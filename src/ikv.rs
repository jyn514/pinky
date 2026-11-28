//! `.ikv` Pre-Processed File-to-KV Cartridges & Instant Multi-File Stitching for Inkling 2 Mini.
//!
//! Because Inkling 2 Mini has **zero RoPE** on stored K/V vectors (positional structure enters solely
//! via dynamic relative bias `r . B[d]` for `d < EXT = 1024` and query log-scale `tau`), arbitrary files
//! and directories can be pre-compiled ONCE into compact `.ikv` binary cartridges and instantly mounted
//! + stitched behind ANY agent's system prompt in milliseconds instead of re-prefilling.
//!
//! Format & OOM-safety highlights:
//! - Versioned `IKV1` binary format with all 6 payload sections **4096-byte aligned** for direct
//!   `F_NOCACHE` `pread` (macOS unified buffer cache never bloats RAM on large 64K-256K+ archives).
//! - Three KV storage codecs:
//!   - `0 = FP16`      : exact archival fp16 (`512 B` per K+V pair; bit-exact 1-file roundtrip)
//!   - `1 = WHT_KV4`   : WHT-128 + Rademacher + 4-bit Lloyd-Max + per-head DC key mean (`132 B` / pair, `3.88x`)
//!   - `2 = WHT_K3V2`  : WHT-128 + Rademacher + 3-bit centered K (`50 B`) + 2-bit V (`34 B`) Lloyd-Max (`84 B` / pair, `6.10x`!)
//! - Page-major 64-token Full-attention pages (`4096 * pair_bytes` per page -> naturally 4 KiB aligned!)
//!   plus compact `144 B` per-`(page, slot, head)` `WHT-2bit` sub-block sketches & `(k_mean, v_mean)`
//!   background centroids so opening a 256K `.ikv` reads `< 100 MiB` (`< 20 ms`) and supports demand-reading
//!   only top-K pages from NVMe.
//! - Multi-file stitching loads Full KV for all files, skips SWA completely for earlier files outside
//!   the live 1024-token tail window (when `recompute_seam == 0`), and optionally refreshes boundary seams
//!   (`recompute_seam`, default 0 tokens/file) or strips a canonical sink-absorber prefix at pack time.

use inkling::engine::{Engine, EXT, HD, NCH, NKV, N_SLOT};
use inkling::kv256k::{Kv256kPool, Kv256kSession};
use inkling::metal::wait_for_gpu;
use inkling::sampler::Sampler;
use inkling::session::{Renderer, Session};
use inkling::tokenizer::Tokenizer;
use objc2_metal::{MTLBuffer, MTLCommandBuffer};
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

// =============================================================================
// Format constants & flags
// =============================================================================

pub const IKV_MAGIC: [u8; 8] = *b"IKV1\0\0\0\0";
pub const IKV_VERSION: u32 = 1;
pub const IKV_ALIGN: u64 = 4096;
pub const IKV_PAGE_TOKS: usize = 64;
pub const IKV_N_FULL: usize = 8;
pub const IKV_N_SWA: usize = 40;
pub const IKV_SWA_RECENT: usize = 256;
pub const IKV_PAGE_SKETCH_BYTES: usize = 144;

/// Exact FP16 storage (`512 B` per K+V pair).
pub const KV_FMT_FP16: u32 = 0;
/// WHT-128 + Rademacher + 4-bit Lloyd-Max + per-head DC key mean (`132 B` per K+V pair, 3.88x).
pub const KV_FMT_WHT_KV4: u32 = 1;
/// WHT-128 + Rademacher + 3-bit DC-centered K (`50 B`) + 2-bit V (`34 B`) Lloyd-Max (`84 B` per K+V pair, 6.10x).
pub const KV_FMT_WHT_K3V2: u32 = 2;

/// `cs_tail` stored as exact FP32 (`3.66 MiB`) instead of FP16 (`1.83 MiB`) for bit-exact archival roundtrips.
pub const IKV_FLAG_CS_FP32: u32 = 1 << 0;
/// Packed with a short canonical sink-absorber prefix that was stripped before writing the cartridge.
pub const IKV_FLAG_PREFIX_CONDITIONED: u32 = 1 << 1;
/// SWA tail stored in tiered precision: older up to 768 tokens in `WHT_KV2`, newest up to 256 tokens in `WHT_KV4`.
pub const IKV_FLAG_SWA_TIERED: u32 = 1 << 2;

const N_THREADS: usize = 8;
const STREAM_PAGE_BATCH: usize = 16; // 16 pages = 1024 tokens per streaming read/write batch (<= 32 MiB peak!)
const FIXED_HEADER_BYTES: usize = 168;
const MAX_SOURCE_NAME_BYTES: usize = 3800;

/// Canonical ~16-token sink-absorber prefix stripped during prefix-conditioned packing.
/// Absorbs token-0 attention sink energy and initializes conv state before token 0 of the file.
pub(crate) const CANONICAL_SINK_PREFIX: &str =
    "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Reference files:\n";

// =============================================================================
// Exact Gaussian N(0, 1) Lloyd-Max tables (Max 1960, verified to 7 decimals)
// =============================================================================

const LM2_VAL: [f32; 4] = [-1.5104176, -0.4527800, 0.4527800, 1.5104176];
const LM2_THR: [f32; 3] = [-0.9815988, 0.0, 0.9815988];

const LM3_VAL: [f32; 8] = [
    -2.1519457, -1.3439093, -0.7560053, -0.2450942, 0.2450942, 0.7560053, 1.3439093, 2.1519457,
];
const LM3_THR: [f32; 7] = [
    -1.7479275, -1.0499573, -0.5005497, 0.0, 0.5005497, 1.0499573, 1.7479275,
];

const LM4_VAL: [f32; 16] = [
    -2.7325896, -2.0690172, -1.6180464, -1.2562312, -0.9423405, -0.6567591, -0.3880483, -0.1283950,
    0.1283950, 0.3880483, 0.6567591, 0.9423405, 1.2562312, 1.6180464, 2.0690172, 2.7325896,
];
const LM4_THR: [f32; 15] = [
    -2.4008034, -1.8435318, -1.4371388, -1.0992858, -0.7995498, -0.5224037, -0.2582217, 0.0,
    0.2582217, 0.5224037, 0.7995498, 1.0992858, 1.4371388, 1.8435318, 2.4008034,
];

// =============================================================================
// FP16, FNV-1a, Math & Self-Contained WHT-128 + Lloyd-Max Codec
// =============================================================================

static H2F_LUT: OnceLock<Vec<f32>> = OnceLock::new();

#[inline]
fn h2f_lut() -> &'static [f32] {
    H2F_LUT.get_or_init(|| {
        (0..65536u32)
            .map(|h| {
                let sg = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 };
                let e = ((h >> 10) & 31) as i32;
                let m = (h & 1023) as f32;
                if e == 0 {
                    sg * m * 2f32.powi(-24)
                } else if e == 31 {
                    0.0
                } else {
                    sg * (1.0 + m / 1024.0) * 2f32.powi(e - 15)
                }
            })
            .collect()
    })
}

#[inline]
fn f32_to_f16(v: f32) -> u16 {
    if !v.is_finite() {
        return if v.is_nan() {
            0
        } else if v.is_sign_negative() {
            0xFBFF
        } else {
            0x7BFF
        };
    }
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    if v == 0.0 || exp < -10 {
        return sign;
    }
    if exp <= 0 {
        let mant = (bits & 0x7fffff) | 0x800000;
        let shift = (14 - exp) as u32;
        let sub = mant >> shift;
        let rem = mant & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        let round = if rem > half || (rem == half && (sub & 1) == 1) {
            1
        } else {
            0
        };
        return sign | ((sub + round) as u16);
    }
    let mant = (bits >> 13) & 0x3ff;
    let rem = bits & 0x1fff;
    let mut h = ((exp as u32) << 10 | mant)
        + if rem > 0x1000 || (rem == 0x1000 && (mant & 1) == 1) {
            1
        } else {
            0
        };
    if h >= 0x7c00 {
        h = 0x7bff;
    }
    sign | (h as u16)
}

#[inline]
pub(crate) fn fnv1a_bytes(data: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

#[inline]
fn align_up(v: u64, align: u64) -> u64 {
    (v + align - 1) & !(align - 1)
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn rademacher_signs(is_swa: bool, slot_idx: usize, is_v: usize, g: usize) -> [f32; HD] {
    let seed = ((is_swa as u64) << 40)
        ^ ((slot_idx as u64) << 16)
        ^ ((is_v as u64) << 8)
        ^ (g as u64)
        ^ 0x494B_5631_A5A5_5A5Au64;
    let mut st = seed;
    let mut s = [1.0f32; HD];
    let b0 = splitmix64(&mut st);
    let b1 = splitmix64(&mut st);
    for i in 0..64 {
        s[i] = if (b0 >> i) & 1 == 0 { 1.0 } else { -1.0 };
        s[64 + i] = if (b1 >> i) & 1 == 0 { 1.0 } else { -1.0 };
    }
    s
}

/// Exact normalized 128-point Fast Walsh-Hadamard Transform (`H_128 * x`, symmetric & self-inverse).
#[inline]
fn wht_128(x: &mut [f32; HD]) {
    let mut h = 1usize;
    while h < HD {
        let step = h * 2;
        let mut i = 0;
        while i < HD {
            for j in i..i + h {
                let u = x[j];
                let v = x[j + h];
                x[j] = u + v;
                x[j + h] = u - v;
            }
            i += step;
        }
        h = step;
    }
    const INV_SQRT_128: f32 = 0.08838834764831845;
    for v in x.iter_mut() {
        *v *= INV_SQRT_128;
    }
}

#[inline]
fn rotate_fwd(x: &[f32; HD], signs: &[f32; HD]) -> [f32; HD] {
    let mut y = [0.0f32; HD];
    for c in 0..HD {
        y[c] = x[c] * signs[c];
    }
    wht_128(&mut y);
    y
}

#[inline]
fn rotate_inv(y: &[f32; HD], signs: &[f32; HD]) -> [f32; HD] {
    let mut x = *y;
    wht_128(&mut x);
    for c in 0..HD {
        x[c] *= signs[c];
    }
    x
}

#[inline(always)]
fn vec_rms(y: &[f32; HD]) -> f32 {
    let mut acc = [0.0f32; 8];
    for c in (0..HD).step_by(8) {
        for u in 0..8 {
            let v = y[c + u];
            acc[u] += v * v;
        }
    }
    let ss = (acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7]);
    (ss * (1.0 / HD as f32)).sqrt()
}

#[inline(always)]
fn quant_lm2(u: f32) -> u8 {
    ((u >= LM2_THR[0]) as u8) + ((u >= LM2_THR[1]) as u8) + ((u >= LM2_THR[2]) as u8)
}

#[inline(always)]
fn quant_lm3(u: f32) -> u32 {
    if u < 0.0 {
        if u < LM3_THR[1] {
            if u < LM3_THR[0] { 0 } else { 1 }
        } else if u < LM3_THR[2] {
            2
        } else {
            3
        }
    } else if u < LM3_THR[5] {
        if u < LM3_THR[4] { 4 } else { 5 }
    } else if u < LM3_THR[6] {
        6
    } else {
        7
    }
}

#[inline(always)]
fn quant_lm4(u: f32) -> u8 {
    if u < 0.0 {
        if u < LM4_THR[3] {
            if u < LM4_THR[1] {
                if u < LM4_THR[0] { 0 } else { 1 }
            } else if u < LM4_THR[2] {
                2
            } else {
                3
            }
        } else if u < LM4_THR[5] {
            if u < LM4_THR[4] { 4 } else { 5 }
        } else if u < LM4_THR[6] {
            6
        } else {
            7
        }
    } else if u < LM4_THR[11] {
        if u < LM4_THR[9] {
            if u < LM4_THR[8] { 8 } else { 9 }
        } else if u < LM4_THR[10] {
            10
        } else {
            11
        }
    } else if u < LM4_THR[13] {
        if u < LM4_THR[12] { 12 } else { 13 }
    } else if u < LM4_THR[14] {
        14
    } else {
        15
    }
}

/// Encode already-rotated 128-dim vector into 2-bit Lloyd-Max: `32 B` codes + `2 B` f16 RMS scale = `34 B`.
#[inline]
fn pack_rot_lm2(y: &[f32; HD], out: &mut [u8]) {
    debug_assert_eq!(out.len(), 34);
    let rms = vec_rms(y);
    if rms <= 1e-12 {
        out.fill(0);
        return;
    }
    let sc_h = f32_to_f16(rms);
    let rms_q = h2f_lut()[sc_h as usize];
    if rms_q <= 1e-12 {
        out.fill(0);
        return;
    }
    let inv = 1.0 / rms_q;
    for i in 0..32 {
        let c = i * 4;
        let q0 = quant_lm2(y[c] * inv);
        let q1 = quant_lm2(y[c + 1] * inv);
        let q2 = quant_lm2(y[c + 2] * inv);
        let q3 = quant_lm2(y[c + 3] * inv);
        out[i] = q0 | (q1 << 2) | (q2 << 4) | (q3 << 6);
    }
    let sb = sc_h.to_le_bytes();
    out[32] = sb[0];
    out[33] = sb[1];
}

/// Decode 2-bit Lloyd-Max (`34 B`) into rotated 128-dim vector.
#[inline]
fn unpack_rot_lm2(src: &[u8], lut: &[f32], y: &mut [f32; HD]) {
    debug_assert_eq!(src.len(), 34);
    let sc_h = u16::from_le_bytes([src[32], src[33]]);
    let rms = lut[sc_h as usize];
    if rms == 0.0 {
        y.fill(0.0);
        return;
    }
    let v0 = LM2_VAL[0] * rms;
    let v1 = LM2_VAL[1] * rms;
    let v2 = LM2_VAL[2] * rms;
    let v3 = LM2_VAL[3] * rms;
    let tbl = [v0, v1, v2, v3];
    for i in 0..32 {
        let b = src[i] as usize;
        let c = i * 4;
        y[c] = tbl[b & 3];
        y[c + 1] = tbl[(b >> 2) & 3];
        y[c + 2] = tbl[(b >> 4) & 3];
        y[c + 3] = tbl[(b >> 6) & 3];
    }
}

/// Encode already-rotated 128-dim vector into 3-bit Lloyd-Max: `48 B` packed codes + `2 B` f16 RMS scale = `50 B`.
#[inline]
fn pack_rot_lm3(y: &[f32; HD], out: &mut [u8]) {
    debug_assert_eq!(out.len(), 50);
    let rms = vec_rms(y);
    if rms <= 1e-12 {
        out.fill(0);
        return;
    }
    let sc_h = f32_to_f16(rms);
    let rms_q = h2f_lut()[sc_h as usize];
    if rms_q <= 1e-12 {
        out.fill(0);
        return;
    }
    let inv = 1.0 / rms_q;
    for grp in 0..16 {
        let c = grp * 8;
        let bits: u32 = quant_lm3(y[c] * inv)
            | (quant_lm3(y[c + 1] * inv) << 3)
            | (quant_lm3(y[c + 2] * inv) << 6)
            | (quant_lm3(y[c + 3] * inv) << 9)
            | (quant_lm3(y[c + 4] * inv) << 12)
            | (quant_lm3(y[c + 5] * inv) << 15)
            | (quant_lm3(y[c + 6] * inv) << 18)
            | (quant_lm3(y[c + 7] * inv) << 21);
        let o = grp * 3;
        out[o] = (bits & 0xFF) as u8;
        out[o + 1] = ((bits >> 8) & 0xFF) as u8;
        out[o + 2] = ((bits >> 16) & 0xFF) as u8;
    }
    let sb = sc_h.to_le_bytes();
    out[48] = sb[0];
    out[49] = sb[1];
}

/// Decode 3-bit Lloyd-Max (`50 B`) into rotated 128-dim vector.
#[inline]
fn unpack_rot_lm3(src: &[u8], lut: &[f32], y: &mut [f32; HD]) {
    debug_assert_eq!(src.len(), 50);
    let sc_h = u16::from_le_bytes([src[48], src[49]]);
    let rms = lut[sc_h as usize];
    if rms == 0.0 {
        y.fill(0.0);
        return;
    }
    let mut tbl = [0.0f32; 8];
    for i in 0..8 {
        tbl[i] = LM3_VAL[i] * rms;
    }
    for grp in 0..16 {
        let o = grp * 3;
        let bits: u32 = (src[o] as u32) | ((src[o + 1] as u32) << 8) | ((src[o + 2] as u32) << 16);
        let c = grp * 8;
        y[c] = tbl[(bits & 7) as usize];
        y[c + 1] = tbl[((bits >> 3) & 7) as usize];
        y[c + 2] = tbl[((bits >> 6) & 7) as usize];
        y[c + 3] = tbl[((bits >> 9) & 7) as usize];
        y[c + 4] = tbl[((bits >> 12) & 7) as usize];
        y[c + 5] = tbl[((bits >> 15) & 7) as usize];
        y[c + 6] = tbl[((bits >> 18) & 7) as usize];
        y[c + 7] = tbl[((bits >> 21) & 7) as usize];
    }
}

/// Encode already-rotated 128-dim vector into 4-bit Lloyd-Max: `64 B` nibbles + `2 B` f16 RMS scale = `66 B`.
#[inline]
fn pack_rot_lm4(y: &[f32; HD], out: &mut [u8]) {
    debug_assert_eq!(out.len(), 66);
    let rms = vec_rms(y);
    if rms <= 1e-12 {
        out.fill(0);
        return;
    }
    let sc_h = f32_to_f16(rms);
    let rms_q = h2f_lut()[sc_h as usize];
    if rms_q <= 1e-12 {
        out.fill(0);
        return;
    }
    let inv = 1.0 / rms_q;
    for i in 0..64 {
        let c = i * 2;
        let q0 = quant_lm4(y[c] * inv);
        let q1 = quant_lm4(y[c + 1] * inv);
        out[i] = q0 | (q1 << 4);
    }
    let sb = sc_h.to_le_bytes();
    out[64] = sb[0];
    out[65] = sb[1];
}

/// Decode 4-bit Lloyd-Max (`66 B`) into rotated 128-dim vector.
#[inline]
fn unpack_rot_lm4(src: &[u8], lut: &[f32], y: &mut [f32; HD]) {
    debug_assert_eq!(src.len(), 66);
    let sc_h = u16::from_le_bytes([src[64], src[65]]);
    let rms = lut[sc_h as usize];
    if rms == 0.0 {
        y.fill(0.0);
        return;
    }
    let mut tbl = [0.0f32; 16];
    for i in 0..16 {
        tbl[i] = LM4_VAL[i] * rms;
    }
    for i in 0..64 {
        let b = src[i] as usize;
        let c = i * 2;
        y[c] = tbl[b & 0xF];
        y[c + 1] = tbl[b >> 4];
    }
}

#[inline]
fn dot128(a: &[f32; HD], b: &[f32; HD]) -> f32 {
    let mut acc = [0.0f32; 8];
    for c in (0..HD).step_by(8) {
        for u in 0..8 {
            acc[u] += a[c + u] * b[c + u];
        }
    }
    (acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7])
}

#[inline]
fn dot_rot_lm2(q_rot: &[f32; HD], code34: &[u8], lut: &[f32]) -> f32 {
    let sc_h = u16::from_le_bytes([code34[32], code34[33]]);
    let rms = lut[sc_h as usize];
    if rms == 0.0 {
        return 0.0;
    }
    let mut acc = 0.0f32;
    for i in 0..32 {
        let b = code34[i] as usize;
        let c = i * 4;
        acc += q_rot[c] * LM2_VAL[b & 3]
            + q_rot[c + 1] * LM2_VAL[(b >> 2) & 3]
            + q_rot[c + 2] * LM2_VAL[(b >> 4) & 3]
            + q_rot[c + 3] * LM2_VAL[(b >> 6) & 3];
    }
    acc * rms
}

#[inline]
fn softcap(x: f32, c: f32) -> f32 {
    if c > 0.0 { c * (x / c).tanh() } else { x }
}

#[inline]
fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |b, (i, &x)| {
            if x > b.1 { (i, x) } else { b }
        })
        .0
}

fn kl_div(gt: &[f32], cand: &[f32]) -> f64 {
    let lse = |v: &[f32]| -> f64 {
        let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let s: f64 = v.iter().map(|&x| ((x as f64) - m).exp()).sum();
        m + s.ln()
    };
    let (lg, lc) = (lse(gt), lse(cand));
    gt.iter()
        .zip(cand)
        .map(|(&g, &c)| {
            let log_pg = g as f64 - lg;
            let log_pc = c as f64 - lc;
            log_pg.exp() * (log_pg - log_pc)
        })
        .sum::<f64>()
        .max(0.0)
}

#[inline]
pub(crate) fn kv_fmt_name(kv_format: u32) -> &'static str {
    match kv_format {
        KV_FMT_FP16 => "FP16",
        KV_FMT_WHT_KV4 => "WHT_KV4",
        KV_FMT_WHT_K3V2 => "WHT_K3V2",
        _ => "UNKNOWN",
    }
}

#[inline]
pub(crate) fn kv_bits_to_format(kv_bits: u32) -> u32 {
    match kv_bits {
        16 => KV_FMT_FP16,
        4 => KV_FMT_WHT_KV4,
        3 | 2 | 0 => KV_FMT_WHT_K3V2,
        _ => KV_FMT_WHT_K3V2,
    }
}

/// Canonical `// === FILE: <rel_path> ===\n...` document framing shared between `pack` and shadow `.ikv`.
pub(crate) fn format_file_document(rel_path: &str, text: &str) -> String {
    let mut doc = String::with_capacity(text.len() + rel_path.len() + 32);
    doc.push_str(&format!("// === FILE: {rel_path} ===\n"));
    doc.push_str(text);
    if !doc.ends_with('\n') {
        doc.push('\n');
    }
    doc.push('\n');
    doc
}

/// Byte size of one `(K, V)` 128-dim pair in Full-attention pages.
#[inline]
pub fn full_pair_bytes(kv_format: u32) -> usize {
    match kv_format {
        KV_FMT_FP16 => 512,     // 256 B K + 256 B V
        KV_FMT_WHT_KV4 => 132,  // 66 B K + 66 B V
        KV_FMT_WHT_K3V2 => 84,  // 50 B K + 34 B V (6.10x smaller than FP16!)
        _ => 512,
    }
}

/// Byte size of one Full-attention page (`8 slots * 8 kv_heads * 64 tokens * pair_bytes`).
/// Because `8 * 8 * 64 = 4096`, EVERY format's page stride is an EXACT multiple of 4096 bytes!
#[inline]
pub fn full_page_stride_bytes(kv_format: u32, n_full: usize, nkv: usize, page_toks: usize) -> usize {
    n_full * nkv * page_toks * full_pair_bytes(kv_format)
}

// =============================================================================
// `.ikv` Binary Header & Page Sketch Structures
// =============================================================================

#[derive(Clone, Debug)]
pub struct IkvHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub flags: u32,
    pub kv_format: u32,
    pub n_tokens: u64,
    pub swa_tail_len: u32,
    pub n_full_slots: u32,
    pub n_swa_slots: u32,
    pub nkv: u32,
    pub hd: u32,
    pub page_toks: u32,
    pub content_hash: u64,
    pub model_vocab: u32,
    #[allow(dead_code)]
    pub source_name_len: u32,
    pub tokens_off: u64,
    pub tokens_len: u64,
    pub dc_mean_off: u64,
    pub dc_mean_len: u64,
    pub full_pages_off: u64,
    pub full_pages_len: u64,
    pub page_sketch_off: u64,
    pub page_sketch_len: u64,
    pub swa_tail_off: u64,
    pub swa_tail_len_bytes: u64,
    pub cs_tail_off: u64,
    pub cs_tail_len: u64,
    pub source_name: String,
}

impl IkvHeader {
    pub fn n_pages(&self) -> usize {
        (self.n_tokens as usize).div_ceil(self.page_toks as usize)
    }

    pub fn serialize_page(&self) -> Vec<u8> {
        let name_bytes = self.source_name.as_bytes();
        let name_len = name_bytes.len().min(MAX_SOURCE_NAME_BYTES);
        let total = align_up((FIXED_HEADER_BYTES + name_len) as u64, IKV_ALIGN) as usize;
        let mut buf = vec![0u8; total];
        let mut o = 0usize;
        let put_bytes = |buf: &mut [u8], o: &mut usize, b: &[u8]| {
            buf[*o..*o + b.len()].copy_from_slice(b);
            *o += b.len();
        };
        put_bytes(&mut buf, &mut o, &self.magic);
        put_bytes(&mut buf, &mut o, &self.version.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.flags.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.kv_format.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.n_tokens.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.swa_tail_len.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.n_full_slots.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.n_swa_slots.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.nkv.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.hd.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.page_toks.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.content_hash.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.model_vocab.to_le_bytes());
        put_bytes(&mut buf, &mut o, &(name_len as u32).to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.tokens_off.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.tokens_len.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.dc_mean_off.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.dc_mean_len.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.full_pages_off.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.full_pages_len.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.page_sketch_off.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.page_sketch_len.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.swa_tail_off.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.swa_tail_len_bytes.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.cs_tail_off.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.cs_tail_len.to_le_bytes());
        put_bytes(&mut buf, &mut o, &0u32.to_le_bytes()); // reserved padding to 168 B
        debug_assert_eq!(o, FIXED_HEADER_BYTES);
        put_bytes(&mut buf, &mut o, &name_bytes[..name_len]);
        buf
    }

    pub fn deserialize(buf: &[u8]) -> Result<Self, String> {
        if buf.len() < FIXED_HEADER_BYTES {
            return Err(format!("ikv header truncated ({} bytes)", buf.len()));
        }
        let rd_u32 = |o: &mut usize| -> u32 {
            let v = u32::from_le_bytes(buf[*o..*o + 4].try_into().unwrap());
            *o += 4;
            v
        };
        let rd_u64 = |o: &mut usize| -> u64 {
            let v = u64::from_le_bytes(buf[*o..*o + 8].try_into().unwrap());
            *o += 8;
            v
        };
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&buf[0..8]);
        let mut o = 8usize;
        if magic != IKV_MAGIC {
            return Err(format!("invalid .ikv magic: {:?}", magic));
        }
        let version = rd_u32(&mut o);
        if version != IKV_VERSION {
            return Err(format!("unsupported .ikv version {version} (expected {IKV_VERSION})"));
        }
        let flags = rd_u32(&mut o);
        let kv_format = rd_u32(&mut o);
        if kv_format > KV_FMT_WHT_K3V2 {
            return Err(format!("unsupported .ikv kv_format {kv_format}"));
        }
        let n_tokens = rd_u64(&mut o);
        let swa_tail_len = rd_u32(&mut o);
        let n_full_slots = rd_u32(&mut o);
        let n_swa_slots = rd_u32(&mut o);
        let nkv = rd_u32(&mut o);
        let hd = rd_u32(&mut o);
        let page_toks = rd_u32(&mut o);
        let content_hash = rd_u64(&mut o);
        let model_vocab = rd_u32(&mut o);
        let source_name_len = rd_u32(&mut o);
        let tokens_off = rd_u64(&mut o);
        let tokens_len = rd_u64(&mut o);
        let dc_mean_off = rd_u64(&mut o);
        let dc_mean_len = rd_u64(&mut o);
        let full_pages_off = rd_u64(&mut o);
        let full_pages_len = rd_u64(&mut o);
        let page_sketch_off = rd_u64(&mut o);
        let page_sketch_len = rd_u64(&mut o);
        let swa_tail_off = rd_u64(&mut o);
        let swa_tail_len_bytes = rd_u64(&mut o);
        let cs_tail_off = rd_u64(&mut o);
        let cs_tail_len = rd_u64(&mut o);
        let _reserved = rd_u32(&mut o);
        debug_assert_eq!(o, FIXED_HEADER_BYTES);

        let name_end = FIXED_HEADER_BYTES + (source_name_len as usize).min(MAX_SOURCE_NAME_BYTES);
        if name_end > buf.len() {
            return Err("ikv source_name extends past header page".into());
        }
        let source_name = String::from_utf8_lossy(&buf[FIXED_HEADER_BYTES..name_end]).to_string();
        if n_tokens == 0 || page_toks == 0 {
            return Err("ikv contains 0 tokens or 0 page_toks".into());
        }
        Ok(Self {
            magic,
            version,
            flags,
            kv_format,
            n_tokens,
            swa_tail_len,
            n_full_slots,
            n_swa_slots,
            nkv,
            hd,
            page_toks,
            content_hash,
            model_vocab,
            source_name_len,
            tokens_off,
            tokens_len,
            dc_mean_off,
            dc_mean_len,
            full_pages_off,
            full_pages_len,
            page_sketch_off,
            page_sketch_len,
            swa_tail_off,
            swa_tail_len_bytes,
            cs_tail_off,
            cs_tail_len,
            source_name,
        })
    }
}

/// Compact 144-byte per-`(page, full_slot, kv_head)` sketch record for O(1) RAM 256K mounting
/// and instant top-K page retrieval + diffuse background centroid approximation.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PageSketch {
    /// WHT-2bit sketch of sub-block 0 (tokens `0..32` centered rotated key mean): 32B codes + 2B f16 rms.
    pub sub_k0: [u8; 34],
    /// WHT-2bit sketch of sub-block 1 (tokens `32..64` centered rotated key mean): 32B codes + 2B f16 rms.
    pub sub_k1: [u8; 34],
    /// WHT-2bit background key centroid `k_mean` (centered rotated).
    pub bg_k: [u8; 34],
    /// WHT-2bit background value centroid `v_mean` (rotated).
    pub bg_v: [u8; 34],
    /// Max L2 radius `max ||k_j - k_mean||_2` in this page (FP16).
    pub k_radius: u16,
    /// Number of valid tokens in this page (`1..=64`).
    pub valid_count: u16,
    pub pad: u32,
}

const _: () = assert!(std::mem::size_of::<PageSketch>() == IKV_PAGE_SKETCH_BYTES);

impl Default for PageSketch {
    fn default() -> Self {
        Self {
            sub_k0: [0u8; 34],
            sub_k1: [0u8; 34],
            bg_k: [0u8; 34],
            bg_v: [0u8; 34],
            k_radius: 0,
            valid_count: 0,
            pad: 0,
        }
    }
}

// =============================================================================
// Mounted `.ikv` Reader (`F_NOCACHE` + Demand Page I/O)
// =============================================================================

/// An opened `.ikv` cartridge backed by an `F_NOCACHE` file handle.
/// Mounting a 256K cartridge reads ONLY the 4 KiB header, 16 KiB DC means, and 36 MiB page sketches
/// into RAM (`< 40 MiB`, `< 20 ms`), leaving the 1.3+ GiB Full-KV pages on NVMe for streaming or top-K demand reads!
pub struct MountedIkv {
    pub path: String,
    pub file: File,
    pub file_bytes: u64,
    pub header: IkvHeader,
    /// `[n_full_slots][nkv][HD]` per-head DC key means in f32 (zero when `kv_format == FP16`).
    pub dc_mean: Vec<f32>,
    /// `[n_pages][n_full_slots][nkv]` compact `144 B` page sketches.
    pub sketches: Vec<PageSketch>,
}

impl MountedIkv {
    /// Open an `.ikv` cartridge with `F_NOCACHE` enabled and load ONLY its lightweight index (header + DC + sketches).
    pub fn open(path: &str) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("open {path}: {e}"))?;
        let file_bytes = file.metadata().map_err(|e| format!("stat {path}: {e}"))?.len();
        unsafe {
            libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1);
        }
        let mut hdr_buf = vec![0u8; IKV_ALIGN as usize];
        if file_bytes < IKV_ALIGN {
            return Err(format!("{path}: file too small ({file_bytes} B)"));
        }
        file.read_exact_at(&mut hdr_buf, 0)
            .map_err(|e| format!("read header {path}: {e}"))?;
        let header = IkvHeader::deserialize(&hdr_buf)?;
        if header.n_full_slots as usize != IKV_N_FULL
            || header.n_swa_slots as usize != IKV_N_SWA
            || header.nkv as usize != NKV
            || header.hd as usize != HD
            || header.page_toks as usize != IKV_PAGE_TOKS
        {
            return Err(format!(
                "{path}: incompatible geometry full={} swa={} nkv={} hd={} page={}",
                header.n_full_slots, header.n_swa_slots, header.nkv, header.hd, header.page_toks
            ));
        }

        // Load DC key means (16 KiB)
        let lut = h2f_lut();
        let dc_elems = IKV_N_FULL * NKV * HD;
        let mut dc_raw = vec![0u8; dc_elems * 2];
        if header.dc_mean_len as usize == dc_raw.len() {
            file.read_exact_at(&mut dc_raw, header.dc_mean_off)
                .map_err(|e| format!("read dc_mean {path}: {e}"))?;
        }
        let mut dc_mean = vec![0.0f32; dc_elems];
        for i in 0..dc_elems {
            let h = u16::from_le_bytes([dc_raw[i * 2], dc_raw[i * 2 + 1]]);
            dc_mean[i] = lut[h as usize];
        }

        // Load compact page sketches (`9 KiB / page` -> 36 MiB at 256K)
        let n_pages = header.n_pages();
        let n_sk = n_pages * IKV_N_FULL * NKV;
        let expected_sk_bytes = n_sk * IKV_PAGE_SKETCH_BYTES;
        let mut sketches = vec![PageSketch::default(); n_sk];
        if header.page_sketch_len as usize == expected_sk_bytes && expected_sk_bytes > 0 {
            let sk_bytes = unsafe {
                std::slice::from_raw_parts_mut(
                    sketches.as_mut_ptr() as *mut u8,
                    expected_sk_bytes,
                )
            };
            file.read_exact_at(sk_bytes, header.page_sketch_off)
                .map_err(|e| format!("read page_sketch {path}: {e}"))?;
        }

        Ok(Self {
            path: path.to_string(),
            file,
            file_bytes,
            header,
            dc_mean,
            sketches,
        })
    }

    pub fn validate_for_engine(&self, eng: &Engine) -> Result<(), String> {
        if self.header.model_vocab as usize != eng.n_vocab {
            return Err(format!(
                "{}: vocab mismatch (cartridge {} vs engine {})",
                self.path, self.header.model_vocab, eng.n_vocab
            ));
        }
        let n_swa = eng.slot_kind.iter().filter(|k| k.0).count();
        let n_full = N_SLOT - n_swa;
        if n_full != IKV_N_FULL || n_swa != IKV_N_SWA {
            return Err(format!(
                "{}: engine slot layout ({n_full} full, {n_swa} swa) does not match IKV1",
                self.path
            ));
        }
        Ok(())
    }

    #[inline]
    pub fn n_tokens(&self) -> usize {
        self.header.n_tokens as usize
    }

    #[inline]
    pub fn swa_tail_len(&self) -> usize {
        self.header.swa_tail_len as usize
    }

    #[inline]
    pub fn full_page_bytes(&self) -> usize {
        full_page_stride_bytes(self.header.kv_format, IKV_N_FULL, NKV, IKV_PAGE_TOKS)
    }

    /// Read the first `count` raw token IDs (`count <= n_tokens`) directly from the cartridge.
    pub fn read_tokens_prefix(&self, count: usize) -> Result<Vec<u32>, String> {
        let n = count.min(self.n_tokens());
        self.read_tokens_range(0, n)
    }

    /// Read all `n_tokens` raw token IDs from the cartridge.
    pub fn read_all_tokens(&self) -> Result<Vec<u32>, String> {
        self.read_tokens_range(0, self.n_tokens())
    }

    /// Read raw token IDs for range `[t_start .. t_end)` directly via `pread`.
    pub fn read_tokens_range(&self, t_start: usize, t_end: usize) -> Result<Vec<u32>, String> {
        let n_toks = self.n_tokens();
        if t_start > t_end || t_end > n_toks {
            return Err(format!(
                "token range [{t_start}..{t_end}) out of bounds for {} ({n_toks} tok)",
                self.path
            ));
        }
        let n = t_end - t_start;
        if n == 0 {
            return Ok(Vec::new());
        }
        let mut raw = vec![0u8; n * 4];
        let off = self.header.tokens_off + (t_start as u64) * 4;
        self.file
            .read_exact_at(&mut raw, off)
            .map_err(|e| format!("read tokens [{t_start}..{t_end}) {}: {e}", self.path))?;
        let mut toks = Vec::with_capacity(n);
        for chunk in raw.chunks_exact(4) {
            toks.push(u32::from_le_bytes(chunk.try_into().unwrap()));
        }
        Ok(toks)
    }

    /// Read a single 4096-aligned Full-attention page directly via `F_NOCACHE pread` (256K demand-paging primitive).
    pub fn read_full_page(&self, page_idx: usize, out_buf: &mut [u8]) -> Result<(), String> {
        let pbytes = self.full_page_bytes();
        if page_idx >= self.header.n_pages() {
            return Err(format!("page {page_idx} out of range ({})", self.header.n_pages()));
        }
        if out_buf.len() != pbytes {
            return Err(format!("page buf len {} != expected {}", out_buf.len(), pbytes));
        }
        let off = self.header.full_pages_off + (page_idx as u64) * (pbytes as u64);
        self.file
            .read_exact_at(out_buf, off)
            .map_err(|e| format!("pread page {page_idx} of {}: {e}", self.path))
    }

    /// Score all pages for `(fi, g)` in RAM using the `WHT-2bit` sub-block sketches + `dc_mean`
    /// and return the `top_k` `(page_idx, score)` pairs for demand page reads!
    pub fn score_pages_for_query(
        &self,
        fi: usize,
        g: usize,
        q: &[f32; HD],
        top_k: usize,
    ) -> Vec<(usize, f32)> {
        let n_pages = self.header.n_pages();
        if n_pages == 0 || top_k == 0 {
            return Vec::new();
        }
        let lut = h2f_lut();
        let signs_k = rademacher_signs(false, fi, 0, g);
        let q_rot = rotate_fwd(q, &signs_k);
        let dc_base = (fi * NKV + g) * HD;
        let mut dc_arr = [0.0f32; HD];
        dc_arr.copy_from_slice(&self.dc_mean[dc_base..dc_base + HD]);
        let q_dc = dot128(q, &dc_arr);
        let q_norm = (dot128(q, q)).sqrt();

        let mut scored: Vec<(usize, f32)> = Vec::with_capacity(n_pages);
        for p in 0..n_pages {
            let sk = &self.sketches[(p * IKV_N_FULL + fi) * NKV + g];
            let s0 = dot_rot_lm2(&q_rot, &sk.sub_k0, lut);
            let s1 = if sk.valid_count > 32 {
                dot_rot_lm2(&q_rot, &sk.sub_k1, lut)
            } else {
                f32::NEG_INFINITY
            };
            let s_bg = dot_rot_lm2(&q_rot, &sk.bg_k, lut) + 0.15 * q_norm * lut[sk.k_radius as usize];
            let score = q_dc + s0.max(s1).max(s_bg);
            scored.push((p, score));
        }
        let k = top_k.min(n_pages);
        scored.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
        scored.truncate(k);
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        scored
    }

    /// Core parallel page-range Full-KV decoder supporting all 3 codecs (`FP16`, `WHT_KV4`, `WHT_K3V2`).
    /// Reads ONLY overlapping 64-token pages `p_lo = t_start / 64 .. p_hi = t_end.div_ceil(64)` via
    /// `F_NOCACHE pread`, decoding local token `loc in [t_start .. t_end)` into head buffer offset
    /// `(dst_pos0 + (loc - t_start)) * HD`. Returns `(pages_read, disk_bytes_read)`.
    fn decode_full_range_to_heads(
        &self,
        t_start: usize,
        t_end: usize,
        dst_pos0: usize,
        k_heads: &[usize],
        v_heads: &[usize],
    ) -> Result<(usize, u64), String> {
        let n_toks = self.n_tokens();
        if t_start > t_end || t_end > n_toks {
            return Err(format!(
                "full-KV slice [{t_start}..{t_end}) out of bounds for {} ({n_toks} tok)",
                self.path
            ));
        }
        if t_start == t_end {
            return Ok((0, 0));
        }
        debug_assert_eq!(k_heads.len(), IKV_N_FULL * NKV);
        debug_assert_eq!(v_heads.len(), IKV_N_FULL * NKV);

        let p_lo = t_start / IKV_PAGE_TOKS;
        let p_hi = t_end.div_ceil(IKV_PAGE_TOKS);
        let total_pages = p_hi - p_lo;
        let kv_fmt = self.header.kv_format;
        let pair_b = full_pair_bytes(kv_fmt);
        let page_b = self.full_page_bytes();
        let head_b = IKV_PAGE_TOKS * pair_b;
        let slot_b = NKV * head_b;
        let lut = h2f_lut();
        let dc_mean = &self.dc_mean;

        // Bounded streaming buffer: at most STREAM_PAGE_BATCH pages in RAM at once!
        let batch_pages = STREAM_PAGE_BATCH.min(total_pages).max(1);
        let mut io_buf = vec![0u8; batch_pages * page_b];
        let mut bytes_read = 0u64;

        let mut p_cur = p_lo;
        while p_cur < p_hi {
            let n_p = (p_hi - p_cur).min(batch_pages);
            let read_len = n_p * page_b;
            let file_off = self.header.full_pages_off + (p_cur as u64) * (page_b as u64);
            self.file
                .read_exact_at(&mut io_buf[..read_len], file_off)
                .map_err(|e| format!("pread full_pages {} @ page {p_cur}: {e}", self.path))?;
            bytes_read += read_len as u64;

            let n_tasks = n_p * IKV_N_FULL * NKV;
            let next = AtomicUsize::new(0);
            let io_ref = &io_buf[..read_len];

            std::thread::scope(|sc| {
                for _ in 0..N_THREADS.min(n_tasks) {
                    sc.spawn(|| {
                        let mut yk = [0.0f32; HD];
                        let mut yv = [0.0f32; HD];
                        loop {
                            let task = next.fetch_add(1, Ordering::Relaxed);
                            if task >= n_tasks {
                                break;
                            }
                            let lp = task / (IKV_N_FULL * NKV);
                            let rem = task % (IKV_N_FULL * NKV);
                            let fi = rem / NKV;
                            let g = rem % NKV;
                            let page_idx = p_cur + lp;
                            let tok_p0 = page_idx * IKV_PAGE_TOKS;
                            let tok_p1 = (tok_p0 + IKV_PAGE_TOKS).min(t_end);
                            let loc_a = tok_p0.max(t_start);
                            if loc_a >= tok_p1 {
                                continue;
                            }
                            let pt_start = loc_a - tok_p0;
                            let pt_end = tok_p1 - tok_p0;

                            let head_idx = fi * NKV + g;
                            let dst_k_head = k_heads[head_idx] as *mut u16;
                            let dst_v_head = v_heads[head_idx] as *mut u16;
                            let src_head = &io_ref[lp * page_b + fi * slot_b + g * head_b
                                ..lp * page_b + fi * slot_b + (g + 1) * head_b];

                            if kv_fmt == KV_FMT_FP16 {
                                for t in pt_start..pt_end {
                                    let dst_pos = dst_pos0 + (tok_p0 + t - t_start);
                                    let p_off = t * 512;
                                    unsafe {
                                        std::ptr::copy_nonoverlapping(
                                            src_head.as_ptr().add(p_off),
                                            dst_k_head.add(dst_pos * HD) as *mut u8,
                                            256,
                                        );
                                        std::ptr::copy_nonoverlapping(
                                            src_head.as_ptr().add(p_off + 256),
                                            dst_v_head.add(dst_pos * HD) as *mut u8,
                                            256,
                                        );
                                    }
                                }
                            } else {
                                let signs_k = rademacher_signs(false, fi, 0, g);
                                let signs_v = rademacher_signs(false, fi, 1, g);
                                let dc = &dc_mean[head_idx * HD..(head_idx + 1) * HD];
                                for t in pt_start..pt_end {
                                    let dst_pos = dst_pos0 + (tok_p0 + t - t_start);
                                    let p_off = t * pair_b;
                                    if kv_fmt == KV_FMT_WHT_KV4 {
                                        unpack_rot_lm4(&src_head[p_off..p_off + 66], lut, &mut yk);
                                        unpack_rot_lm4(
                                            &src_head[p_off + 66..p_off + 132],
                                            lut,
                                            &mut yv,
                                        );
                                    } else {
                                        unpack_rot_lm3(&src_head[p_off..p_off + 50], lut, &mut yk);
                                        unpack_rot_lm2(
                                            &src_head[p_off + 50..p_off + 84],
                                            lut,
                                            &mut yv,
                                        );
                                    }
                                    let xk = rotate_inv(&yk, &signs_k);
                                    let xv = rotate_inv(&yv, &signs_v);
                                    let dk = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            dst_k_head.add(dst_pos * HD),
                                            HD,
                                        )
                                    };
                                    let dv = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            dst_v_head.add(dst_pos * HD),
                                            HD,
                                        )
                                    };
                                    for c in 0..HD {
                                        dk[c] = f32_to_f16(xk[c] + dc[c]);
                                        dv[c] = f32_to_f16(xv[c]);
                                    }
                                }
                            }
                        }
                    });
                }
            });

            p_cur += n_p;
        }
        Ok((total_pages, bytes_read))
    }

    /// CPU-only page-range Full-KV decoder: decodes `[t_start .. t_end)` into flat FP16 buffers
    /// `(k_f16, v_f16, pages_read, disk_bytes_read)` with layout `[fi * NKV + g][rel_tok][HD]`.
    /// Reads ONLY overlapping 64-token pages via `F_NOCACHE pread`.
    #[allow(dead_code)]
    pub fn decode_full_kv_range(
        &self,
        t_start: usize,
        t_end: usize,
    ) -> Result<(Vec<u16>, Vec<u16>, usize, u64), String> {
        let n_toks = self.n_tokens();
        if t_start > t_end || t_end > n_toks {
            return Err(format!(
                "full-KV slice [{t_start}..{t_end}) out of bounds for {} ({n_toks} tok)",
                self.path
            ));
        }
        let len = t_end - t_start;
        let head_elems = len * HD;
        let total_elems = IKV_N_FULL * NKV * head_elems;
        let mut k_buf = vec![0u16; total_elems];
        let mut v_buf = vec![0u16; total_elems];
        if len == 0 {
            return Ok((k_buf, v_buf, 0, 0));
        }
        let k_base = k_buf.as_mut_ptr() as usize;
        let v_base = v_buf.as_mut_ptr() as usize;
        let mut k_heads = Vec::with_capacity(IKV_N_FULL * NKV);
        let mut v_heads = Vec::with_capacity(IKV_N_FULL * NKV);
        for h in 0..(IKV_N_FULL * NKV) {
            let byte_off = h * head_elems * std::mem::size_of::<u16>();
            k_heads.push(k_base + byte_off);
            v_heads.push(v_base + byte_off);
        }
        let (pages_read, bytes_read) =
            self.decode_full_range_to_heads(t_start, t_end, 0, &k_heads, &v_heads)?;
        Ok((k_buf, v_buf, pages_read, bytes_read))
    }

    /// Stream-decode Full-attention pages for local tokens `[t_start .. t_end)` directly into
    /// `eng.kv_full[dst_pos0 .. dst_pos0 + (t_end - t_start)]`, reading ONLY overlapping pages
    /// via `F_NOCACHE pread`. Returns `(pages_read, disk_bytes_read)`.
    pub fn mount_full_slice_into_engine(
        &self,
        eng: &Engine,
        dst_pos0: usize,
        t_start: usize,
        t_end: usize,
    ) -> Result<(usize, u64), String> {
        if t_start >= t_end {
            return Ok((0, 0));
        }
        let full_slots: Vec<usize> = (0..N_SLOT).filter(|&s| !eng.slot_kind[s].0).collect();
        let cap = eng.full_cap.get();
        let kv_buf = eng.kv_full.borrow();
        let dst_addr = kv_buf.contents().as_ptr() as usize;
        let mut k_heads = Vec::with_capacity(IKV_N_FULL * NKV);
        let mut v_heads = Vec::with_capacity(IKV_N_FULL * NKV);
        for &s in &full_slots {
            let (kb, vb, _) = eng.kv_slot(s);
            let kb = kb as usize;
            let vb = vb as usize;
            for g in 0..NKV {
                let k_ptr = unsafe { (dst_addr as *mut u16).add(kb + g * cap * HD) } as usize;
                let v_ptr = unsafe { (dst_addr as *mut u16).add(vb + g * cap * HD) } as usize;
                k_heads.push(k_ptr);
                v_heads.push(v_ptr);
            }
        }
        let res = self.decode_full_range_to_heads(t_start, t_end, dst_pos0, &k_heads, &v_heads);
        drop(kv_buf);
        res
    }

    /// Stream-decode Full-attention pages for local tokens `[skip_first .. n_tokens)` directly into
    /// `eng.kv_full[dst_pos0 + skip_first .. dst_pos0 + n_tokens]` using bounded RAM (`<= 32 MiB`) and 8 threads.
    pub fn mount_full_into_engine(
        &self,
        eng: &Engine,
        dst_pos0: usize,
        skip_first: usize,
    ) -> Result<u64, String> {
        let n_toks = self.n_tokens();
        if skip_first >= n_toks {
            return Ok(0);
        }
        self.mount_full_slice_into_engine(eng, dst_pos0 + skip_first, skip_first, n_toks)
            .map(|(_, bytes)| bytes)
    }

    /// Mount SWA tail tokens for local range `[loc_start .. loc_end)` of a slice starting at
    /// `slice_t_start` into `eng.kv_swa` at ring indices `(dst_pos0 + (loc - slice_t_start)) % swa_cap`.
    pub fn mount_swa_slice_into_engine(
        &self,
        eng: &Engine,
        dst_pos0: usize,
        slice_t_start: usize,
        loc_start: usize,
        loc_end: usize,
    ) -> Result<u64, String> {
        let n_toks = self.n_tokens();
        let swa_len = self.swa_tail_len();
        if swa_len == 0 || loc_start >= loc_end {
            return Ok(0);
        }
        let tail_base = n_toks.saturating_sub(swa_len);
        let eff_start = loc_start.max(tail_base).max(slice_t_start);
        let eff_end = loc_end.min(n_toks);
        if eff_start >= eff_end {
            return Ok(0);
        }
        let t_start = eff_start - tail_base;
        let t_end = eff_end - tail_base;

        let kv_fmt = self.header.kv_format;
        let tiered = (self.header.flags & IKV_FLAG_SWA_TIERED) != 0;
        let swa_total_bytes = self.header.swa_tail_len_bytes as usize;
        if swa_total_bytes == 0 {
            return Ok(0);
        }

        // Read SWA tail section via F_NOCACHE pread (<= 160 MiB for FP16, <= 28 MiB for WHT_K3V2!)
        let mut raw = vec![0u8; swa_total_bytes];
        self.file
            .read_exact_at(&mut raw, self.header.swa_tail_off)
            .map_err(|e| format!("pread swa_tail {}: {e}", self.path))?;

        let swa_slots: Vec<usize> = (0..N_SLOT).filter(|&s| eng.slot_kind[s].0).collect();
        let bases: Vec<(usize, usize)> = swa_slots
            .iter()
            .map(|&s| {
                let (kb, vb, _) = eng.kv_slot(s);
                (kb as usize, vb as usize)
            })
            .collect();
        let cap = eng.swa_cap.get();
        let kv_buf = eng.kv_swa.borrow();
        let dst_addr = kv_buf.contents().as_ptr() as usize;
        let lut = h2f_lut();

        let dc_bytes = if kv_fmt == KV_FMT_FP16 {
            0usize
        } else {
            IKV_N_SWA * NKV * HD * 2
        };
        let recent = swa_len.min(IKV_SWA_RECENT);
        let outer = swa_len - recent;
        let head_stride = if kv_fmt == KV_FMT_FP16 {
            swa_len * 512
        } else if kv_fmt == KV_FMT_WHT_KV4 || !tiered {
            swa_len * 132
        } else {
            outer * 68 + recent * 132
        };

        let next = AtomicUsize::new(0);
        let raw_ref = &raw;
        let bases_ref = &bases;

        std::thread::scope(|sc| {
            for _ in 0..N_THREADS {
                sc.spawn(|| {
                    let mut yk = [0.0f32; HD];
                    let mut yv = [0.0f32; HD];
                    let mut dc = [0.0f32; HD];
                    loop {
                        let si = next.fetch_add(1, Ordering::Relaxed);
                        if si >= IKV_N_SWA {
                            break;
                        }
                        let (kb, vb) = bases_ref[si];
                        for g in 0..NKV {
                            let dst_k_head =
                                unsafe { (dst_addr as *mut u16).add(kb + g * cap * HD) };
                            let dst_v_head =
                                unsafe { (dst_addr as *mut u16).add(vb + g * cap * HD) };
                            let h_off = dc_bytes + (si * NKV + g) * head_stride;
                            let src_head = &raw_ref[h_off..h_off + head_stride];

                            if kv_fmt == KV_FMT_FP16 {
                                for t in t_start..t_end {
                                    let ring_i = (dst_pos0 + (tail_base + t) - slice_t_start) % cap;
                                    let p_off = t * 512;
                                    unsafe {
                                        std::ptr::copy_nonoverlapping(
                                            src_head.as_ptr().add(p_off),
                                            dst_k_head.add(ring_i * HD) as *mut u8,
                                            256,
                                        );
                                        std::ptr::copy_nonoverlapping(
                                            src_head.as_ptr().add(p_off + 256),
                                            dst_v_head.add(ring_i * HD) as *mut u8,
                                            256,
                                        );
                                    }
                                }
                            } else {
                                let dc_off = (si * NKV + g) * HD * 2;
                                for c in 0..HD {
                                    let h = u16::from_le_bytes([
                                        raw_ref[dc_off + c * 2],
                                        raw_ref[dc_off + c * 2 + 1],
                                    ]);
                                    dc[c] = lut[h as usize];
                                }
                                let signs_k = rademacher_signs(true, si, 0, g);
                                let signs_v = rademacher_signs(true, si, 1, g);
                                for t in t_start..t_end {
                                    let ring_i = (dst_pos0 + (tail_base + t) - slice_t_start) % cap;
                                    if kv_fmt == KV_FMT_WHT_KV4 || !tiered {
                                        let p_off = t * 132;
                                        unpack_rot_lm4(&src_head[p_off..p_off + 66], lut, &mut yk);
                                        unpack_rot_lm4(
                                            &src_head[p_off + 66..p_off + 132],
                                            lut,
                                            &mut yv,
                                        );
                                    } else if t < outer {
                                        let p_off = t * 68;
                                        unpack_rot_lm2(&src_head[p_off..p_off + 34], lut, &mut yk);
                                        unpack_rot_lm2(
                                            &src_head[p_off + 34..p_off + 68],
                                            lut,
                                            &mut yv,
                                        );
                                    } else {
                                        let p_off = outer * 68 + (t - outer) * 132;
                                        unpack_rot_lm4(&src_head[p_off..p_off + 66], lut, &mut yk);
                                        unpack_rot_lm4(
                                            &src_head[p_off + 66..p_off + 132],
                                            lut,
                                            &mut yv,
                                        );
                                    }
                                    let xk = rotate_inv(&yk, &signs_k);
                                    let xv = rotate_inv(&yv, &signs_v);
                                    let dk = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            dst_k_head.add(ring_i * HD),
                                            HD,
                                        )
                                    };
                                    let dv = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            dst_v_head.add(ring_i * HD),
                                            HD,
                                        )
                                    };
                                    for c in 0..HD {
                                        dk[c] = f32_to_f16(xk[c] + dc[c]);
                                        dv[c] = f32_to_f16(xv[c]);
                                    }
                                }
                            }
                        }
                    }
                });
            }
        });
        drop(kv_buf);
        Ok(swa_total_bytes as u64)
    }

    /// Mount SWA tail tokens for local range `[loc_start .. loc_end)` of this file into `eng.kv_swa`
    /// at ring indices `(file_g_start + loc) % swa_cap`.
    pub fn mount_swa_range_into_engine(
        &self,
        eng: &Engine,
        file_g_start: usize,
        loc_start: usize,
        loc_end: usize,
    ) -> Result<u64, String> {
        self.mount_swa_slice_into_engine(eng, file_g_start, 0, loc_start, loc_end)
    }

    /// Mount the 48-slot short-conv tail state (`1.83 MiB` FP16 or `3.66 MiB` FP32) into `eng.cs`.
    pub fn mount_cs_into_engine(&self, eng: &Engine) -> Result<u64, String> {
        let cs_elems = N_SLOT * NCH * 3;
        let is_fp32 = (self.header.flags & IKV_FLAG_CS_FP32) != 0;
        let need_bytes = if is_fp32 { cs_elems * 4 } else { cs_elems * 2 };
        if self.header.cs_tail_len as usize != need_bytes {
            return Err(format!(
                "{}: cs_tail_len {} != expected {}",
                self.path, self.header.cs_tail_len, need_bytes
            ));
        }
        let mut raw = vec![0u8; need_bytes];
        self.file
            .read_exact_at(&mut raw, self.header.cs_tail_off)
            .map_err(|e| format!("pread cs_tail {}: {e}", self.path))?;
        let dst = eng.cs.contents().as_ptr() as *mut f32;
        if is_fp32 {
            unsafe {
                std::ptr::copy_nonoverlapping(raw.as_ptr(), dst as *mut u8, need_bytes);
            }
        } else {
            let lut = h2f_lut();
            let dst_sl = unsafe { std::slice::from_raw_parts_mut(dst, cs_elems) };
            for i in 0..cs_elems {
                let h = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
                dst_sl[i] = lut[h as usize];
            }
        }
        Ok(need_bytes as u64)
    }
}

// =============================================================================
// Input File / Directory Collector
// =============================================================================

const SKIP_DIRS: &[&str] = &[
    "target",
    "node_modules",
    "dist",
    "build",
    "__pycache__",
    "venv",
    ".venv",
    ".git",
];

const BINARY_EXTS: &[&str] = &[
    "gguf", "ikv", "imsa", "ilora", "bin", "o", "a", "so", "dylib", "dll", "exe", "wasm", "png",
    "jpg", "jpeg", "gif", "webp", "ico", "bmp", "pdf", "zip", "tar", "gz", "bz2", "xz", "zst",
    "7z", "mp3", "mp4", "mov", "avi", "wav", "flac", "ttf", "otf", "woff", "woff2", "pyc", "class",
];

fn is_skipped_ext(p: &Path) -> bool {
    let Some(ext) = p.extension().and_then(|s| s.to_str()) else {
        return false;
    };
    let lower = ext.to_ascii_lowercase();
    BINARY_EXTS.iter().any(|&e| e == lower)
}

fn walk_dir_sorted(root: &Path, dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| format!("read_dir {}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .collect();
    entries.sort();
    for path in entries {
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }
        if path.is_dir() {
            if SKIP_DIRS.iter().any(|&d| d == name) {
                continue;
            }
            walk_dir_sorted(root, &path, out)?;
        } else if path.is_file() && !is_skipped_ext(&path) {
            out.push(path);
        }
    }
    Ok(())
}

/// Read a single file or recursively concatenate a directory of text/code files into canonical
/// `// === FILE: <relpath> ===\n...` document framing. Returns `(doc_text, source_name, n_files, raw_bytes)`.
fn collect_input_document(input_path: &str) -> Result<(String, String, usize, usize), String> {
    let p = Path::new(input_path);
    if !p.exists() {
        return Err(format!("input path does not exist: {input_path}"));
    }
    let mut doc = String::new();
    let mut n_files = 0usize;
    if p.is_file() {
        let bytes = std::fs::read(p).map_err(|e| format!("read {input_path}: {e}"))?;
        let probe = &bytes[..bytes.len().min(8192)];
        if probe.contains(&0) {
            return Err(format!("input file appears binary: {input_path}"));
        }
        let text = String::from_utf8(bytes)
            .map_err(|_| format!("input file is not valid UTF-8: {input_path}"))?;
        let name = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(input_path)
            .to_string();
        doc.push_str(&format!("// === FILE: {name} ===\n"));
        doc.push_str(&text);
        if !doc.ends_with('\n') {
            doc.push('\n');
        }
        doc.push('\n');
        n_files = 1;
        let raw_len = doc.len();
        Ok((doc, name, n_files, raw_len))
    } else if p.is_dir() {
        let mut files = Vec::new();
        walk_dir_sorted(p, p, &mut files)?;
        for f in &files {
            let Ok(bytes) = std::fs::read(f) else {
                continue;
            };
            let probe = &bytes[..bytes.len().min(8192)];
            if probe.contains(&0) {
                continue;
            }
            let Ok(text) = String::from_utf8(bytes) else {
                continue;
            };
            let rel = f
                .strip_prefix(p)
                .unwrap_or(f)
                .to_string_lossy()
                .replace('\\', "/");
            doc.push_str(&format!("// === FILE: {rel} ===\n"));
            doc.push_str(&text);
            if !doc.ends_with('\n') {
                doc.push('\n');
            }
            doc.push('\n');
            n_files += 1;
        }
        if n_files == 0 {
            return Err(format!("no readable UTF-8 text files found in {input_path}"));
        }
        let name = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(input_path)
            .to_string();
        let raw_len = doc.len();
        Ok((doc, name, n_files, raw_len))
    } else {
        Err(format!("unsupported input path type: {input_path}"))
    }
}

// =============================================================================
// Prefill & Streaming `.ikv` Cartridge Compiler
// =============================================================================

pub(crate) fn prefill_chunks(eng: &Engine, toks: &[u32], p0: usize, logits_end: bool) {
    if toks.is_empty() {
        return;
    }
    let chunk_sz = eng.chunk.min(4096);
    eng.ensure_batch(toks.len().min(chunk_sz));
    eng.set_tokens(p0, toks);
    let mut off = 0usize;
    while off < toks.len() {
        let t = (toks.len() - off).min(chunk_sz);
        let cb = eng.gpu.cmd();
        eng.encode_prefill(&cb, p0 + off, t, logits_end && (off + t == toks.len()), false);
        cb.commit();
        cb.waitUntilCompleted();
        off += t;
    }
}

pub(crate) struct PackMetrics {
    pub(crate) n_tokens: usize,
    #[allow(dead_code)]
    pub(crate) kv_format: u32,
    pub(crate) prefill_ms: f64,
    pub(crate) pack_write_ms: f64,
    pub(crate) raw_fp16_bytes: u64,
    pub(crate) ikv_file_bytes: u64,
    pub(crate) full_bytes: u64,
    pub(crate) swa_bytes: u64,
    pub(crate) sketch_bytes: u64,
    pub(crate) cs_bytes: u64,
    pub(crate) content_hash: u64,
}

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn write_pad_to_4k<W: Write>(w: &mut W, cur: &mut u64) -> Result<(), String> {
    let aligned = align_up(*cur, IKV_ALIGN);
    let pad = (aligned - *cur) as usize;
    if pad > 0 {
        static ZEROS: [u8; 4096] = [0u8; 4096];
        w.write_all(&ZEROS[..pad])
            .map_err(|e| format!("write alignment pad: {e}"))?;
        *cur = aligned;
    }
    Ok(())
}

pub(crate) enum PackOutcome {
    Done(PackMetrics),
    Preempted,
}

/// Core streaming cartridge packer: prefills `file_toks` (optionally prefixed with `CANONICAL_SINK_PREFIX`
/// which is stripped on write), computes per-head DC key means, streams Full pages + PageSketches +
/// SWA tail + CS tail directly to `out_path` atomically.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_tokens_to_ikv(
    eng: &Engine,
    tk: &Tokenizer,
    file_toks: &[u32],
    source_name: &str,
    content_hash: u64,
    out_path: &str,
    kv_format: u32,
    prefix_conditioned: bool,
) -> Result<PackMetrics, String> {
    static NEVER_PREEMPT: AtomicBool = AtomicBool::new(false);
    match pack_tokens_to_ikv_preemptible(
        eng,
        tk,
        file_toks,
        source_name,
        content_hash,
        out_path,
        kv_format,
        prefix_conditioned,
        eng.chunk.min(4096),
        &NEVER_PREEMPT,
        |_, _| {},
    )? {
        PackOutcome::Done(m) => Ok(m),
        PackOutcome::Preempted => Err("unexpected preemption in non-preemptible pack".into()),
    }
}

/// Cooperative preemptible cartridge packer used by the idle-time background shadow compiler.
/// Prefills in `chunk_toks` chunks (e.g. 256 tokens), checking `should_preempt` before every GPU
/// chunk and every disk streaming batch. If preempted mid-file, cleanly deletes any partial temp
/// file, releases batch scratch, restores `eng.tail`, and returns `Ok(PackOutcome::Preempted)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_tokens_to_ikv_preemptible(
    eng: &Engine,
    tk: &Tokenizer,
    file_toks: &[u32],
    source_name: &str,
    content_hash: u64,
    out_path: &str,
    kv_format: u32,
    prefix_conditioned: bool,
    chunk_toks: usize,
    should_preempt: &AtomicBool,
    mut on_progress: impl FnMut(usize, usize),
) -> Result<PackOutcome, String> {
    if should_preempt.load(Ordering::Acquire) {
        return Ok(PackOutcome::Preempted);
    }
    if eng.kv8 || eng.tier_on() {
        return Err("kv-pack requires exact FP16 in-memory KV cache (disable --kv8 and --kv-disk)".into());
    }
    let n_toks = file_toks.len();
    if n_toks == 0 {
        return Err("cannot pack an empty token sequence".into());
    }

    let prefix_toks: Vec<u32> = if prefix_conditioned {
        tk.encode(CANONICAL_SINK_PREFIX, true)
    } else {
        Vec::new()
    };
    let p_len = prefix_toks.len();
    let total_len = p_len + n_toks;
    if total_len > eng.max_ctx {
        return Err(format!(
            "document ({n_toks} tok + {p_len} prefix = {total_len} tok) exceeds engine max_ctx={}; pass -c {}",
            eng.max_ctx,
            total_len.div_ceil(64) * 64
        ));
    }
    if IKV_N_FULL * 2 * NKV * total_len * HD >= u32::MAX as usize {
        return Err(format!(
            "document length {total_len} exceeds 32-bit dense Engine KV addressing limit"
        ));
    }

    // 1. Streaming prefill in `eff_chunk`-token chunks with tail-trim disabled so final KV & CS are exact.
    let eff_chunk = chunk_toks.min(eng.chunk).clamp(32, 4096);
    let prev_tail = eng.tail.get();
    eng.tail.set(false);
    eng.reset();
    eng.reserve(total_len, false);
    eng.ensure_batch(total_len.min(eff_chunk));
    let prefill_chunk = |pos, count| {
        let cb = eng.gpu.cmd();
        eng.encode_prefill(&cb, pos, count, false, false);
        cb.commit();
        wait_for_gpu(&cb, "cartridge prefill").inspect_err(|_| {
            eng.release_batch();
            eng.tail.set(prev_tail);
        })
    };

    let t_pf = Instant::now();
    if !prefix_toks.is_empty() {
        eng.set_tokens(0, &prefix_toks);
        let mut off = 0usize;
        while off < prefix_toks.len() {
            if should_preempt.load(Ordering::Acquire) {
                eng.release_batch();
                eng.tail.set(prev_tail);
                return Ok(PackOutcome::Preempted);
            }
            let t = (prefix_toks.len() - off).min(eff_chunk);
            prefill_chunk(off, t)?;
            off += t;
        }
    }

    eng.set_tokens(p_len, file_toks);
    on_progress(0, n_toks);
    let mut off = 0usize;
    while off < n_toks {
        if should_preempt.load(Ordering::Acquire) {
            eng.release_batch();
            eng.tail.set(prev_tail);
            return Ok(PackOutcome::Preempted);
        }
        let t = (n_toks - off).min(eff_chunk);
        prefill_chunk(p_len + off, t)?;
        off += t;
        on_progress(off, n_toks);
    }
    let prefill_ms = t_pf.elapsed().as_secs_f64() * 1e3;
    // Immediately release batch prefill scratch arena so RAM stays minimal during compression!
    eng.release_batch();
    eng.tail.set(prev_tail);

    if should_preempt.load(Ordering::Acquire) {
        return Ok(PackOutcome::Preempted);
    }

    let t_pack = Instant::now();
    let lut = h2f_lut();
    let full_slots: Vec<usize> = (0..N_SLOT).filter(|&s| !eng.slot_kind[s].0).collect();
    let swa_slots: Vec<usize> = (0..N_SLOT).filter(|&s| eng.slot_kind[s].0).collect();
    if full_slots.len() != IKV_N_FULL || swa_slots.len() != IKV_N_SWA {
        return Err("unexpected Inkling slot counts".into());
    }

    let full_bases: Vec<(usize, usize)> = full_slots
        .iter()
        .map(|&s| {
            let (kb, vb, _) = eng.kv_slot(s);
            (kb as usize, vb as usize)
        })
        .collect();
    let swa_bases: Vec<(usize, usize)> = swa_slots
        .iter()
        .map(|&s| {
            let (kb, vb, _) = eng.kv_slot(s);
            (kb as usize, vb as usize)
        })
        .collect();

    let full_cap = eng.full_cap.get();
    let swa_cap = eng.swa_cap.get();
    let swa_tail_len = n_toks.min(EXT);
    let n_pages = n_toks.div_ceil(IKV_PAGE_TOKS);

    // 2. Compute per-(full_slot, kv_head) DC key mean directly from unified memory (64 KiB scratch!)
    let mut dc_mean = vec![0.0f32; IKV_N_FULL * NKV * HD];
    let mut dc_mean_f16 = vec![0u16; IKV_N_FULL * NKV * HD];
    if kv_format != KV_FMT_FP16 {
        let fkv = eng.kv_full.borrow();
        let src_addr = fkv.contents().as_ptr() as usize;
        let dc_ptr = dc_mean.as_mut_ptr() as usize;
        let dc_h_ptr = dc_mean_f16.as_mut_ptr() as usize;
        let next = AtomicUsize::new(0);
        let bases_ref = &full_bases;
        std::thread::scope(|sc| {
            for _ in 0..N_THREADS {
                sc.spawn(|| {
                    let mut sum = [0.0f64; HD];
                    loop {
                        let task = next.fetch_add(1, Ordering::Relaxed);
                        if task >= IKV_N_FULL * NKV {
                            break;
                        }
                        let fi = task / NKV;
                        let g = task % NKV;
                        let (kb, _) = bases_ref[fi];
                        sum.fill(0.0);
                        let head_ptr = unsafe { (src_addr as *const u16).add(kb + g * full_cap * HD) };
                        for i in 0..n_toks {
                            let row = unsafe {
                                std::slice::from_raw_parts(head_ptr.add((p_len + i) * HD), HD)
                            };
                            for c in 0..HD {
                                sum[c] += lut[row[c] as usize] as f64;
                            }
                        }
                        let inv = 1.0 / n_toks as f64;
                        let out_f = unsafe {
                            std::slice::from_raw_parts_mut((dc_ptr as *mut f32).add(task * HD), HD)
                        };
                        let out_h = unsafe {
                            std::slice::from_raw_parts_mut((dc_h_ptr as *mut u16).add(task * HD), HD)
                        };
                        for c in 0..HD {
                            let h = f32_to_f16((sum[c] * inv) as f32);
                            out_h[c] = h;
                            out_f[c] = lut[h as usize]; // use quantized f16 DC mean so encoder & decoder match identically!
                        }
                    }
                });
            }
        });
        drop(fkv);
    }

    // 3. Plan exact 4096-byte aligned layout for all 6 sections
    let mut flags = 0u32;
    if kv_format == KV_FMT_FP16 {
        flags |= IKV_FLAG_CS_FP32;
    }
    if prefix_conditioned {
        flags |= IKV_FLAG_PREFIX_CONDITIONED;
    }
    if kv_format == KV_FMT_WHT_K3V2 {
        flags |= IKV_FLAG_SWA_TIERED;
    }

    let mut name_len = source_name.len().min(MAX_SOURCE_NAME_BYTES);
    while name_len > 0 && !source_name.is_char_boundary(name_len) {
        name_len -= 1;
    }
    let hdr_bytes = align_up((FIXED_HEADER_BYTES + name_len) as u64, IKV_ALIGN);

    let tokens_off = hdr_bytes;
    let tokens_len = (n_toks as u64) * 4;

    let dc_mean_off = align_up(tokens_off + tokens_len, IKV_ALIGN);
    let dc_mean_len = (IKV_N_FULL * NKV * HD * 2) as u64;

    let pair_b = full_pair_bytes(kv_format);
    let page_b = full_page_stride_bytes(kv_format, IKV_N_FULL, NKV, IKV_PAGE_TOKS);
    let full_pages_off = align_up(dc_mean_off + dc_mean_len, IKV_ALIGN);
    let full_pages_len = (n_pages as u64) * (page_b as u64);

    let page_sketch_off = align_up(full_pages_off + full_pages_len, IKV_ALIGN);
    let page_sketch_len = (n_pages * IKV_N_FULL * NKV * IKV_PAGE_SKETCH_BYTES) as u64;

    let swa_recent = swa_tail_len.min(IKV_SWA_RECENT);
    let swa_outer = swa_tail_len - swa_recent;
    let swa_dc_bytes = if kv_format == KV_FMT_FP16 {
        0usize
    } else {
        IKV_N_SWA * NKV * HD * 2
    };
    let swa_head_stride = if kv_format == KV_FMT_FP16 {
        swa_tail_len * 512
    } else if kv_format == KV_FMT_WHT_KV4 {
        swa_tail_len * 132
    } else {
        swa_outer * 68 + swa_recent * 132
    };
    let swa_tail_off = align_up(page_sketch_off + page_sketch_len, IKV_ALIGN);
    let swa_tail_len_bytes = (swa_dc_bytes + IKV_N_SWA * NKV * swa_head_stride) as u64;

    let cs_elems = N_SLOT * NCH * 3;
    let cs_tail_off = align_up(swa_tail_off + swa_tail_len_bytes, IKV_ALIGN);
    let cs_tail_len = if (flags & IKV_FLAG_CS_FP32) != 0 {
        (cs_elems * 4) as u64
    } else {
        (cs_elems * 2) as u64
    };

    let header = IkvHeader {
        magic: IKV_MAGIC,
        version: IKV_VERSION,
        flags,
        kv_format,
        n_tokens: n_toks as u64,
        swa_tail_len: swa_tail_len as u32,
        n_full_slots: IKV_N_FULL as u32,
        n_swa_slots: IKV_N_SWA as u32,
        nkv: NKV as u32,
        hd: HD as u32,
        page_toks: IKV_PAGE_TOKS as u32,
        content_hash,
        model_vocab: eng.n_vocab as u32,
        source_name_len: name_len as u32,
        tokens_off,
        tokens_len,
        dc_mean_off,
        dc_mean_len,
        full_pages_off,
        full_pages_len,
        page_sketch_off,
        page_sketch_len,
        swa_tail_off,
        swa_tail_len_bytes,
        cs_tail_off,
        cs_tail_len,
        source_name: source_name[..name_len].to_string(),
    };

    // 4. Open atomic temp file next to out_path (with F_NOCACHE so packing big archives never bloats page cache!)
    let out_p = Path::new(out_path);
    if let Some(parent) = out_p.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
        }
    }
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = format!("{out_path}.tmp.{}.{seq}", std::process::id());
    let file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(&tmp_path)
        .map_err(|e| format!("create temp {tmp_path}: {e}"))?;
    unsafe {
        libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1);
    }

    let write_res: Result<u64, String> = (|| {
        let mut w = BufWriter::with_capacity(4 << 20, file);
        let mut pos = 0u64;

        // [0] Header (4096-aligned)
        let hdr_page = header.serialize_page();
        debug_assert_eq!(hdr_page.len() as u64, hdr_bytes);
        w.write_all(&hdr_page).map_err(|e| format!("write header: {e}"))?;
        pos += hdr_page.len() as u64;

        // [1] Tokens
        debug_assert_eq!(pos, tokens_off);
        for &t in file_toks {
            w.write_all(&t.to_le_bytes())
                .map_err(|e| format!("write tokens: {e}"))?;
        }
        pos += tokens_len;
        write_pad_to_4k(&mut w, &mut pos)?;

        // [2] DC key means
        debug_assert_eq!(pos, dc_mean_off);
        for &h in &dc_mean_f16 {
            w.write_all(&h.to_le_bytes())
                .map_err(|e| format!("write dc_mean: {e}"))?;
        }
        pos += dc_mean_len;
        write_pad_to_4k(&mut w, &mut pos)?;

        // [3] Full-attention pages (streamed in <= STREAM_PAGE_BATCH page batches, building PageSketches simultaneously!)
        debug_assert_eq!(pos, full_pages_off);
        let mut sketches = vec![PageSketch::default(); n_pages * IKV_N_FULL * NKV];
        let batch_pages = STREAM_PAGE_BATCH.min(n_pages).max(1);
        let mut page_buf = vec![0u8; batch_pages * page_b];
        let head_b = IKV_PAGE_TOKS * pair_b;
        let slot_b = NKV * head_b;

        {
            let fkv = eng.kv_full.borrow();
            let src_addr = fkv.contents().as_ptr() as usize;
            let bases_ref = &full_bases;
            let dc_ref = &dc_mean;

            let mut p_cur = 0usize;
            while p_cur < n_pages {
                if should_preempt.load(Ordering::Acquire) {
                    return Err("__IKV_PREEMPTED__".to_string());
                }
                let n_p = (n_pages - p_cur).min(batch_pages);
                let out_slice = &mut page_buf[..n_p * page_b];
                out_slice.fill(0);
                let out_addr = out_slice.as_mut_ptr() as usize;
                let sk_addr = sketches.as_mut_ptr() as usize;
                let n_tasks = n_p * IKV_N_FULL * NKV;
                let next = AtomicUsize::new(0);

                std::thread::scope(|sc| {
                    for _ in 0..N_THREADS.min(n_tasks) {
                        sc.spawn(|| {
                            let mut xk = [0.0f32; HD];
                            let mut xv = [0.0f32; HD];
                            let mut s0_k = [0.0f64; HD];
                            let mut s1_k = [0.0f64; HD];
                            let mut bg_k = [0.0f64; HD];
                            let mut bg_v = [0.0f64; HD];
                            let mut tmp = [0.0f32; HD];
                            loop {
                                let task = next.fetch_add(1, Ordering::Relaxed);
                                if task >= n_tasks {
                                    break;
                                }
                                let lp = task / (IKV_N_FULL * NKV);
                                let rem = task % (IKV_N_FULL * NKV);
                                let fi = rem / NKV;
                                let g = rem % NKV;
                                let page_idx = p_cur + lp;
                                let tok_p0 = page_idx * IKV_PAGE_TOKS;
                                let valid = (n_toks - tok_p0).min(IKV_PAGE_TOKS);

                                let (kb, vb) = bases_ref[fi];
                                let src_k_head =
                                    unsafe { (src_addr as *const u16).add(kb + g * full_cap * HD) };
                                let src_v_head =
                                    unsafe { (src_addr as *const u16).add(vb + g * full_cap * HD) };
                                let dst_head = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (out_addr as *mut u8)
                                            .add(lp * page_b + fi * slot_b + g * head_b),
                                        head_b,
                                    )
                                };

                                let signs_k = rademacher_signs(false, fi, 0, g);
                                let signs_v = rademacher_signs(false, fi, 1, g);
                                let dc = &dc_ref[(fi * NKV + g) * HD..(fi * NKV + g + 1) * HD];

                                s0_k.fill(0.0);
                                s1_k.fill(0.0);
                                bg_k.fill(0.0);
                                bg_v.fill(0.0);

                                for t in 0..valid {
                                    let gpos = p_len + tok_p0 + t;
                                    let kr = unsafe {
                                        std::slice::from_raw_parts(src_k_head.add(gpos * HD), HD)
                                    };
                                    let vr = unsafe {
                                        std::slice::from_raw_parts(src_v_head.add(gpos * HD), HD)
                                    };

                                    for c in 0..HD {
                                        let kc = lut[kr[c] as usize] - dc[c];
                                        let vc = lut[vr[c] as usize];
                                        xk[c] = kc;
                                        xv[c] = vc;
                                        bg_k[c] += kc as f64;
                                        bg_v[c] += vc as f64;
                                        if t < 32 {
                                            s0_k[c] += kc as f64;
                                        } else {
                                            s1_k[c] += kc as f64;
                                        }
                                    }

                                    let p_off = t * pair_b;
                                    if kv_format == KV_FMT_FP16 {
                                        unsafe {
                                            std::ptr::copy_nonoverlapping(
                                                kr.as_ptr() as *const u8,
                                                dst_head.as_mut_ptr().add(p_off),
                                                256,
                                            );
                                            std::ptr::copy_nonoverlapping(
                                                vr.as_ptr() as *const u8,
                                                dst_head.as_mut_ptr().add(p_off + 256),
                                                256,
                                            );
                                        }
                                    } else {
                                        let yk = rotate_fwd(&xk, &signs_k);
                                        let yv = rotate_fwd(&xv, &signs_v);
                                        if kv_format == KV_FMT_WHT_KV4 {
                                            pack_rot_lm4(&yk, &mut dst_head[p_off..p_off + 66]);
                                            pack_rot_lm4(
                                                &yv,
                                                &mut dst_head[p_off + 66..p_off + 132],
                                            );
                                        } else {
                                            pack_rot_lm3(&yk, &mut dst_head[p_off..p_off + 50]);
                                            pack_rot_lm2(&yv, &mut dst_head[p_off + 50..p_off + 84]);
                                        }
                                    }
                                }

                                // Compute compact PageSketch (sub-block WHT-2bit sketches + bg_k/bg_v + radius)
                                let n0 = valid.min(32).max(1) as f64;
                                let n1 = valid.saturating_sub(32) as f64;
                                let nv = valid.max(1) as f64;

                                let mut k_mean_c = [0.0f32; HD];
                                for c in 0..HD {
                                    k_mean_c[c] = (bg_k[c] / nv) as f32;
                                }
                                let mut max_r2 = 0.0f32;
                                for t in 0..valid {
                                    let gpos = p_len + tok_p0 + t;
                                    let kr = unsafe {
                                        std::slice::from_raw_parts(src_k_head.add(gpos * HD), HD)
                                    };
                                    let mut d2 = 0.0f32;
                                    for c in 0..HD {
                                        let df = (lut[kr[c] as usize] - dc[c]) - k_mean_c[c];
                                        d2 += df * df;
                                    }
                                    if d2 > max_r2 {
                                        max_r2 = d2;
                                    }
                                }

                                let sk = unsafe {
                                    &mut *(sk_addr as *mut PageSketch)
                                        .add((page_idx * IKV_N_FULL + fi) * NKV + g)
                                };
                                for c in 0..HD {
                                    tmp[c] = (s0_k[c] / n0) as f32;
                                }
                                let r0 = rotate_fwd(&tmp, &signs_k);
                                pack_rot_lm2(&r0, &mut sk.sub_k0);

                                if n1 > 0.0 {
                                    for c in 0..HD {
                                        tmp[c] = (s1_k[c] / n1) as f32;
                                    }
                                    let r1 = rotate_fwd(&tmp, &signs_k);
                                    pack_rot_lm2(&r1, &mut sk.sub_k1);
                                } else {
                                    sk.sub_k1.fill(0);
                                }

                                let r_bgk = rotate_fwd(&k_mean_c, &signs_k);
                                pack_rot_lm2(&r_bgk, &mut sk.bg_k);

                                for c in 0..HD {
                                    tmp[c] = (bg_v[c] / nv) as f32;
                                }
                                let r_bgv = rotate_fwd(&tmp, &signs_v);
                                pack_rot_lm2(&r_bgv, &mut sk.bg_v);

                                sk.k_radius = f32_to_f16(max_r2.sqrt());
                                sk.valid_count = valid as u16;
                                sk.pad = 0;
                            }
                        });
                    }
                });

                w.write_all(out_slice)
                    .map_err(|e| format!("write full_pages batch: {e}"))?;
                pos += out_slice.len() as u64;
                p_cur += n_p;
            }
        }
        drop(page_buf);
        write_pad_to_4k(&mut w, &mut pos)?;

        // [4] Page sketches
        debug_assert_eq!(pos, page_sketch_off);
        let sk_bytes = unsafe {
            std::slice::from_raw_parts(
                sketches.as_ptr() as *const u8,
                sketches.len() * IKV_PAGE_SKETCH_BYTES,
            )
        };
        w.write_all(sk_bytes)
            .map_err(|e| format!("write page_sketch: {e}"))?;
        pos += sk_bytes.len() as u64;
        drop(sketches);
        write_pad_to_4k(&mut w, &mut pos)?;

        // [5] SWA tail (ONLY the last min(n_tokens, 1024) tokens across 40 SWA slots!)
        debug_assert_eq!(pos, swa_tail_off);
        let mut swa_buf = vec![0u8; swa_tail_len_bytes as usize];
        {
            let skv = eng.kv_swa.borrow();
            let src_addr = skv.contents().as_ptr() as usize;
            let dst_addr = swa_buf.as_mut_ptr() as usize;
            let tail_g0 = p_len + n_toks - swa_tail_len;
            let next = AtomicUsize::new(0);
            let bases_ref = &swa_bases;

            std::thread::scope(|sc| {
                for _ in 0..N_THREADS {
                    sc.spawn(|| {
                        let mut xk = [0.0f32; HD];
                        let mut xv = [0.0f32; HD];
                        let mut sum = [0.0f64; HD];
                        let mut dc = [0.0f32; HD];
                        loop {
                            let si = next.fetch_add(1, Ordering::Relaxed);
                            if si >= IKV_N_SWA {
                                break;
                            }
                            let (kb, vb) = bases_ref[si];
                            for g in 0..NKV {
                                let src_k_head =
                                    unsafe { (src_addr as *const u16).add(kb + g * swa_cap * HD) };
                                let src_v_head =
                                    unsafe { (src_addr as *const u16).add(vb + g * swa_cap * HD) };
                                let dst_head = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (dst_addr as *mut u8)
                                            .add(swa_dc_bytes + (si * NKV + g) * swa_head_stride),
                                        swa_head_stride,
                                    )
                                };

                                if kv_format == KV_FMT_FP16 {
                                    for t in 0..swa_tail_len {
                                        let ring_i = (tail_g0 + t) % swa_cap;
                                        let p_off = t * 512;
                                        unsafe {
                                            std::ptr::copy_nonoverlapping(
                                                src_k_head.add(ring_i * HD) as *const u8,
                                                dst_head.as_mut_ptr().add(p_off),
                                                256,
                                            );
                                            std::ptr::copy_nonoverlapping(
                                                src_v_head.add(ring_i * HD) as *const u8,
                                                dst_head.as_mut_ptr().add(p_off + 256),
                                                256,
                                            );
                                        }
                                    }
                                } else {
                                    // Compute per-head SWA DC key mean (80 KiB total across all 320 heads!)
                                    sum.fill(0.0);
                                    for t in 0..swa_tail_len {
                                        let ring_i = (tail_g0 + t) % swa_cap;
                                        let kr = unsafe {
                                            std::slice::from_raw_parts(
                                                src_k_head.add(ring_i * HD),
                                                HD,
                                            )
                                        };
                                        for c in 0..HD {
                                            sum[c] += lut[kr[c] as usize] as f64;
                                        }
                                    }
                                    let inv = 1.0 / swa_tail_len.max(1) as f64;
                                    let dc_dst = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            (dst_addr as *mut u8)
                                                .add((si * NKV + g) * HD * 2),
                                            HD * 2,
                                        )
                                    };
                                    for c in 0..HD {
                                        let h = f32_to_f16((sum[c] * inv) as f32);
                                        let hb = h.to_le_bytes();
                                        dc_dst[c * 2] = hb[0];
                                        dc_dst[c * 2 + 1] = hb[1];
                                        dc[c] = lut[h as usize];
                                    }

                                    let signs_k = rademacher_signs(true, si, 0, g);
                                    let signs_v = rademacher_signs(true, si, 1, g);
                                    for t in 0..swa_tail_len {
                                        let ring_i = (tail_g0 + t) % swa_cap;
                                        let kr = unsafe {
                                            std::slice::from_raw_parts(
                                                src_k_head.add(ring_i * HD),
                                                HD,
                                            )
                                        };
                                        let vr = unsafe {
                                            std::slice::from_raw_parts(
                                                src_v_head.add(ring_i * HD),
                                                HD,
                                            )
                                        };
                                        for c in 0..HD {
                                            xk[c] = lut[kr[c] as usize] - dc[c];
                                            xv[c] = lut[vr[c] as usize];
                                        }
                                        let yk = rotate_fwd(&xk, &signs_k);
                                        let yv = rotate_fwd(&xv, &signs_v);
                                        if kv_format == KV_FMT_WHT_KV4 {
                                            let p_off = t * 132;
                                            pack_rot_lm4(&yk, &mut dst_head[p_off..p_off + 66]);
                                            pack_rot_lm4(
                                                &yv,
                                                &mut dst_head[p_off + 66..p_off + 132],
                                            );
                                        } else if t < swa_outer {
                                            let p_off = t * 68;
                                            pack_rot_lm2(&yk, &mut dst_head[p_off..p_off + 34]);
                                            pack_rot_lm2(
                                                &yv,
                                                &mut dst_head[p_off + 34..p_off + 68],
                                            );
                                        } else {
                                            let p_off = swa_outer * 68 + (t - swa_outer) * 132;
                                            pack_rot_lm4(&yk, &mut dst_head[p_off..p_off + 66]);
                                            pack_rot_lm4(
                                                &yv,
                                                &mut dst_head[p_off + 66..p_off + 132],
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    });
                }
            });
        }
        w.write_all(&swa_buf)
            .map_err(|e| format!("write swa_tail: {e}"))?;
        pos += swa_buf.len() as u64;
        drop(swa_buf);
        write_pad_to_4k(&mut w, &mut pos)?;

        // [6] CS tail (48 * NCH * 3 in FP16 = 1.83 MiB, or FP32 = 3.66 MiB for exact archival FP16)
        debug_assert_eq!(pos, cs_tail_off);
        let cs_src = unsafe {
            std::slice::from_raw_parts(eng.cs.contents().as_ptr() as *const f32, cs_elems)
        };
        if (flags & IKV_FLAG_CS_FP32) != 0 {
            let cs_bytes = unsafe {
                std::slice::from_raw_parts(eng.cs.contents().as_ptr() as *const u8, cs_elems * 4)
            };
            w.write_all(cs_bytes)
                .map_err(|e| format!("write cs_tail fp32: {e}"))?;
        } else {
            let mut cs_h = vec![0u8; cs_elems * 2];
            for (i, &v) in cs_src.iter().enumerate() {
                let hb = f32_to_f16(v).to_le_bytes();
                cs_h[i * 2] = hb[0];
                cs_h[i * 2 + 1] = hb[1];
            }
            w.write_all(&cs_h)
                .map_err(|e| format!("write cs_tail fp16: {e}"))?;
        }
        pos += cs_tail_len;
        write_pad_to_4k(&mut w, &mut pos)?;
        w.flush().map_err(|e| format!("flush {tmp_path}: {e}"))?;
        Ok(pos)
    })();

    let ikv_file_bytes = match write_res {
        Ok(sz) => {
            if should_preempt.load(Ordering::Acquire) {
                let _ = std::fs::remove_file(&tmp_path);
                return Ok(PackOutcome::Preempted);
            }
            std::fs::rename(&tmp_path, out_path)
                .map_err(|e| {
                    let _ = std::fs::remove_file(&tmp_path);
                    format!("rename {tmp_path} -> {out_path}: {e}")
                })?;
            sz
        }
        Err(e) => {
            let _ = std::fs::remove_file(&tmp_path);
            if e == "__IKV_PREEMPTED__" {
                return Ok(PackOutcome::Preempted);
            }
            return Err(e);
        }
    };

    let pack_write_ms = t_pack.elapsed().as_secs_f64() * 1e3;
    let raw_fp16_bytes = (IKV_N_FULL * n_toks + IKV_N_SWA * swa_tail_len) as u64 * 4096
        + (N_SLOT * NCH * 3 * 4) as u64;

    Ok(PackOutcome::Done(PackMetrics {
        n_tokens: n_toks,
        kv_format,
        prefill_ms,
        pack_write_ms,
        raw_fp16_bytes,
        ikv_file_bytes,
        full_bytes: full_pages_len,
        swa_bytes: swa_tail_len_bytes,
        sketch_bytes: page_sketch_len,
        cs_bytes: cs_tail_len,
        content_hash,
    }))
}

// =============================================================================
// Multi-File `.ikv` Stitching Engine
// =============================================================================

pub(crate) struct StitchTiming {
    pub(crate) mounted_tokens: usize,
    pub(crate) mount_decode_ms: f64,
    pub(crate) seam_ms: f64,
    pub(crate) disk_bytes_read: u64,
    pub(crate) swa_files_skipped: usize,
    pub(crate) end_pos: usize,
}

/// Mount & stitch `cartridges` sequentially starting at global position `start_pos` in `eng`.
/// Assumes `eng.reserve(final_total_ctx, false)` has ALREADY been called so `swa_cap` never resizes mid-stitch!
pub(crate) fn stitch_mounted_ikvs(
    eng: &Engine,
    cartridges: &[MountedIkv],
    start_pos: usize,
    recompute_seam: usize,
) -> Result<StitchTiming, String> {
    let total_file_toks: usize = cartridges.iter().map(|c| c.n_tokens()).sum();
    let total_end = start_pos + total_file_toks;
    let swa_win_start = total_end.saturating_sub(EXT);

    let mut mount_decode_ms = 0.0f64;
    let mut seam_ms = 0.0f64;
    let mut disk_bytes_read = 0u64;
    let mut swa_files_skipped = 0usize;

    let prev_tail = eng.tail.get();
    if recompute_seam > 0 {
        eng.tail.set(false);
        eng.ensure_batch(recompute_seam.min(eng.chunk));
    }

    let mut g_cur = start_pos;
    let k_files = cartridges.len();
    for (idx, cart) in cartridges.iter().enumerate() {
        let f_len = cart.n_tokens();
        let g_end = g_cur + f_len;
        let is_last = idx + 1 == k_files;

        if recompute_seam == 0 {
            let t0 = Instant::now();
            // 1. Mount Full KV (all tokens of this file)
            disk_bytes_read += cart.mount_full_into_engine(eng, g_cur, 0)?;

            // 2. Mount SWA tail ONLY if this file overlaps the live [total_end - 1024 .. total_end) window!
            let ov_start = g_cur.max(swa_win_start);
            if ov_start < g_end {
                let loc_start = ov_start - g_cur;
                disk_bytes_read += cart.mount_swa_range_into_engine(eng, g_cur, loc_start, f_len)?;
            } else {
                swa_files_skipped += 1;
            }

            // 3. Mount conv-state tail ONLY from the very last file!
            if is_last {
                disk_bytes_read += cart.mount_cs_into_engine(eng)?;
            }
            mount_decode_ms += t0.elapsed().as_secs_f64() * 1e3;
        } else {
            // Seam refresh path: recompute first `s_n` boundary tokens of this file with real preceding context!
            let s_n = recompute_seam.min(f_len);
            let t_s = Instant::now();
            let seam_toks = cart.read_tokens_prefix(s_n)?;
            prefill_chunks(eng, &seam_toks, g_cur, false);
            seam_ms += t_s.elapsed().as_secs_f64() * 1e3;

            let t_m = Instant::now();
            // Mount remaining Full KV [s_n .. f_len)
            if s_n < f_len {
                disk_bytes_read += cart.mount_full_into_engine(eng, g_cur, s_n)?;
            }

            // SWA tail is needed either because a subsequent file will refresh its seam OR because
            // this file overlaps the final live SWA window `[swa_win_start .. total_end)`.
            let need_swa_for_next = !is_last;
            let ov_start = g_cur.max(swa_win_start);
            if need_swa_for_next || ov_start < g_end {
                let mut loc_from = s_n.max(f_len.saturating_sub(EXT));
                if !need_swa_for_next {
                    loc_from = loc_from.max(ov_start.saturating_sub(g_cur));
                }
                if loc_from < f_len {
                    disk_bytes_read +=
                        cart.mount_swa_range_into_engine(eng, g_cur, loc_from, f_len)?;
                }
            } else {
                swa_files_skipped += 1;
            }

            // Restore end conv-state of this file (unless the seam covered the entire file)
            if s_n < f_len {
                disk_bytes_read += cart.mount_cs_into_engine(eng)?;
            }
            mount_decode_ms += t_m.elapsed().as_secs_f64() * 1e3;
        }

        g_cur = g_end;
    }

    if recompute_seam > 0 {
        eng.tail.set(prev_tail);
    }

    Ok(StitchTiming {
        mounted_tokens: total_file_toks,
        mount_decode_ms,
        seam_ms,
        disk_bytes_read,
        swa_files_skipped,
        end_pos: total_end,
    })
}

/// Mount a single `.ikv` cartridge directly into a live `Kv256kPool` session at `sess.pos`
/// (supports arbitrary non-page-aligned `sess.pos` from `0` up to `256K+`!).
/// Uses `eng` ONLY as transient single-file scratch and shrinks `eng`'s dense KV right after!
pub(crate) fn stitch_ikv_into_kv256k(
    eng: &Engine,
    pool: &mut Kv256kPool,
    sess: &mut Kv256kSession,
    cart: &MountedIkv,
) -> Result<StitchTiming, String> {
    let f_len = cart.n_tokens();
    if f_len == 0 {
        return Err("cannot mount empty .ikv cartridge".into());
    }
    let start_pos = sess.pos;
    let end_pos = start_pos + f_len;
    if end_pos + 64 >= pool.cfg.max_ctx {
        return Err(format!(
            "mounting {} ({f_len} tok) would exceed Kv256k ctx {} (current {})",
            cart.header.source_name, pool.cfg.max_ctx, start_pos
        ));
    }
    if f_len > eng.max_ctx {
        return Err(format!(
            "cartridge {} ({f_len} tok) exceeds transient unpack capacity ({} tok)",
            cart.header.source_name, eng.max_ctx
        ));
    }

    let t0 = Instant::now();
    // Ensure `eng.swa_cap == EXT (1024)` and `eng.full_cap >= f_len` for exact ring/linear unpack
    eng.reserve(f_len.max(EXT).min(eng.max_ctx), false);

    let mut disk_bytes_read = 0u64;
    // 1. Unpack Full KV into transient `eng.kv_full[0..f_len)`
    disk_bytes_read += cart.mount_full_into_engine(eng, 0, 0)?;

    // 2. Unpack SWA tail for global range `[swa_first .. end_pos)` into `eng.kv_swa` at `p % EXT`
    let swa_win_start = end_pos.saturating_sub(EXT);
    let swa_first = start_pos.max(swa_win_start);
    let swa_nkeys = end_pos - swa_first;
    let swa_loc_start = swa_first - start_pos;
    if swa_nkeys > 0 {
        disk_bytes_read += cart.mount_swa_range_into_engine(eng, start_pos, swa_loc_start, f_len)?;
    }

    // 3. Unpack CS tail into `eng.cs`
    disk_bytes_read += cart.mount_cs_into_engine(eng)?;

    // 4. Compress & append straight into `Kv256kPool` (with shared `pool.k_dc_mean`, `WHT-2bit-sketch`,
    //    Tiered-SWA graduation, and FP16 CS rotation!)
    pool.append_fp16_kv_from_engine(sess, 0, f_len, swa_first, swa_nkeys, true)?;

    // 5. Immediately release transient dense FP16 scratch!
    eng.shrink_kv();

    Ok(StitchTiming {
        mounted_tokens: f_len,
        mount_decode_ms: t0.elapsed().as_secs_f64() * 1e3,
        seam_ms: 0.0,
        disk_bytes_read,
        swa_files_skipped: 0,
        end_pos,
    })
}

// =============================================================================
// Hybrid `.ikv` Range-Slicing (Sub-Cartridge Token Mapper & Dense/Sparse Stitchers)
// =============================================================================

/// Exact mapping of a byte span inside a cartridge's token sequence to the maximal
/// wholly-contained token slice `[t_start, t_end)` plus any partial boundary UTF-8 text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MappedTokenSlice {
    pub t_start: usize,     // inclusive token index in cart.tokens()
    pub t_end: usize,       // exclusive token index in cart.tokens()
    pub lead_text: String,  // any partial bytes before t_start (usually empty)
    pub trail_text: String, // any partial bytes after t_end (usually empty)
}

/// Pure CPU mapper: map `[byte_start, byte_end)` inside `tokens` (decoded via `decode_tok`) to
/// `[t_start, t_end)` plus `lead_text` / `trail_text`, verifying exact byte-for-byte equality
/// (`lead_text + decoded[t_start..t_end] + trail_text == expected_slice`).
/// Returns `None` on any mismatch or invalid UTF-8 boundary so callers safely fall back to raw text.
pub fn map_byte_span_to_tokens<F>(
    tokens: &[u32],
    byte_start: usize,
    byte_end: usize,
    expected_slice: &str,
    decode_tok: F,
) -> Option<MappedTokenSlice>
where
    F: Fn(u32) -> Vec<u8>,
{
    if byte_start > byte_end || (byte_end - byte_start) != expected_slice.len() {
        return None;
    }
    if byte_start == byte_end {
        return Some(MappedTokenSlice {
            t_start: 0,
            t_end: 0,
            lead_text: String::new(),
            trail_text: String::new(),
        });
    }

    let mut cur = 0usize;
    let mut t_start: Option<usize> = None;
    let mut t_end = 0usize;
    let mut lead_bytes: Vec<u8> = Vec::new();
    let mut trail_bytes: Vec<u8> = Vec::new();
    let mut tok_cache: Vec<Vec<u8>> = Vec::new();

    for (idx, &tok) in tokens.iter().enumerate() {
        let tb = decode_tok(tok);
        let tok_start = cur;
        let tok_end = cur + tb.len();
        cur = tok_end;

        if tok_end <= byte_start {
            continue;
        }
        if tok_start >= byte_end {
            break;
        }

        if tok_start >= byte_start && tok_end <= byte_end {
            if tb.is_empty() && t_start.is_none() {
                continue;
            }
            if t_start.is_none() {
                t_start = Some(idx);
            }
            t_end = idx + 1;
            tok_cache.push(tb);
        } else {
            let ov_a = tok_start.max(byte_start) - tok_start;
            let ov_b = tok_end.min(byte_end) - tok_start;
            if t_start.is_none() {
                lead_bytes.extend_from_slice(&tb[ov_a..ov_b]);
            } else {
                trail_bytes.extend_from_slice(&tb[ov_a..ov_b]);
            }
        }
    }

    let (mut ts, mut te) = match t_start {
        Some(s) => (s, t_end),
        None => (0, 0),
    };
    let mut cache_lo = 0usize;
    let mut cache_hi = tok_cache.len();

    // Handle byte-level BPE multi-byte UTF-8 splits across straddling boundaries cleanly.
    let mut absorbed = 0usize;
    while std::str::from_utf8(&lead_bytes).is_err() && cache_lo < cache_hi && absorbed < 4 {
        lead_bytes.extend_from_slice(&tok_cache[cache_lo]);
        cache_lo += 1;
        ts += 1;
        absorbed += 1;
    }
    absorbed = 0;
    while std::str::from_utf8(&trail_bytes).is_err() && cache_lo < cache_hi && absorbed < 4 {
        cache_hi -= 1;
        te -= 1;
        let mut combined = tok_cache[cache_hi].clone();
        combined.extend_from_slice(&trail_bytes);
        trail_bytes = combined;
        absorbed += 1;
    }
    if cache_lo == cache_hi {
        if std::str::from_utf8(&lead_bytes).is_err() || std::str::from_utf8(&trail_bytes).is_err() {
            lead_bytes.extend_from_slice(&trail_bytes);
            trail_bytes.clear();
        }
        ts = 0;
        te = 0;
    }

    let mut reconstructed = Vec::with_capacity(expected_slice.len());
    reconstructed.extend_from_slice(&lead_bytes);
    for tb in &tok_cache[cache_lo..cache_hi] {
        reconstructed.extend_from_slice(tb);
    }
    reconstructed.extend_from_slice(&trail_bytes);

    if reconstructed.as_slice() != expected_slice.as_bytes() {
        return None;
    }

    let lead_text = String::from_utf8(lead_bytes).ok()?;
    let trail_text = String::from_utf8(trail_bytes).ok()?;

    Some(MappedTokenSlice {
        t_start: ts,
        t_end: te,
        lead_text,
        trail_text,
    })
}

/// Map `file_text[byte_start..byte_end]` against pre-loaded cartridge `tokens`, accounting for
/// `format_file_document(rel_path, &file_text)`'s `"// === FILE: {rel_path} ===\n"` header.
pub fn map_file_byte_span_in_tokens(
    tokens: &[u32],
    tk: &Tokenizer,
    rel_path: &str,
    file_text: &str,
    byte_start: usize,
    byte_end: usize,
) -> Option<MappedTokenSlice> {
    let expected = file_text.get(byte_start..byte_end)?;
    let hdr_len = format!("// === FILE: {rel_path} ===\n").len();
    map_byte_span_to_tokens(
        tokens,
        hdr_len + byte_start,
        hdr_len + byte_end,
        expected,
        |t| tk.decode_bytes(t),
    )
}

/// Convenience wrapper reading `cart`'s token table and mapping raw `file_text[byte_start..byte_end]`.
#[allow(dead_code)]
pub fn map_file_byte_span_to_ikv_tokens(
    cart: &MountedIkv,
    tk: &Tokenizer,
    rel_path: &str,
    file_text: &str,
    byte_start: usize,
    byte_end: usize,
) -> Option<MappedTokenSlice> {
    let tokens = cart.read_all_tokens().ok()?;
    map_file_byte_span_in_tokens(&tokens, tk, rel_path, file_text, byte_start, byte_end)
}

#[derive(Clone, Debug)]
pub struct SliceStitchStats {
    pub stitched_tokens: usize,
    #[allow(dead_code)]
    pub pages_read: usize,
    pub disk_bytes_read: u64,
    #[allow(dead_code)]
    pub loaded_eof_swa_and_cs: bool,
    pub stitch_ms: f64,
    pub end_pos: usize,
}

/// Stitch sub-cartridge slice `cart[t_start..t_end)` directly into Dense `eng.kv_full` at
/// `[pos .. pos + (t_end - t_start))`, reading ONLY overlapping 64-token pages via `pread`.
///
/// - When `load_eof_swa_and_cs` is `true` (only valid when `t_end == cart.n_tokens()` and
///   either `t_end - t_start >= EXT` or `t_start == 0`), also mounts `swa_tail` and `cs_tail`.
/// - When `load_eof_swa_and_cs` is `false`, writes Full KV only and zeroes `eng.cs` so a
///   subsequent `>= EXT` prefill tail refreshes SWA + `cs` cleanly.
pub fn stitch_ikv_slice_dense(
    eng: &Engine,
    cart: &MountedIkv,
    pos: usize,
    t_start: usize,
    t_end: usize,
    load_eof_swa_and_cs: bool,
) -> Result<SliceStitchStats, String> {
    let n_toks = cart.n_tokens();
    if t_start >= t_end || t_end > n_toks {
        return Err(format!(
            "invalid slice [{t_start}..{t_end}) for {} ({n_toks} tok)",
            cart.header.source_name
        ));
    }
    let len = t_end - t_start;
    if load_eof_swa_and_cs && !(t_end == n_toks && (len >= EXT || t_start == 0)) {
        return Err(format!(
            "load_eof_swa_and_cs requires EOF slice with len >= {EXT} or t_start == 0 (got [{t_start}..{t_end}) / {n_toks})"
        ));
    }
    let end_pos = pos + len;
    if end_pos + 64 > eng.max_ctx {
        return Err(format!(
            "stitching {} slice ({len} tok) exceeds dense ctx {} (current {pos})",
            cart.header.source_name, eng.max_ctx
        ));
    }

    let t0 = Instant::now();
    eng.reserve(end_pos.max(EXT).min(eng.max_ctx), true);

    let (pages_read, mut disk_bytes_read) =
        cart.mount_full_slice_into_engine(eng, pos, t_start, t_end)?;
    let slice_toks = cart.read_tokens_range(t_start, t_end)?;
    eng.set_tokens(pos, &slice_toks);

    if load_eof_swa_and_cs {
        let swa_win_start = end_pos.saturating_sub(EXT);
        let swa_first = pos.max(swa_win_start);
        let loc_start = t_start + (swa_first - pos);
        disk_bytes_read += cart.mount_swa_slice_into_engine(eng, pos, t_start, loc_start, t_end)?;
        disk_bytes_read += cart.mount_cs_into_engine(eng)?;
    } else {
        let cs_bytes = eng.cs.length();
        unsafe {
            std::ptr::write_bytes(eng.cs.contents().as_ptr() as *mut u8, 0, cs_bytes);
        }
    }

    Ok(SliceStitchStats {
        stitched_tokens: len,
        pages_read,
        disk_bytes_read,
        loaded_eof_swa_and_cs: load_eof_swa_and_cs,
        stitch_ms: t0.elapsed().as_secs_f64() * 1e3,
        end_pos,
    })
}

/// Stitch sub-cartridge slice `cart[t_start..t_end)` directly into a live `Kv256kPool` session
/// at `[sess.pos .. sess.pos + (t_end - t_start))` (supports arbitrary non-page-aligned `t_start`
/// AND arbitrary non-page-aligned `sess.pos`, updating all touched page summaries/sketches!).
/// Uses `eng` ONLY as transient slice-sized scratch and immediately calls `eng.shrink_kv()`.
pub fn stitch_ikv_slice_kv256k(
    eng: &Engine,
    pool: &mut Kv256kPool,
    sess: &mut Kv256kSession,
    cart: &MountedIkv,
    t_start: usize,
    t_end: usize,
    load_eof_swa_and_cs: bool,
) -> Result<SliceStitchStats, String> {
    let n_toks = cart.n_tokens();
    if t_start >= t_end || t_end > n_toks {
        return Err(format!(
            "invalid slice [{t_start}..{t_end}) for {} ({n_toks} tok)",
            cart.header.source_name
        ));
    }
    let len = t_end - t_start;
    if load_eof_swa_and_cs && !(t_end == n_toks && (len >= EXT || t_start == 0)) {
        return Err(format!(
            "load_eof_swa_and_cs requires EOF slice with len >= {EXT} or t_start == 0 (got [{t_start}..{t_end}) / {n_toks})"
        ));
    }
    let start_pos = sess.pos;
    let end_pos = start_pos + len;
    if end_pos + 64 >= pool.cfg.max_ctx {
        return Err(format!(
            "stitching {} slice ({len} tok) exceeds Kv256k ctx {} (current {start_pos})",
            cart.header.source_name, pool.cfg.max_ctx
        ));
    }
    if len > eng.max_ctx {
        return Err(format!(
            "slice {} ({len} tok) exceeds transient unpack capacity ({} tok)",
            cart.header.source_name, eng.max_ctx
        ));
    }

    let t0 = Instant::now();
    eng.reserve(len.max(EXT).min(eng.max_ctx), false);

    // 1. Unpack ONLY overlapping pages of `[t_start..t_end)` into transient `eng.kv_full[0..len)`
    let (pages_read, mut disk_bytes_read) =
        cart.mount_full_slice_into_engine(eng, 0, t_start, t_end)?;

    // 2. Append into `Kv256kPool` (handling arbitrary `start_pos % pt` & summarizing completed pages)
    if load_eof_swa_and_cs {
        let swa_win_start = end_pos.saturating_sub(EXT);
        let swa_first = start_pos.max(swa_win_start);
        let swa_nkeys = end_pos - swa_first;
        let swa_loc_start = t_start + (swa_first - start_pos);
        if swa_nkeys > 0 {
            disk_bytes_read +=
                cart.mount_swa_slice_into_engine(eng, start_pos, t_start, swa_loc_start, t_end)?;
        }
        disk_bytes_read += cart.mount_cs_into_engine(eng)?;
        pool.append_fp16_kv_from_engine(sess, 0, len, swa_first, swa_nkeys, true)?;
    } else {
        pool.append_fp16_kv_from_engine(sess, 0, len, 0, 0, false)?;
        if let Some(cs_slot) = sess.cs_slot {
            pool.zero_cs_slots(&[cs_slot]);
        }
    }

    // 3. Immediately release transient dense FP16 scratch!
    eng.shrink_kv();

    Ok(SliceStitchStats {
        stitched_tokens: len,
        pages_read,
        disk_bytes_read,
        loaded_eof_swa_and_cs: load_eof_swa_and_cs,
        stitch_ms: t0.elapsed().as_secs_f64() * 1e3,
        end_pos,
    })
}

// =============================================================================
// Public Entry Point 0: `inspect_ikv` (CPU-only `< 1 ms` 4 KiB header inspection)
// =============================================================================

/// Read only the 4 KiB header of an `.ikv` cartridge (`F_NOCACHE`) and print format,
/// token/page geometry, content hash, all 6 aligned sections, and compression stats in `< 1 ms`
/// without loading the GGUF model or touching the GPU.
pub fn inspect_ikv(path: &str) -> Result<(), String> {
    let t0 = Instant::now();
    let file = File::open(path).map_err(|e| format!("open {path}: {e}"))?;
    let file_bytes = file.metadata().map_err(|e| format!("stat {path}: {e}"))?.len();
    unsafe {
        libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1);
    }
    if file_bytes < IKV_ALIGN {
        return Err(format!("{path}: file too small ({file_bytes} B < {IKV_ALIGN} B header)"));
    }
    let mut hdr_buf = vec![0u8; IKV_ALIGN as usize];
    file.read_exact_at(&mut hdr_buf, 0)
        .map_err(|e| format!("read header {path}: {e}"))?;
    let h = IkvHeader::deserialize(&hdr_buf)?;
    let elapsed_us = t0.elapsed().as_secs_f64() * 1e6;

    let n_pages = h.n_pages();
    let pair_bytes = full_pair_bytes(h.kv_format);
    let page_bytes = full_page_stride_bytes(
        h.kv_format,
        h.n_full_slots as usize,
        h.nkv as usize,
        h.page_toks as usize,
    );

    let mut flag_names: Vec<&str> = Vec::new();
    if (h.flags & IKV_FLAG_CS_FP32) != 0 {
        flag_names.push("CS_FP32");
    }
    if (h.flags & IKV_FLAG_PREFIX_CONDITIONED) != 0 {
        flag_names.push("PREFIX_CONDITIONED");
    }
    if (h.flags & IKV_FLAG_SWA_TIERED) != 0 {
        flag_names.push("SWA_TIERED");
    }
    let flags_str = if flag_names.is_empty() {
        "none".to_string()
    } else {
        flag_names.join(" | ")
    };

    let kv_pair_fp16 = 2u64 * (h.nkv as u64) * (h.hd as u64) * 2;
    let total_slots = (h.n_full_slots as u64) + (h.n_swa_slots as u64);
    let raw_fp16_bytes = ((h.n_full_slots as u64) * h.n_tokens
        + (h.n_swa_slots as u64) * (h.swa_tail_len as u64))
        * kv_pair_fp16
        + total_slots * (NCH as u64) * 3 * 4;
    let compr = raw_fp16_bytes as f64 / file_bytes.max(1) as f64;
    let bytes_per_tok = file_bytes as f64 / h.n_tokens.max(1) as f64;
    let full_bytes_per_tok = h.full_pages_len as f64 / h.n_tokens.max(1) as f64;
    let ram_mount_bytes = h.dc_mean_len + h.page_sketch_len + h.swa_tail_len_bytes + h.cs_tail_len;

    let fmt_sz = |b: u64| -> String {
        if b >= (1u64 << 30) {
            format!("{:.2} GiB", b as f64 / (1u64 << 30) as f64)
        } else if b >= (1u64 << 20) {
            format!("{:.2} MiB", b as f64 / (1u64 << 20) as f64)
        } else {
            format!("{:.1} KiB", b as f64 / 1024.0)
        }
    };

    println!("File        : {path}");
    println!("Source      : {}", h.source_name);
    println!(
        "Format      : IKV{} | codec {} ({} B/pair, {} KiB/page) | flags: {flags_str}",
        h.version,
        kv_fmt_name(h.kv_format),
        pair_bytes,
        page_bytes / 1024
    );
    println!(
        "Tokens      : {} tokens ({} pages x {} tok) | SWA tail: {} tok | vocab: {}",
        h.n_tokens, n_pages, h.page_toks, h.swa_tail_len, h.model_vocab
    );
    println!(
        "Geometry    : {} Full + {} SWA slots | {} KV heads x {} dim",
        h.n_full_slots, h.n_swa_slots, h.nkv, h.hd
    );
    println!("Content Hash: 0x{:016x}", h.content_hash);
    println!(
        "Compression : {} ({} B) vs {} raw FP16 ({:.2}x smaller | {:.1} KiB/tok total, {:.2} KiB/tok FullKV)",
        fmt_sz(file_bytes),
        file_bytes,
        fmt_sz(raw_fp16_bytes),
        compr,
        bytes_per_tok / 1024.0,
        full_bytes_per_tok / 1024.0
    );
    println!(
        "RAM Mount   : {} (DC means + sketches + SWA tail + conv state; FullKV pages stay on NVMe)",
        fmt_sz(ram_mount_bytes)
    );
    println!("Sections (4096-byte aligned):");
    for (name, off, len) in [
        ("tokens", h.tokens_off, h.tokens_len),
        ("dc_mean", h.dc_mean_off, h.dc_mean_len),
        ("full_pages", h.full_pages_off, h.full_pages_len),
        ("page_sketch", h.page_sketch_off, h.page_sketch_len),
        ("swa_tail", h.swa_tail_off, h.swa_tail_len_bytes),
        ("cs_tail", h.cs_tail_off, h.cs_tail_len),
    ] {
        println!(
            "  {name:<12}: off 0x{off:010x} | len {:>12} B ({:>10})",
            len,
            fmt_sz(len)
        );
    }
    println!("Inspected   : {:.2} ms (4 KiB header read only)", elapsed_us / 1e3);
    Ok(())
}

// =============================================================================
// Public Entry Point 1: `run_kv_pack`
// =============================================================================

/// Pre-process a single file or directory of text/code files into a versioned `.ikv` binary cartridge.
///
/// `kv_bits`:
/// - `16`: exact archival `FP16` (`512 B` / K+V pair)
/// - `4` : `WHT_KV4` 4-bit Lloyd-Max + per-head DC key mean (`132 B` / pair, `3.88x`)
/// - `3` (default): `WHT_K3V2` 3-bit DC-centered K + 2-bit V Lloyd-Max (`84 B` / pair, `6.10x`)
pub fn run_kv_pack(eng: &Engine, tk: &Tokenizer, input_path: &str, out_path: &str, kv_bits: u32) {
    let kv_format = match kv_bits {
        16 => KV_FMT_FP16,
        4 => KV_FMT_WHT_KV4,
        3 | 2 | 0 => KV_FMT_WHT_K3V2,
        other => {
            eprintln!("[ikv] unsupported --kv-bits {other} (expected 3, 4, or 16); defaulting to WHT_K3V2 (3)");
            KV_FMT_WHT_K3V2
        }
    };

    let (doc_text, source_name, n_files, raw_text_bytes) = match collect_input_document(input_path)
    {
        Ok(v) => v,
        Err(e) => {
            eprintln!("[ikv] error: {e}");
            return;
        }
    };

    let content_hash = fnv1a_bytes(doc_text.as_bytes());
    // Tokenize source files with `parse_special = false` so literal `<|...|>` in code never hijacks chat framing!
    let file_toks = tk.encode(&doc_text, false);
    drop(doc_text);

    println!(
        "[ikv] Packing {} ({} file{}, {:.1} KiB text -> {} tokens) as {} -> {}",
        input_path,
        n_files,
        if n_files == 1 { "" } else { "s" },
        raw_text_bytes as f64 / 1024.0,
        file_toks.len(),
        kv_fmt_name(kv_format),
        out_path
    );

    match pack_tokens_to_ikv(
        eng,
        tk,
        &file_toks,
        &source_name,
        content_hash,
        out_path,
        kv_format,
        true,
    ) {
        Ok(m) => {
            let pf_tps = m.n_tokens as f64 / (m.prefill_ms / 1e3).max(1e-9);
            let compr = m.raw_fp16_bytes as f64 / m.ikv_file_bytes.max(1) as f64;
            println!(
                "[ikv] DONE  : {} tokens | prefill {:.1} ms ({:.0} tok/s) | compress+write {:.1} ms",
                m.n_tokens, m.prefill_ms, pf_tps, m.pack_write_ms
            );
            println!(
                "[ikv] SIZE  : raw FP16 {:.2} MiB -> .ikv {:.2} MiB ({:.2}x smaller) | hash 0x{:016x}",
                m.raw_fp16_bytes as f64 / 1048576.0,
                m.ikv_file_bytes as f64 / 1048576.0,
                compr,
                m.content_hash
            );
            println!(
                "[ikv] LAYOUT: FullKV {:.2} MiB + SWA tail {:.2} MiB + Sketches {:.2} MiB + CS {:.2} MiB (4 KiB aligned)",
                m.full_bytes as f64 / 1048576.0,
                m.swa_bytes as f64 / 1048576.0,
                m.sketch_bytes as f64 / 1048576.0,
                m.cs_bytes as f64 / 1048576.0
            );
        }
        Err(e) => {
            eprintln!("[ikv] pack failed: {e}");
        }
    }
}

// =============================================================================
// Public Entry Point 2: `run_kv_read`
// =============================================================================

/// Instant multi-file `.ikv` reader: prefills ONLY the short `system_prompt`, mounts & stitches all
/// `ikv_paths` directly into `Engine`'s KV cache, optionally refreshes boundary seams, prefills
/// ONLY `question`, and streams the generated answer live to stdout.
#[allow(clippy::too_many_arguments)]
pub fn run_kv_read(
    eng: &Engine,
    tk: &Tokenizer,
    ikv_paths: &[String],
    system_prompt: &str,
    question: &str,
    max_new: usize,
    recompute_seam: usize,
    temp: f32,
) {
    if eng.kv8 || eng.tier_on() {
        eprintln!("[ikv] error: kv-read requires exact FP16 in-memory KV cache (disable --kv8 and --kv-disk)");
        return;
    }
    if ikv_paths.is_empty() {
        eprintln!("[ikv] error: no .ikv cartridge paths provided");
        return;
    }

    let t_open = Instant::now();
    let mut cartridges = Vec::with_capacity(ikv_paths.len());
    for p in ikv_paths {
        match MountedIkv::open(p) {
            Ok(m) => {
                if let Err(e) = m.validate_for_engine(eng) {
                    eprintln!("[ikv] error: {e}");
                    return;
                }
                cartridges.push(m);
            }
            Err(e) => {
                eprintln!("[ikv] error: {e}");
                return;
            }
        }
    }
    let open_ms = t_open.elapsed().as_secs_f64() * 1e3;

    // Build canonical Inkling system prompt opening the user turn for stitched files
    let sys_text = if system_prompt.contains("<|message_system|>") {
        if system_prompt.contains("<|message_user|>") {
            system_prompt.to_string()
        } else {
            format!("{system_prompt}<|message_user|><|content_text|>")
        }
    } else if !system_prompt.is_empty() {
        format!(
            "<|message_system|><|content_text|>{system_prompt}<|end_message|>\
             <|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>\
             <|message_user|><|content_text|>"
        )
    } else {
        "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>\
         <|message_user|><|content_text|>"
            .to_string()
    };
    let q_text = if question.contains("<|end_message|>") {
        question.to_string()
    } else {
        format!("\n{question}<|end_message|>")
    };

    let sys_toks = tk.encode(&sys_text, true);
    let q_toks = tk.encode(&q_text, true);
    let mounted_toks: usize = cartridges.iter().map(|c| c.n_tokens()).sum();
    let total_prompt = sys_toks.len() + mounted_toks + q_toks.len();
    if total_prompt + 4 >= eng.max_ctx {
        eprintln!(
            "[ikv] error: stitched context ({total_prompt} tok) + generation exceeds max_ctx={}; pass -c {}",
            eng.max_ctx,
            (total_prompt + max_new + 64).div_ceil(64) * 64
        );
        return;
    }

    let reserve_len = (total_prompt + max_new + 16).min(eng.max_ctx);
    eng.reset();
    eng.reserve(reserve_len, false);

    // 1. Prefill ONLY the short system prompt
    let t_sys = Instant::now();
    prefill_chunks(eng, &sys_toks, 0, false);
    let sys_ms = t_sys.elapsed().as_secs_f64() * 1e3;

    // 2. Mount & stitch all `.ikv` cartridges directly into Engine KV cache
    let st = match stitch_mounted_ikvs(eng, &cartridges, sys_toks.len(), recompute_seam) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("[ikv] stitch failed: {e}");
            return;
        }
    };

    // 3. Prefill ONLY the short question suffix via Session::resume
    let mut sess = Session::resume(eng, tk, st.end_pos);
    let t_q = Instant::now();
    let first = sess.prefill(&q_toks);
    let q_ms = t_q.elapsed().as_secs_f64() * 1e3;

    let total_ttft_ms = open_ms + sys_ms + st.mount_decode_ms + st.seam_ms + q_ms;
    let total_disk_mib: f64 = cartridges.iter().map(|c| c.file_bytes as f64).sum::<f64>() / 1048576.0;
    let read_mib = st.disk_bytes_read as f64 / 1048576.0;

    // 4. Stream generated answer live to stdout
    let seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(42);
    let mut sampler = Sampler::new(temp, 64, 0.95, eng.softcap, seed);
    let mut out = std::io::stdout();
    let mut renderer = Renderer::new(true, false);
    let max_gen = max_new.min(sess.ctx_left().saturating_sub(2));
    if max_gen > 0 {
        sess.generate(first, max_gen, &mut sampler, |t| {
            renderer.push(tk, t, &mut out);
            true
        });
    }
    renderer.end(&mut out);

    // 5. Timing & speedup summary
    let gen_toks = sess.stats.gen_tokens;
    let gen_tps = gen_toks as f64 / sess.stats.gen_time.as_secs_f64().max(1e-9);
    let mount_eff_tps = st.mounted_tokens as f64 / ((open_ms + st.mount_decode_ms) / 1e3).max(1e-9);
    // Conservative full-prefill baseline on Apple Silicon (~1100 tok/s for Inkling 2 Mini)
    let est_full_pf_ms = (total_prompt as f64 / 1100.0) * 1e3;
    let est_speedup = est_full_pf_ms / total_ttft_ms.max(0.05);

    eprintln!(
        "\n[ikv-read] Mounted {} cartridge{} ({} tok, {:.1} MiB on disk, {:.1} MiB read, {} SWA skipped, seam={})",
        cartridges.len(),
        if cartridges.len() == 1 { "" } else { "s" },
        st.mounted_tokens,
        total_disk_mib,
        read_mib,
        st.swa_files_skipped,
        recompute_seam
    );
    eprintln!(
        "[ikv-read] TTFT breakdown: open {:.1} ms | sys ({} tok) {:.1} ms | mount+decode {:.1} ms ({:.0} eff tok/s) | seam {:.1} ms | question ({} tok) {:.1} ms",
        open_ms,
        sys_toks.len(),
        sys_ms,
        st.mount_decode_ms,
        mount_eff_tps,
        st.seam_ms,
        q_toks.len(),
        q_ms
    );
    eprintln!(
        "[ikv-read] TOTAL TTFT: {:.1} ms vs ~{:.0} ms est. full prefill ({:.1}x instant-read speedup) | decode {} tok @ {:.1} tok/s",
        total_ttft_ms, est_full_pf_ms, est_speedup, gen_toks, gen_tps
    );
}

// =============================================================================
// Public Entry Point 3: `run_kv_pack_check` (Rigorous Empirical Verification)
// =============================================================================

pub(crate) struct TempFileGuard {
    paths: Vec<String>,
}

impl TempFileGuard {
    pub(crate) fn new() -> Self {
        Self { paths: Vec::new() }
    }
    pub(crate) fn track(&mut self, path: String) -> String {
        self.paths.push(path.clone());
        path
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        for p in &self.paths {
            let _ = std::fs::remove_file(p);
        }
    }
}

fn load_source_snippet(rel: &str, fallback_tag: &str) -> String {
    let candidates = [
        format!("src/{rel}"),
        format!("../inkling-engine/src/{rel}"),
        format!("/Users/eris/Documents/Programming/Projects/inkling-engine/src/{rel}"),
    ];
    for c in &candidates {
        if let Ok(s) = std::fs::read_to_string(c) {
            return s;
        }
    }
    // Self-contained deterministic Rust fallback if executed outside repository root
    let mut s = String::new();
    for i in 0..90 {
        s.push_str(&format!(
            "pub fn {fallback_tag}_worker_{i}(slot: usize, page: u64, stride: usize) -> u64 {{\n\
             \tlet base = (slot as u64).wrapping_mul(0x9E37_79B9) ^ page.rotate_left({r});\n\
             \tbase.wrapping_add((stride * {m}) as u64) & 0xFFFF_FFFF\n\
             }}\n\n",
            r = (i % 29) + 1,
            m = i * 17 + 31
        ));
    }
    s
}

/// Trim or pad `code` to hit roughly `target_toks`, planting `needle_block` right in the middle.
fn build_realistic_test_file(
    tk: &Tokenizer,
    filename: &str,
    raw_src: &str,
    needle_block: &str,
    target_toks: usize,
) -> (String, Vec<u32>) {
    let lines: Vec<&str> = raw_src.lines().collect();
    let mut body_before = String::new();
    let mut body_after = String::new();
    let half_target = target_toks / 2;

    let mut idx = 0usize;
    let mut cur_toks = 0usize;
    while cur_toks < half_target && !lines.is_empty() {
        let end = (idx + 12).min(lines.len());
        let chunk = lines[idx..end].join("\n") + "\n";
        cur_toks += tk.encode(&chunk, false).len();
        body_before.push_str(&chunk);
        idx = if end >= lines.len() { 0 } else { end };
    }
    cur_toks = 0;
    while cur_toks < half_target && !lines.is_empty() {
        let end = (idx + 12).min(lines.len());
        let chunk = lines[idx..end].join("\n") + "\n";
        cur_toks += tk.encode(&chunk, false).len();
        body_after.push_str(&chunk);
        idx = if end >= lines.len() { 0 } else { end };
    }

    let doc = format!(
        "// === FILE: {filename} ===\n{body_before}\n{needle_block}\n{body_after}\n"
    );
    let toks = tk.encode(&doc, false);
    (doc, toks)
}

fn decode_tokens_string(tk: &Tokenizer, toks: &[u32]) -> String {
    let bytes: Vec<u8> = toks.iter().flat_map(|&t| tk.decode_bytes(t)).collect();
    String::from_utf8_lossy(&bytes).to_string()
}

/// Evaluate teacher-forced KL & argmax on `d` steps + capture `gen_len` free-running greedy tokens.
/// Expects `eng` KV+CS to be positioned right at `q_start` (immediately before `q_toks`).
#[allow(clippy::too_many_arguments)]
fn eval_stitched_against_gt(
    eng: &Engine,
    tk: &Tokenizer,
    q_start: usize,
    q_toks: &[u32],
    gt_toks: &[u32],
    gt_logits: &[Vec<f32>],
    d: usize,
    gen_len: usize,
) -> (f64, f64, usize, f64, String) {
    let t_q = Instant::now();
    prefill_chunks(eng, q_toks, q_start, true);
    let q_ms = t_q.elapsed().as_secs_f64() * 1e3;

    // Snapshot post-question state so we can run BOTH teacher-forced KL AND free-running greedy generation!
    let snap = eng.snapshot();
    let first_logits_raw = eng.logits().to_vec();

    // 1. Teacher-forced KL & argmax across `d` steps
    let mut sum_kl = 0.0f64;
    let mut worst_kl = 0.0f64;
    let mut agree = 0usize;
    for step in 0..d {
        let lg: Vec<f32> = if step == 0 {
            first_logits_raw
                .iter()
                .map(|&x| softcap(x, eng.softcap))
                .collect()
        } else {
            let pos = q_start + q_toks.len() + step - 1;
            eng.set_tokens(pos, &[gt_toks[step - 1]]);
            let cb = eng.gpu.cmd();
            eng.encode_step(&cb, pos, true, false);
            cb.commit();
            cb.waitUntilCompleted();
            eng.logits().iter().map(|&x| softcap(x, eng.softcap)).collect()
        };
        let kl = kl_div(&gt_logits[step], &lg);
        if argmax(&lg) == argmax(&gt_logits[step]) {
            agree += 1;
        }
        sum_kl += kl;
        if kl > worst_kl {
            worst_kl = kl;
        }
    }

    // 2. Free-running greedy decode to test real end-to-end needle recall!
    eng.restore(&snap);
    let mut gen_toks = Vec::with_capacity(gen_len);
    let mut cur_tok = argmax(&first_logits_raw) as u32;
    gen_toks.push(cur_tok);
    for step in 1..gen_len {
        if cur_tok == tk.eos {
            break;
        }
        let pos = q_start + q_toks.len() + step - 1;
        eng.set_tokens(pos, &[cur_tok]);
        let cb = eng.gpu.cmd();
        eng.encode_step(&cb, pos, true, false);
        cb.commit();
        cb.waitUntilCompleted();
        cur_tok = argmax(eng.logits()) as u32;
        gen_toks.push(cur_tok);
    }
    let gen_text = decode_tokens_string(tk, &gen_toks);

    (sum_kl / d as f64, worst_kl, agree, q_ms, gen_text)
}

/// Rigorous empirical verification suite for `.ikv` binary cartridges:
/// 1. 1-file standalone FP16 exact roundtrip check (verifies `KL = 0.000000`, bit-exact `d/d` argmax).
/// 2. 3-file standalone multi-file `.ikv` stitching + cross-file needle recall across FP16 / WHT_K3V2,
///    `seam = 0` vs `seam = 16`, and standalone vs prefix-conditioned (sink-stripped) cartridges.
/// 3. 256K archive size & RAM mount projection table.
pub fn run_kv_pack_check(eng: &Engine, tk: &Tokenizer, decode_steps: usize) {
    if eng.kv8 || eng.tier_on() {
        eprintln!("[ikv-check] error: requires exact FP16 in-memory KV cache (disable --kv8 and --kv-disk)");
        return;
    }

    let d = decode_steps.clamp(8, 96);
    let gen_len = d.max(64);
    let pid = std::process::id();
    let mut tmp = TempFileGuard::new();

    println!("==========================================================================================");
    println!("  INKLING-2-MINI `.ikv` PRE-PROCESSED KV CARTRIDGES & INSTANT MULTI-FILE STITCHING CHECK");
    println!("==========================================================================================");

    // -------------------------------------------------------------------------
    // PART 0: 1-File Bit-Exact FP16 Roundtrip Verification
    // -------------------------------------------------------------------------
    println!("\n[PART 0] 1-File Standalone FP16 Roundtrip Parity Check (must be KL = 0.000000, bit-exact):");
    let rt_src = load_source_snippet("sampler.rs", "rt_sampler");
    let (_, rt_file_toks) = build_realistic_test_file(
        tk,
        "roundtrip_test.rs",
        &rt_src,
        "pub const ROUNDTRIP_MAGIC: u64 = 0xCAFE_BEEF_1337;",
        640,
    );
    let rt_q_toks = tk.encode(
        "\n// What is the exact hexadecimal value of ROUNDTRIP_MAGIC?\n// Answer: 0x",
        false,
    );
    let rt_d = d.min(16);
    let rt_path = tmp.track(format!("/tmp/inkling_ikv_test_{pid}_rt1_fp16.ikv"));
    let rt_pack = match pack_tokens_to_ikv(
        eng,
        tk,
        &rt_file_toks,
        "roundtrip_test.rs",
        fnv1a_bytes(b"roundtrip_test.rs"),
        &rt_path,
        KV_FMT_FP16,
        false,
    ) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("[ikv-check] roundtrip pack failed: {e}");
            return;
        }
    };

    // Ground truth for 1-file roundtrip
    let rt_total = rt_file_toks.len() + rt_q_toks.len() + rt_d + 8;
    let prev_tail = eng.tail.get();
    eng.tail.set(false);
    eng.reset();
    eng.reserve(rt_total, false);
    prefill_chunks(eng, &rt_file_toks, 0, false);
    prefill_chunks(eng, &rt_q_toks, rt_file_toks.len(), true);
    let mut rt_gt_toks = Vec::with_capacity(rt_d);
    let mut rt_gt_raw = Vec::with_capacity(rt_d);
    let mut rt_gt_sc = Vec::with_capacity(rt_d);
    for step in 0..rt_d {
        if step > 0 {
            let pos = rt_file_toks.len() + rt_q_toks.len() + step - 1;
            eng.set_tokens(pos, &[rt_gt_toks[step - 1]]);
            let cb = eng.gpu.cmd();
            eng.encode_step(&cb, pos, true, false);
            cb.commit();
            cb.waitUntilCompleted();
        }
        let raw = eng.logits().to_vec();
        let sc: Vec<f32> = raw.iter().map(|&x| softcap(x, eng.softcap)).collect();
        rt_gt_toks.push(argmax(&sc) as u32);
        rt_gt_raw.push(raw);
        rt_gt_sc.push(sc);
    }

    // Load 1-file FP16 cartridge into a fresh engine and verify bit-exact logits!
    let rt_cart = MountedIkv::open(&rt_path).expect("open rt1.ikv");
    eng.reset();
    eng.reserve(rt_total, false);
    let _ = stitch_mounted_ikvs(eng, &[rt_cart], 0, 0).expect("stitch rt1");
    prefill_chunks(eng, &rt_q_toks, rt_file_toks.len(), true);
    let mut rt_sum_kl = 0.0f64;
    let mut rt_worst_kl = 0.0f64;
    let mut rt_max_diff = 0.0f32;
    let mut rt_agree = 0usize;
    let mut rt_bit_exact = 0usize;
    for step in 0..rt_d {
        if step > 0 {
            let pos = rt_file_toks.len() + rt_q_toks.len() + step - 1;
            eng.set_tokens(pos, &[rt_gt_toks[step - 1]]);
            let cb = eng.gpu.cmd();
            eng.encode_step(&cb, pos, true, false);
            cb.commit();
            cb.waitUntilCompleted();
        }
        let raw = eng.logits();
        let sc: Vec<f32> = raw.iter().map(|&x| softcap(x, eng.softcap)).collect();
        let kl = kl_div(&rt_gt_sc[step], &sc);
        rt_sum_kl += kl;
        rt_worst_kl = rt_worst_kl.max(kl);
        if argmax(&sc) == argmax(&rt_gt_sc[step]) {
            rt_agree += 1;
        }
        let mut step_exact = true;
        for (&a, &b) in raw.iter().zip(&rt_gt_raw[step]) {
            let df = (a - b).abs();
            if df > rt_max_diff {
                rt_max_diff = df;
            }
            if a.to_bits() != b.to_bits() {
                step_exact = false;
            }
        }
        if step_exact {
            rt_bit_exact += 1;
        }
    }
    eng.tail.set(prev_tail);
    println!(
        "  1-File FP16 roundtrip ({} tok, {:.1} MiB): mean KL = {:.6} | worst KL = {:.6} | max |dlogit| = {:.2e} | argmax {}/{} | bit-exact {}/{} [{}]",
        rt_pack.n_tokens,
        rt_pack.ikv_file_bytes as f64 / 1048576.0,
        rt_sum_kl / rt_d as f64,
        rt_worst_kl,
        rt_max_diff,
        rt_agree,
        rt_d,
        rt_bit_exact,
        rt_d,
        if rt_agree == rt_d && rt_worst_kl < 1e-6 { "PASS" } else { "WARN" }
    );

    // -------------------------------------------------------------------------
    // PART 1: Build 3 Completely Separate Realistic Files with Planted Needles
    // -------------------------------------------------------------------------
    let src1 = load_source_snippet("session.rs", "telemetry");
    let src2 = load_source_snippet("tokenizer.rs", "ledger");
    let src3 = load_source_snippet("engine.rs", "dispatch");

    let needle1 = "\
// ---- Telemetry Router Production Constants (File 1) ----\n\
pub const HELIOS_CANARY_CODENAME: &str = \"OBSIDIAN-FALCON-419\";\n\
pub const PRIMARY_INGEST_PORT: u16 = 28473;\n";

    let needle2 = "\
// ---- Storage Ledger Production Constants (File 2) ----\n\
pub const SHARD_QUORUM_TOKEN: &str = \"QUARTZ-MEADOW-772\";\n\
pub const EVICTION_WATERMARK_PCT: u32 = 83;\n";

    let needle3 = "\
// ---- Kernel Dispatch Production Constants (File 3) ----\n\
pub const FALLBACK_KERNEL_TAG: &str = \"k_wht_emerald_906\";\n\
pub const RELEASE_FREEZE_EPOCH: &str = \"2026-11-29T18:45Z\";\n";

    let (doc1, f1_toks) = build_realistic_test_file(tk, "telemetry_router.rs", &src1, needle1, 1450);
    let (doc2, f2_toks) = build_realistic_test_file(tk, "storage_ledger.rs", &src2, needle2, 1450);
    let (doc3, f3_toks) = build_realistic_test_file(tk, "kernel_dispatch.rs", &src3, needle3, 1450);

    let sys_prompt = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>\
        <|message_system|><|content_text|>You are a precise code analysis assistant. \
        Report every requested constant verbatim from the three source files provided.<|end_message|>\
        <|message_user|><|content_text|>";
    let q_prompt = "\nList the exact constant values defined across the three files above:\n\
        1. From telemetry_router.rs: HELIOS_CANARY_CODENAME and PRIMARY_INGEST_PORT\n\
        2. From storage_ledger.rs: SHARD_QUORUM_TOKEN and EVICTION_WATERMARK_PCT\n\
        3. From kernel_dispatch.rs: FALLBACK_KERNEL_TAG and RELEASE_FREEZE_EPOCH\n\
        Reply concisely in 3 numbered lines with exact values.<|end_message|><|message_model|><|content_text|>";

    let sys_toks = tk.encode(sys_prompt, true);
    let q_toks = tk.encode(q_prompt, true);
    let total_files_toks = f1_toks.len() + f2_toks.len() + f3_toks.len();
    let q_start = sys_toks.len() + total_files_toks;
    let total_prompt = q_start + q_toks.len();
    let need_ctx = total_prompt + gen_len + 16;

    if need_ctx > eng.max_ctx {
        eprintln!(
            "[ikv-check] error: test needs {need_ctx} ctx tokens but engine max_ctx={}; run with -c 8192",
            eng.max_ctx
        );
        return;
    }

    println!(
        "\n[PART 1] 3-File Standalone Multi-File Stitching Corpus:\n  \
         sys={} tok | File1(telemetry_router.rs)={} tok | File2(storage_ledger.rs)={} tok | File3(kernel_dispatch.rs)={} tok | Q={} tok\n  \
         Total prompt = {} tok (files = {} tok, decode eval = {} steps, free-gen = {} tok)",
        sys_toks.len(),
        f1_toks.len(),
        f2_toks.len(),
        f3_toks.len(),
        q_toks.len(),
        total_prompt,
        total_files_toks,
        d,
        gen_len
    );

    let files_meta: [(&str, &str, &[u32]); 3] = [
        ("telemetry_router.rs", &doc1, &f1_toks),
        ("storage_ledger.rs", &doc2, &f2_toks),
        ("kernel_dispatch.rs", &doc3, &f3_toks),
    ];

    // Pack all 3 files COMPLETELY STANDALONE (zero knowledge of system prompt or sibling files!)
    let mut pack_set = |tag: &str, kv_fmt: u32, pc: bool| -> Result<(Vec<String>, u64, u64), String> {
        let mut paths = Vec::with_capacity(3);
        let mut tot_disk = 0u64;
        let mut tot_raw = 0u64;
        for (i, (name, doc, toks)) in files_meta.iter().enumerate() {
            let p = tmp.track(format!("/tmp/inkling_ikv_test_{pid}_{tag}_f{i}.ikv"));
            let m = pack_tokens_to_ikv(
                eng,
                tk,
                toks,
                name,
                fnv1a_bytes(doc.as_bytes()),
                &p,
                kv_fmt,
                pc,
            )?;
            tot_disk += m.ikv_file_bytes;
            tot_raw += m.raw_fp16_bytes;
            paths.push(p);
        }
        Ok((paths, tot_disk, tot_raw))
    };

    let (p_sa_fp16, sz_sa_fp16, raw_3files) = pack_set("sa_fp16", KV_FMT_FP16, false).expect("pack sa_fp16");
    let (p_sa_k3v2, sz_sa_k3v2, _) = pack_set("sa_k3v2", KV_FMT_WHT_K3V2, false).expect("pack sa_k3v2");
    let (p_pc_fp16, sz_pc_fp16, _) = pack_set("pc_fp16", KV_FMT_FP16, true).expect("pack pc_fp16");
    let (p_pc_k3v2, sz_pc_k3v2, _) = pack_set("pc_k3v2", KV_FMT_WHT_K3V2, true).expect("pack pc_k3v2");

    // -------------------------------------------------------------------------
    // PART 2: Ground Truth (Full Fresh Prefill of [sys | f1 | f2 | f3 | Q])
    // -------------------------------------------------------------------------
    eng.tail.set(false);
    eng.reset();
    eng.reserve(need_ctx, false);
    eng.ensure_batch(total_prompt.min(eng.chunk));

    let mut full_prompt_toks = Vec::with_capacity(total_prompt);
    full_prompt_toks.extend_from_slice(&sys_toks);
    full_prompt_toks.extend_from_slice(&f1_toks);
    full_prompt_toks.extend_from_slice(&f2_toks);
    full_prompt_toks.extend_from_slice(&f3_toks);
    full_prompt_toks.extend_from_slice(&q_toks);

    let t_gt = Instant::now();
    prefill_chunks(eng, &full_prompt_toks, 0, true);
    let gt_ttft_ms = t_gt.elapsed().as_secs_f64() * 1e3;

    let mut gt_toks = Vec::with_capacity(gen_len);
    let mut gt_logits = Vec::with_capacity(d);
    for step in 0..gen_len {
        if step > 0 {
            let pos = total_prompt + step - 1;
            eng.set_tokens(pos, &[gt_toks[step - 1]]);
            let cb = eng.gpu.cmd();
            eng.encode_step(&cb, pos, true, false);
            cb.commit();
            cb.waitUntilCompleted();
        }
        let sc: Vec<f32> = eng.logits().iter().map(|&x| softcap(x, eng.softcap)).collect();
        let tok = argmax(&sc) as u32;
        gt_toks.push(tok);
        if step < d {
            gt_logits.push(sc);
        }
    }
    let gt_text = decode_tokens_string(tk, &gt_toks);

    // Quick sketch top-K page retrieval sanity test on one WHT_K3V2 cartridge
    {
        let probe_cart = MountedIkv::open(&p_pc_k3v2[0]).expect("open sketch probe");
        let q_test = [0.088f32; HD];
        let top4 = probe_cart.score_pages_for_query(0, 0, &q_test, 4);
        let mut pbuf = vec![0u8; probe_cart.full_page_bytes()];
        probe_cart.read_full_page(top4[0].0, &mut pbuf).expect("demand pread top page");
        println!(
            "  Demand-page F_NOCACHE pread check: {} pages indexed ({:.1} KiB sketches), top-1 page={} ({:.1} KiB page)",
            probe_cart.header.n_pages(),
            probe_cart.header.page_sketch_len as f64 / 1024.0,
            top4[0].0,
            pbuf.len() as f64 / 1024.0
        );
    }

    let check_needles = |text: &str| -> (usize, usize) {
        let f1_ok = text.contains("OBSIDIAN-FALCON-419");
        let f2_ok = text.contains("QUARTZ-MEADOW-772");
        let f3_ok = text.contains("k_wht_emerald_906");
        let files_hit = (f1_ok as usize) + (f2_ok as usize) + (f3_ok as usize);
        let facts_hit = files_hit
            + (text.contains("28473") as usize)
            + (text.contains("83") as usize)
            + (text.contains("2026-11-29T18:45Z") as usize);
        (files_hit, facts_hit)
    };
    let snippet = |text: &str| -> String {
        let clean: String = text
            .chars()
            .map(|c| if c == '\n' || c == '\r' { ' ' } else { c })
            .collect();
        let trimmed = clean.trim();
        let mut chars = trimmed.chars();
        let head: String = chars.by_ref().take(71).collect();
        if chars.next().is_some() {
            format!("{head}...")
        } else {
            head
        }
    };

    // -------------------------------------------------------------------------
    // PART 3: Evaluate All Instant-Mount Modes vs Ground Truth
    // -------------------------------------------------------------------------
    let modes: [(&str, &[String], u64, usize); 7] = [
        ("1. FP16 Standalone  (seam= 0)", &p_sa_fp16, sz_sa_fp16, 0),
        ("2. FP16 Standalone  (seam=16)", &p_sa_fp16, sz_sa_fp16, 16),
        ("3. K3V2 Standalone  (seam= 0)", &p_sa_k3v2, sz_sa_k3v2, 0),
        ("4. K3V2 Standalone  (seam=16)", &p_sa_k3v2, sz_sa_k3v2, 16),
        ("5. FP16 Prefix-Cond (seam= 0)", &p_pc_fp16, sz_pc_fp16, 0),
        ("6. K3V2 Prefix-Cond (seam= 0)", &p_pc_k3v2, sz_pc_k3v2, 0),
        ("7. K3V2 Prefix-Cond (seam=16)", &p_pc_k3v2, sz_pc_k3v2, 16),
    ];

    println!("\n[PART 2] Multi-File `.ikv` Instant-Mount Benchmark vs Full Fresh Prefill:");
    println!(
        "  {:<30} | {:>8} | {:>9} {:>7} | {:>8} {:>8} | {:>6} | {:>7}",
        "Mode", "Disk MiB", "TTFT ms", "Speedup", "Mean KL", "Worst KL", "Argmax", "Needles"
    );
    println!("  {}", "-".repeat(104));

    let (gt_files, gt_facts) = check_needles(&gt_text);
    println!(
        "  {:<30} | {:>6.1} M | {:>7.1} ms {:>6.2}x | {:>8.5} {:>8.5} | {:>2}/{:<3} | {}/3 ({}/6)",
        "0. Ground Truth (Full Prefill)",
        raw_3files as f64 / 1048576.0,
        gt_ttft_ms,
        1.0,
        0.0,
        0.0,
        d,
        d,
        gt_files,
        gt_facts
    );

    let mut snippets: Vec<(String, String)> = vec![("Ground Truth".into(), snippet(&gt_text))];

    for &(label, paths, disk_bytes, seam) in &modes {
        eng.reset();
        eng.reserve(need_ctx, false);

        let t_open = Instant::now();
        let carts: Vec<MountedIkv> = paths
            .iter()
            .map(|p| MountedIkv::open(p).expect("open test cartridge"))
            .collect();
        let open_ms = t_open.elapsed().as_secs_f64() * 1e3;

        let t_sys = Instant::now();
        prefill_chunks(eng, &sys_toks, 0, false);
        let sys_ms = t_sys.elapsed().as_secs_f64() * 1e3;

        let st = stitch_mounted_ikvs(eng, &carts, sys_toks.len(), seam).expect("stitch test");
        let (mean_kl, worst_kl, agree, q_ms, gen_text) =
            eval_stitched_against_gt(eng, tk, q_start, &q_toks, &gt_toks, &gt_logits, d, gen_len);

        let ttft_ms = open_ms + sys_ms + st.mount_decode_ms + st.seam_ms + q_ms;
        let speedup = gt_ttft_ms / ttft_ms.max(0.05);
        let (nf_hit, nfact_hit) = check_needles(&gen_text);

        println!(
            "  {:<30} | {:>6.1} M | {:>7.1} ms {:>6.2}x | {:>8.5} {:>8.5} | {:>2}/{:<3} | {}/3 ({}/6)",
            label,
            disk_bytes as f64 / 1048576.0,
            ttft_ms,
            speedup,
            mean_kl,
            worst_kl,
            agree,
            d,
            nf_hit,
            nfact_hit
        );
        snippets.push((label.to_string(), snippet(&gen_text)));
    }

    println!("\n  Generated answer snippets (actual free-running greedy decode):");
    for (lbl, sn) in &snippets {
        println!("    {:<30}: {sn}", lbl);
    }

    // -------------------------------------------------------------------------
    // PART 4: Exact 256K Archive Footprint & Mount Projection
    // -------------------------------------------------------------------------
    let ctx_256k = 262_144usize;
    let pages_256k = ctx_256k / IKV_PAGE_TOKS;
    let sk_256k_mib = (pages_256k * IKV_N_FULL * NKV * IKV_PAGE_SKETCH_BYTES) as f64 / 1048576.0;
    let tok_256k_mib = (ctx_256k * 4) as f64 / 1048576.0;
    let cs_fp16_mib = (N_SLOT * NCH * 3 * 2) as f64 / 1048576.0;
    let cs_fp32_mib = (N_SLOT * NCH * 3 * 4) as f64 / 1048576.0;

    let fp16_full_gib = (pages_256k * full_page_stride_bytes(KV_FMT_FP16, IKV_N_FULL, NKV, IKV_PAGE_TOKS)) as f64 / (1u64 << 30) as f64;
    let fp16_swa_mib = (IKV_N_SWA * NKV * EXT * 512) as f64 / 1048576.0;
    let kv4_full_gib = (pages_256k * full_page_stride_bytes(KV_FMT_WHT_KV4, IKV_N_FULL, NKV, IKV_PAGE_TOKS)) as f64 / (1u64 << 30) as f64;
    let kv4_swa_mib = (IKV_N_SWA * NKV * (HD * 2 + EXT * 132)) as f64 / 1048576.0;
    let k3v2_full_gib = (pages_256k * full_page_stride_bytes(KV_FMT_WHT_K3V2, IKV_N_FULL, NKV, IKV_PAGE_TOKS)) as f64 / (1u64 << 30) as f64;
    let k3v2_swa_mib = (IKV_N_SWA * NKV * (HD * 2 + 768 * 68 + 256 * 132)) as f64 / 1048576.0;

    println!("\n[PART 3] Exact 256K-Token (262,144 tok) `.ikv` Archive & Demand-Mount Footprint:");
    println!(
        "  {:<12} | {:>10} | {:>10} | {:>10} | {:>11} | {:>8}",
        "Format", "Full Pages", "SWA Tail", "Sketches", "Total Disk", "RAM Mount"
    );
    println!("  {}", "-".repeat(78));
    println!(
        "  {:<12} | {:>7.2} GiB | {:>7.1} MiB | {:>7.1} MiB | {:>8.2} GiB | {:>6.1} MiB",
        "FP16",
        fp16_full_gib,
        fp16_swa_mib,
        sk_256k_mib,
        fp16_full_gib + (fp16_swa_mib + sk_256k_mib + cs_fp32_mib + tok_256k_mib) / 1024.0,
        sk_256k_mib + fp16_swa_mib + cs_fp32_mib
    );
    println!(
        "  {:<12} | {:>7.2} GiB | {:>7.1} MiB | {:>7.1} MiB | {:>8.2} GiB | {:>6.1} MiB",
        "WHT_KV4",
        kv4_full_gib,
        kv4_swa_mib,
        sk_256k_mib,
        kv4_full_gib + (kv4_swa_mib + sk_256k_mib + cs_fp16_mib + tok_256k_mib) / 1024.0,
        sk_256k_mib + kv4_swa_mib + cs_fp16_mib
    );
    println!(
        "  {:<12} | {:>7.2} GiB | {:>7.1} MiB | {:>7.1} MiB | {:>8.2} GiB | {:>6.1} MiB",
        "WHT_K3V2",
        k3v2_full_gib,
        k3v2_swa_mib,
        sk_256k_mib,
        k3v2_full_gib + (k3v2_swa_mib + sk_256k_mib + cs_fp16_mib + tok_256k_mib) / 1024.0,
        sk_256k_mib + k3v2_swa_mib + cs_fp16_mib
    );

    eng.release_batch();
    eng.tail.set(prev_tail);
    println!("\n[ikv-check] All temporary /tmp/inkling_ikv_test_*.ikv files cleaned up.");
}

// =============================================================================
// CPU-Only Unit Tests for Sub-Cartridge Token Mapping & Page-Range KV Decoding
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_map_byte_span_to_tokens_exact_and_straddling_newlines() {
        // Synthetic vocabulary with exact line-aligned tokens, tokens straddling '\n',
        // and a 3-byte UTF-8 symbol '⚡' (0xE2 0x9A 0xA1) split across two byte-BPE tokens!
        let vocab: Vec<&[u8]> = vec![
            b"// === FILE: demo.rs ===\n", // 0: 25 B [0..25)
            b"fn alpha() {\n",             // 1: 13 B [25..38)
            b"    let x = 1;\n",           // 2: 15 B [38..53)
            b"}\nfn beta() {\n",           // 3: 14 B [53..67)  <-- straddles '\n' between line 3 & 4!
            b"    let y = 2;\n    let ",   // 4: 23 B [67..90)  <-- straddles '\n' between line 5 & 6!
            b"z = 3;\n",                   // 5:  7 B [90..97)
            &[b'}', b'\n', 0xE2],          // 6:  3 B [97..100) <-- straddles '\n' AND splits '⚡'!
            &[0x9A, 0xA1, b' ', b'o', b'k', b'\n'], // 7: 6 B [100..106)
            b"\n",                         // 8:  1 B [106..107) (format_file_document trailing '\n')
        ];
        let tokens: Vec<u32> = (0..vocab.len() as u32).collect();
        let decode = |t: u32| -> Vec<u8> { vocab[t as usize].to_vec() };

        let mut full_bytes = Vec::new();
        for &t in &tokens {
            full_bytes.extend_from_slice(&decode(t));
        }
        let full_doc = String::from_utf8(full_bytes).expect("valid UTF-8 doc");
        let hdr = "// === FILE: demo.rs ===\n";
        assert!(full_doc.starts_with(hdr));
        let file_text = &full_doc[hdr.len()..full_doc.len() - 1]; // strip header + extra trailing '\n'

        // Helper verifying exact reconstruction invariant!
        let verify = |b0: usize, b1: usize| -> MappedTokenSlice {
            let expected = &file_text[b0..b1];
            let m = map_byte_span_to_tokens(
                &tokens,
                hdr.len() + b0,
                hdr.len() + b1,
                expected,
                decode,
            )
            .expect("mapping must succeed");
            let mut recon = m.lead_text.clone();
            for &t in &tokens[m.t_start..m.t_end] {
                recon.push_str(std::str::from_utf8(&decode(t)).unwrap());
            }
            recon.push_str(&m.trail_text);
            assert_eq!(recon, expected, "exact byte reconstruction failed");
            m
        };

        // 1. Exact token-aligned slice (lines 1..=2: "fn alpha() {\n    let x = 1;\n")
        let s1 = "fn alpha() {\n    let x = 1;\n";
        let m1 = verify(0, s1.len());
        assert_eq!((m1.t_start, m1.t_end), (1, 3));
        assert!(m1.lead_text.is_empty());
        assert!(m1.trail_text.is_empty());

        // 2. Straddling '\n' on two adjacent tokens with zero wholly-contained inner tokens
        let start_beta = file_text.find("fn beta()").unwrap();
        let end_line5 = file_text.find("    let z = 3;").unwrap();
        let m2 = verify(start_beta, end_line5);
        assert_eq!(m2.lead_text, "fn beta() {\n    let y = 2;\n");
        assert_eq!((m2.t_start, m2.t_end), (0, 0));
        assert!(m2.trail_text.is_empty());

        // 2b. Straddling '\n' at BOTH start (tok 3) AND end (tok 6) with wholly-contained inner tokens [4..6)!
        let start_bolt = file_text.find("⚡").unwrap();
        let m2b = verify(start_beta, start_bolt);
        assert_eq!(m2b.lead_text, "fn beta() {\n");
        assert_eq!((m2b.t_start, m2b.t_end), (4, 6));
        assert_eq!(m2b.trail_text, "}\n");

        // 3. Straddling '\n' at start + wholly contained inner tokens (lines 4..=6)
        let end_line6 = file_text.find("}\n⚡").unwrap();
        let m3 = verify(start_beta, end_line6);
        assert_eq!(m3.lead_text, "fn beta() {\n");
        assert_eq!((m3.t_start, m3.t_end), (4, 6));
        assert!(m3.trail_text.is_empty());

        // 4. Multi-byte UTF-8 '⚡' split across straddling boundary token 6 + token 7!
        let m4 = verify(start_bolt, file_text.len());
        assert_eq!(m4.lead_text, "⚡ ok\n");
        assert_eq!((m4.t_start, m4.t_end), (0, 0));

        // 5. Span covering lines 1..=6 with straddling end at tok 6 ("}\n" before 0xE2)
        let end_brace = start_bolt;
        let m5 = verify(0, end_brace);
        assert_eq!((m5.t_start, m5.t_end), (1, 6));
        assert!(m5.lead_text.is_empty());
        assert_eq!(m5.trail_text, "}\n");

        // 6. Mismatched expected_slice MUST return None (safe fallback!)
        assert!(map_byte_span_to_tokens(
            &tokens,
            hdr.len(),
            hdr.len() + s1.len(),
            &"X".repeat(s1.len()),
            decode,
        )
        .is_none());

        // 7. Out-of-bounds span MUST return None!
        assert!(map_byte_span_to_tokens(&tokens, 500, 505, "12345", decode).is_none());
    }

    /// Construct a valid spec-compliant `IKV1` cartridge on disk purely on CPU (ZERO GPU!)
    /// for any of the 3 codecs (`KV_FMT_FP16`, `KV_FMT_WHT_KV4`, `KV_FMT_WHT_K3V2`).
    fn write_synthetic_ikv(
        path: &Path,
        kv_format: u32,
        tokens: &[u32],
        dc_mean_f32: &[f32],
        k_fp16: &[u16], // [IKV_N_FULL * NKV][n_tokens][HD]
        v_fp16: &[u16], // [IKV_N_FULL * NKV][n_tokens][HD]
    ) {
        let n_toks = tokens.len();
        let n_pages = n_toks.div_ceil(IKV_PAGE_TOKS);
        let pair_b = full_pair_bytes(kv_format);
        let page_b = full_page_stride_bytes(kv_format, IKV_N_FULL, NKV, IKV_PAGE_TOKS);
        let head_b = IKV_PAGE_TOKS * pair_b;
        let slot_b = NKV * head_b;
        let lut = h2f_lut();

        let source_name = "synthetic_test.rs";
        let hdr_bytes = align_up((FIXED_HEADER_BYTES + source_name.len()) as u64, IKV_ALIGN);
        let tokens_off = hdr_bytes;
        let tokens_len = (n_toks * 4) as u64;
        let dc_mean_off = align_up(tokens_off + tokens_len, IKV_ALIGN);
        let dc_mean_len = (IKV_N_FULL * NKV * HD * 2) as u64;
        let full_pages_off = align_up(dc_mean_off + dc_mean_len, IKV_ALIGN);
        let full_pages_len = (n_pages * page_b) as u64;
        let page_sketch_off = align_up(full_pages_off + full_pages_len, IKV_ALIGN);
        let page_sketch_len = (n_pages * IKV_N_FULL * NKV * IKV_PAGE_SKETCH_BYTES) as u64;
        let swa_tail_off = align_up(page_sketch_off + page_sketch_len, IKV_ALIGN);
        let swa_tail_len_bytes = 0u64;
        let cs_tail_off = align_up(swa_tail_off + swa_tail_len_bytes, IKV_ALIGN);
        let cs_tail_len = 0u64;

        let header = IkvHeader {
            magic: IKV_MAGIC,
            version: IKV_VERSION,
            flags: 0,
            kv_format,
            n_tokens: n_toks as u64,
            swa_tail_len: 0,
            n_full_slots: IKV_N_FULL as u32,
            n_swa_slots: IKV_N_SWA as u32,
            nkv: NKV as u32,
            hd: HD as u32,
            page_toks: IKV_PAGE_TOKS as u32,
            content_hash: 0xDEAD_BEEF_CAFE_0001,
            model_vocab: 200_000,
            source_name_len: source_name.len() as u32,
            tokens_off,
            tokens_len,
            dc_mean_off,
            dc_mean_len,
            full_pages_off,
            full_pages_len,
            page_sketch_off,
            page_sketch_len,
            swa_tail_off,
            swa_tail_len_bytes,
            cs_tail_off,
            cs_tail_len,
            source_name: source_name.to_string(),
        };

        let mut f = File::create(path).expect("create synthetic ikv");
        let mut pos = 0u64;

        let hdr_page = header.serialize_page();
        f.write_all(&hdr_page).unwrap();
        pos += hdr_page.len() as u64;

        for &t in tokens {
            f.write_all(&t.to_le_bytes()).unwrap();
        }
        pos += tokens_len;
        write_pad_to_4k(&mut f, &mut pos).unwrap();

        // Store quantized FP16 dc_mean and use exact quantized dc_mean during encode (matching packer!)
        let mut dc_q = vec![0.0f32; IKV_N_FULL * NKV * HD];
        for i in 0..dc_q.len() {
            let h = if kv_format == KV_FMT_FP16 {
                0u16
            } else {
                f32_to_f16(dc_mean_f32[i])
            };
            f.write_all(&h.to_le_bytes()).unwrap();
            dc_q[i] = lut[h as usize];
        }
        pos += dc_mean_len;
        write_pad_to_4k(&mut f, &mut pos).unwrap();

        let mut page_buf = vec![0u8; page_b];
        for p in 0..n_pages {
            page_buf.fill(0);
            let tok_p0 = p * IKV_PAGE_TOKS;
            let valid = (n_toks - tok_p0).min(IKV_PAGE_TOKS);
            for fi in 0..IKV_N_FULL {
                for g in 0..NKV {
                    let h_idx = fi * NKV + g;
                    let signs_k = rademacher_signs(false, fi, 0, g);
                    let signs_v = rademacher_signs(false, fi, 1, g);
                    let dc = &dc_q[h_idx * HD..(h_idx + 1) * HD];
                    let dst_head =
                        &mut page_buf[fi * slot_b + g * head_b..fi * slot_b + (g + 1) * head_b];
                    let mut xk = [0.0f32; HD];
                    let mut xv = [0.0f32; HD];
                    for t in 0..valid {
                        let tok_i = tok_p0 + t;
                        let base = (h_idx * n_toks + tok_i) * HD;
                        let kr = &k_fp16[base..base + HD];
                        let vr = &v_fp16[base..base + HD];
                        let p_off = t * pair_b;
                        if kv_format == KV_FMT_FP16 {
                            for c in 0..HD {
                                let kb = kr[c].to_le_bytes();
                                let vb = vr[c].to_le_bytes();
                                dst_head[p_off + c * 2] = kb[0];
                                dst_head[p_off + c * 2 + 1] = kb[1];
                                dst_head[p_off + 256 + c * 2] = vb[0];
                                dst_head[p_off + 256 + c * 2 + 1] = vb[1];
                            }
                        } else {
                            for c in 0..HD {
                                xk[c] = lut[kr[c] as usize] - dc[c];
                                xv[c] = lut[vr[c] as usize];
                            }
                            let yk = rotate_fwd(&xk, &signs_k);
                            let yv = rotate_fwd(&xv, &signs_v);
                            if kv_format == KV_FMT_WHT_KV4 {
                                pack_rot_lm4(&yk, &mut dst_head[p_off..p_off + 66]);
                                pack_rot_lm4(&yv, &mut dst_head[p_off + 66..p_off + 132]);
                            } else {
                                pack_rot_lm3(&yk, &mut dst_head[p_off..p_off + 50]);
                                pack_rot_lm2(&yv, &mut dst_head[p_off + 50..p_off + 84]);
                            }
                        }
                    }
                }
            }
            f.write_all(&page_buf).unwrap();
            pos += page_b as u64;
        }
        write_pad_to_4k(&mut f, &mut pos).unwrap();

        let zero_sk = vec![0u8; page_sketch_len as usize];
        f.write_all(&zero_sk).unwrap();
        pos += page_sketch_len;
        write_pad_to_4k(&mut f, &mut pos).unwrap();
        f.flush().unwrap();
    }

    #[test]
    fn test_ikv_subrange_full_kv_decode_fp16_kv4_k3v2() {
        let n_toks = 210usize; // 4 pages: 64 + 64 + 64 + 18 (tests full + partial last page!)
        let tokens: Vec<u32> = (0..n_toks).map(|i| 1000 + (i as u32) * 7).collect();
        let n_heads = IKV_N_FULL * NKV;

        // Deterministic non-trivial FP16 K/V + DC key mean patterns
        let mut dc_mean = vec![0.0f32; n_heads * HD];
        for h in 0..n_heads {
            for c in 0..HD {
                dc_mean[h * HD + c] = (((h * 31 + c * 17) % 100) as f32 - 50.0) * 0.025;
            }
        }
        let mut k_fp16 = vec![0u16; n_heads * n_toks * HD];
        let mut v_fp16 = vec![0u16; n_heads * n_toks * HD];
        for h in 0..n_heads {
            for t in 0..n_toks {
                for c in 0..HD {
                    let seed = ((h * 131 + t * 977 + c * 37) % 2001) as f32 - 1000.0;
                    let kv = dc_mean[h * HD + c] + seed * 0.002;
                    let vv = (((h * 53 + t * 419 + c * 13) % 1601) as f32 - 800.0) * 0.002;
                    let idx = (h * n_toks + t) * HD + c;
                    k_fp16[idx] = f32_to_f16(kv);
                    v_fp16[idx] = f32_to_f16(vv);
                }
            }
        }

        let mut tmp_guard = TempFileGuard::new();
        let pid = std::process::id();

        for &kv_fmt in &[KV_FMT_FP16, KV_FMT_WHT_KV4, KV_FMT_WHT_K3V2] {
            let p_str = tmp_guard.track(
                std::env::temp_dir()
                    .join(format!("inkling_subrange_test_{pid}_fmt{kv_fmt}.ikv"))
                    .to_string_lossy()
                    .to_string(),
            );
            write_synthetic_ikv(
                Path::new(&p_str),
                kv_fmt,
                &tokens,
                &dc_mean,
                &k_fp16,
                &v_fp16,
            );

            let cart = MountedIkv::open(&p_str).expect("open synthetic ikv");
            assert_eq!(cart.n_tokens(), n_toks);
            let page_b = cart.full_page_bytes() as u64;

            // Full-cartridge decode reference
            let (full_k, full_v, full_pages, full_bytes) =
                cart.decode_full_kv_range(0, n_toks).expect("full decode");
            assert_eq!(full_pages, 4);
            assert_eq!(full_bytes, 4 * page_b);
            if kv_fmt == KV_FMT_FP16 {
                assert_eq!(full_k, k_fp16, "FP16 K must roundtrip bit-for-bit");
                assert_eq!(full_v, v_fp16, "FP16 V must roundtrip bit-for-bit");
            }

            // Test non-page-aligned subranges spanning 1, 2, and 3 pages (including partial last page)
            let ranges = [
                (17usize, 53usize, 1usize),  // interior of page 0 only
                (63, 65, 2),                 // straddles page 0 -> page 1 boundary
                (50, 140, 3),                // pages 0, 1, 2 (page 3 NOT read!)
                (77, 203, 3),                // pages 1, 2, 3 (page 0 NOT read!)
                (128, 210, 2),               // exact EOF tail: pages 2, 3
                (195, 210, 1),               // partial last page 3 only
            ];

            for (ts, te, expected_pages) in ranges {
                let (sk, sv, pages_read, bytes_read) = cart
                    .decode_full_kv_range(ts, te)
                    .expect("subrange decode");
                assert_eq!(
                    pages_read, expected_pages,
                    "fmt={kv_fmt} range [{ts}..{te}) must read ONLY {expected_pages} pages"
                );
                assert_eq!(bytes_read, expected_pages as u64 * page_b);

                // Verify bit-for-bit equality against full-cartridge decode at EVERY (h, t, c)!
                let len = te - ts;
                for h in 0..n_heads {
                    for rt in 0..len {
                        let sub_off = (h * len + rt) * HD;
                        let full_off = (h * n_toks + (ts + rt)) * HD;
                        assert_eq!(
                            &sk[sub_off..sub_off + HD],
                            &full_k[full_off..full_off + HD],
                            "K mismatch fmt={kv_fmt} range=[{ts}..{te}) head={h} rel_t={rt}"
                        );
                        assert_eq!(
                            &sv[sub_off..sub_off + HD],
                            &full_v[full_off..full_off + HD],
                            "V mismatch fmt={kv_fmt} range=[{ts}..{te}) head={h} rel_t={rt}"
                        );
                    }
                }

                // Verify token subrange reader too
                let sub_toks = cart.read_tokens_range(ts, te).expect("read_tokens_range");
                assert_eq!(sub_toks, &tokens[ts..te]);
            }
        }
    }
}
