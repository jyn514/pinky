use std::collections::{HashSet, VecDeque};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use inkling::engine::Engine;
use inkling::tokenizer::Tokenizer;

use crate::ikv::{
    fnv1a_bytes, pack_tokens_to_ikv_preemptible, MountedIkv, PackOutcome, CANONICAL_SINK_PREFIX,
    KV_FMT_WHT_KV4,
};
use crate::pi_server::{metal_bytes, peak_rss_bytes};

const PACK_CHUNK_TOKENS: usize = 128;

pub struct Cache {
    directory: PathBuf,
    model_key: String,
    pending: VecDeque<(u64, Vec<u32>)>,
    scheduled: HashSet<u64>,
}

impl Cache {
    pub fn new(directory: PathBuf, model: &Path) -> Result<Self, String> {
        std::fs::create_dir_all(&directory).map_err(|error| {
            format!(
                "cannot create cartridge directory {}: {error}",
                directory.display()
            )
        })?;
        let metadata = model.metadata().map_err(|error| error.to_string())?;
        let model_key = format!(
            "{:x}-{:x}-{:x}-{:x}-{:x}",
            metadata.dev(),
            metadata.ino(),
            metadata.len(),
            metadata.mtime(),
            metadata.mtime_nsec()
        );
        Ok(Self {
            directory,
            model_key,
            pending: VecDeque::new(),
            scheduled: HashSet::new(),
        })
    }

    fn path(&self, hash: u64) -> PathBuf {
        self.directory
            .join(format!("{}-{hash:016x}.ikv", self.model_key))
    }

    pub fn find(
        &self,
        engine: &Engine,
        tk: &Tokenizer,
        body: &str,
        tokens: &[u32],
    ) -> Result<Option<MountedIkv>, String> {
        let hash = fnv1a_bytes(body.as_bytes());
        let path = self.path(hash);
        if !path.exists() {
            return Ok(None);
        }
        let cart = MountedIkv::open(path.to_str().ok_or("cache path must be UTF-8")?)?;
        cart.validate_for_engine(engine)?;
        if cart.header.content_hash != hash || cart.n_tokens() != tokens.len() {
            return Err("cartridge metadata mismatch".into());
        }
        let recorded = cart.read_all_tokens()?;
        if recorded != tokens {
            return Err("cartridge token mismatch".into());
        }
        let bytes: Vec<u8> = recorded
            .into_iter()
            .flat_map(|id| tk.decode_bytes(id))
            .collect();
        if bytes != body.as_bytes() {
            return Err("cartridge tool-result bytes mismatch".into());
        }
        Ok(Some(cart))
    }

    pub fn schedule(&mut self, body: &str, tokens: &[u32], limit: usize) {
        let hash = fnv1a_bytes(body.as_bytes());
        if tokens.len() <= limit
            && self.pending.len() < 64
            && !self.path(hash).exists()
            && self.scheduled.insert(hash)
        {
            self.pending.push_back((hash, tokens.to_vec()));
        }
    }

    pub fn has_work(&self) -> bool {
        !self.pending.is_empty()
    }

    pub fn pack_one(&mut self, eng: &Engine, tk: &Tokenizer, urgent: &AtomicBool, budget: usize) {
        let Some((hash, tokens)) = self.pending.pop_front() else {
            return;
        };
        let count = tokens.len() + tk.encode(CANONICAL_SINK_PREFIX, true).len();
        let scratch = eng.dense_prefill_growth_bytes(count, count.min(PACK_CHUNK_TOKENS));
        if count > eng.max_ctx || metal_bytes(eng).saturating_add(scratch) > budget {
            self.scheduled.remove(&hash);
            eprintln!("pi pack outcome=memory tokens={}", tokens.len());
            return;
        }
        let path = self.path(hash);
        let started = Instant::now();
        let mut peak_metal = metal_bytes(eng);
        let result = path
            .to_str()
            .ok_or_else(|| "cache path must be UTF-8".into())
            .and_then(|path| {
                pack_tokens_to_ikv_preemptible(
                    eng,
                    tk,
                    &tokens,
                    "Pi read result",
                    hash,
                    path,
                    KV_FMT_WHT_KV4,
                    true,
                    PACK_CHUNK_TOKENS,
                    urgent,
                    |_, _| peak_metal = peak_metal.max(metal_bytes(eng)),
                )
            });
        eng.release_batch();
        eng.shrink_kv();
        if matches!(result, Ok(PackOutcome::Preempted)) {
            self.pending.push_front((hash, tokens));
            return;
        }
        self.scheduled.remove(&hash);
        let outcome = match result {
            Ok(_) => "done",
            Err(_) => "error",
        };
        eprintln!(
            "pi pack outcome={outcome} tokens={} pack_ms={} metal_bytes={} peak_metal_bytes={peak_metal} peak_rss_bytes={}",
            tokens.len(),
            started.elapsed().as_millis(),
            metal_bytes(eng),
            peak_rss_bytes()
        );
    }
}
