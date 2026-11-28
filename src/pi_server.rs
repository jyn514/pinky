use std::collections::{HashMap, VecDeque};
use std::convert::Infallible;
use std::io::Read;
use std::net::{Ipv4Addr, SocketAddrV4};
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::task::{Context, Poll};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::extract::{DefaultBodyLimit, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::{routing::post, Json, Router};
use inkling::engine::Engine;
use inkling::kv256k::{DuoHeadConfig, Kv256kConfig, Kv256kPool, Kv256kSession};
use inkling::sampler::Sampler;
use inkling::tokenizer::Tokenizer;
use objc2_metal::MTLDevice;
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;
use tokio_stream::Stream;

use crate::ikv::stitch_ikv_into_kv256k;
use crate::pi_cache::Cache;
use crate::pi_output::Output;
use crate::pi_protocol::{Effort, Prompt, Request, MODEL_ID};

pub const USAGE: &str = "usage: pinky serve-pi --model GGUF [--port 8910] [--context-limit 8192] [--retained-sessions 2] [--memory-budget-mib 24576] [--pool-budget-mib 2048] [--reasoning-effort low] [--cache-dir PATH] [--no-ikv]";

const SAMPLE_TOP_K: usize = 64;
const RETRIEVAL_TOP_K_PAGES: usize = 128;
const CLIENT_DISCONNECTED: &str = "client disconnected";

struct Options {
    model: String,
    port: u16,
    context: usize,
    retained: usize,
    pool_budget: usize,
    memory_budget: usize,
    effort: Effort,
    cache: Option<PathBuf>,
}

impl Options {
    fn parse(mut args: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut options = Self {
            model: String::new(),
            port: 8910,
            context: 8192,
            retained: 2,
            pool_budget: 2048,
            memory_budget: 24576,
            effort: Effort::Low,
            cache: Some(PathBuf::from(".pi-ikv")),
        };
        let mut cache_enabled = true;
        while let Some(flag) = args.next() {
            if flag == "--no-ikv" {
                cache_enabled = false;
                continue;
            }
            let value = args
                .next()
                .ok_or_else(|| format!("missing value for {flag}"))?;
            let bad_value = || format!("invalid value for {flag}: {value}");
            match flag.as_str() {
                "--model" | "-m" => options.model = value,
                "--port" => options.port = value.parse().map_err(|_| bad_value())?,
                "--context-limit" => options.context = value.parse().map_err(|_| bad_value())?,
                "--retained-sessions" => {
                    options.retained = value.parse().map_err(|_| bad_value())?
                }
                "--pool-budget-mib" => {
                    options.pool_budget = value.parse().map_err(|_| bad_value())?;
                }
                "--memory-budget-mib" => {
                    options.memory_budget = value.parse().map_err(|_| bad_value())?;
                }
                "--reasoning-effort" => {
                    options.effort =
                        serde_json::from_value(json!(value)).map_err(|_| bad_value())?;
                }
                "--cache-dir" => options.cache = Some(PathBuf::from(value)),
                _ => return Err(format!("unknown option {flag}")),
            }
        }
        if options.model.is_empty() {
            return Err("--model GGUF is required".into());
        }
        if !(128..=262144).contains(&options.context)
            || !(1..=16).contains(&options.retained)
            || options.context % 64 != 0
            || options.pool_budget.checked_mul(1 << 20).is_none()
            || options.memory_budget.checked_mul(1 << 20).is_none()
        {
            return Err("invalid context, retained-session count, or memory budget".into());
        }
        if !cache_enabled {
            options.cache = None;
        }
        Ok(options)
    }
}

type Events = mpsc::UnboundedSender<Result<Event, Infallible>>;

pub fn metal_bytes(engine: &Engine) -> usize {
    engine.gpu.dev.currentAllocatedSize().max(engine.g.file_len)
}

pub fn peak_rss_bytes() -> i64 {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) } == 0 {
        unsafe { usage.assume_init() }.ru_maxrss
    } else {
        0
    }
}

struct Job {
    turn: u64,
    completion_id: String,
    created: u64,
    affinity: Option<String>,
    prompt: Prompt,
    events: Events,
    queued: Instant,
}

#[derive(Default)]
struct Queue {
    jobs: Mutex<VecDeque<Job>>,
    ready: Condvar,
    urgent: AtomicBool,
}

impl Queue {
    fn push(&self, job: Job) {
        let mut jobs = self.jobs.lock().unwrap();
        jobs.push_back(job);
        self.urgent.store(true, Ordering::Release);
        self.ready.notify_one();
    }

    fn remove(&self, turn: u64) {
        let mut jobs = self.jobs.lock().unwrap();
        jobs.retain(|job| job.turn != turn);
        self.urgent.store(!jobs.is_empty(), Ordering::Release);
    }

    fn pop(&self, packing_ready: bool) -> Option<Job> {
        let mut jobs = self.jobs.lock().unwrap();
        loop {
            while let Some(job) = jobs.pop_front() {
                if !job.events.is_closed() {
                    return Some(job);
                }
            }
            self.urgent.store(false, Ordering::Release);
            if packing_ready {
                return None;
            }
            jobs = self.ready.wait(jobs).unwrap();
        }
    }
}

struct Http {
    tokenizer: Arc<Tokenizer>,
    queue: Arc<Queue>,
    next_turn: AtomicU64,
    instance: String,
    context: usize,
    max_pool_tokens: usize,
    effort: Effort,
}

struct ResponseEvents {
    queue: Arc<Queue>,
    turn: u64,
    stream: UnboundedReceiverStream<Result<Event, Infallible>>,
}

impl Stream for ResponseEvents {
    type Item = Result<Event, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Pin::new(&mut self.stream).poll_next(cx)
    }
}

impl Drop for ResponseEvents {
    fn drop(&mut self) {
        self.stream.close();
        self.queue.remove(self.turn);
    }
}

fn bad_request(message: impl ToString) -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(json!({"error": {"type": "invalid_request_error", "message": message.to_string()}})),
    )
        .into_response()
}

async fn completions(
    State(server): State<Arc<Http>>,
    headers: HeaderMap,
    request: Result<Json<Request>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Json(request) = match request {
        Ok(request) => request,
        Err(error) => return bad_request(error.body_text()),
    };
    let affinity = match headers.get("x-session-affinity") {
        None => None,
        Some(value) => match value.to_str() {
            Ok(value) if !value.is_empty() && value.len() <= 256 => Some(value.to_owned()),
            _ => return bad_request("invalid x-session-affinity header"),
        },
    };
    let prompt = match request.render(&server.tokenizer, server.context, server.effort) {
        Ok(prompt) => prompt,
        Err(error) => return bad_request(error),
    };
    if prompt.tokens.len() + prompt.max_new > server.max_pool_tokens {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error": {"type": "resource_error", "message": "request cannot fit in the configured KV pool"}})),
        ).into_response();
    }
    let (events, receiver) = mpsc::unbounded_channel();
    let turn = server.next_turn.fetch_add(1, Ordering::Relaxed);
    server.queue.push(Job {
        turn,
        completion_id: format!("{}-{turn}", server.instance),
        created: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs(),
        affinity,
        prompt,
        events,
        queued: Instant::now(),
    });
    Sse::new(ResponseEvents {
        queue: Arc::clone(&server.queue),
        turn,
        stream: UnboundedReceiverStream::new(receiver),
    })
    .into_response()
}

impl Job {
    fn send(&self, event: Event) -> Result<(), String> {
        self.events
            .send(Ok(event))
            .map_err(|_| CLIENT_DISCONNECTED.into())
    }

    fn json(&self, body: Value) -> Result<(), String> {
        self.send(Event::default().data(body.to_string()))
    }

    fn chunk(&self, delta: Value, finish_reason: Option<&str>) -> Result<(), String> {
        self.json(json!({
            "id": self.completion_id, "object": "chat.completion.chunk",
            "created": self.created, "model": MODEL_ID,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]
        }))
    }

    fn finish(&self, reason: &str, generated: usize) -> Result<(), String> {
        self.chunk(json!({}), Some(reason))?;
        if self.prompt.include_usage {
            let prompt = self.prompt.tokens.len();
            self.json(json!({
                "id": self.completion_id, "object": "chat.completion.chunk",
                "created": self.created, "model": MODEL_ID, "choices": [],
                "usage": {"prompt_tokens": prompt, "completion_tokens": generated, "total_tokens": prompt + generated},
            }))?;
        }
        self.send(Event::default().data("[DONE]"))
    }

    fn check_connected(&self) -> Result<(), String> {
        if self.events.is_closed() {
            Err(CLIENT_DISCONNECTED.into())
        } else {
            Ok(())
        }
    }
}

struct Retained {
    session: Kv256kSession,
    committed: Vec<u32>,
    pending: Option<u32>,
    last_turn: u64,
}

impl Retained {
    fn matches(&self, request: &[u32]) -> bool {
        request.starts_with(&self.committed)
            && self
                .pending
                .is_none_or(|pending| request.get(self.committed.len()) == Some(&pending))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edited_pending_token_replays_the_session() {
        let state = Retained {
            session: Kv256kSession::new(0),
            committed: vec![4, 8, 15],
            pending: Some(16),
            last_turn: 1,
        };
        assert!(state.matches(&[4, 8, 15, 16, 23]));
        assert!(!state.matches(&[4, 8, 15, 42, 23]));
        assert!(!state.matches(&[4, 8, 15]));
        assert!(!state.matches(&[4, 42, 15, 16, 23]));
    }
}

fn consume(
    pool: &mut Kv256kPool<'_>,
    session: &mut Kv256kSession,
    token: u32,
    sampler: &mut Sampler,
) -> Result<u32, String> {
    if sampler.greedy() {
        pool.step_one(session, token, true)
    } else {
        session.next_tok = token;
        pool.step_single_logits(session)
            .map(|logits| sampler.sample(&logits))
    }
}

fn raw_prefill(
    pool: &mut Kv256kPool<'_>,
    session: &mut Kv256kSession,
    job: &Job,
    tokens: &[u32],
) -> Result<(), String> {
    for chunk in tokens.chunks(pool.cfg.chunk_cap) {
        job.check_connected()?;
        if session.pos + chunk.len() + 2 >= pool.cfg.max_ctx {
            for &token in chunk {
                pool.step_one(session, token, false)?;
            }
        } else {
            pool.prefill_append_chunked(session, chunk, pool.cfg.chunk_cap)?;
        }
    }
    Ok(())
}

fn prefill(
    engine: &Engine,
    pool: &mut Kv256kPool<'_>,
    tk: &Tokenizer,
    session: &mut Kv256kSession,
    job: &Job,
    reused: &mut usize,
    cache: Option<&Cache>,
    budget: usize,
) -> Result<usize, String> {
    let request = &job.prompt.tokens;
    let end = request.len() - 1;
    let mut position = *reused;
    let mut mounted = 0;
    if let Some(cache) = cache {
        for read in job
            .prompt
            .reads
            .iter()
            .filter(|r| r.tokens.start >= *reused)
        {
            job.check_connected()?;
            if read.tokens.end + 64 >= pool.cfg.max_ctx {
                eprintln!("pi turn={} ikv_miss=position", job.turn);
                continue;
            }
            let scratch = engine.dense_prefill_growth_bytes(read.tokens.len().max(1024), 0);
            if metal_bytes(engine).saturating_add(scratch) > budget {
                eprintln!("pi turn={} ikv_miss=memory", job.turn);
                continue;
            }
            let cart = match cache.find(engine, tk, &read.body, &request[read.tokens.clone()]) {
                Ok(Some(cart)) => cart,
                Ok(None) => {
                    eprintln!("pi turn={} ikv_miss=cold", job.turn);
                    continue;
                }
                Err(_) => {
                    eprintln!("pi turn={} ikv_miss=invalid", job.turn);
                    continue;
                }
            };
            raw_prefill(pool, session, job, &request[position..read.tokens.start])?;
            match stitch_ikv_into_kv256k(engine, pool, session, &cart) {
                Ok(_) => {
                    position = read.tokens.end;
                    mounted += read.tokens.len();
                }
                Err(_) => {
                    // A failed append can have allocated pages or modified CS.
                    // Drop the affected state and rebuild from the full request.
                    eprintln!("pi turn={} ikv_miss=mount", job.turn);
                    engine.shrink_kv();
                    pool.reset_session(session);
                    *reused = 0;
                    position = 0;
                    mounted = 0;
                    break;
                }
            }
        }
    }
    raw_prefill(pool, session, job, &request[position..end])?;
    Ok(mounted)
}

fn run_turn(
    engine: &Engine,
    pool: &mut Kv256kPool<'_>,
    tk: &Tokenizer,
    state: &mut Retained,
    job: &Job,
    cache: Option<&Cache>,
    budget: usize,
) -> Result<(&'static str, usize, usize, usize), String> {
    let request = &job.prompt.tokens;
    let mut reused = state.committed.len();
    if !state.matches(request) || reused == request.len() {
        pool.reset_session(&mut state.session);
        state.committed.clear();
        reused = 0;
    }
    // Pending tokens have not entered the pool. They are checked against Pi's
    // replay above, then consumed with the remaining prompt tokens below.
    state.pending = None;
    let original_reuse = reused;
    let mounted = prefill(
        engine,
        pool,
        tk,
        &mut state.session,
        job,
        &mut reused,
        cache,
        budget,
    )?;
    if reused != original_reuse {
        state.committed.clear();
    }
    job.check_connected()?;
    let mut sampler = Sampler::new(
        job.prompt.temperature,
        SAMPLE_TOP_K,
        job.prompt.top_p,
        engine.softcap,
        job.turn,
    );
    let mut next = consume(
        pool,
        &mut state.session,
        *request.last().unwrap(),
        &mut sampler,
    )?;
    state.committed.extend_from_slice(&request[reused..]);
    job.chunk(json!({"role": "assistant"}), None)?;
    let mut output = Output::default();
    let mut generated = 1;
    while next != tk.eos {
        job.check_connected()?;
        if let Some(delta) = output.push(tk, next)? {
            job.chunk(delta, None)?;
        }
        if generated == job.prompt.max_new {
            break;
        }
        let token = next;
        next = consume(pool, &mut state.session, token, &mut sampler)?;
        state.committed.push(token);
        generated += 1;
    }
    let (reason, tool_delta) =
        output.finish(&job.prompt.tools, &job.completion_id, next != tk.eos)?;
    if let Some(delta) = tool_delta {
        job.chunk(delta, None)?;
    }
    state.pending = Some(next);
    job.finish(reason, generated)?;
    Ok((reason, reused, mounted, generated))
}

fn run_worker(
    engine: &Engine,
    mut pool: Kv256kPool<'_>,
    tk: &Tokenizer,
    queue: &Queue,
    options: &Options,
    mut cache: Option<Cache>,
) -> ! {
    let mut retained = HashMap::<String, Retained>::new();
    let budget = options.memory_budget << 20;
    loop {
        let Some(job) = queue.pop(cache.as_ref().is_some_and(Cache::has_work)) else {
            cache
                .as_mut()
                .unwrap()
                .pack_one(engine, tk, &queue.urgent, budget);
            continue;
        };
        let queue_ms = job.queued.elapsed().as_millis();
        let started = Instant::now();
        let saved = job.affinity.as_ref().and_then(|key| retained.remove(key));
        let recoverable = saved.as_ref().is_some_and(|state| {
            state.matches(&job.prompt.tokens) && state.committed.len() < job.prompt.tokens.len()
        });
        let required_pages =
            (job.prompt.tokens.len() + job.prompt.max_new).div_ceil(pool.cfg.page_toks);
        let page_budget = pool.cfg.hot_full_pages.min(pool.cfg.sum_pool_pages);
        while retained.len() >= options.retained
            || required_pages
                + retained
                    .values()
                    .map(|s| s.session.pos.div_ceil(pool.cfg.page_toks))
                    .sum::<usize>()
                > page_budget
        {
            let oldest = retained
                .iter()
                .min_by_key(|(_, s)| s.last_turn)
                .unwrap()
                .0
                .clone();
            let mut evicted = retained.remove(&oldest).unwrap();
            pool.reset_session(&mut evicted.session);
            eprintln!("pi turn={} eviction=capacity", job.turn);
        }
        let mut state = saved.unwrap_or_else(|| Retained {
            session: Kv256kSession::new(0),
            committed: Vec::new(),
            pending: None,
            last_turn: job.turn,
        });
        let recovery = if recoverable {
            match pool.checkpoint_session(&state.session) {
                Ok(checkpoint) => Some((checkpoint, state.committed.clone(), state.pending, state.last_turn)),
                Err(error) => {
                    eprintln!("pi turn={} checkpoint_failed={error}", job.turn);
                    None
                }
            }
        } else {
            None
        };
        let result = run_turn(
            engine,
            &mut pool,
            tk,
            &mut state,
            &job,
            cache.as_ref(),
            budget,
        );
        let keep = match result {
            Ok((reason, reused, mounted, generated)) => {
                eprintln!("pi turn={} outcome={reason} queue_ms={queue_ms} elapsed_ms={} prefill_tokens={} exact_prefix_tokens={reused} ikv_tokens={mounted} completion_tokens={generated} metal_bytes={} peak_rss_bytes={}",
                    job.turn, started.elapsed().as_millis(), job.prompt.tokens.len() - reused - mounted,
                    metal_bytes(engine), peak_rss_bytes());
                if let Some(cache) = &mut cache {
                    for read in &job.prompt.reads {
                        cache.schedule(
                            &read.body,
                            &job.prompt.tokens[read.tokens.clone()],
                            engine.max_ctx.saturating_sub(64),
                        );
                    }
                }
                job.affinity.is_some()
            }
            Err(error) => {
                eprintln!(
                    "pi turn={} outcome=error queue_ms={queue_ms} error={error}",
                    job.turn
                );
                let _ = job.json(json!({"error": {"type": "server_error", "message": error}}));
                let _ = job.send(Event::default().data("[DONE]"));
                if error == CLIENT_DISCONNECTED {
                    if let Some((checkpoint, committed, pending, last_turn)) = recovery {
                        match pool.rollback_session(&mut state.session, checkpoint) {
                            Ok(()) => {
                                state.committed = committed;
                                state.pending = pending;
                                state.last_turn = last_turn;
                                eprintln!("pi turn={} cache_restored=interrupted", job.turn);
                                true
                            }
                            Err(reason) => {
                                eprintln!("pi turn={} cache_restore_failed={reason}", job.turn);
                                false
                            }
                        }
                    } else {
                        false
                    }
                } else {
                    false
                }
            }
        };
        if keep {
            state.last_turn = job.turn;
            retained.insert(job.affinity.unwrap(), state);
        } else {
            pool.reset_session(&mut state.session);
        }
    }
}

pub fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(2).peekable();
    if matches!(args.peek().map(String::as_str), Some("-h" | "--help")) {
        println!("{USAGE}");
        return Ok(());
    }
    let options = Options::parse(args)?;
    let mut model_file = std::fs::File::open(&options.model)
        .map_err(|error| format!("cannot open GGUF {}: {error}", options.model))?;
    let mut header = [0; 24];
    model_file
        .read_exact(&mut header)
        .map_err(|error| format!("cannot read GGUF header {}: {error}", options.model))?;
    if &header[..4] != b"GGUF" {
        return Err(format!("invalid GGUF signature in {}", options.model));
    }
    let model_bytes = model_file
        .metadata()
        .map_err(|error| error.to_string())?
        .len();
    if model_bytes >= (options.memory_budget as u64) << 20 {
        return Err(format!(
            "GGUF {} exceeds the configured memory budget",
            options.model
        ));
    }
    let cache = options
        .cache
        .clone()
        .map(|directory| Cache::new(directory, options.model.as_ref()))
        .transpose()?;
    let listener =
        std::net::TcpListener::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, options.port))
            .map_err(|error| format!("cannot bind loopback port {}: {error}", options.port))?;
    listener
        .set_nonblocking(true)
        .map_err(|error| error.to_string())?;
    let (startup, ready) = std::sync::mpsc::sync_channel(0);
    let queue = Arc::new(Queue::default());
    let worker_queue = Arc::clone(&queue);
    let context = options.context;
    let effort = options.effort;
    std::thread::Builder::new()
        .name("pi-inference".into())
        .spawn(move || {
            let engine = Engine::load_with(&options.model, options.context, false);
            let tokenizer = Arc::new(Tokenizer::load(&engine.g));
            let pool_budget = (options.pool_budget << 20)
                .min((options.memory_budget << 20).saturating_sub(metal_bytes(&engine)));
            let pages = (options.context.div_ceil(64) + 2) * options.retained;
            let pool = if engine.hgemm {
                Kv256kPool::try_new(
                    &engine,
                    Kv256kConfig {
                        max_active_batch: options.retained,
                        max_ctx: options.context,
                        page_toks: 64,
                        kv_bits: 4,
                        top_k_pages: RETRIEVAL_TOP_K_PAGES,
                        use_centroids: true,
                        use_wht2_sketch: true,
                        use_tiered_swa: true,
                        swa_inner_fp16: false,
                        use_dc_mean: false,
                        duo: DuoHeadConfig::all_retrieval(),
                        max_mem_bytes: pool_budget,
                        sum_pool_pages: pages,
                        hot_full_pages: pages,
                        chunk_cap: 256,
                    },
                )
            } else {
                Err("model requires a supported sparse tensor layout".into())
            };
            match pool {
                Ok(pool) => {
                    let max_pool_tokens =
                        pool.cfg.hot_full_pages.min(pool.cfg.sum_pool_pages) * pool.cfg.page_toks;
                    if startup
                        .send(Ok((Arc::clone(&tokenizer), max_pool_tokens)))
                        .is_ok()
                    {
                        run_worker(&engine, pool, &tokenizer, &worker_queue, &options, cache);
                    }
                }
                Err(error) => {
                    let _ = startup.send(Err(error));
                }
            }
        })
        .map_err(|error| error.to_string())?;
    let (tokenizer, max_pool_tokens) = ready
        .recv()
        .map_err(|_| "inference worker exited during startup")??;
    let http = Arc::new(Http {
        tokenizer,
        queue,
        next_turn: AtomicU64::new(1),
        instance: format!(
            "chatcmpl-inkling-{:x}-{:x}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ),
        context,
        max_pool_tokens,
        effort,
    });
    let address = listener.local_addr().map_err(|error| error.to_string())?;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_io()
        .build()
        .map_err(|error| error.to_string())?;
    runtime.block_on(async {
        let listener =
            tokio::net::TcpListener::from_std(listener).map_err(|error| error.to_string())?;
        let app = Router::new()
            .route("/v1/chat/completions", post(completions))
            .layer(DefaultBodyLimit::max(16 << 20))
            .with_state(http);
        eprintln!("pi listening at http://{address}/v1");
        axum::serve(listener, app)
            .await
            .map_err(|error| error.to_string())
    })
}
