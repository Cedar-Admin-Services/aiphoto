//! Prompt+ with an engine that cannot write text (upstream stable-diffusion.cpp has no text
//! endpoint, only Kokon's engine has `POST /sdcpp/v1/text_gen`). Kokon then starts llama.cpp's
//! `llama-server` on 127.0.0.1 when Prompt+ first needs it, with a Qwen3-VL model already on disk
//! (the text encoders of Qwen-Image 2.1 and of the Krea 2 add-ons, with their vision files so it
//! sees the images of an edit), and sends it the same requests ([`TextGenRequest`]) through its
//! OpenAI-style chat endpoint. It stops after a few idle minutes, and right after each use when it
//! runs on the GPU, so the image model gets its memory back.
//!
//! llama.cpp lives in `<sdcpp_dir>/llama/` with its own ggml libraries; the CUDA runtime is the
//! engine's, in `<sdcpp_dir>` (looked up after its own folder).

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::Serialize;
use tokio::sync::Mutex;

use crate::config::AppConfig;
use crate::error::{AppError, AppResult, ErrorCode};
use crate::sdcpp::{SseParser, TextGenDone, TextGenRequest, TextUsage};

/// A language model on disk that can write Prompt+'s prompts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct WriterModel {
    pub id: &'static str,
    pub label: &'static str,
    /// Under the sdcpp folder.
    pub model: &'static str,
    pub vision: &'static str,
}

/// Best first: the 8B writes better prompts, the 4B about twice as fast.
pub const MODELS: &[WriterModel] = &[
    WriterModel { id: "qwen3-vl-8b", label: "Qwen3-VL 8B", model: "models/qwen21/Qwen3VL-8B-Instruct-Q4_K_M.gguf", vision: "models/qwen21/mmproj-Qwen3VL-8B-Instruct-F16.gguf" },
    WriterModel { id: "qwen3-vl-4b", label: "Qwen3-VL 4B", model: "models/krea2/Qwen3VL-4B-Instruct-Q4_K_M.gguf", vision: "models/krea2/mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf" },
];

/// Where Kokon keeps llama.cpp.
pub fn dir(sdcpp_dir: &Path) -> PathBuf {
    sdcpp_dir.join("llama")
}

fn binary(sdcpp_dir: &Path) -> PathBuf {
    dir(sdcpp_dir).join(if cfg!(windows) { "llama-server.exe" } else { "llama-server" })
}

/// The models on disk Prompt+ can use here (none without llama.cpp).
pub fn installed(sdcpp_dir: &Path) -> Vec<WriterModel> {
    if !binary(sdcpp_dir).is_file() {
        return Vec::new();
    }
    MODELS.iter().copied().filter(|m| sdcpp_dir.join(m.model).is_file() && sdcpp_dir.join(m.vision).is_file()).collect()
}

/// How to start llama.cpp for the settings in `cfg`: None when Prompt+ is off here (no llama.cpp,
/// no model, or "off" chosen).
#[derive(Debug, Clone, PartialEq)]
pub struct Launch {
    pub binary: PathBuf,
    pub model: PathBuf,
    pub vision: PathBuf,
    pub gpu: bool,
    pub lib_dirs: Vec<PathBuf>,
}

pub fn launch(cfg: &AppConfig) -> Option<Launch> {
    let choice = cfg.prompt_writer.trim();
    if choice == OFF {
        return None;
    }
    let models = installed(&cfg.sdcpp_dir);
    let m = models.iter().find(|m| m.id == choice).or(models.first())?;
    Some(Launch {
        binary: binary(&cfg.sdcpp_dir),
        model: cfg.sdcpp_dir.join(m.model),
        vision: cfg.sdcpp_dir.join(m.vision),
        gpu: cfg.prompt_writer_gpu,
        lib_dirs: vec![dir(&cfg.sdcpp_dir), cfg.sdcpp_dir.clone()],
    })
}

/// `prompt_writer` value that turns it off.
pub const OFF: &str = "off";

/// Stopped after this long unused (on the CPU; on the GPU right after each use, as it loads in
/// about 1.3 s once the file is in the disk cache).
const IDLE_STOP: Duration = Duration::from_secs(300);
/// Loading the model (from disk the first time: about 5 GB for the 8B).
const START_TIMEOUT: Duration = Duration::from_secs(180);
/// Context: a long system prompt (20 000 characters, about 5 000 tokens), an image and the answer.
/// Fixed, so llama.cpp's fitting gives the GPU's free memory to the model's layers.
const CONTEXT: u32 = 8192;

struct Running {
    child: tokio::process::Child,
    port: u16,
    launch: Launch,
    last_used: Instant,
}

/// The llama.cpp server Kokon runs for Prompt+ (at most one).
#[derive(Default)]
pub struct Writer {
    running: Mutex<Option<Running>>,
}

impl Writer {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Writes the answer to `req` with llama.cpp, streaming it to `on_delta`, like
    /// `SdcppClient::text_gen` does with Kokon's engine.
    pub async fn text_gen(self: &Arc<Self>, launch: &Launch, req: &TextGenRequest, idle: Duration, mut on_delta: impl FnMut(&str), cancelled: impl Fn() -> bool) -> AppResult<TextGenDone> {
        use futures_util::StreamExt;
        let failed = |detail: String| AppError::new(ErrorCode::GenerationFailed, "The prompt enhancer failed.").detail(detail);
        let cancel_err = || AppError::new(ErrorCode::Cancelled, "Cancelled.");
        let mut guard = self.running.lock().await;
        let port = self.ensure(&mut guard, launch, &cancelled).await?;
        let http = reqwest::Client::builder().no_proxy().connect_timeout(Duration::from_secs(3)).build().map_err(AppError::internal)?;
        let started = Instant::now();
        let r = http
            .post(format!("http://127.0.0.1:{port}/v1/chat/completions"))
            .json(&chat_body(req))
            .send()
            .await
            .map_err(|e| failed(format!("llama.cpp: {e}")))?;
        if !r.status().is_success() {
            let status = r.status().as_u16();
            let text = r.text().await.unwrap_or_default();
            return Err(failed(format!("llama.cpp HTTP {status}: {text}")));
        }
        let mut stream = r.bytes_stream();
        let mut parser = SseParser::default();
        let (mut text, mut finish, mut usage) = (String::new(), String::new(), TextUsage::default());
        let mut last_chunk = Instant::now();
        let result = 'read: loop {
            let chunk = tokio::select! {
                c = stream.next() => c,
                _ = tokio::time::sleep(Duration::from_millis(200)) => {
                    if cancelled() {
                        break 'read Err(cancel_err());
                    }
                    if last_chunk.elapsed() > idle {
                        break 'read Err(failed(format!("no answer for {} s", idle.as_secs())));
                    }
                    continue;
                }
            };
            let bytes = match chunk {
                Some(Ok(b)) => b,
                Some(Err(e)) => break Err(failed(format!("connection broke: {e}"))),
                None => break Err(failed("the stream ended without an answer".into())),
            };
            last_chunk = Instant::now();
            for (_, data) in parser.push(&bytes) {
                if data.trim() == "[DONE]" {
                    break 'read Ok(());
                }
                let Ok(v) = serde_json::from_str::<serde_json::Value>(&data) else { continue };
                if let Some(e) = v.get("error") {
                    break 'read Err(failed(e["message"].as_str().map_or_else(|| e.to_string(), str::to_owned)));
                }
                let choice = &v["choices"][0];
                if let Some(t) = choice["delta"]["content"].as_str().filter(|t| !t.is_empty()) {
                    text.push_str(t);
                    on_delta(t);
                }
                if let Some(f) = choice["finish_reason"].as_str() {
                    finish = f.to_string();
                }
                if let Some(u) = v.get("usage").filter(|u| u.is_object()) {
                    usage = TextUsage { prompt_tokens: u["prompt_tokens"].as_u64().unwrap_or(0) as u32, completion_tokens: u["completion_tokens"].as_u64().unwrap_or(0) as u32 };
                }
            }
            if cancelled() {
                break Err(cancel_err());
            }
        };
        let stopped = result.is_err();
        if let Some(r) = guard.as_mut() {
            r.last_used = Instant::now();
        }
        // On the GPU it gives the image model its memory back now; a cancel may leave it writing.
        if launch.gpu || stopped {
            stop(&mut guard).await;
        } else {
            self.stop_when_idle();
        }
        result?;
        tracing::info!("prompt writer: {} + {} tokens in {:.1} s", usage.prompt_tokens, usage.completion_tokens, started.elapsed().as_secs_f32());
        Ok(TextGenDone { text, finish_reason: if finish.is_empty() { "stop".into() } else { finish }, seed: req.sampling.seed, usage, timings: serde_json::Value::Null })
    }

    /// The port of a running server for `launch`, started (and loaded) when needed.
    async fn ensure(&self, slot: &mut Option<Running>, launch: &Launch, cancelled: &impl Fn() -> bool) -> AppResult<u16> {
        if let Some(r) = slot.as_mut() {
            if r.launch == *launch && matches!(r.child.try_wait(), Ok(None)) {
                return Ok(r.port);
            }
            stop(slot).await;
        }
        let failed = |detail: String| AppError::new(ErrorCode::GenerationFailed, "The prompt writer (llama.cpp) could not start.").detail(detail);
        let port = std::net::TcpListener::bind("127.0.0.1:0").and_then(|l| l.local_addr()).map(|a| a.port()).map_err(|e| failed(e.to_string()))?;
        let mut cmd = tokio::process::Command::new(&launch.binary);
        cmd.args(args(launch, port)).kill_on_drop(true).stdin(std::process::Stdio::null()).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null());
        let var = if cfg!(windows) { "PATH" } else { "LD_LIBRARY_PATH" };
        let mut paths = launch.lib_dirs.clone();
        paths.extend(std::env::var_os(var).map(|v| std::env::split_paths(&v).collect::<Vec<_>>()).unwrap_or_default());
        if let Ok(joined) = std::env::join_paths(paths) {
            cmd.env(var, joined);
        }
        let mut child = cmd.spawn().map_err(|e| failed(format!("{}: {e}", launch.binary.display())))?;
        let http = reqwest::Client::builder().no_proxy().timeout(Duration::from_secs(2)).build().map_err(AppError::internal)?;
        let started = Instant::now();
        loop {
            if let Ok(Some(status)) = child.try_wait() {
                return Err(failed(format!("it stopped ({status}) while loading {}", launch.model.display())));
            }
            if cancelled() {
                let _ = child.kill().await;
                return Err(AppError::new(ErrorCode::Cancelled, "Cancelled."));
            }
            if started.elapsed() > START_TIMEOUT {
                let _ = child.kill().await;
                return Err(failed(format!("not ready after {} s", START_TIMEOUT.as_secs())));
            }
            if http.get(format!("http://127.0.0.1:{port}/health")).send().await.is_ok_and(|r| r.status().is_success()) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
        tracing::info!("prompt writer ready in {:.1} s ({}, {})", started.elapsed().as_secs_f32(), launch.model.display(), if launch.gpu { "GPU" } else { "CPU" });
        *slot = Some(Running { child, port, launch: launch.clone(), last_used: Instant::now() });
        Ok(port)
    }

    /// Stops the server once it has been idle for [`IDLE_STOP`].
    fn stop_when_idle(self: &Arc<Self>) {
        let this = Arc::downgrade(self);
        tokio::spawn(async move {
            tokio::time::sleep(IDLE_STOP + Duration::from_secs(1)).await;
            let Some(this) = this.upgrade() else { return };
            let mut slot = this.running.lock().await;
            if slot.as_ref().is_some_and(|r| r.last_used.elapsed() >= IDLE_STOP) {
                stop(&mut slot).await;
            }
        });
    }

    /// Stops it now (settings changed, the service quits).
    pub async fn stop(&self) {
        stop(&mut *self.running.lock().await).await;
    }
}

async fn stop(slot: &mut Option<Running>) {
    if let Some(mut r) = slot.take() {
        let _ = r.child.kill().await;
        tracing::info!("prompt writer stopped");
    }
}

/// llama-server's arguments. On the GPU, llama.cpp's own fitting (`--fit on`, its default with no
/// `-ngl`) puts as many layers there as the free memory takes with a 1 GiB margin, the rest on
/// the CPU: the image model keeps its weights loaded. Measured on an RTX 5080 (16 GB) with
/// nothing else loaded, a 160-word Prompt+ answer: Qwen3-VL 8B 1.1 s (8.2 GB), 4B 0.7 s
/// (5.3 GB); all on the CPU (Ryzen 5 9600X) 16.2 s and 6.4 s. On the CPU the vision encoder
/// stays there too.
fn args(l: &Launch, port: u16) -> Vec<String> {
    let mut a: Vec<String> = vec![
        "--host".into(),
        "127.0.0.1".into(),
        "--port".into(),
        port.to_string(),
        "-m".into(),
        l.model.display().to_string(),
        "--mmproj".into(),
        l.vision.display().to_string(),
        "-c".into(),
        CONTEXT.to_string(),
        "-np".into(),
        "1".into(),
        "--no-webui".into(),
    ];
    if l.gpu {
        a.extend(["--fit", "on", "-fa", "on"].map(String::from));
    } else {
        a.extend(["-ngl", "0", "--no-mmproj-offload"].map(String::from));
    }
    a
}

/// The OpenAI-style chat request for `req`: images first (like Kokon's engine), then the text.
fn chat_body(req: &TextGenRequest) -> serde_json::Value {
    use serde_json::json;
    let mut content: Vec<serde_json::Value> = req.images.iter().map(|b64| json!({ "type": "image_url", "image_url": { "url": format!("data:{};base64,{b64}", mime(b64)) } })).collect();
    content.push(json!({ "type": "text", "text": req.prompt }));
    let mut messages = Vec::new();
    if !req.system_prompt.trim().is_empty() {
        messages.push(json!({ "role": "system", "content": req.system_prompt }));
    }
    messages.push(json!({ "role": "user", "content": content }));
    let s = &req.sampling;
    let mut body = json!({
        "messages": messages,
        "max_tokens": req.max_tokens,
        "temperature": s.temperature,
        "top_p": s.top_p,
        "top_k": s.top_k,
        "presence_penalty": s.presence_penalty,
        "stream": true,
        "stream_options": { "include_usage": true },
    });
    if s.seed >= 0 {
        body["seed"] = json!(s.seed % (1 << 31));
    }
    body
}

/// The image type of a base64 image, from its first bytes.
fn mime(b64: &str) -> &'static str {
    match b64.get(..4) {
        Some("/9j/") => "image/jpeg",
        Some("UklG") => "image/webp",
        _ => "image/png",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sdcpp::TextSampling;

    #[test]
    fn chat_request_like_the_engines() {
        let req = TextGenRequest {
            prompt: "rendi il gatto nero".into(),
            system_prompt: "You write prompts.".into(),
            images: vec!["iVBORw0K".into(), "/9j/4AAQ".into()],
            max_tokens: 512,
            sampling: TextSampling { temperature: 0.7, top_p: 0.8, top_k: 20, presence_penalty: 1.5, seed: 1 << 40 },
            stream: true,
        };
        let b = chat_body(&req);
        assert_eq!(b["messages"][0], serde_json::json!({ "role": "system", "content": "You write prompts." }));
        let user = &b["messages"][1]["content"];
        assert_eq!(user[0]["image_url"]["url"], "data:image/png;base64,iVBORw0K");
        assert_eq!(user[1]["image_url"]["url"], "data:image/jpeg;base64,/9j/4AAQ");
        assert_eq!(user[2]["text"], "rendi il gatto nero");
        assert_eq!((b["max_tokens"].as_u64(), b["top_k"].as_u64(), b["stream"].as_bool()), (Some(512), Some(20), Some(true)));
        assert!(b["seed"].as_i64().unwrap() < 1 << 31, "llama.cpp takes a 32-bit seed");
        // No system turn when there is none; the server picks a seed.
        let b = chat_body(&TextGenRequest { system_prompt: " ".into(), images: vec![], sampling: TextSampling { seed: -1, ..req.sampling }, ..req });
        assert_eq!((b["messages"].as_array().unwrap().len(), b.get("seed")), (1, None));
    }

    #[test]
    fn finds_models_on_disk_and_the_choice() {
        let d = tempfile::tempdir().unwrap();
        let mut cfg = AppConfig { sdcpp_dir: d.path().to_path_buf(), ..AppConfig::default() };
        let touch = |p: &str| {
            let p = d.path().join(p);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, b"x").unwrap();
        };
        for m in MODELS {
            touch(m.model);
            touch(m.vision);
        }
        assert!(launch(&cfg).is_none(), "no llama.cpp");
        touch("llama/llama-server");
        if cfg!(windows) {
            touch("llama/llama-server.exe");
        }
        assert!(launch(&cfg).unwrap().model.ends_with(MODELS[0].model), "the best one by default");
        cfg.prompt_writer = "qwen3-vl-4b".into();
        let l = launch(&cfg).unwrap();
        assert!(l.vision.ends_with(MODELS[1].vision));
        assert_eq!(l.lib_dirs[0], dir(d.path()), "its own ggml before the engine's");
        cfg.prompt_writer = OFF.into();
        assert!(launch(&cfg).is_none());
        let a = args(&Launch { gpu: false, ..l.clone() }, 4242);
        assert!(a.windows(2).any(|w| w == ["-ngl", "0"]) && a.contains(&"--no-mmproj-offload".to_string()));
        let a = args(&Launch { gpu: true, ..l }, 4242);
        assert!(a.windows(2).any(|w| w == ["--fit", "on"]) && !a.contains(&"-ngl".to_string()), "llama.cpp fits the layers to the free memory");
    }
}
