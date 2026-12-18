//! Stable local API, versioned under /api/v1, independent of sd-server's own schema (the
//! engine adapts between the two). On loopback it takes the token (desktop app, MCP, scripts)
//! or a signed-in browser; on the network listener only a signed-in browser (see `remote`).

use std::collections::HashSet;
use std::convert::Infallible;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::{
    Json, Router,
    body::{Body, Bytes},
    extract::{DefaultBodyLimit, Extension, Path as AxPath, Query, Request, State},
    http::{HeaderMap, HeaderValue, Method, StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Response, Sse, sse::Event as SseEvent},
    routing::{delete, get, post, put},
};
use futures_util::stream::Stream;
use qls_core::{
    catalog,
    config::{AppConfig, GpuBackend, OFFICIAL_PROFILE_ID, USER_PROFILE_ID},
    diagnostics,
    engine::{APP_VERSION, JobView, LoraPatch},
    error::{AppError, ErrorCode},
    geometry::{ExpansionUnits, Size, aspect_label},
    imaging, installer,
    modelfile::{self, FileInfo, Role, Slot},
    paths,
    planner::{GenerationRequest, InpaintAction, Mode, OutpaintSpec, Quality, UpscaleMethod, UpscaleSpec},
    projects::Project,
    store::{GenerationRecord, ListQuery},
};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio_stream::StreamExt;

use crate::remote::{self as web, Caller, SessionId, Who};
use qls_core::users::{ADMIN_ID, UserView};
use crate::{AppState, Lease};

type St = State<Arc<AppState>>;

pub(crate) struct ApiError(pub AppError);

impl From<AppError> for ApiError {
    fn from(e: AppError) -> Self {
        Self(e)
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let status = StatusCode::from_u16(self.0.http_status()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        (status, Json(json!({ "error": self.0 }))).into_response()
    }
}

type ApiResult<T> = Result<T, ApiError>;

const ALLOWED_ORIGINS: &[&str] = &["http://tauri.localhost", "https://tauri.localhost", "tauri://localhost", "http://localhost:1420"];

/// The API and the UI. `lan`: the network listener, where the token is refused.
pub fn router(state: Arc<AppState>, lan: bool) -> Router {
    let ctx = AuthCtx { app: state.clone(), lan };
    let api = Router::new()
        .route("/status", get(status))
        .route("/setup", get(setup))
        .route("/setup/hardware", get(setup_hardware))
        .route("/setup/install", get(install_status).post(install_start))
        .route("/setup/install/cancel", post(install_cancel))
        .route("/setup/gpu", post(setup_gpu))
        .route("/setup/legacy-upscalers", get(legacy_upscalers).delete(remove_legacy_upscalers))
        .route("/models", get(models_status))
        .route("/models/scan", post(models_scan))
        .route("/models/inspect", post(models_inspect))
        .route("/models/user", post(models_set_user))
        .route("/models/use", post(models_use))
        .route("/models/vae", post(models_improve_vae))
        .route("/models/dit", post(models_new_dit))
        .route("/models/hf", get(models_hf_status).post(models_hf_add))
        .route("/models/hf/token", put(models_hf_token))
        .route("/models/hf/cancel", post(models_hf_cancel))
        .route("/models/hf/{id}", delete(models_hf_remove))
        .route("/upscalers", get(list_upscalers))
        .route("/upscalers/{name}/download", post(download_upscaler))
        .route("/matte", get(matte_status).post(matte_image))
        .route("/matte/download", post(matte_download))
        .route("/matte/cancel", post(matte_cancel))
        .route("/segment", get(segment_status))
        .route("/segment/download", post(segment_download))
        .route("/segment/models/{file}", get(segment_model))
        .route("/config", get(get_config).put(put_config))
        .route("/enhancer/defaults", get(enhancer_defaults))
        .route("/mac-engine/bench", get(mac_bench_status).post(mac_bench_start).delete(mac_bench_clear))
        .route("/mac-engine/bench/cancel", post(mac_bench_cancel))
        .route("/backend/start", post(backend_start))
        .route("/backend/stop", post(backend_stop))
        .route("/backend/restart", post(backend_restart))
        .route("/diagnostics", get(diagnostics_json))
        .route("/logs", get(logs))
        .route("/plan", post(plan))
        .route("/jobs", get(list_jobs).post(create_job))
        .route("/jobs/{id}", get(get_job))
        .route("/jobs/{id}/cancel", post(cancel_job))
        .route("/jobs/{id}/wait", get(wait_job))
        .route("/generate", post(op_generate))
        .route("/edit", post(op_edit))
        .route("/inpaint", post(op_inpaint))
        .route("/outpaint", post(op_outpaint))
        .route("/upscale", post(op_upscale))
        .route("/events", get(events))
        .route("/inputs/import", post(import_input))
        .route("/private/clear", post(private_clear))
        .route("/inputs/{id}", get(get_input))
        .route("/inputs/{id}/image", get(input_image))
        .route("/inputs/{id}/thumb", get(input_thumb))
        .route("/inputs/{id}/preview", get(input_preview))
        .route("/gallery", get(gallery_list))
        .route("/gallery/layers", post(gallery_save_layers))
        .route("/gallery/{id}", get(gallery_get).patch(gallery_patch).delete(gallery_delete))
        .route("/gallery/{id}/image", get(gallery_image))
        .route("/gallery/{id}/thumb", get(gallery_thumb))
        .route("/gallery/{id}/preview", get(gallery_preview))
        .route("/gallery/{id}/original", get(gallery_original))
        .route("/gallery/{id}/export", post(gallery_export))
        .route("/image-info", post(image_info))
        .route("/loras", get(loras_list).post(loras_add))
        .route("/loras/hf", get(loras_hf_status).post(loras_hf_add))
        .route("/loras/hf/cancel", post(loras_hf_cancel))
        .route("/loras/{id}", delete(loras_remove).patch(loras_update))
        .route("/luts", get(luts_list))
        .route("/luts/import", post(luts_import))
        .route("/luts/{name}", delete(luts_remove))
        .route("/luts/{name}/preview", get(luts_preview))
        .route("/luts/{name}/apply", post(luts_apply))
        .route("/examples", post(install_examples))
        .route("/projects", get(projects_list))
        .route("/projects/import", post(projects_import))
        .route("/projects/{id}", get(projects_get).put(projects_put).delete(projects_delete))
        .route("/projects/{id}/records", get(projects_records))
        .route("/session/heartbeat", post(heartbeat))
        .route("/session/release", post(release))
        .route("/shutdown", post(shutdown))
        .route("/remote", get(remote_status).post(remote_set))
        .route("/remote/password", post(remote_password).delete(remote_password_clear))
        .route("/users", get(web::users_list).post(web::users_create))
        .route("/users/{id}", axum::routing::patch(web::users_patch).delete(web::users_delete))
        .route("/account/password", post(web::account_password))
        .layer(middleware::from_fn_with_state(ctx.clone(), auth))
        .layer(DefaultBodyLimit::max(4 * 1024 * 1024));
    let uploads = Router::new()
        .route("/inputs", post(upload_input))
        .route("/provenance/check", post(check_provenance))
        .layer(DefaultBodyLimit::max(210 * 1024 * 1024))
        // Streamed to disk (`loras_upload` caps it): LoRAs reach 1-2 GB.
        .merge(Router::new().route("/loras/upload", post(loras_upload)).layer(DefaultBodyLimit::disable()))
        .route("/skills", get(skills_list))
        .merge(Router::new().route("/skills/{family}", post(skills_attach).delete(skills_remove)).layer(DefaultBodyLimit::max(qls_core::skills::MAX_FILE + 1024)));
    Router::new()
        .route("/api/v1/ping", get(ping))
        .route("/api/v1/auth/session", get(web::session))
        .route("/api/v1/auth/login", post(web::login))
        .route("/api/v1/auth/logout", post(web::logout))
        .nest("/api/v1", api.merge(uploads.layer(middleware::from_fn_with_state(ctx, auth))))
        .fallback(web::ui)
        .layer(middleware::from_fn(cors))
        .with_state(state)
}

#[derive(Clone)]
struct AuthCtx {
    app: Arc<AppState>,
    lan: bool,
}

/// CORS for the desktop webview origins only; everything else gets no CORS headers.
async fn cors(req: Request, next: Next) -> Response {
    let origin = req.headers().get(header::ORIGIN).and_then(|o| o.to_str().ok()).map(str::to_owned);
    let allowed = origin.as_deref().filter(|o| ALLOWED_ORIGINS.contains(o)).map(str::to_owned);
    if req.method() == Method::OPTIONS {
        let mut r = StatusCode::NO_CONTENT.into_response();
        if let Some(o) = allowed {
            set_cors(r.headers_mut(), &o);
        }
        return r;
    }
    let mut r = next.run(req).await;
    // Windows PowerShell 5.1 decodes JSON without an explicit charset as Latin-1.
    if r.headers().get(header::CONTENT_TYPE).map(|v| v == "application/json").unwrap_or(false) {
        r.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static("application/json; charset=utf-8"));
    }
    if let Some(o) = allowed {
        set_cors(r.headers_mut(), &o);
    }
    // Responses differ by Origin (CORS headers), so caches must not reuse one for the other.
    r.headers_mut().insert(header::VARY, HeaderValue::from_static("Origin"));
    r
}

fn set_cors(h: &mut HeaderMap, origin: &str) {
    if let Ok(v) = HeaderValue::from_str(origin) {
        h.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, v);
    }
    h.insert(header::ACCESS_CONTROL_ALLOW_METHODS, HeaderValue::from_static("GET, POST, PUT, PATCH, DELETE, OPTIONS"));
    h.insert(header::ACCESS_CONTROL_ALLOW_HEADERS, HeaderValue::from_static("authorization, content-type, x-filename"));
    h.insert(header::VARY, HeaderValue::from_static("Origin"));
}

/// Bearer token (or `?token=` for <img>/EventSource) on loopback, with a foreign-Origin block
/// so web pages open in a browser cannot drive the local API; or a signed-in browser, limited
/// to what the UI needs (`qls_core::remote::browser_allowed`) and sending the CSRF header with
/// every change. The network listener never takes the token.
async fn auth(State(c): State<AuthCtx>, mut req: Request, next: Next) -> Response {
    let s = &c.app;
    let header_tok = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .map(str::to_owned);
    let query_tok = req.uri().query().and_then(|q| q.split('&').find_map(|kv| kv.strip_prefix("token=")).map(str::to_owned)).filter(|t| !t.is_empty());
    if let Some(t) = header_tok.or(query_tok)
        && !c.lan
    {
        if let Some(o) = req.headers().get(header::ORIGIN).and_then(|o| o.to_str().ok())
            && !ALLOWED_ORIGINS.contains(&o)
        {
            return ApiError(AppError::new(ErrorCode::Unauthorized, "Requests from web pages are not allowed.")).into_response();
        }
        if !constant_eq(t.as_bytes(), s.token.as_bytes()) {
            return ApiError(AppError::new(ErrorCode::Unauthorized, "Missing or invalid API token (see service.json).")).into_response();
        }
        req.extensions_mut().insert(Caller::Local);
        req.extensions_mut().insert(Who(UserView::admin()));
        // No `touch()` here: heartbeats and status polls are not work, and counting them kept
        // the model loaded for as long as an MCP client stayed connected.
        return next.run(req).await;
    }
    if let Some((user, session)) = web::browser_user(s, req.headers()) {
        let path = req.uri().path();
        let path = path.strip_prefix("/api/v1").unwrap_or(path);
        if !qls_core::remote::browser_allowed(req.method().as_str(), path) {
            return ApiError(AppError::new(ErrorCode::Forbidden, "This is not available from a browser.")).into_response();
        }
        if !user.is_admin() && qls_core::remote::admin_only(req.method().as_str(), path) {
            return ApiError(AppError::new(ErrorCode::Forbidden, "Only an admin can change this.")).into_response();
        }
        if !matches!(*req.method(), Method::GET | Method::HEAD) && !web::has_csrf_header(req.headers()) {
            return ApiError(AppError::new(ErrorCode::Forbidden, "Requests from other sites are not allowed.")).into_response();
        }
        req.extensions_mut().insert(Caller::Browser);
        req.extensions_mut().insert(Who(user));
        req.extensions_mut().insert(SessionId(session));
        return next.run(req).await;
    }
    ApiError(AppError::new(ErrorCode::LoginRequired, "Sign in with the password (scripts on this computer: the API token in service.json).")).into_response()
}

/// The owner recorded for what account `me` makes: none for admin (as before accounts).
fn owner_of(me: &UserView) -> Option<String> {
    (me.id != ADMIN_ID).then(|| me.id.clone())
}

/// Gallery result `id`, if account `me` may see it (else "not found", as if it were not there).
fn visible_gen(s: &AppState, id: &str, me: &UserView) -> Result<GenerationRecord, AppError> {
    let r = s.engine.gen_store(id).get_generation(id)?;
    if r.visible_to(me) { Ok(r) } else { Err(AppError::new(ErrorCode::NotFound, "That image is no longer in the gallery.")) }
}

/// Project `id`, if account `me` may see it.
fn visible_project(s: &AppState, id: &str, me: &UserView) -> Result<Project, AppError> {
    s.engine.projects.get(id).filter(|p| me.can_see(p.meta.owner.as_deref())).ok_or_else(|| AppError::new(ErrorCode::NotFound, "No such project."))
}

fn constant_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

async fn ping() -> Json<Value> {
    Json(json!({ "service": "kokon", "version": APP_VERSION }))
}

// ---------------------------------------------------------------------------------------
// Status, setup, config, backend
// ---------------------------------------------------------------------------------------

async fn status(State(s): St, Extension(Who(me)): Extension<Who>) -> Json<Value> {
    let e = s.engine.clone();
    let gpu = tokio::task::spawn_blocking(move || e.gpu()).await.ok().flatten();
    let srv = s.engine.server.status();
    let jobs = s.engine.jobs();
    let queued = jobs.iter().filter(|j| j.status == qls_core::engine::JobStatus::Queued).count();
    let cfg = s.engine.config();
    let e = s.engine.clone();
    let engine_update = tokio::task::spawn_blocking(move || e.engine_update_needed()).await.unwrap_or(false);
    Json(json!({
        "service": { "version": APP_VERSION, "pid": std::process::id(), "uptime_s": s.started.elapsed().as_secs() },
        "server": {
            "state": srv.state, "owned": srv.owned, "pid": srv.pid, "port": if srv.port > 0 { srv.port } else { cfg.server_port },
            "model": srv.model, "model_loaded": srv.state == qls_core::process::ServerState::Ready,
            "error": srv.error,
            "cancel_generating": srv.capabilities.as_ref().map(|c| c.img_feature("cancel_generating")),
            "samplers": srv.capabilities.as_ref().map(|c| c.samplers.clone()).unwrap_or_default(),
            "schedulers": srv.capabilities.as_ref().map(|c| c.schedulers.clone()).unwrap_or_default(),
            "upscale": srv.capabilities.as_ref().map(|c| c.upscale || c.generation_model_selection),
            // The engine's own, or llama.cpp's for Prompt+ (writer.rs).
            "text_generation": match (srv.capabilities.as_ref(), qls_core::writer::launch(&cfg).is_some()) {
                (_, true) => Some(true),
                (c, false) => c.map(|c| c.text_generation),
            },
        },
        "upscaler": { "model": cfg.upscaler().map(|u| u.0).unwrap_or_else(|| cfg.upscaler_model.clone()), "available": cfg.upscaler_file().is_some() },
        "engine": { "release": catalog::engine_tag(), "update_needed": engine_update },
        "profile": { "id": cfg.profile().id, "display_name": cfg.profile().display_name, "source": cfg.profile().source },
        "gpu": gpu,
        "active_job": s.engine.active_job().map(|j| j.for_user(&me)),
        "queue": { "queued": queued, "jobs": jobs.iter().filter(|j| !j.status.is_terminal()).map(|j| j.for_user(&me)).collect::<Vec<_>>() },
        "setup_complete": cfg.setup_complete,
        // Kokon's Mac engine: installed (inside the app or by hand) and switched on.
        "mac_engine": { "available": cfg.gpu_backend == GpuBackend::Metal && cfg.mac_engine_exe().is_file(), "on": cfg.uses_mac_engine() },
    }))
}

async fn setup(State(s): St) -> ApiResult<Json<Value>> {
    let e = s.engine.clone();
    let _ = tokio::task::spawn_blocking(move || {
        e.place_bundled_upscaler();
        e.place_bundled_watermark();
    })
    .await;
    let cfg = s.engine.config();
    let srv_ok = s.engine.server.status().state == qls_core::process::ServerState::Ready;
    let e = s.engine.clone();
    let report = tokio::task::spawn_blocking(move || diagnostics::setup_checks_with(&cfg, Some(srv_ok), e.devices(), e.backend_version())).await.map_err(AppError::internal)?;
    Ok(Json(serde_json::to_value(report).unwrap()))
}

/// What the setup wizard shows: the GPU, the recommended preset and, per preset, which files
/// are installed in the configured folder and how much is left to download.
#[derive(Deserialize)]
struct HardwareQ {
    /// Engine to list the downloads for; default: the configured one.
    backend: Option<GpuBackend>,
    /// Card (index in `gpus`) to size the presets for; default: the one in use.
    gpu: Option<usize>,
}

async fn setup_hardware(State(s): St, Query(q): Query<HardwareQ>) -> ApiResult<Json<Value>> {
    let engine = s.engine.clone();
    let v = tokio::task::spawn_blocking(move || {
        let cfg = engine.config();
        let cards = engine.gpus();
        let in_use = engine.gpu_index();
        let card = q.gpu.filter(|&i| i < cards.len()).unwrap_or(in_use);
        let gpu = cards.get(card).cloned();
        let detected = gpu.as_ref().map(|g| g.planning_mib());
        let vram = cfg.planning_vram_mib(detected);
        let mut sys = sysinfo::System::new();
        sys.refresh_memory();
        let dir = cfg.sdcpp_dir.clone();
        let vendor = gpu.as_ref().map(|g| g.vendor.clone());
        let recommended_backend = vendor.as_deref().map(GpuBackend::for_vendor).unwrap_or_default();
        let backend = q.backend.unwrap_or(if cfg.setup_complete { cfg.gpu_backend } else { recommended_backend });
        let unified = gpu.as_ref().is_some_and(|g| g.unified);
        let presets: Vec<Value> = catalog::PRESETS
            .iter()
            .filter(|p| p.offered(unified))
            .map(|p| {
                let files = catalog::downloads_for(p, backend, &dir);
                let (download, disk) = installer::space_needed(&dir, &files);
                json!({
                    "id": p.id, "label": if unified { p.unified_label } else { p.label }, "summary": if unified { p.unified_summary } else { p.summary }, "verified": p.verified, "min_vram_mib": p.min_vram_mib,
                    "files": installer::preview(&dir, &files), "download_bytes": download, "disk_bytes": disk,
                })
            })
            .collect();
        // The user's own files: what their profile still needs (engine, upscalers, official
        // pieces they chose to download).
        let user_files = cfg.user_profile().map(|u| {
            let files = catalog::downloads_for_profile(u, backend);
            let (download, disk) = installer::space_needed(&dir, &files);
            json!({ "files": installer::preview(&dir, &files), "download_bytes": download, "disk_bytes": disk })
        });
        json!({
            "active_source": cfg.profile().source,
            "user_files": user_files,
            "gpu": gpu,
            "gpus": cards.iter().map(|c| json!({ "name": c.name, "memory_total_mib": c.memory_total_mib })).collect::<Vec<_>>(),
            "gpu_index": card,
            "gpu_in_use": in_use,
            "nvidia": vendor.as_deref() == Some("nvidia"),
            "vendor": vendor,
            "backend": backend,
            "recommended_backend": recommended_backend,
            "vram_mib": vram,
            "vram_simulated": cfg.vram_override_mib > 0,
            "ram_total_mib": sys.total_memory() / (1024 * 1024),
            "recommended": catalog::recommended_preset(vram, unified).id,
            "current": cfg.hardware_preset,
            "current_backend": cfg.gpu_backend,
            "presets": presets,
            "sdcpp_dir": dir,
            "default_sdcpp_dir": qls_core::config::default_sdcpp_dir(),
            "free_bytes": installer::free_space(&dir),
            "issues_url": catalog::ISSUES_URL,
        })
    })
    .await
    .map_err(AppError::internal)?;
    Ok(Json(v))
}

#[derive(Deserialize)]
struct InstallBody {
    preset: String,
    /// Engine to install; default: the configured one.
    backend: Option<GpuBackend>,
    /// Make the preset active when done (false: an engine update keeps the current settings).
    #[serde(default = "yes")]
    apply: bool,
    /// Card (index in `/setup/hardware` `gpus`) to run on once the engine is installed.
    gpu: Option<usize>,
    /// Which files: "official" (the preset's, made active when done) or "user" (the engine
    /// and what the user's own profile still needs). Default: "official" when `apply`, else
    /// the active profile's (an engine update never downloads models a user doesn't use).
    target: Option<String>,
}

fn yes() -> bool {
    true
}

/// Starts downloading a preset into the configured folder. When every file is installed the
/// preset's runtime settings apply, and for the official files their profile becomes active.
async fn install_start(State(s): St, Json(b): Json<InstallBody>) -> ApiResult<Json<Value>> {
    let preset = catalog::preset(&b.preset).ok_or_else(|| AppError::invalid(format!("Unknown preset {}.", b.preset)))?;
    let cfg = s.engine.config();
    let backend = b.backend.unwrap_or(cfg.gpu_backend);
    let user = match b.target.as_deref() {
        Some("user") => true,
        Some("official") => false,
        None => !b.apply && !cfg.profile().is_official(),
        Some(t) => return Err(AppError::invalid(format!("Unknown install target {t}.")).into()),
    };
    let downloads = if user {
        let u = cfg.user_profile().ok_or_else(|| AppError::invalid("Choose your model files first."))?;
        catalog::downloads_for_profile(u, backend)
    } else {
        catalog::downloads_for(preset, backend, &cfg.sdcpp_dir)
    };
    // A running server keeps its DLLs open; the engine zip may need to replace them.
    let st = s.engine.server.status();
    if st.owned && st.state != qls_core::process::ServerState::Stopped {
        if s.engine.has_pending_work() {
            return Err(AppError::new(ErrorCode::QueueFull, "Wait for the current images to finish, then install.").into());
        }
        s.engine.server.stop().await;
        s.engine.emit_server();
    }
    let engine = s.engine.clone();
    // Below ~8 GiB of planning memory (a 16 GB Mac) only streaming weights from disk fits.
    let small_unified = s.engine.gpu().is_some_and(|g| g.unified && g.planning_mib() < 8 * 1024);
    let apply = b.apply;
    let card = b.gpu;
    let on_finish = Box::new(move |complete: bool| {
        if !complete || !apply {
            return;
        }
        let mut c = engine.config();
        c.apply_preset(preset);
        if !user {
            c.use_official();
        }
        c.gpu_backend = backend;
        if backend == GpuBackend::Metal && small_unified {
            c.text_encoder_placement = qls_core::config::TextEncoderPlacement::Disk;
        }
        if let Err(e) = engine.set_config(c) {
            tracing::error!("could not save the installed preset: {}", e.message);
        }
        // The engine can name its devices only now that it is installed.
        if let Some(i) = card {
            match engine.use_card(i) {
                Ok(Some(_)) => {}
                Ok(None) => tracing::warn!("the engine does not list card {i}; keeping device {}", engine.config().device),
                Err(e) => tracing::error!("could not save the chosen GPU: {}", e.message),
            }
        }
    });
    // The bundled upscaler first, so it is not downloaded again.
    let e = s.engine.clone();
    let _ = tokio::task::spawn_blocking(move || {
        e.place_bundled_upscaler();
        e.place_bundled_watermark();
    })
    .await;
    let label = if user { format!("user:{}", preset.id) } else { preset.id.to_string() };
    s.engine.installer.start(cfg.sdcpp_dir.clone(), &label, downloads, on_finish)?;
    Ok(Json(serde_json::to_value(s.engine.installer.status()).unwrap()))
}

/// The upscalers Settings offers, with whether each is installed and what it takes to get it.
async fn list_upscalers(State(s): St) -> Json<Value> {
    let cfg = s.engine.config();
    let active = cfg.upscaler().map(|u| u.0);
    let items: Vec<Value> = qls_core::config::UPSCALER_CHOICES
        .iter()
        .map(|(name, label)| {
            let d = catalog::upscaler_download(name);
            let installed = d.is_none_or(|d| d.is_present(&cfg.sdcpp_dir));
            json!({ "name": name, "label": label, "installed": installed, "size": d.map(|d| d.size), "page": d.map(|d| d.page) })
        })
        .collect();
    Json(json!({ "selected": cfg.upscaler_model, "active": active, "items": items }))
}

/// Downloads one upscaler model (progress in `/setup/install`).
async fn download_upscaler(State(s): St, AxPath(name): AxPath<String>) -> ApiResult<Json<Value>> {
    let d = catalog::upscaler_download(&name).ok_or_else(|| AppError::invalid(format!("Unknown upscaler {name}.")))?;
    let dir = s.engine.config().sdcpp_dir;
    s.engine.installer.start(dir, &format!("upscaler:{name}"), vec![d], Box::new(|_| {}))?;
    Ok(Json(serde_json::to_value(s.engine.installer.status()).unwrap()))
}

/// The fast-sticker model (layers lab): there or not, and its download size.
async fn matte_status(State(s): St) -> Json<Value> {
    let path = qls_core::matting::model_path(&s.engine.config().sdcpp_dir);
    Json(json!({ "installed": path.is_file(), "bytes": qls_core::matting::BIREFNET_LITE.size }))
}

async fn matte_download(State(s): St) -> ApiResult<Json<Value>> {
    let dir = s.engine.config().sdcpp_dir;
    s.engine.installer.start(dir, "matting", vec![qls_core::matting::BIREFNET_LITE], Box::new(|_| {}))?;
    Ok(Json(serde_json::to_value(s.engine.installer.status()).unwrap()))
}

/// The layers lab's click-to-select model (MobileSAM, run in the webview): there or not, and its size.
async fn segment_status(State(s): St) -> Json<Value> {
    let dir = s.engine.config().sdcpp_dir;
    let bytes: u64 = qls_core::matting::MOBILE_SAM.iter().map(|d| d.size).sum();
    Json(json!({ "installed": qls_core::matting::sam_installed(&dir), "bytes": bytes }))
}

async fn segment_download(State(s): St) -> ApiResult<Json<Value>> {
    let dir = s.engine.config().sdcpp_dir;
    s.engine.installer.start(dir, "segment", qls_core::matting::MOBILE_SAM.to_vec(), Box::new(|_| {}))?;
    Ok(Json(serde_json::to_value(s.engine.installer.status()).unwrap()))
}

/// One MobileSAM file, for onnxruntime-web in the webview (only these two names are served).
async fn segment_model(State(s): St, AxPath(file): AxPath<String>) -> ApiResult<Response> {
    let path = qls_core::matting::sam_file(&s.engine.config().sdcpp_dir, &file)
        .filter(|p| p.is_file())
        .ok_or_else(|| AppError::new(ErrorCode::NotFound, "The selection model is not downloaded."))?;
    serve_file(&path, Some("application/octet-stream")).await
}

#[derive(Deserialize)]
struct MatteBody {
    /// "input:<id>" / "gen:<id>".
    image: String,
    /// The app's id for this cut-out, for Stop (`/matte/cancel`).
    run: Option<String>,
}

/// The matte of an image (grey PNG at its size) for a fast sticker.
async fn matte_image(State(s): St, Extension(Who(me)): Extension<Who>, Json(b): Json<MatteBody>) -> ApiResult<Response> {
    s.engine.check_source(&b.image, &me)?;
    let engine = s.engine.clone();
    let image = b.image.clone();
    // Every run has an id: when the app drops the request (Stop, the lab closed), the guard below
    // stops the model too instead of letting it finish for no one.
    let run = b.run.clone().unwrap_or_else(|| format!("auto-{}", uuid::Uuid::new_v4()));
    struct StopIfDropped(String, bool);
    impl Drop for StopIfDropped {
        fn drop(&mut self) {
            if !self.1 && qls_core::matting::cancel(&self.0) {
                tracing::info!("quick cut-out {} dropped by the app: its model run stopped", self.0);
            }
        }
    }
    let mut guard = StopIfDropped(run.clone(), false);
    let started = std::time::Instant::now();
    let res = tokio::task::spawn_blocking(move || engine.matte(&b.image, Some(&run))).await.map_err(AppError::internal)?;
    guard.1 = true;
    // Logged: a quick cut-out that fails or crawls is otherwise invisible (the lab runs it in the window).
    match &res {
        Ok(_) => tracing::info!("quick cut-out matte of {image} in {} ms", started.elapsed().as_millis()),
        Err(e) if e.code == ErrorCode::Cancelled => tracing::info!("quick cut-out matte of {image} stopped after {} ms", started.elapsed().as_millis()),
        Err(e) => tracing::warn!("quick cut-out matte of {image} failed after {} ms: {} {:?}", started.elapsed().as_millis(), e.message, e.detail),
    }
    Ok(([(header::CONTENT_TYPE, "image/png")], res?).into_response())
}

#[derive(Deserialize)]
struct MatteCancelBody {
    run: String,
}

/// Stop for a quick cut-out: its model run ends at once (or as soon as it starts).
async fn matte_cancel(Json(b): Json<MatteCancelBody>) -> Json<Value> {
    let running = qls_core::matting::cancel(&b.run);
    tracing::info!("quick cut-out {} stopped ({})", b.run, if running { "while running" } else { "before it ran" });
    Json(json!({ "stopped": running }))
}

/// Upscaler models of earlier versions in the app's own folder (Settings offers to delete
/// them; files elsewhere are never touched).
#[derive(Deserialize)]
struct KeepQ {
    /// Another model to keep besides the saved one (an unsaved choice in Settings).
    keep: Option<String>,
}

async fn legacy_upscalers(State(s): St, Query(q): Query<KeepQ>) -> Json<Value> {
    let cfg = s.engine.config();
    let files = installer::legacy_upscalers(&cfg.sdcpp_dir, &[cfg.upscaler_model.trim(), q.keep.as_deref().unwrap_or("")]);
    let bytes: u64 = files.iter().map(|(_, n)| n).sum();
    Json(json!({ "files": files.iter().map(|(p, _)| p).collect::<Vec<_>>(), "bytes": bytes }))
}

async fn remove_legacy_upscalers(State(s): St, Query(q): Query<KeepQ>) -> ApiResult<Json<Value>> {
    let cfg = s.engine.config();
    let keep = q.keep.unwrap_or_default();
    let freed = tokio::task::spawn_blocking(move || installer::remove_legacy_upscalers(&cfg.sdcpp_dir, &[cfg.upscaler_model.trim(), keep.as_str()])).await.map_err(AppError::internal)??;
    Ok(Json(json!({ "freed_bytes": freed })))
}

#[derive(Deserialize)]
struct GpuBody {
    /// Index in `/setup/hardware` `gpus`.
    gpu: usize,
}

/// Runs the engine on another card (setup's GPU picker).
async fn setup_gpu(State(s): St, Json(b): Json<GpuBody>) -> ApiResult<Json<Value>> {
    let e = s.engine.clone();
    let r = tokio::task::spawn_blocking(move || e.use_card(b.gpu)).await.map_err(AppError::internal)??;
    let Some(restart) = r else {
        return Err(AppError::invalid("The engine does not see this graphics card. Pick it in Settings → Performance → GPU device.").into());
    };
    let st = s.engine.server.status();
    if restart && st.owned && st.state != qls_core::process::ServerState::Stopped && !s.engine.has_pending_work() {
        s.engine.server.stop().await;
        s.engine.emit_server();
    }
    Ok(Json(json!({ "saved": true })))
}

async fn install_status(State(s): St) -> Json<Value> {
    Json(serde_json::to_value(s.engine.installer.status()).unwrap())
}

async fn install_cancel(State(s): St) -> Json<Value> {
    s.engine.installer.cancel();
    Json(serde_json::to_value(s.engine.installer.status()).unwrap())
}

async fn get_config(State(s): St) -> Json<AppConfig> {
    Json(s.engine.config())
}

/// The prompt enhancer's built-in system prompts (Settings shows them for "" and restores them).
/// Prompt+'s built-in instructions (`families`: by model family, `ModelProfile::model`), and the
/// language models llama.cpp can write them with when the engine cannot (`writer.rs`).
async fn enhancer_defaults(State(s): St) -> Json<Value> {
    use qls_core::{config, enhancer, planner::ResolvedMode};
    let family = |f: &str| json!({ "t2i": enhancer::builtin(f, ResolvedMode::Generate), "edit": enhancer::builtin(f, ResolvedMode::Edit), "compose": enhancer::builtin(f, ResolvedMode::Compose) });
    let cfg = s.engine.config();
    let engine_writes = s.engine.server.status().capabilities.map(|c| c.text_generation);
    Json(json!({
        "t2i": enhancer::T2I_SYSTEM_PROMPT, "edit": enhancer::EDIT_SYSTEM_PROMPT, "compose": enhancer::COMPOSE_SYSTEM_PROMPT, "max_chars": enhancer::MAX_SYSTEM_PROMPT_CHARS,
        "families": { (config::QWEN_IMAGE_21): family(config::QWEN_IMAGE_21), (config::IDEOGRAM_46): family(config::IDEOGRAM_46), (config::KREA_2): family(config::KREA_2) },
        "writers": qls_core::writer::installed(&cfg.sdcpp_dir),
        "engine_writes": engine_writes,
    }))
}

async fn put_config(State(s): St, Extension(caller): Extension<Caller>, Extension(Who(me)): Extension<Who>, Json(mut cfg): Json<AppConfig>) -> ApiResult<Json<Value>> {
    if caller == Caller::Browser {
        cfg.keep_computer_settings(&s.engine.config(), me.is_admin());
    }
    let restart = s.engine.set_config(cfg)?;
    let st = s.engine.server.status();
    if restart && st.owned && st.state == qls_core::process::ServerState::Ready && !s.engine.has_pending_work() {
        s.engine.server.stop().await;
        s.engine.emit_server();
    }
    Ok(Json(json!({ "saved": true, "backend_restart_needed": restart })))
}

#[derive(Deserialize, Default)]
struct BenchBody {
    #[serde(default)]
    quick: bool,
}

async fn mac_bench_status(State(s): St) -> Json<Value> {
    Json(serde_json::to_value(s.engine.mac_bench.state()).unwrap())
}

/// Settings → Performance → Benchmark this Mac (see `qls_core::mac_bench`). `{"quick": true}`: one image per run.
async fn mac_bench_start(State(s): St, body: Option<Json<BenchBody>>) -> ApiResult<Json<Value>> {
    let quick = body.map(|b| b.0.quick).unwrap_or_default();
    let state = s.engine.start_mac_bench(quick).await?;
    Ok(Json(serde_json::to_value(state).unwrap()))
}

async fn mac_bench_cancel(State(s): St) -> Json<Value> {
    s.engine.mac_bench.cancel();
    Json(serde_json::to_value(s.engine.mac_bench.state()).unwrap())
}

async fn mac_bench_clear(State(s): St) -> Json<Value> {
    s.engine.mac_bench.clear();
    Json(serde_json::to_value(s.engine.mac_bench.state()).unwrap())
}

async fn backend_start(State(s): St) -> ApiResult<Json<Value>> {
    let cfg = s.engine.config();
    let engine = s.engine.clone();
    engine.emit_server();
    let r = engine.server.ensure_ready(&cfg).await;
    engine.emit_server();
    let caps = r?;
    Ok(Json(json!({ "ready": true, "model": caps.model.name })))
}

async fn backend_stop(State(s): St) -> Json<Value> {
    let stopped = s.engine.server.stop().await;
    s.engine.emit_server();
    Json(json!({ "stopped": stopped }))
}

async fn backend_restart(State(s): St) -> ApiResult<Json<Value>> {
    s.engine.server.stop().await;
    backend_start(State(s)).await
}

async fn diagnostics_json(State(s): St) -> ApiResult<Json<Value>> {
    let engine = s.engine.clone();
    let v = tokio::task::spawn_blocking(move || {
        let cfg = engine.config();
        let gpus = diagnostics::query_gpus();
        let srv = engine.server.status();
        let version = engine.backend_version();
        let devices = diagnostics::list_devices(&cfg.server_exe());
        let log = engine.server.log.tail(300);
        let args = qls_core::process::build_server_args(&cfg, cfg.profile());
        let mut text = String::new();
        use std::fmt::Write;
        let _ = writeln!(text, "Kokon {APP_VERSION} — diagnostics ({})", qls_core::store::now_rfc3339());
        let _ = writeln!(text, "\n[GPU]");
        match &gpus {
            Some(g) => {
                for x in g {
                    let _ = writeln!(text, "{} — {} MiB total, {} MiB used, {} MiB free, driver {}{}", x.name, x.memory_total_mib, x.memory_used_mib, x.memory_free_mib, x.driver_version, if x.compute_capability.is_empty() { String::new() } else { format!(", compute capability {}", x.compute_capability) });
                }
            }
            None => {
                let _ = writeln!(text, "nvidia-smi not available");
            }
        }
        let _ = writeln!(text, "Backend devices: {}", devices.iter().map(|(n, d)| format!("{n} ({d})")).collect::<Vec<_>>().join(", "));
        let cuda = devices.iter().any(|(n, _)| n.to_ascii_lowercase().starts_with("cuda"));
        let _ = writeln!(text, "CUDA backend: {}", if cuda { "available" } else { "NOT available" });
        let _ = writeln!(text, "\n[Inference server]");
        let _ = writeln!(text, "stable-diffusion.cpp: {}", version.clone().unwrap_or_else(|| "unknown".into()));
        let tags: Vec<String> = catalog::engine_downloads(cfg.gpu_backend)
            .iter()
            .filter(|d| d.engine_tag.is_some())
            .map(|d| d.installed_tag(&cfg.sdcpp_dir).unwrap_or_else(|| "none".into()))
            .collect();
        let _ = writeln!(text, "Engine release: {} (expected {})", tags.join(", "), catalog::engine_tag());
        let _ = writeln!(text, "State: {:?}, owned: {}, pid: {:?}, port: {}", srv.state, srv.owned, srv.pid, srv.port);
        if let Some(e) = &srv.error {
            let _ = writeln!(text, "Last error: {} {}", e.message, e.detail.clone().unwrap_or_default());
        }
        let _ = writeln!(text, "Launch: sd-server.exe {}", args.join(" "));
        if let Some(c) = &srv.capabilities {
            let _ = writeln!(text, "Model: {} ({})", c.model.name, c.model.path);
            let _ = writeln!(text, "Modes: {:?}; limits {}..{} px; features {}", c.supported_modes, c.limits.min_width, c.limits.max_width, c.features_by_mode);
            let models: Vec<&str> = c.upscalers.iter().filter(|u| u.model).map(|u| u.name.as_str()).collect();
            let _ = writeln!(text, "Upscalers: {} (image upscale: {})", if models.is_empty() { "none".into() } else { models.join(", ") }, c.upscale);
        }
        let _ = writeln!(text, "\n[Configuration]");
        let _ = writeln!(text, "sdcpp dir: {}", cfg.sdcpp_dir.display());
        let official = cfg.profile().is_official();
        let _ = writeln!(text, "Preset: {}, profile: {} ({})", cfg.hardware_preset, cfg.profile().display_name, if official { "official files" } else { "the user's own files, not tested by Kokon" });
        if cfg.vram_override_mib > 0 {
            let _ = writeln!(text, "Simulated VRAM for planning: {} MiB", cfg.vram_override_mib);
        }
        for (label, p, _) in cfg.profile().files() {
            let state = match (p.is_file(), official) {
                (false, _) => "MISSING".to_string(),
                (true, true) => "ok".to_string(),
                // Own files: what they are, so a report shows the quantization in use.
                (true, false) => modelfile::inspect(p).map(|i| format!("ok, {:.2} GB, {}{}", i.size as f64 / 1e9, i.weights, i.problem.map(|e| format!(", {e}")).unwrap_or_default())).unwrap_or_else(|e| e.to_string()),
            };
            let _ = writeln!(text, "{label}: {} ({state})", p.display());
        }
        let _ = writeln!(text, "Device: {}, text encoder: {:?}, VRAM reserve: {} GiB, flash attention: {}, sage attention: {} (in use: {})", cfg.effective_device(), cfg.text_encoder_placement, cfg.vram_reserve_gib, cfg.flash_attention, cfg.sage_attention, cfg.uses_sage_attention());
        let _ = writeln!(text, "VAE tile size: {} (engine: {}), upscale tile size: {}", cfg.vae_tile_size, cfg.server_vae_tile_size(), cfg.upscale_tile_size);
        let up = diagnostics::upscaler_check(&cfg);
        let model = cfg.upscaler().map(|u| u.0).unwrap_or_default();
        let tile = qls_core::planner::upscale_tile(cfg.upscale_tile_size, cfg.planning_vram_mib(gpus.as_ref().and_then(|g| g.first()).map(|g| g.planning_mib())), &model);
        let _ = writeln!(text, "Upscaler: {} (tile {tile} px, blend {:.0} %, pre-shrink {})", up.detail, cfg.upscale_blend * 100.0, cfg.upscale_prescale);
        let _ = writeln!(text, "Ports: server {}, service {}", cfg.server_port, cfg.service_port);
        let _ = writeln!(text, "Output: {}", cfg.output_dir.display());
        let _ = writeln!(text, "Data: {}", qls_core::config::data_dir().display());
        let _ = writeln!(text, "\n[Server log — last {} lines]", log.len());
        for l in &log {
            let _ = writeln!(text, "{l}");
        }
        json!({
            "gpus": gpus, "devices": devices, "cuda_available": cuda, "backend_version": version,
            "server": srv, "launch_args": args, "config": cfg, "log": log, "text": text,
        })
    })
    .await
    .map_err(AppError::internal)?;
    Ok(Json(v))
}

#[derive(Deserialize)]
struct LinesQ {
    lines: Option<usize>,
}

async fn logs(State(s): St, Query(q): Query<LinesQ>) -> Json<Value> {
    Json(json!({ "lines": s.engine.server.log.tail(q.lines.unwrap_or(200).min(4000)) }))
}

// ---------------------------------------------------------------------------------------
// Jobs
// ---------------------------------------------------------------------------------------

#[derive(Deserialize)]
struct JobBody {
    #[serde(flatten)]
    request: GenerationRequest,
    /// Caller's project folder (MCP): relative paths resolve here; allowed output root.
    #[serde(default)]
    workspace: Option<String>,
}

fn workspace_path(w: Option<&str>) -> Result<Option<PathBuf>, AppError> {
    match w {
        Some(w) if !w.trim().is_empty() => {
            let p = paths::normalize(w, None)?;
            if !p.is_dir() {
                return Err(AppError::new(ErrorCode::InvalidPath, format!("Workspace folder not found: {}", p.display())));
            }
            Ok(Some(p))
        }
        _ => Ok(None),
    }
}

async fn create_job(State(s): St, Extension(caller): Extension<Caller>, Extension(Who(me)): Extension<Who>, Json(mut b): Json<JobBody>) -> ApiResult<(StatusCode, Json<JobView>)> {
    if caller == Caller::Browser {
        qls_core::remote::stored_sources_only(&b.request, b.workspace.as_deref())?;
        // Browser jobs outlive the desktop window (`client_left` cancels "ui" jobs).
        b.request.client = Some("web".into());
    }
    let engine = s.engine.clone();
    let (req, who) = (b.request.clone(), me.clone());
    tokio::task::spawn_blocking(move || engine.check_request_sources(&req, &who)).await.map_err(AppError::internal)??;
    b.request.owner = owner_of(&me);
    let ws = workspace_path(b.workspace.as_deref())?;
    let j = s.engine.submit(b.request, ws)?;
    Ok((StatusCode::ACCEPTED, Json(j)))
}

/// Every job: another account's without its content (`JobView::redacted`), so everyone sees
/// how long the queue is.
async fn list_jobs(State(s): St, Extension(Who(me)): Extension<Who>) -> Json<Vec<JobView>> {
    Json(s.engine.jobs().iter().map(|j| j.for_user(&me)).collect())
}

async fn get_job(State(s): St, Extension(Who(me)): Extension<Who>, AxPath(id): AxPath<String>) -> ApiResult<Json<JobView>> {
    Ok(Json(s.engine.job(&id).ok_or_else(|| AppError::new(ErrorCode::NotFound, "Unknown job."))?.for_user(&me)))
}

/// Only the job's account, or an admin, can cancel it.
async fn cancel_job(State(s): St, Extension(Who(me)): Extension<Who>, AxPath(id): AxPath<String>) -> ApiResult<Json<JobView>> {
    let j = s.engine.job(&id).ok_or_else(|| AppError::new(ErrorCode::NotFound, "Unknown job."))?;
    if !me.can_see(j.owner.as_deref()) {
        return Err(AppError::new(ErrorCode::Forbidden, "Only its owner or an admin can cancel this job.").into());
    }
    Ok(Json(s.engine.cancel(&id)?))
}

#[derive(Deserialize)]
struct WaitQ {
    timeout: Option<u64>,
}

async fn wait_for(s: &AppState, id: &str, timeout: Duration) -> Result<JobView, AppError> {
    let mut rx = s.engine.events.subscribe();
    let deadline = Instant::now() + timeout;
    loop {
        let j = s.engine.job(id).ok_or_else(|| AppError::new(ErrorCode::NotFound, "Unknown job."))?;
        if j.status.is_terminal() || Instant::now() >= deadline {
            return Ok(j);
        }
        let _ = tokio::time::timeout(Duration::from_millis(1000).min(deadline - Instant::now()), rx.recv()).await;
    }
}

/// Long-poll until the job finishes or `timeout` seconds pass (default 60, max 600).
async fn wait_job(State(s): St, Extension(Who(me)): Extension<Who>, AxPath(id): AxPath<String>, Query(q): Query<WaitQ>) -> ApiResult<Json<JobView>> {
    Ok(Json(wait_for(&s, &id, Duration::from_secs(q.timeout.unwrap_or(60).min(600))).await?.for_user(&me)))
}

/// Stable convenience endpoints. Body is a simplified request; `?wait=false` returns the
/// queued job immediately, otherwise the call returns when the job finishes.
#[derive(Deserialize, Default)]
#[serde(default)]
struct SimpleOp {
    prompt: String,
    negative_prompt: Option<String>,
    image: Option<String>,
    images: Vec<String>,
    mask: Option<String>,
    /// Inpaint: `edit` (default), `remove`, `replace` or `add`.
    action: Option<InpaintAction>,
    width: Option<u32>,
    height: Option<u32>,
    aspect_ratio: Option<String>,
    quality: Option<Quality>,
    seed: Option<i64>,
    output_path: Option<String>,
    preserve_dimensions: Option<bool>,
    left: f64,
    right: f64,
    top: f64,
    bottom: f64,
    units: Option<ExpansionUnits>,
    workspace: Option<String>,
    client: Option<String>,
    /// Upscale: factor (default 2), or a target `width`/`height`.
    scale: Option<f64>,
    method: Option<UpscaleMethod>,
}

#[derive(Deserialize)]
struct OpQ {
    wait: Option<bool>,
}

async fn run_simple(s: Arc<AppState>, mode: Mode, op: SimpleOp, wait: bool) -> ApiResult<Json<JobView>> {
    let mut images = op.images.clone();
    if let Some(i) = op.image.clone() {
        images.insert(0, i);
    }
    let req = GenerationRequest {
        prompt: op.prompt,
        negative_prompt: op.negative_prompt,
        mode,
        images,
        mask: op.mask,
        inpaint_action: op.action.unwrap_or_default(),
        outpaint: (mode == Mode::Outpaint).then_some(OutpaintSpec { left: op.left, right: op.right, top: op.top, bottom: op.bottom, units: op.units.unwrap_or_default() }),
        quality: op.quality.unwrap_or_default(),
        aspect_ratio: op.aspect_ratio,
        width: op.width,
        height: op.height,
        seed: op.seed,
        preserve_dimensions: op.preserve_dimensions.unwrap_or(true),
        output_path: op.output_path,
        client: op.client.or(Some("api".into())),
        upscale: (mode == Mode::Upscale).then_some(UpscaleSpec { method: op.method.unwrap_or_default(), scale: op.scale, width: op.width, height: op.height }),
        ..Default::default()
    };
    let ws = workspace_path(op.workspace.as_deref())?;
    let j = s.engine.submit(req, ws)?;
    if !wait {
        return Ok(Json(j));
    }
    Ok(Json(wait_for(&s, &j.id, Duration::from_secs(3600)).await?))
}

/// A new image; with `images`, a new image that uses them as references (sized like
/// text-to-image, not like image 1).
async fn op_generate(State(s): St, Query(q): Query<OpQ>, Json(op): Json<SimpleOp>) -> ApiResult<Json<JobView>> {
    let mode = if op.images.is_empty() && op.image.is_none() { Mode::Generate } else { Mode::Compose };
    run_simple(s, mode, op, q.wait.unwrap_or(true)).await
}
async fn op_edit(State(s): St, Query(q): Query<OpQ>, Json(op): Json<SimpleOp>) -> ApiResult<Json<JobView>> {
    let mode = if op.images.len() + op.image.is_some() as usize > 1 { Mode::MultiReference } else { Mode::Edit };
    run_simple(s, mode, op, q.wait.unwrap_or(true)).await
}
async fn op_inpaint(State(s): St, Query(q): Query<OpQ>, Json(op): Json<SimpleOp>) -> ApiResult<Json<JobView>> {
    run_simple(s, Mode::Inpaint, op, q.wait.unwrap_or(true)).await
}
async fn op_outpaint(State(s): St, Query(q): Query<OpQ>, Json(op): Json<SimpleOp>) -> ApiResult<Json<JobView>> {
    run_simple(s, Mode::Outpaint, op, q.wait.unwrap_or(true)).await
}
/// `{"image": "...", "scale": 2 | "width"/"height", "prompt"?}`: the upscaler model only.
async fn op_upscale(State(s): St, Query(q): Query<OpQ>, Json(op): Json<SimpleOp>) -> ApiResult<Json<JobView>> {
    run_simple(s, Mode::Upscale, op, q.wait.unwrap_or(true)).await
}

#[derive(Deserialize)]
struct PlanBody {
    #[serde(flatten)]
    request: GenerationRequest,
    #[serde(default)]
    workspace: Option<String>,
}

/// Dry run: resolved mode, working/output size and notes for the current inputs.
async fn plan(State(s): St, Extension(caller): Extension<Caller>, Extension(Who(me)): Extension<Who>, Json(b): Json<PlanBody>) -> ApiResult<Json<Value>> {
    if caller == Caller::Browser {
        qls_core::remote::stored_sources_only(&b.request, b.workspace.as_deref())?;
    }
    let engine = s.engine.clone();
    let ws = workspace_path(b.workspace.as_deref())?;
    let v = tokio::task::spawn_blocking(move || -> Result<Value, AppError> {
        engine.check_request_sources(&b.request, &me)?;
        let mut sizes = Vec::new();
        for src in &b.request.images {
            sizes.push(source_size(&engine, src, ws.as_deref())?);
        }
        let mask = match &b.request.mask {
            Some(m) => {
                let (img, _) = engine.resolve_source(m, ws.as_deref(), b.request.private, owner_of(&me).as_deref())?;
                let mm = imaging::mask_from_image(&img);
                Some((Size::new(mm.width(), mm.height()), imaging::mask_bbox(&mm, 16), imaging::mask_coverage(&mm, 16)))
            }
            None => None,
        };
        let p = engine.preview_plan(&b.request, sizes, mask)?;
        Ok(serde_json::to_value(p).unwrap())
    })
    .await
    .map_err(AppError::internal)??;
    Ok(Json(v))
}

fn source_size(engine: &qls_core::engine::Engine, src: &str, ws: Option<&Path>) -> Result<Size, AppError> {
    if let Some(id) = src.strip_prefix("input:") {
        let r = engine.input_store(id).get_input(id)?;
        return Ok(Size::new(r.width, r.height));
    }
    if let Some(id) = src.strip_prefix("gen:") {
        let r = engine.gen_store(id).get_generation(id)?;
        return Ok(Size::new(r.width, r.height));
    }
    // Only sizes are needed: a file path is read into the private store, which is temporary.
    let (img, _) = engine.resolve_source(src, ws, true, None)?;
    Ok(img.size())
}

// ---------------------------------------------------------------------------------------
// Events (SSE)
// ---------------------------------------------------------------------------------------

async fn events(State(s): St, Extension(caller): Extension<Caller>, Extension(Who(me)): Extension<Who>, session: Option<Extension<SessionId>>) -> Sse<impl Stream<Item = Result<SseEvent, Infallible>>> {
    let rx = s.engine.events.subscribe();
    // Each account hears its own work, and others' jobs without their content.
    let stream = tokio_stream::wrappers::BroadcastStream::new(rx)
        .filter_map(move |r| r.ok().and_then(|ev| ev.for_user(&me)))
        .map(|ev| Ok(SseEvent::default().json_data(ev).unwrap_or_default()));
    // Streams end when the service shuts down (an open browser tab would otherwise hold the
    // graceful shutdown, and with it an app update), and a browser's with its session (new
    // password, access turned off).
    let mut epoch = s.remote.epoch.subscribe();
    let st = s.clone();
    let ended = async move {
        // Sessions end for one account (a new password, removed) or all: a browser's stream
        // ends with its own; a changed role reloads the page too.
        let session_ended = async {
            match (caller, session) {
                (Caller::Browser, Some(Extension(SessionId(id)))) => {
                    let role = st.remote.sessions.user_of(&id, std::time::SystemTime::now()).and_then(|u| st.remote.users.get(&u)).map(|u| u.role);
                    while epoch.changed().await.is_ok() {
                        let now = st.remote.sessions.user_of(&id, std::time::SystemTime::now()).and_then(|u| st.remote.users.get(&u)).map(|u| u.role);
                        if now.is_none() || now != role {
                            break;
                        }
                    }
                }
                (Caller::Browser, None) => {
                    let _ = epoch.changed().await;
                }
                _ => std::future::pending::<()>().await,
            }
        };
        tokio::select! {
            _ = st.shutdown.notified() => {}
            _ = session_ended => {}
        }
    };
    Sse::new(futures_util::StreamExt::take_until(stream, ended)).keep_alive(axum::response::sse::KeepAlive::new().interval(Duration::from_secs(15)))
}

// ---------------------------------------------------------------------------------------
// Inputs
// ---------------------------------------------------------------------------------------

#[derive(Deserialize, Default)]
struct PrivateQ {
    #[serde(default)]
    private: bool,
}

/// "Check an image": what its AI markings say (provenance::check). The image is read in memory
/// and never stored (the Code of Practice's zero retention for detection).
async fn check_provenance(State(s): St, body: Bytes) -> ApiResult<Json<Value>> {
    let dir = s.engine.config().sdcpp_dir;
    let report = tokio::task::spawn_blocking(move || qls_core::provenance::check(&dir, &body)).await.map_err(AppError::internal)??;
    Ok(Json(report))
}

async fn upload_input(State(s): St, Extension(Who(me)): Extension<Who>, Query(q): Query<PrivateQ>, headers: HeaderMap, body: Bytes) -> ApiResult<Json<Value>> {
    if body.is_empty() {
        return Err(AppError::invalid("The upload was empty.").into());
    }
    let name = headers.get("x-filename").and_then(|v| v.to_str().ok()).map(|n| percent_decode(n).chars().take(200).collect::<String>());
    let store = if q.private { s.engine.private_store.clone() } else { s.engine.store.clone() };
    let owner = owner_of(&me);
    let rec = tokio::task::spawn_blocking(move || store.put_input_for(&body, name.as_deref(), None, owner.as_deref())).await.map_err(AppError::internal)??;
    Ok(Json(serde_json::to_value(rec).unwrap()))
}

#[derive(Deserialize)]
struct PathBody {
    path: String,
}

async fn import_input(State(s): St, Query(q): Query<PrivateQ>, Json(b): Json<PathBody>) -> ApiResult<Json<Value>> {
    let store = if q.private { s.engine.private_store.clone() } else { s.engine.store.clone() };
    let rec = tokio::task::spawn_blocking(move || -> Result<_, AppError> {
        let p = paths::validate_input_image(&b.path, None, &[])?;
        let bytes = std::fs::read(&p).map_err(|e| AppError::io("read the image", &p, e))?;
        let name = p.file_name().map(|n| n.to_string_lossy().into_owned());
        store.put_input(&bytes, name.as_deref(), Some(&p.to_string_lossy()))
    })
    .await
    .map_err(AppError::internal)??;
    Ok(Json(serde_json::to_value(rec).unwrap()))
}

/// Input `id`, if account `me` uploaded or used it (or is an admin).
fn visible_input(s: &AppState, id: &str, me: &UserView) -> Result<qls_core::store::InputRecord, AppError> {
    s.engine.check_source(&format!("input:{id}"), me)?;
    s.engine.input_store(id).get_input(id)
}

async fn get_input(State(s): St, Extension(Who(me)): Extension<Who>, AxPath(id): AxPath<String>) -> ApiResult<Json<Value>> {
    Ok(Json(serde_json::to_value(visible_input(&s, &id, &me)?).unwrap()))
}

/// Ends private mode for the caller's account: deletes its private inputs and results.
async fn private_clear(State(s): St, Extension(Who(me)): Extension<Who>) -> ApiResult<Json<Value>> {
    let n = s.engine.clear_private_of(&me.id)?;
    Ok(Json(json!({ "cleared": n })))
}

async fn serve_file(path: &Path, content_type: Option<&str>) -> ApiResult<Response> {
    let bytes = tokio::fs::read(path).await.map_err(|e| AppError::io("read the image", path, e))?;
    let ct = content_type.map(str::to_owned).unwrap_or_else(|| {
        match path.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).as_deref() {
            Some("png") => "image/png",
            Some("jpg") | Some("jpeg") => "image/jpeg",
            Some("webp") => "image/webp",
            Some("gif") => "image/gif",
            Some("bmp") => "image/bmp",
            Some("tif") | Some("tiff") => "image/tiff",
            _ => "application/octet-stream",
        }
        .to_string()
    });
    Ok(Response::builder()
        .header(header::CONTENT_TYPE, ct)
        .header(header::CACHE_CONTROL, "private, max-age=31536000, immutable")
        .body(Body::from(bytes))
        .unwrap())
}

async fn loras_list(State(s): St) -> Json<Value> {
    let cfg = s.engine.config();
    Json(json!({ "items": s.engine.loras(), "dir": cfg.lora_dir(), "max_active": qls_core::lora::MAX_ACTIVE }))
}

#[derive(Deserialize)]
struct LoraAddBody {
    path: String,
    /// The model (profile id) it is for; the active model when missing.
    model: Option<String>,
}

/// Loads a LoRA file the user picked: checked against the image model, then copied into
/// Kokon's LoRA folder (the user's file stays as it is).
async fn loras_add(State(s): St, Json(b): Json<LoraAddBody>) -> ApiResult<Json<Value>> {
    let p = PathBuf::from(&b.path);
    if !p.is_absolute() || !p.is_file() {
        return Err(AppError::new(ErrorCode::InvalidInput, "Choose a LoRA file (.safetensors).").into());
    }
    let engine = s.engine.clone();
    let entry = tokio::task::spawn_blocking(move || engine.add_lora(&p, b.model.as_deref(), None)).await.map_err(AppError::internal)??;
    Ok(Json(serde_json::to_value(entry).unwrap()))
}

/// Where an upload or download waits to be checked: its own folder under the LoRA folder, so the
/// file keeps its name (the LoRA's id and name come from it). Removed once it is loaded or refused.
fn lora_incoming(cfg: &qls_core::config::AppConfig) -> PathBuf {
    let n = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    cfg.lora_dir().join("incoming").join(format!("{n:x}"))
}

/// A .safetensors file name to save as, from what the page or the link gave.
fn lora_file_name(name: &str) -> qls_core::error::AppResult<String> {
    let base = name.rsplit(['/', '\\']).next().unwrap_or("").trim();
    let stem = base.strip_suffix(".safetensors").or_else(|| base.strip_suffix(".SAFETENSORS"));
    // Readable: the stem becomes the LoRA's name (its id is cleaned by `lora::new_id`).
    let clean = |s: &str| s.chars().map(|c| if c.is_control() || "<>:\"|?*".contains(c) { '-' } else { c }).take(120).collect::<String>().trim().trim_matches('.').to_string();
    match stem.map(clean) {
        Some(s) if !s.is_empty() => Ok(format!("{s}.safetensors")),
        _ => Err(AppError::invalid("Kokon only loads LoRAs in .safetensors files (.ckpt, .pt and .bin files can run code when loaded).")),
    }
}

#[derive(Deserialize)]
struct LoraUploadQ {
    model: String,
}

/// Largest LoRA file accepted from the page (the biggest Qwen-Image LoRAs are about 2.4 GB).
const LORA_UPLOAD_MAX: u64 = 6 * 1024 * 1024 * 1024;

/// A LoRA file sent from the page (Settings → LoRA → Attach a file, which also works in a
/// browser): written to disk as it arrives, then checked and copied like a picked file.
async fn loras_upload(State(s): St, Query(q): Query<LoraUploadQ>, headers: HeaderMap, body: Body) -> ApiResult<Json<Value>> {
    use tokio::io::AsyncWriteExt;
    let shown = headers.get("x-filename").and_then(|v| v.to_str().ok()).map(percent_decode).unwrap_or_default();
    let file = lora_file_name(&shown)?;
    let dir = lora_incoming(&s.engine.config());
    tokio::fs::create_dir_all(&dir).await.map_err(|e| AppError::io("create the LoRA folder", &dir, e))?;
    let path = dir.join(&file);
    let written: qls_core::error::AppResult<()> = async {
        let mut out = tokio::fs::File::create(&path).await.map_err(|e| AppError::io("save the LoRA as", &path, e))?;
        let mut stream = body.into_data_stream();
        let mut total = 0u64;
        while let Some(chunk) = futures_util::StreamExt::next(&mut stream).await {
            let chunk = chunk.map_err(|e| AppError::invalid(format!("The upload stopped: {e}")))?;
            total += chunk.len() as u64;
            if total > LORA_UPLOAD_MAX {
                return Err(AppError::invalid("This file is too large to be a LoRA."));
            }
            out.write_all(&chunk).await.map_err(|e| AppError::io("save the LoRA as", &path, e))?;
        }
        out.flush().await.map_err(|e| AppError::io("save the LoRA as", &path, e))
    }
    .await;
    let result = match written {
        Ok(()) => {
            let engine = s.engine.clone();
            let p = path.clone();
            tokio::task::spawn_blocking(move || engine.add_lora(&p, Some(&q.model), Some(PathBuf::from(shown.trim())))).await.map_err(AppError::internal)?
        }
        Err(e) => Err(e),
    };
    let _ = tokio::fs::remove_dir_all(&dir).await;
    Ok(Json(serde_json::to_value(result?).unwrap()))
}

#[derive(Deserialize)]
struct LoraHfBody {
    link: String,
    model: String,
}

async fn loras_hf_status(State(s): St) -> Json<Value> {
    let add = s.engine.lora_add.lock().unwrap().clone();
    let install = add.running.then(|| s.engine.installer.status());
    Json(json!({ "add": add, "install": install }))
}

/// Downloads a LoRA from a Hugging Face file link for one model (Settings → LoRA), with the
/// installer (resumed, checked against the SHA-256 Hugging Face gives), then loads it.
async fn loras_hf_add(State(s): St, Json(b): Json<LoraHfBody>) -> ApiResult<Json<Value>> {
    if s.engine.installer.is_running() || s.engine.hf_add.lock().unwrap().running || s.engine.lora_add.lock().unwrap().running {
        return Err(AppError::invalid("Another download is running. Try again when it has finished.").into());
    }
    let cfg = s.engine.config();
    if !cfg.profiles.iter().any(|p| p.id == b.model) {
        return Err(AppError::new(ErrorCode::NotFound, "This model is no longer installed.").into());
    }
    use qls_core::hf::{self, HfFile};
    let file = HfFile::parse(&b.link)?;
    let name = lora_file_name(&file.file_name())?;
    let (size, sha256) = hf::file_meta(&file).await?;
    let dir = lora_incoming(&cfg);
    let dest = dir.join(&name);
    let download = file.download_to(&dest, &format!("LoRA: {}", file.file_name()), size, &sha256);
    *s.engine.lora_add.lock().unwrap() = qls_core::lora::AddStatus { running: true, name: file.file_name(), model: b.model.clone(), ..Default::default() };
    let engine = s.engine.clone();
    let page = file.page();
    let on_finish = Box::new(move |complete: bool| {
        std::thread::spawn(move || {
            let result = if complete { engine.add_lora(&dest, Some(&b.model), Some(PathBuf::from(page))).map(|e| e.id) } else { Err(AppError::invalid("Stopped.")) };
            let _ = std::fs::remove_dir_all(&dir);
            let mut st = engine.lora_add.lock().unwrap();
            st.running = false;
            match result {
                Ok(id) => st.added = Some(id),
                Err(e) => st.error = Some(e.message),
            }
        });
    });
    s.engine.installer.start(cfg.sdcpp_dir.clone(), "lora", vec![download], on_finish)?;
    Ok(loras_hf_status(State(s)).await)
}

async fn loras_hf_cancel(State(s): St) -> Json<Value> {
    if s.engine.lora_add.lock().unwrap().running {
        s.engine.installer.cancel();
    }
    loras_hf_status(State(s)).await
}

async fn loras_update(State(s): St, AxPath(id): AxPath<String>, Json(b): Json<LoraPatch>) -> ApiResult<Json<Value>> {
    let entry = s.engine.update_lora(&id, b)?;
    Ok(Json(serde_json::to_value(entry).unwrap()))
}

async fn loras_remove(State(s): St, AxPath(id): AxPath<String>) -> ApiResult<Json<Value>> {
    s.engine.remove_lora(&id)?;
    Ok(Json(json!({ "removed": id })))
}

/// Every model family Kokon knows with the skill attached for it (Settings → Skills).
async fn skills_list(State(s): St) -> Json<Value> {
    let cfg = s.engine.config();
    let skills = qls_core::skills::list(&cfg);
    let families: Vec<Value> = [qls_core::config::QWEN_IMAGE_21, qls_core::config::IDEOGRAM_46, qls_core::config::KREA_2]
        .iter()
        .map(|f| {
            let installed = cfg.profiles.iter().any(|p| p.model == *f);
            let label = match *f { qls_core::config::IDEOGRAM_46 => "Ideogram 4.6", qls_core::config::KREA_2 => "Krea 2", _ => "Qwen-Image" };
            json!({ "family": f, "label": label, "installed": installed, "skill": skills.iter().find(|k| k.family == *f) })
        })
        .collect();
    Json(json!({ "families": families, "max_chars": qls_core::skills::MAX_CHARS }))
}

/// A skill file sent from the page (its name in `x-filename`), for one family.
async fn skills_attach(State(s): St, AxPath(family): AxPath<String>, headers: HeaderMap, body: axum::body::Bytes) -> ApiResult<Json<Value>> {
    if ![qls_core::config::QWEN_IMAGE_21, qls_core::config::IDEOGRAM_46, qls_core::config::KREA_2].contains(&family.as_str()) {
        return Err(AppError::invalid("Unknown model family.").into());
    }
    let name = headers.get("x-filename").and_then(|v| v.to_str().ok()).map(percent_decode).unwrap_or_else(|| "SKILL.md".into());
    let cfg = s.engine.config();
    let skill = tokio::task::spawn_blocking(move || qls_core::skills::attach(&cfg, &family, &name, &body)).await.map_err(AppError::internal)??;
    s.engine.warm_skills(&s.engine.config());
    Ok(Json(json!({ "skill": skill })))
}

async fn skills_remove(State(s): St, AxPath(family): AxPath<String>) -> ApiResult<Json<Value>> {
    qls_core::skills::remove(&s.engine.config(), &family)?;
    Ok(Json(json!({ "removed": family })))
}

async fn luts_list(State(s): St) -> Json<Value> {
    let lib = s.engine.luts();
    Json(json!({ "items": tokio::task::spawn_blocking(move || lib.list()).await.unwrap_or_default() }))
}

/// Adds a .cube file the user picked to the LUT list (copied into the data folder).
async fn luts_import(State(s): St, Json(b): Json<PathBody>) -> ApiResult<Json<Value>> {
    let p = PathBuf::from(&b.path);
    if !p.is_absolute() || !p.extension().is_some_and(|e| e.eq_ignore_ascii_case("cube")) {
        return Err(AppError::new(ErrorCode::InvalidInput, "Choose a .cube LUT file.").into());
    }
    let lib = s.engine.luts();
    let entry = tokio::task::spawn_blocking(move || lib.import(&p)).await.map_err(AppError::internal)??;
    Ok(Json(serde_json::to_value(entry).unwrap()))
}

async fn luts_remove(State(s): St, AxPath(name): AxPath<String>) -> ApiResult<Json<Value>> {
    s.engine.luts().remove(&name)?;
    Ok(Json(json!({ "removed": name })))
}

#[derive(Deserialize)]
struct LutPreviewQ {
    source: String,
    #[serde(default = "default_preview_side")]
    max: u32,
}

fn default_preview_side() -> u32 {
    2048
}

/// The LUT on an image, reduced, for the live preview.
async fn luts_preview(State(s): St, Extension(Who(me)): Extension<Who>, AxPath(name): AxPath<String>, Query(q): Query<LutPreviewQ>) -> ApiResult<Response> {
    s.engine.check_source(&q.source, &me)?;
    let engine = s.engine.clone();
    let (bytes, ct) = tokio::task::spawn_blocking(move || engine.lut_preview(&q.source, &name, q.max)).await.map_err(AppError::internal)??;
    Ok(Response::builder().header(header::CONTENT_TYPE, ct).header(header::CACHE_CONTROL, "no-store").body(Body::from(bytes)).unwrap())
}

#[derive(Deserialize)]
struct LutApplyBody {
    source: String,
    #[serde(default = "default_intensity")]
    intensity: f32,
    #[serde(default)]
    private: bool,
    /// The app's project title (see `GenerationRequest::project`).
    #[serde(default)]
    project: Option<String>,
}

fn default_intensity() -> f32 {
    1.0
}

/// Saves the image with the LUT applied as a new version (the source is kept).
async fn luts_apply(State(s): St, Extension(Who(me)): Extension<Who>, AxPath(name): AxPath<String>, Json(b): Json<LutApplyBody>) -> ApiResult<Json<Value>> {
    s.engine.check_source(&b.source, &me)?;
    let engine = s.engine.clone();
    let owner = owner_of(&me);
    let rec = tokio::task::spawn_blocking(move || engine.apply_lut(&b.source, &name, b.intensity, b.private, b.project.as_deref(), owner.as_deref())).await.map_err(AppError::internal)??;
    Ok(Json(serde_json::to_value(rec).unwrap()))
}

async fn input_image(State(s): St, Extension(Who(me)): Extension<Who>, AxPath(id): AxPath<String>) -> ApiResult<Response> {
    let store = s.engine.input_store(&id);
    let r = visible_input(&s, &id, &me)?;
    if r.format == "heic" {
        return serve_file(&store.input_display_path(&id), Some("image/jpeg")).await;
    }
    serve_file(Path::new(&r.path), None).await
}

async fn input_thumb(State(s): St, Extension(Who(me)): Extension<Who>, AxPath(id): AxPath<String>) -> ApiResult<Response> {
    let store = s.engine.input_store(&id);
    visible_input(&s, &id, &me)?;
    serve_file(&store.input_thumb_path(&id), Some("image/jpeg")).await
}

/// A screen-sized copy of `src` for the browser's stage, made once (`qls_core::store::preview`).
async fn serve_preview(src: PathBuf, stem: PathBuf) -> ApiResult<Response> {
    let (p, ct) = tokio::task::spawn_blocking(move || qls_core::store::preview(&src, &stem)).await.map_err(AppError::internal)??;
    serve_file(&p, Some(ct)).await
}

async fn input_preview(State(s): St, Extension(Who(me)): Extension<Who>, AxPath(id): AxPath<String>) -> ApiResult<Response> {
    let store = s.engine.input_store(&id);
    let r = visible_input(&s, &id, &me)?;
    // From the JPEG kept for display, as `input_image` serves it.
    let src = if r.format == "heic" { store.input_display_path(&id) } else { PathBuf::from(&r.path) };
    serve_preview(src, store.input_preview_path(&id)).await
}

// ---------------------------------------------------------------------------------------
// Gallery
// ---------------------------------------------------------------------------------------

/// The caller's results; an admin's are everyone's, or one account's with `?owner=<id>`.
async fn gallery_list(State(s): St, Extension(Who(me)): Extension<Who>, Query(mut q): Query<ListQuery>, axum::extract::RawQuery(raw): axum::extract::RawQuery) -> ApiResult<Json<Value>> {
    let asked = raw.as_deref().unwrap_or("").split('&').find_map(|kv| kv.strip_prefix("owner=")).map(|o| percent_decode(o)).filter(|o| !o.is_empty() && o != "all");
    q.owner = if me.is_admin() { asked } else { Some(me.id.clone()) };
    let (items, total) = s.engine.store.list_generations(&q)?;
    Ok(Json(json!({ "items": items, "total": total })))
}

async fn gallery_get(State(s): St, Extension(Who(me)): Extension<Who>, AxPath(id): AxPath<String>) -> ApiResult<Json<GenerationRecord>> {
    Ok(Json(visible_gen(&s, &id, &me)?))
}

#[derive(Deserialize)]
struct PatchBody {
    favorite: Option<bool>,
    /// Left out of the gallery list (layers lab steps).
    #[serde(default)]
    hidden: Option<bool>,
}

async fn gallery_patch(State(s): St, Extension(Who(me)): Extension<Who>, AxPath(id): AxPath<String>, Json(b): Json<PatchBody>) -> ApiResult<Json<GenerationRecord>> {
    let rec = visible_gen(&s, &id, &me)?;
    // The examples are everyone's: a favourite or hidden flag on one would change it for all.
    if rec.is_example() && !me.is_admin() {
        return Err(AppError::new(ErrorCode::Forbidden, "Only an admin can change an example.").into());
    }
    let owner = rec.owner;
    let store = s.engine.gen_store(&id);
    if let Some(f) = b.favorite {
        store.set_favorite(&id, f)?;
        let _ = s.engine.events.send(qls_core::engine::Event::Gallery { id: id.clone(), change: "updated", owner: owner.clone() });
    }
    if let Some(h) = b.hidden {
        store.set_hidden(&id, h)?;
        let _ = s.engine.events.send(qls_core::engine::Event::Gallery { id: id.clone(), change: "updated", owner: owner.clone() });
    }
    Ok(Json(store.get_generation(&id)?))
}

#[derive(Deserialize)]
struct LayersBody {
    /// The flattened image ("input:<id>").
    image: String,
    /// The image the layers were split from.
    #[serde(default)]
    from: Option<String>,
    #[serde(default)]
    private: bool,
    /// The app's project title (see `GenerationRequest::project`).
    #[serde(default)]
    project: Option<String>,
}

/// The layers lab's image, saved to the gallery (its steps are hidden there).
async fn gallery_save_layers(State(s): St, Extension(Who(me)): Extension<Who>, Json(b): Json<LayersBody>) -> ApiResult<Json<GenerationRecord>> {
    s.engine.check_source(&b.image, &me)?;
    if let Some(f) = &b.from {
        s.engine.check_source(f, &me)?;
    }
    let engine = s.engine.clone();
    let owner = owner_of(&me);
    let rec = tokio::task::spawn_blocking(move || engine.save_layers(&b.image, b.from.as_deref(), b.private, b.project.as_deref(), owner.as_deref())).await.map_err(AppError::internal)??;
    Ok(Json(rec))
}

async fn gallery_delete(State(s): St, Extension(Who(me)): Extension<Who>, AxPath(id): AxPath<String>) -> ApiResult<Json<Value>> {
    let rec = visible_gen(&s, &id, &me)?;
    // The examples are everyone's: only an admin removes one.
    if rec.is_example() && !me.is_admin() {
        return Err(AppError::new(ErrorCode::Forbidden, "Only an admin can remove an example.").into());
    }
    let out = s.engine.output_root(&id);
    s.engine.gen_store(&id).delete_generation(&id, &out)?;
    let _ = s.engine.events.send(qls_core::engine::Event::Gallery { id: id.clone(), change: "deleted", owner: rec.owner });
    Ok(Json(json!({ "deleted": id })))
}

async fn gallery_image(State(s): St, Extension(Who(me)): Extension<Who>, AxPath(id): AxPath<String>) -> ApiResult<Response> {
    let r = visible_gen(&s, &id, &me)?;
    serve_file(Path::new(&r.file_path), None).await
}

/// The result before the upscaler enlarged it, when it was kept.
async fn gallery_original(State(s): St, Extension(Who(me)): Extension<Who>, AxPath(id): AxPath<String>) -> ApiResult<Response> {
    let r = visible_gen(&s, &id, &me)?;
    let p = r.pipeline.and_then(|p| p.original_path).ok_or_else(|| AppError::new(ErrorCode::NotFound, "This image has no pre-upscale original."))?;
    serve_file(Path::new(&p), Some("image/png")).await
}

async fn gallery_thumb(State(s): St, Extension(Who(me)): Extension<Who>, AxPath(id): AxPath<String>) -> ApiResult<Response> {
    let store = s.engine.gen_store(&id);
    let r = visible_gen(&s, &id, &me)?;
    let p = store.thumb_path(&id);
    if !p.is_file() {
        return serve_file(Path::new(&r.file_path), None).await;
    }
    serve_file(&p, Some("image/jpeg")).await
}

async fn gallery_preview(State(s): St, Extension(Who(me)): Extension<Who>, AxPath(id): AxPath<String>) -> ApiResult<Response> {
    let store = s.engine.gen_store(&id);
    let r = visible_gen(&s, &id, &me)?;
    serve_preview(PathBuf::from(&r.file_path), store.preview_path(&id)).await
}

#[derive(Deserialize)]
struct ExportBody {
    path: String,
    #[serde(default)]
    overwrite: bool,
    /// Save the pre-upscale original instead of the result.
    #[serde(default)]
    original: bool,
}

/// "Save as" from the desktop app (path chosen in the native dialog, which already
/// confirmed any overwrite). Format follows the extension.
async fn gallery_export(State(s): St, Extension(Who(me)): Extension<Who>, AxPath(id): AxPath<String>, Json(b): Json<ExportBody>) -> ApiResult<Json<Value>> {
    let rec = visible_gen(&s, &id, &me)?;
    let saved = tokio::task::spawn_blocking(move || -> Result<PathBuf, AppError> {
        let mut target = paths::normalize(&b.path, None)?;
        let ext = target.extension().map(|e| e.to_string_lossy().to_ascii_lowercase());
        let fmt = match ext.as_deref() {
            Some("jpg") | Some("jpeg") => qls_core::planner::OutputFormat::Jpeg,
            Some("webp") => qls_core::planner::OutputFormat::Webp,
            Some("png") => qls_core::planner::OutputFormat::Png,
            _ => {
                target.set_extension("png");
                qls_core::planner::OutputFormat::Png
            }
        };
        let source = if b.original {
            rec.pipeline.as_ref().and_then(|p| p.original_path.clone()).ok_or_else(|| AppError::new(ErrorCode::NotFound, "This image has no pre-upscale original."))?
        } else {
            rec.file_path.clone()
        };
        if Path::new(&source) == target {
            return Ok(target);
        }
        if !b.overwrite {
            target = paths::unique_path(target, &[]);
        }
        let img = imaging::load_image(Path::new(&source))?;
        let bytes = qls_core::engine::encode_output(&img.pixels, fmt, &rec, img.icc_profile.as_deref())?;
        qls_core::engine::write_atomic(&target, &bytes)?;
        Ok(target)
    })
    .await
    .map_err(AppError::internal)??;
    Ok(Json(json!({ "path": saved })))
}

/// Adds the bundled example projects (first launch, or Settings) and lists them.
/// The projects account `me` sees: its own; an admin's, everyone's.
fn projects_of(s: &AppState, me: &UserView) -> Vec<Project> {
    s.engine.projects.list().into_iter().filter(|p| me.can_see(p.meta.owner.as_deref())).collect()
}

async fn projects_list(State(s): St, Extension(Who(me)): Extension<Who>) -> Json<Value> {
    Json(json!({ "projects": projects_of(&s, &me) }))
}

async fn projects_get(State(s): St, Extension(Who(me)): Extension<Who>, AxPath(id): AxPath<String>) -> ApiResult<Json<Value>> {
    Ok(Json(serde_json::to_value(visible_project(&s, &id, &me)?).unwrap()))
}

/// Every version's record in one answer (a browser opening the project).
async fn projects_records(State(s): St, Extension(Who(me)): Extension<Who>, AxPath(id): AxPath<String>) -> ApiResult<Json<Value>> {
    visible_project(&s, &id, &me)?;
    let engine = s.engine.clone();
    let r = tokio::task::spawn_blocking(move || engine.project_records(&id)).await.map_err(AppError::internal)?;
    let r = r.ok_or_else(|| AppError::new(ErrorCode::NotFound, "No such project."))?;
    Ok(Json(serde_json::to_value(r).unwrap()))
}

#[derive(Deserialize)]
struct ProjectPut {
    project: Project,
    /// The versions this device knew (see `projects.rs`).
    #[serde(default)]
    known: HashSet<String>,
}

/// Saves a device's copy of a project; answers with the merged one.
/// A new project is the caller's; an existing one stays its owner's (only they or an admin save it).
async fn projects_put(State(s): St, Extension(Who(me)): Extension<Who>, AxPath(id): AxPath<String>, Json(mut b): Json<ProjectPut>) -> ApiResult<Json<Value>> {
    if s.engine.projects.get(&id).is_some() {
        visible_project(&s, &id, &me)?;
    }
    b.project.meta.owner = owner_of(&me);
    let engine = s.engine.clone();
    let (p, change) = tokio::task::spawn_blocking(move || engine.projects.put(&id, b.project, &b.known)).await.map_err(AppError::internal)??;
    s.engine.emit_projects(vec![change]);
    Ok(Json(serde_json::to_value(p).unwrap()))
}

async fn projects_delete(State(s): St, Extension(Who(me)): Extension<Who>, AxPath(id): AxPath<String>) -> ApiResult<Json<Value>> {
    visible_project(&s, &id, &me)?;
    let engine = s.engine.clone();
    let key = id.clone();
    let change = tokio::task::spawn_blocking(move || engine.projects.delete(&key, qls_core::engine::now_ms())).await.map_err(AppError::internal)??;
    s.engine.emit_projects(vec![change]);
    Ok(Json(json!({ "deleted": id })))
}

#[derive(Deserialize)]
struct ProjectImport {
    projects: Vec<Project>,
}

/// A device's project list from before 0.11 (its browser storage), merged in once.
async fn projects_import(State(s): St, Extension(Who(me)): Extension<Who>, Json(b): Json<ProjectImport>) -> ApiResult<Json<Value>> {
    // New projects are the caller's; another account's project of the same id is left alone.
    let list: Vec<Project> = b
        .projects
        .into_iter()
        .filter(|p| s.engine.projects.get(&p.meta.id).is_none_or(|stored| me.can_see(stored.meta.owner.as_deref())))
        .map(|mut p| {
            p.meta.owner = owner_of(&me);
            p
        })
        .collect();
    let engine = s.engine.clone();
    let changes = tokio::task::spawn_blocking(move || engine.projects.import(list)).await.map_err(AppError::internal)??;
    let n = changes.len();
    s.engine.emit_projects(changes);
    Ok(Json(json!({ "changed": n, "projects": projects_of(&s, &me) })))
}

async fn install_examples(State(s): St, Extension(Who(me)): Extension<Who>) -> ApiResult<Json<Value>> {
    let engine = s.engine.clone();
    let owner = owner_of(&me);
    let projects = tokio::task::spawn_blocking(move || engine.install_examples(owner.as_deref())).await.map_err(AppError::internal)??;
    Ok(Json(json!({ "projects": projects })))
}

async fn image_info(Json(b): Json<PathBody>) -> ApiResult<Json<Value>> {
    let v = tokio::task::spawn_blocking(move || -> Result<Value, AppError> {
        let p = paths::validate_input_image(&b.path, None, &[])?;
        let bytes = std::fs::read(&p).map_err(|e| AppError::io("read the image", &p, e))?;
        let img = imaging::decode_image(&bytes)?;
        let size = img.size();
        let meta = GenerationRecord::from_png_text(&img.text);
        let parameters = img.text.iter().find(|(k, _)| k == "parameters").map(|(_, v)| v.clone());
        Ok(json!({
            "path": p, "width": size.width, "height": size.height, "aspect_ratio": aspect_label(size),
            "aspect_value": (size.width as f64 / size.height as f64 * 10000.0).round() / 10000.0,
            "file_type": img.format, "file_size": bytes.len(), "exif_orientation": img.exif_orientation,
            "has_transparency": img.has_transparency, "has_icc_profile": img.icc_profile.is_some(),
            "generation": meta, "parameters": parameters,
        }))
    })
    .await
    .map_err(AppError::internal)??;
    Ok(Json(v))
}

// ---------------------------------------------------------------------------------------
// Sessions / lifecycle
// ---------------------------------------------------------------------------------------

#[derive(Deserialize)]
struct HeartbeatBody {
    client_id: String,
    #[serde(default)]
    kind: Option<String>,
    #[serde(default)]
    pid: Option<u32>,
}

async fn heartbeat(State(s): St, Extension(caller): Extension<Caller>, Json(b): Json<HeartbeatBody>) -> Json<Value> {
    // A browser holds its lease by heartbeat only, and never as the desktop window.
    let (kind, pid) = match caller {
        Caller::Local => (b.kind.unwrap_or_else(|| "client".into()), b.pid),
        Caller::Browser => ("web".to_string(), None),
    };
    s.leases.lock().unwrap().insert(b.client_id.chars().take(80).collect(), Lease { kind, last_seen: Instant::now(), pid });
    *s.exit_deadline.lock().unwrap() = None;
    s.quick_exit.store(false, std::sync::atomic::Ordering::Relaxed);
    Json(json!({ "ok": true, "ttl_s": crate::LEASE_TTL.as_secs() }))
}

async fn release(State(s): St, Json(b): Json<HeartbeatBody>) -> Json<Value> {
    let (removed, remaining, ui_remaining) = {
        let mut l = s.leases.lock().unwrap();
        let removed = l.remove(&b.client_id);
        (removed, crate::holding_clients(&s, &l), l.values().any(|l| l.kind == "ui"))
    };
    if let Some(lease) = removed {
        tracing::info!("client {} ({}) released", b.client_id, lease.kind);
        // The desktop app closed: cancel its jobs and exit promptly instead of finishing
        // them and waiting out the idle grace with the model still in VRAM.
        crate::client_left(&s, &lease.kind, ui_remaining, remaining);
    }
    Json(json!({ "ok": true, "remaining_clients": remaining }))
}

// ---------------------------------------------------------------------------------------
// Access from other devices (desktop app Settings; never from a browser)
// ---------------------------------------------------------------------------------------

async fn remote_status(State(s): St) -> Json<Value> {
    Json(web::status_json(&s))
}

#[derive(Deserialize)]
struct RemoteBody {
    enabled: bool,
    port: Option<u16>,
}

async fn remote_set(State(s): St, Json(b): Json<RemoteBody>) -> ApiResult<Json<Value>> {
    if b.enabled && !s.remote.password_set() {
        return Err(AppError::invalid("Set a password first.").into());
    }
    let port = b.port.unwrap_or(s.engine.config().remote_port);
    s.engine.set_remote(b.enabled, port)?;
    web::sync_listener(&s);
    Ok(Json(web::status_json(&s)))
}

#[derive(Deserialize)]
struct PasswordBody {
    password: String,
}

/// Sets or changes the password; every browser signs in again.
async fn remote_password(State(s): St, Json(b): Json<PasswordBody>) -> ApiResult<Json<Value>> {
    let r = s.clone();
    tokio::task::spawn_blocking(move || r.remote.set_password(&b.password)).await.map_err(AppError::internal)??;
    tracing::info!("password for other devices changed");
    web::sync_listener(&s);
    Ok(Json(web::status_json(&s)))
}

/// Removes the password and closes access from other devices.
async fn remote_password_clear(State(s): St) -> ApiResult<Json<Value>> {
    s.remote.clear_password()?;
    let port = s.engine.config().remote_port;
    s.engine.set_remote(false, port)?;
    web::sync_listener(&s);
    Ok(Json(web::status_json(&s)))
}

async fn shutdown(State(s): St) -> Json<Value> {
    s.shutdown.notify_waiters();
    Json(json!({ "ok": true }))
}

/// Decodes %XX escapes (file names are sent URI-encoded in a header).
fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let Ok(v) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

// ---------------------------------------------------------------------------------------
// The user's own model files (#14)
// ---------------------------------------------------------------------------------------

/// Saves `cfg`; restarts an idle server of ours when the model changed.
async fn save_and_restart(s: &AppState, cfg: AppConfig) -> ApiResult<()> {
    let restart = s.engine.set_config(cfg)?;
    let st = s.engine.server.status();
    if restart && st.owned && st.state != qls_core::process::ServerState::Stopped && !s.engine.has_pending_work() {
        s.engine.server.stop().await;
        s.engine.emit_server();
    }
    Ok(())
}

/// Downloads the texture-fix VAE (#21) into the app's folder and makes the active model use
/// it (progress in `/setup/install`). The server holds the old file open, so it restarts once
/// idle; then the original VAE in the app's folder is deleted if no profile uses it. The user's
/// own VAE is never deleted.
async fn models_improve_vae(State(s): St) -> ApiResult<Json<Value>> {
    let dir = s.engine.config().sdcpp_dir;
    let engine = s.engine.clone();
    let on_finish = Box::new(move |complete: bool| {
        if !complete {
            return;
        }
        let mut c = engine.config();
        c.use_improved_vae();
        let restart = match engine.set_config(c) {
            Ok(r) => r,
            Err(e) => return tracing::error!("could not switch to the new VAE: {}", e.message),
        };
        tracing::info!("switched to the texture-fix VAE");
        tokio::spawn(async move {
            if restart {
                while engine.has_pending_work() {
                    tokio::time::sleep(Duration::from_secs(2)).await;
                }
                let st = engine.server.status();
                if st.owned && st.state != qls_core::process::ServerState::Stopped {
                    engine.server.stop().await;
                    engine.emit_server();
                }
            }
            let e = engine.clone();
            let _ = tokio::task::spawn_blocking(move || e.remove_unused_original_vae()).await;
        });
    });
    s.engine.installer.start(dir, "vae", vec![catalog::VAE], on_finish)?;
    Ok(Json(serde_json::to_value(s.engine.installer.status()).unwrap()))
}

/// Downloads the Q4_K_M image model into the app's folder and makes the active model use it
/// (progress in `/setup/install`), like [`models_improve_vae`]: the server restarts once idle,
/// then the Q4_K in the app's folder is deleted if no profile uses it. The user's own files are
/// never deleted.
async fn models_new_dit(State(s): St) -> ApiResult<Json<Value>> {
    let dir = s.engine.config().sdcpp_dir;
    let engine = s.engine.clone();
    let on_finish = Box::new(move |complete: bool| {
        if !complete {
            return;
        }
        let mut c = engine.config();
        c.use_new_dit();
        let restart = match engine.set_config(c) {
            Ok(r) => r,
            Err(e) => return tracing::error!("could not switch to the Q4_K_M image model: {}", e.message),
        };
        tracing::info!("switched to the Q4_K_M image model");
        tokio::spawn(async move {
            if restart {
                while engine.has_pending_work() {
                    tokio::time::sleep(Duration::from_secs(2)).await;
                }
                let st = engine.server.status();
                if st.owned && st.state != qls_core::process::ServerState::Stopped {
                    engine.server.stop().await;
                    engine.emit_server();
                }
            }
            let e = engine.clone();
            let _ = tokio::task::spawn_blocking(move || e.remove_unused_old_dit()).await;
        });
    });
    s.engine.installer.start(dir, "dit", vec![catalog::TURBO_Q4_K_M], on_finish)?;
    Ok(Json(serde_json::to_value(s.engine.installer.status()).unwrap()))
}

/// Settings → Models → Add from Hugging Face: the progress of the last model added.
async fn models_hf_status(State(s): St) -> Json<Value> {
    let add = s.engine.hf_add.lock().unwrap().clone();
    Json(
        json!({ "add": add, "install": s.engine.installer.status(), "hasToken": qls_core::hf::has_token() }),
    )
}

#[derive(Deserialize)]
struct HfTokenBody {
    token: Option<String>,
}

/// Saves the admin's Hugging Face token (null deletes it). It is never sent back.
async fn models_hf_token(State(s): St, Json(b): Json<HfTokenBody>) -> ApiResult<Json<Value>> {
    qls_core::hf::set_token(&qls_core::config::data_dir(), b.token.as_deref())?;
    Ok(models_hf_status(State(s)).await)
}

/// Stops the model being added: its download, or its conversion to GGUF.
async fn models_hf_cancel(State(s): St) -> Json<Value> {
    let st = s.engine.hf_add.lock().unwrap().clone();
    if st.running {
        s.engine
            .hf_stop
            .store(true, std::sync::atomic::Ordering::SeqCst);
        if st.stage == "download" {
            s.engine.installer.cancel();
        }
    }
    models_hf_status(State(s)).await
}

/// A model being added: what to do once its files are downloaded.
struct HfJob {
    official: qls_core::config::ModelProfile,
    id: String,
    name: String,
    model: String,
    files: Vec<(Role, PathBuf)>,
    convert: Option<qls_core::hf::ConvertPlan>,
    links: Vec<String>,
    schedule: qls_core::config::Schedule,
}

/// Downloads a model from Hugging Face links (hf.rs) and, once every file is there, converted
/// and checked, adds it as a model any user can pick. Files without a link are the official ones.
async fn models_hf_add(
    State(s): St,
    Json(b): Json<qls_core::hf::AddRequest>,
) -> ApiResult<Json<Value>> {
    use qls_core::hf::{self, HfFile, PlannedFile};
    if s.engine.installer.is_running() || s.engine.hf_add.lock().unwrap().running {
        return Err(
            AppError::invalid("A download is already running. Wait for it to finish.").into(),
        );
    }
    let cfg = s.engine.config();
    let dir = cfg.sdcpp_dir.clone();
    // The shared files (Qwen3-VL text encoder, its vision file, Qwen-Image's VAE) are where
    // the official model keeps them, whether or not it is in the list.
    let official = qls_core::config::ModelProfile::official(&cfg.sdcpp_dir, cfg.preset());
    let vram = s.engine.vram_mib();
    let mut name = b.name.trim().to_string();
    let link = |l: &Option<String>| {
        l.as_deref()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(str::to_string)
    };
    let (model, files, convert, license, links, schedule) =
        if let Some((repo, revision)) = hf::parse_repo_link(&b.diffusion) {
            // A repository: Kokon picks its files.
            let info = hf::repo_info(&repo, &revision).await?;
        if info.is_gated() && !hf::has_token() {
            return Err(hf::access_error(403, &repo).into());
        }
            let plan = hf::plan_repo(
                &info,
                &dir.join(hf::DIR).join(repo.replace('/', "--")),
                vram,
            )?;
            if name.is_empty() {
                name = plan.name.clone();
            }
            // Checks access before anything downloads (a gated model: the token and its license).
            hf::file_meta(&plan.files[0].file).await?;
            (
                plan.model,
                plan.files,
                plan.convert,
                plan.license,
                vec![b.diffusion.trim().to_string()],
                plan.schedule,
            )
        } else {
            let mut files: Vec<PlannedFile> = Vec::new();
            let mut links = Vec::new();
            for (role, l) in [
                (Role::Diffusion, Some(b.diffusion.clone())),
                (Role::Vae, b.vae.clone()),
                (Role::TextEncoder, b.text_encoder.clone()),
                (Role::VisionProjector, b.vision_projector.clone()),
            ] {
                if let Some(l) = link(&l) {
                    let file = HfFile::parse(&l)?;
                    let (size, sha256) = hf::file_meta(&file).await?;
                    let dest = file.dest(&dir);
                    files.push(PlannedFile {
                        role,
                        file,
                        size,
                        sha256,
                        dest,
                    });
                    links.push(l);
                }
            }
            // A diffusion model in .safetensors becomes a GGUF the engine loads in less memory.
            let convert = files
                .iter()
                .find(|f| {
                    f.role == Role::Diffusion
                        && f.dest
                            .extension()
                            .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
                })
                .map(|f| {
                    let (quant, quant_args) =
                        hf::quantization(qls_core::config::QWEN_IMAGE_21, f.size, vram);
                    let stem = f
                        .dest
                        .file_stem()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .into_owned();
                    hf::ConvertPlan {
                        input: f.dest.clone(),
                        sources: vec![f.dest.clone()],
                        output: f.dest.with_file_name(format!("{stem}-{quant}.gguf")),
                        quant_args,
                        quant,
                    }
                });
            let schedule = hf::qwen_schedule(&b.diffusion);
            (
                qls_core::config::QWEN_IMAGE_21.to_string(),
                files,
                convert,
                None,
                links,
                schedule,
            )
        };
    if name.is_empty() || name.chars().count() > 80 {
        return Err(AppError::invalid("Name the model (up to 80 characters).").into());
    }
    if cfg
        .profiles
        .iter()
        .any(|p| p.display_name.eq_ignore_ascii_case(&name))
    {
        return Err(AppError::invalid(format!("A model named {name} already exists.")).into());
    }
    if !files.iter().any(|f| f.role == Role::Diffusion) {
        return Err(AppError::invalid(
            "Paste the link of the diffusion model file, or of its repository.",
        )
        .into());
    }
    let has = |r: Role| files.iter().any(|f| f.role == r);
    // Files without a link: the shared ones, downloaded with the model when missing (from
    // Hugging Face, checked like the official files). Ideogram 4.6 uses the same Qwen3-VL text
    // encoder, without the vision file.
    // Krea 2 has its own: the Wan 2.1 VAE and Qwen3-VL 4B (catalog.rs).
    let ideogram = model == qls_core::config::IDEOGRAM_46;
    let krea = model == qls_core::config::KREA_2;
    let mut official = official;
    let mut shared = vec![];
    if krea {
        official.vae = catalog::KREA2_VAE.path(&dir);
        official.text_encoder = catalog::KREA2_TEXT_ENCODER.path(&dir);
        official.vision_projector = None;
        if !has(Role::Vae) {
            shared.push(catalog::KREA2_VAE);
        }
        if !has(Role::TextEncoder) {
            shared.push(catalog::KREA2_TEXT_ENCODER);
        }
    } else {
        if !has(Role::Vae) {
            shared.push(catalog::official_vae(&dir));
        }
        if !has(Role::TextEncoder) {
            shared.push(cfg.preset().text_encoder);
            if !ideogram {
                shared.push(catalog::VISION_PROJECTOR);
            }
        }
    }
    let mut downloads: Vec<catalog::Download> = shared.into_iter().filter(|d| !d.is_present(&dir)).collect();
    downloads.extend(files.iter().map(|f| f.file.download_to(&f.dest, &format!("{name}: {}", f.role.label()), f.size, &f.sha256)));
    let taken: Vec<&str> = cfg.profiles.iter().map(|p| p.id.as_str()).collect();
    let id = hf::profile_id(&name, &taken);
    *s.engine.hf_add.lock().unwrap() = hf::AddStatus {
        name: name.clone(),
        running: true,
        stage: "download".into(),
        quant: convert.as_ref().map(|c| c.quant.clone()),
        license,
        ..Default::default()
    };
    s.engine
        .hf_stop
        .store(false, std::sync::atomic::Ordering::SeqCst);

    let engine = s.engine.clone();
    let job = HfJob {
        official,
        id,
        name,
        model,
        files: files.iter().map(|f| (f.role, f.dest.clone())).collect(),
        convert,
        links,
        schedule,
    };
    // On its own thread: the conversion takes minutes and must not hold the installer's task.
    let on_finish = Box::new(move |complete: bool| {
        std::thread::spawn(move || finish_hf_add(&engine, complete, job));
    });
    s.engine.installer.start(dir, "hf", downloads, on_finish)?;
    Ok(models_hf_status(State(s)).await)
}

/// After the download: converts, checks and adds the model, or records why not.
fn finish_hf_add(engine: &Arc<qls_core::engine::Engine>, complete: bool, job: HfJob) {
    let stopped = || engine.hf_stop.load(std::sync::atomic::Ordering::SeqCst);
    let downloaded: Vec<PathBuf> = job.files.iter().map(|(_, p)| p.clone()).collect();
    let result = if complete {
        convert_and_add(engine, job)
    } else {
        Err(HfFailure::Remove("The download did not finish.".into()))
    };
    let mut st = engine.hf_add.lock().unwrap();
    st.running = false;
    match result {
        Ok(id) => st.profile = Some(id),
        Err(f) => {
            let (msg, remove) = match f {
                HfFailure::Remove(m) => (m, complete || stopped()),
                HfFailure::Keep(m) => (m, false),
            };
            tracing::warn!("adding a model from Hugging Face failed: {msg}");
            st.error = Some(if stopped() { "Stopped.".into() } else { msg });
            drop(st);
            // Files of a model that can't be used go, unless another model uses them.
            if remove {
                remove_unused_hf_files(engine, downloaded);
            }
        }
    }
}

enum HfFailure {
    /// The downloaded files are deleted.
    Remove(String),
    /// They are kept, so adding the model again only redoes the conversion.
    Keep(String),
}

fn convert_and_add(
    engine: &Arc<qls_core::engine::Engine>,
    mut job: HfJob,
) -> Result<String, HfFailure> {
    if let Some(c) = job.convert.take() {
        engine.hf_add.lock().unwrap().stage = "convert".into();
        if c.sources.len() > 1 {
            qls_core::hf::write_index(&c.input, &c.sources)
                .map_err(|e| HfFailure::Keep(e.message))?;
        }
        let e = engine.clone();
        let res = qls_core::convert::run(
            &engine.config().engine_dir(),
            &c.input,
            &c.output,
            &c.quant_args,
            &engine.hf_stop,
            move |d, t| {
                let mut st = e.hf_add.lock().unwrap();
                (st.convert_done, st.convert_total) = (d, t);
            },
        );
        if c.input != c.sources[0] {
            let _ = std::fs::remove_file(&c.input);
        }
        if let Err(e) = res {
            let stopped = engine.hf_stop.load(std::sync::atomic::Ordering::SeqCst);
            let msg = if stopped {
                e.message
            } else {
                format!(
                    "{} The downloaded files are kept: add the model again to retry.",
                    e.message
                )
            };
            return Err(if stopped {
                HfFailure::Remove(msg)
            } else {
                HfFailure::Keep(msg)
            });
        }
        // Krea 2: the engine's own tensor names (krea2.rs), before the downloads go.
        if job.model == qls_core::config::KREA_2 {
            qls_core::krea2::use_native_names(&c.output).map_err(|e| {
                HfFailure::Keep(format!("Could not finish the converted model: {e}."))
            })?;
        }
        for f in &c.sources {
            let _ = std::fs::remove_file(f);
        }
        job.files.retain(|(r, _)| *r != Role::Diffusion);
        job.files.push((Role::Diffusion, c.output.clone()));
    }
    add_hf_profile(engine, &job).map_err(|e| {
        remove_unused_hf_files(engine, job.files.iter().map(|(_, p)| p.clone()).collect());
        HfFailure::Keep(e)
    })
}

/// Checks the downloaded files and saves them as a new model. Returns its profile id.
fn add_hf_profile(engine: &qls_core::engine::Engine, job: &HfJob) -> Result<String, String> {
    use qls_core::config::{IDEOGRAM_46, ProfileCapabilities, RecommendedSettings};
    let files = &job.files;
    let official = &job.official;
    let file = |r: Role| files.iter().find(|(x, _)| *x == r).map(|(_, p)| p.clone());
    let mut te_vision = false;
    for (role, path) in files {
        let vision = modelfile::check_for(path, *role, &job.model).map_err(|e| e.message)?;
        if *role == Role::TextEncoder {
            te_vision = vision;
        }
    }
    let te = file(Role::TextEncoder);
    let ideogram = job.model == IDEOGRAM_46;
    let krea = job.model == qls_core::config::KREA_2;
    let vision = match (&te, te_vision) {
        _ if ideogram || krea => None,
        (Some(_), true) => None,
        _ => file(Role::VisionProjector).or_else(|| official.vision_projector.clone()),
    };
    let mut profile = qls_core::config::ModelProfile {
        id: job.id.clone(),
        display_name: job.name.clone(),
        model: job.model.clone(),
        source: qls_core::config::ProfileSource::User,
        scan_dir: None,
        diffusion_model: file(Role::Diffusion).ok_or("no diffusion model")?,
        vae: file(Role::Vae).unwrap_or_else(|| official.vae.clone()),
        text_encoder: te.unwrap_or_else(|| official.text_encoder.clone()),
        vision_projector: vision,
        links: job.links.clone(),
        ..official.clone()
    };
    if ideogram {
        // Edits work too (Ideogram 4.6's reference images); no transparent output.
        profile.recommended_settings = RecommendedSettings::ideogram_46();
        profile.capabilities = ProfileCapabilities { alpha: false, ..Default::default() };
    } else if krea {
        // New images only (its edits need community LoRAs), Turbo's 8 steps.
        profile.recommended_settings = RecommendedSettings::krea_2();
        profile.capabilities = ProfileCapabilities::text_to_image_only();
    } else {
        profile.recommended_settings = RecommendedSettings { schedule: job.schedule.clone(), ..Default::default() };
    }
    let mut c = engine.config();
    c.profiles.push(profile);
    engine.set_config(c).map_err(|e| e.message)?;
    tracing::info!("added model {} from Hugging Face", job.id);
    Ok(job.id.clone())
}

/// Deletes files downloaded from Hugging Face that no model uses any more.
fn remove_unused_hf_files(engine: &qls_core::engine::Engine, files: Vec<PathBuf>) {
    let cfg = engine.config();
    for f in files {
        let used = cfg.profiles.iter().any(|p| p.files().iter().any(|(_, x, _)| *x == f.as_path()));
        if !used && qls_core::hf::is_downloaded(&cfg.sdcpp_dir, &f) && std::fs::remove_file(&f).is_ok() {
            tracing::info!("removed {}", f.display());
            if let Some(d) = f.parent() {
                let _ = std::fs::remove_dir(d);
            }
        }
    }
}

/// Removes a model added from Hugging Face, and its files no other model uses.
async fn models_hf_remove(State(s): St, AxPath(id): AxPath<String>) -> ApiResult<Json<Value>> {
    let mut c = s.engine.config();
    let Some(i) = c.profiles.iter().position(|p| p.id == id && p.id.starts_with("hf-")) else {
        return Err(AppError::new(ErrorCode::NotFound, "No model added from Hugging Face has this id.").into());
    };
    if s.engine.has_pending_work() {
        return Err(AppError::invalid("Images are being made. Remove the model once the queue is empty.").into());
    }
    let gone = c.profiles.remove(i);
    if c.active_profile == id {
        c.active_profile = OFFICIAL_PROFILE_ID.into();
    }
    s.engine.set_config(c)?;
    let files: Vec<PathBuf> = gone.files().iter().map(|(_, p, _)| p.to_path_buf()).collect();
    let e = s.engine.clone();
    let _ = tokio::task::spawn_blocking(move || remove_unused_hf_files(&e, files)).await;
    Ok(Json(json!({ "removed": id })))
}

fn role_of(label: &str) -> Option<Role> {
    Role::ALL.into_iter().find(|r| r.label() == label)
}

/// The active model: its files (what each is, whether it is there), what is missing and what
/// can be done about it. Setup shows this when a file is missing.
async fn models_status(State(s): St) -> ApiResult<Json<Value>> {
    let cfg = s.engine.config();
    let v = tokio::task::spawn_blocking(move || {
        let p = cfg.profile();
        let slots: Vec<Value> = p
            .files()
            .into_iter()
            .map(|(label, path, _)| {
                let exists = path.is_file();
                // Own files only: the official ones are known (and their headers are big).
                let info = (exists && !p.is_official()).then(|| modelfile::inspect(path).ok()).flatten();
                json!({ "role": role_of(label), "label": label, "path": path, "exists": exists, "info": info })
            })
            .collect();
        let downloadable: Vec<&str> = catalog::profile_model_downloads(p).iter().map(|d| d.label).collect();
        let official_installed = cfg.profiles.iter().find(|q| q.id == OFFICIAL_PROFILE_ID).is_some_and(|q| q.files().iter().all(|(_, f, _)| f.is_file()));
        json!({
            "active": { "id": p.id, "display_name": p.display_name, "source": p.source, "model": p.model },
            "slots": slots,
            "missing": cfg.missing_files().iter().map(|(l, f)| json!({ "label": l, "path": f })).collect::<Vec<_>>(),
            "downloadable": downloadable,
            "engine_installed": cfg.server_exe().is_file(),
            // The folder the active files were found in (none for the official ones), and the
            // one of the user's own files (offered to switch back to them).
            "scan_dir": p.scan_dir,
            "user_scan_dir": cfg.user_profile().and_then(|u| u.scan_dir.clone()),
            "has_user_profile": cfg.user_profile().is_some(),
            "user_installed": cfg.user_profile().is_some_and(|u| u.files().iter().all(|(_, f, _)| f.is_file())),
            "official_installed": official_installed,
            "default_download_dir": catalog::join_rel(&cfg.sdcpp_dir, catalog::MODEL_SUBDIR),
            // The texture-fix VAE (#21): in use, or what switching to it downloads.
            "vae": {
                "improved": cfg.uses_improved_vae(),
                "download_bytes": if catalog::VAE.is_present(&cfg.sdcpp_dir) { 0 } else { catalog::VAE.size },
                "page": catalog::VAE.page,
            },
            // The Q4_K_M image model (0.11.1): what is offered, and what switching downloads.
            "dit": {
                "update": catalog::dit_update(&cfg),
                "download_bytes": if catalog::TURBO_Q4_K_M.is_present(&cfg.sdcpp_dir) { 0 } else { catalog::TURBO_Q4_K_M.size },
                "page": catalog::TURBO_Q4_K_M.page,
            },
        })
    })
    .await
    .map_err(AppError::internal)?;
    Ok(Json(v))
}

#[derive(Deserialize)]
struct ScanBody {
    dir: PathBuf,
}

/// Every model file in a folder (sub-folders included), the suggested file for each role, and
/// files with the same name as missing ones of the active profile (moved within the folder).
async fn models_scan(State(s): St, Json(b): Json<ScanBody>) -> ApiResult<Json<Value>> {
    if !b.dir.is_dir() {
        return Err(AppError::invalid(format!("{} is not a folder.", b.dir.display())).into());
    }
    let engine = s.engine.clone();
    let v = tokio::task::spawn_blocking(move || {
        let cfg = engine.config();
        let files = modelfile::scan(&b.dir);
        let vram = cfg.planning_vram_mib(engine.gpu().map(|g| g.planning_mib()));
        let picks = modelfile::best(&files, vram);
        let mut moved = serde_json::Map::new();
        for (label, path) in cfg.missing_files() {
            let name = path.file_name().map(|n| n.to_ascii_lowercase());
            let role = role_of(label);
            if let Some(f) = files.iter().find(|f| f.compatible && f.role == role && f.path.file_name().map(|n| n.to_ascii_lowercase()) == name) {
                moved.insert(serde_json::to_value(role).unwrap().as_str().unwrap_or_default().to_string(), json!(f.path));
            }
        }
        json!({ "dir": b.dir, "files": files, "picks": picks, "moved": moved })
    })
    .await
    .map_err(AppError::internal)?;
    Ok(Json(v))
}

#[derive(Deserialize)]
struct InspectBody {
    path: PathBuf,
}

async fn models_inspect(Json(b): Json<InspectBody>) -> ApiResult<Json<FileInfo>> {
    let p = b.path.clone();
    let info = tokio::task::spawn_blocking(move || modelfile::inspect(&p)).await.map_err(AppError::internal)?.map_err(|e| AppError::io("read", &b.path, e))?;
    Ok(Json(info))
}

#[derive(Deserialize)]
struct UserFilesBody {
    diffusion_model: Slot,
    vae: Slot,
    text_encoder: Slot,
    /// None: not needed (the text encoder carries the vision weights).
    vision_projector: Option<Slot>,
    scan_dir: Option<PathBuf>,
}

/// Saves the user's own files (checked) as the active profile. Official pieces to download are
/// then fetched by `/setup/install` with target "user", together with the engine.
async fn models_set_user(State(s): St, Json(b): Json<UserFilesBody>) -> ApiResult<Json<Value>> {
    let engine = s.engine.clone();
    let cfg = tokio::task::spawn_blocking(move || -> Result<AppConfig, AppError> {
        let mut cfg = engine.config();
        let p = modelfile::user_profile(&b.diffusion_model, &b.vae, &b.text_encoder, b.vision_projector.as_ref(), b.scan_dir, cfg.preset())?;
        cfg.set_user_files(p);
        Ok(cfg)
    })
    .await
    .map_err(AppError::internal)??;
    save_and_restart(&s, cfg).await?;
    models_status(State(s)).await
}

#[derive(Deserialize)]
struct UseBody {
    /// "official" or "user".
    profile: String,
}

/// Switches between the official files and the user's own (both stay saved).
async fn models_use(State(s): St, Json(b): Json<UseBody>) -> ApiResult<Json<Value>> {
    let mut cfg = s.engine.config();
    match b.profile.as_str() {
        "official" => cfg.use_official(),
        "user" if cfg.user_profile().is_some() => cfg.active_profile = USER_PROFILE_ID.into(),
        "user" => return Err(AppError::invalid("Choose your model files first.").into()),
        other => return Err(AppError::invalid(format!("Unknown profile {other}.")).into()),
    }
    save_and_restart(&s, cfg).await?;
    models_status(State(s)).await
}
