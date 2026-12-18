//! Access from other devices: the browser UI on the local network (or through a VPN such as
//! Tailscale), behind a password. The rules live here so they can be tested without HTTP:
//!
//! - the password is stored only as an Argon2id hash (`remote-auth.json` in the data folder,
//!   never in `config.json`, which the API returns);
//! - a login opens a session (a random cookie value); `remote-sessions.json` keeps only the
//!   SHA-256 of each value, so browsers stay signed in across a restart (an app update, a
//!   reboot); changing the password ends every session;
//! - 5 wrong passwords in a row from one address lock it for 1 minute, doubling up to 15;
//! - a browser session may use only the endpoints the UI needs, and never one that takes a
//!   path on the server or changes what the computer runs (see [`browser_allowed`]).

use std::collections::HashMap;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime};

use argon2::{
    Argon2,
    password_hash::{PasswordHasher, PasswordVerifier, phc::PasswordHash},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{AppError, AppResult, ErrorCode};
use crate::planner::GenerationRequest;

pub const MIN_PASSWORD_CHARS: usize = 8;
/// Long enough that a phone or laptop rarely asks again; a new password ends it sooner.
pub const SESSION_TTL: Duration = Duration::from_secs(90 * 24 * 3600);
pub const SESSION_COOKIE: &str = "kokon_session";
/// Wrong passwords in a row before an address waits.
pub const FREE_ATTEMPTS: u32 = 5;
const FIRST_LOCK: Duration = Duration::from_secs(60);
const MAX_LOCK: Duration = Duration::from_secs(15 * 60);
/// Sessions kept at most (oldest dropped): one per browser that logged in.
const MAX_SESSIONS: usize = 200;

#[derive(Serialize, Deserialize)]
struct AuthFile {
    password_hash: String,
}

/// `<data dir>/remote-auth.json`.
pub fn password_file(data_dir: &Path) -> PathBuf {
    data_dir.join("remote-auth.json")
}

/// The stored hash, if a password was set (and the file is readable and well-formed).
pub fn load_hash(file: &Path) -> Option<String> {
    let f: AuthFile = serde_json::from_str(&std::fs::read_to_string(file).ok()?).ok()?;
    PasswordHash::new(&f.password_hash).ok()?;
    Some(f.password_hash)
}

/// The Argon2id hash of `password`, which needs [`MIN_PASSWORD_CHARS`] characters at least.
pub fn hash_password(password: &str) -> AppResult<String> {
    if password.chars().count() < MIN_PASSWORD_CHARS {
        return Err(AppError::invalid(format!("Use at least {MIN_PASSWORD_CHARS} characters.")));
    }
    Ok(Argon2::default().hash_password(password.as_bytes()).map_err(AppError::internal)?.to_string())
}

/// Hashes `password` and writes it to `file` (readable by the owner only on Unix): the admin
/// account's password (`users.rs`).
pub fn set_password(file: &Path, password: &str) -> AppResult<String> {
    let hash = hash_password(password)?;
    let body = serde_json::to_string_pretty(&AuthFile { password_hash: hash.clone() }).map_err(AppError::internal)?;
    let tmp = file.with_extension("json.tmp");
    std::fs::write(&tmp, body).map_err(|e| AppError::io("save the password", &tmp, e))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600));
    }
    std::fs::rename(&tmp, file).map_err(|e| AppError::io("save the password", file, e))?;
    Ok(hash)
}

/// Removes the password (access from other devices then stays closed).
pub fn clear_password(file: &Path) -> AppResult<()> {
    match std::fs::remove_file(file) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(AppError::io("remove the password", file, e)),
        _ => Ok(()),
    }
}

/// Slow on purpose (Argon2): call it off the async runtime.
pub fn verify(hash: &str, password: &str) -> bool {
    PasswordHash::new(hash).is_ok_and(|h| Argon2::default().verify_password(password.as_bytes(), &h).is_ok())
}

struct Failures {
    count: u32,
    locked_until: Option<Instant>,
}

/// Wrong passwords per address.
#[derive(Default)]
pub struct Limiter {
    by_ip: Mutex<HashMap<IpAddr, Failures>>,
}

impl Limiter {
    /// `Err(seconds)` while `ip` has to wait before trying again.
    pub fn check(&self, ip: IpAddr, now: Instant) -> Result<(), u64> {
        match self.by_ip.lock().unwrap().get(&ip).and_then(|f| f.locked_until) {
            Some(t) if t > now => Err((t - now).as_secs().max(1)),
            _ => Ok(()),
        }
    }

    /// A wrong password; returns how long `ip` now waits (0 = it can try again at once).
    pub fn fail(&self, ip: IpAddr, now: Instant) -> u64 {
        let mut m = self.by_ip.lock().unwrap();
        if m.len() > 10_000 {
            m.retain(|_, f| f.locked_until.is_some_and(|t| t > now));
        }
        let f = m.entry(ip).or_insert(Failures { count: 0, locked_until: None });
        f.count += 1;
        if f.count < FREE_ATTEMPTS {
            return 0;
        }
        let lock = FIRST_LOCK.saturating_mul(1 << (f.count - FREE_ATTEMPTS).min(10)).min(MAX_LOCK);
        f.locked_until = Some(now + lock);
        lock.as_secs()
    }

    pub fn succeed(&self, ip: IpAddr) {
        self.by_ip.lock().unwrap().remove(&ip);
    }
}

/// `<data dir>/remote-sessions.json`.
pub fn sessions_file(data_dir: &Path) -> PathBuf {
    data_dir.join("remote-sessions.json")
}

fn sha256_hex(s: &str) -> String {
    hex::encode(Sha256::digest(s.as_bytes()))
}

fn unix_secs(t: SystemTime) -> u64 {
    t.duration_since(SystemTime::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// What `remote-sessions.json` holds: never a cookie value, only its SHA-256 (a copy of the file
/// signs no one in), and the SHA-256 of admin's password hash its sessions were opened under.
#[derive(Serialize, Deserialize, Default)]
struct SessionsFile {
    password: String,
    /// SHA-256 of the cookie value → expiry (seconds since 1970).
    sessions: HashMap<String, u64>,
    /// SHA-256 of the cookie value → the account signed in (`users.rs`). None: admin (sessions
    /// from before accounts, and admin's own).
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    users: HashMap<String, String>,
}

impl SessionsFile {
    fn user_of(&self, key: &str) -> &str {
        self.users.get(key).map(String::as_str).unwrap_or(crate::users::ADMIN_ID)
    }

    /// Drops the sessions `keep` refuses, and their owners.
    fn retain(&mut self, mut keep: impl FnMut(&str, u64, &str) -> bool) {
        let users = std::mem::take(&mut self.users);
        self.sessions.retain(|k, exp| keep(k, *exp, users.get(k).map(String::as_str).unwrap_or(crate::users::ADMIN_ID)));
        self.users = users.into_iter().filter(|(k, _)| self.sessions.contains_key(k)).collect();
    }
}

/// Signed-in browsers. Wall-clock expiry, so it means the same after a restart.
#[derive(Default)]
pub struct Sessions {
    /// `None`: in memory only.
    file: Option<PathBuf>,
    state: Mutex<SessionsFile>,
}

impl Sessions {
    /// Loads the sessions kept in `file`, minus the expired ones. Admin's end if its password
    /// changed while the service was off (`--set-password` from a terminal), and every one ends
    /// when there is no admin password (access from other devices is closed).
    pub fn open(file: PathBuf, password_hash: Option<&str>, now: SystemTime) -> Self {
        let password = password_hash.map(sha256_hex).unwrap_or_default();
        let loaded: Option<SessionsFile> = std::fs::read_to_string(&file).ok().and_then(|t| serde_json::from_str(&t).ok());
        let mut st = SessionsFile { password, ..Default::default() };
        // A file that is unreadable or with nothing left goes.
        let mut changed = file.exists();
        if let Some(f) = loaded
            && password_hash.is_some()
        {
            let same_password = f.password == st.password;
            let n = f.sessions.len();
            let t = unix_secs(now);
            st.sessions = f.sessions;
            st.users = f.users;
            st.retain(|_, exp, user| exp > t && (same_password || user != crate::users::ADMIN_ID));
            if st.sessions.len() > MAX_SESSIONS {
                let mut by_exp: Vec<u64> = st.sessions.values().copied().collect();
                by_exp.sort_unstable();
                let keep_from = by_exp[by_exp.len() - MAX_SESSIONS];
                st.retain(|_, exp, _| exp >= keep_from);
            }
            changed = st.sessions.len() != n || st.sessions.is_empty() || !same_password;
        }
        let s = Self { file: Some(file), state: Mutex::new(st) };
        if changed {
            let st = s.state.lock().unwrap();
            if st.sessions.is_empty() { s.remove_file() } else { s.save(&st) }
        }
        s
    }

    /// Written whole to a temporary file, then renamed over the old one (readable by the owner
    /// only on Unix). A failure only costs a sign-in after the next restart.
    fn save(&self, st: &SessionsFile) {
        let Some(file) = &self.file else { return };
        let Ok(body) = serde_json::to_string(st) else { return };
        let tmp = file.with_extension("json.tmp");
        let res = std::fs::write(&tmp, body).and_then(|_| {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600));
            }
            std::fs::rename(&tmp, file)
        });
        if let Err(e) = res {
            let _ = std::fs::remove_file(&tmp);
            tracing::warn!("cannot save browser sessions to {}: {e}", file.display());
        }
    }

    fn remove_file(&self) {
        if let Some(file) = &self.file
            && let Err(e) = std::fs::remove_file(file)
            && e.kind() != std::io::ErrorKind::NotFound
        {
            tracing::warn!("cannot remove {}: {e}", file.display());
        }
    }

    /// A new session for account `user`; returns the cookie value.
    pub fn create(&self, now: SystemTime, user: &str) -> String {
        let id = format!("{}{}", uuid::Uuid::new_v4().simple(), uuid::Uuid::new_v4().simple());
        let t = unix_secs(now);
        let mut st = self.state.lock().unwrap();
        st.retain(|_, exp, _| exp > t);
        if st.sessions.len() >= MAX_SESSIONS
            && let Some(oldest) = st.sessions.iter().min_by_key(|(_, exp)| **exp).map(|(k, _)| k.clone())
        {
            st.retain(|k, _, _| k != oldest);
        }
        let key = sha256_hex(&id);
        st.sessions.insert(key.clone(), t + SESSION_TTL.as_secs());
        if user != crate::users::ADMIN_ID {
            st.users.insert(key, user.to_string());
        }
        self.save(&st);
        id
    }

    /// The account session `id` is signed in as, while it lasts.
    pub fn user_of(&self, id: &str, now: SystemTime) -> Option<String> {
        let st = self.state.lock().unwrap();
        let key = sha256_hex(id);
        st.sessions.get(&key).filter(|exp| **exp > unix_secs(now)).map(|_| st.user_of(&key).to_string())
    }

    pub fn valid(&self, id: &str, now: SystemTime) -> bool {
        self.user_of(id, now).is_some()
    }

    pub fn remove(&self, id: &str) {
        let mut st = self.state.lock().unwrap();
        let key = sha256_hex(id);
        if st.sessions.contains_key(&key) {
            st.retain(|k, _, _| k != key);
            self.save(&st);
        }
    }

    /// Ends every session of account `user` (a new password, a removed account).
    pub fn end_user(&self, user: &str) {
        let mut st = self.state.lock().unwrap();
        let n = st.sessions.len();
        st.retain(|_, _, u| u != user);
        if st.sessions.len() != n {
            if st.sessions.is_empty() { self.remove_file() } else { self.save(&st) }
        }
    }

    /// Admin's password changed (`password_hash`: the one now in use): admin's browsers sign in
    /// again, after a restart too; the other accounts stay signed in.
    pub fn admin_password_changed(&self, password_hash: Option<&str>) {
        self.end_user(crate::users::ADMIN_ID);
        let mut st = self.state.lock().unwrap();
        st.password = password_hash.map(sha256_hex).unwrap_or_default();
        if !st.sessions.is_empty() {
            self.save(&st);
        }
    }

    /// Access from other devices closed or no password left (`password_hash`: the one now in
    /// use): every browser signs in again, after a restart too.
    pub fn clear(&self, password_hash: Option<&str>) {
        let mut st = self.state.lock().unwrap();
        st.sessions.clear();
        st.users.clear();
        st.password = password_hash.map(sha256_hex).unwrap_or_default();
        self.remove_file();
    }
}

/// What a browser session may call, by method and path under `/api/v1`. Everything the UI
/// needs, minus what takes a path on the server (`/inputs/import`, `/models/scan`, exports,
/// `/loras` add, `/luts/import`, `/image-info`), the scripting endpoints that accept paths
/// (`/generate`, `/edit`...), `/shutdown` and the network settings (`/remote`). Jobs and plans
/// are also checked by [`stored_sources_only`]; config saves by `AppConfig::keep_computer_settings` (an admin's browser may choose the model and folders).
#[allow(clippy::match_like_matches_macro)]
pub fn browser_allowed(method: &str, path: &str) -> bool {
    let seg: Vec<&str> = path.trim_matches('/').split('/').collect();
    match (method, seg.as_slice()) {
        ("GET", ["status" | "setup" | "models" | "upscalers" | "config" | "diagnostics" | "logs" | "jobs" | "events" | "gallery" | "loras" | "luts" | "projects" | "skills"]) => true,
        ("GET", ["setup", "hardware" | "install" | "legacy-upscalers"]) => true,
        ("GET", ["enhancer", "defaults"]) => true,
        ("GET", ["jobs", _] | ["jobs", _, "wait"]) => true,
        ("GET", ["inputs", _] | ["inputs", _, "image" | "thumb" | "preview"]) => true,
        ("GET", ["gallery", _] | ["gallery", _, "image" | "thumb" | "preview" | "original"]) => true,
        ("GET", ["projects", _, "records"]) => true,
        ("GET", ["luts", _, "preview"]) => true,
        ("GET" | "POST", ["matte"]) | ("POST", ["matte", "download" | "cancel"]) => true,
        // The selection model (two pinned files, run in the page): refused before, so Select never
        // worked in a browser ("could not be downloaded", 2026-12-16).
        ("GET", ["segment"] | ["segment", "models", _]) | ("POST", ["segment", "download"]) => true,
        ("GET" | "PUT" | "DELETE", ["projects", _]) => true,
        ("PUT", ["config"]) => true,
        ("POST", ["setup", "install" | "gpu"] | ["setup", "install", "cancel"]) => true,
        ("POST", ["models", "use" | "vae" | "dit"]) => true,
        ("GET" | "POST", ["models", "hf"])
        | ("DELETE", ["models", "hf", _])
        | ("PUT", ["models", "hf", "token"])
        | ("POST", ["models", "hf", "cancel"]) => true,
        ("POST", ["upscalers", _, "download"]) => true,
        ("POST", ["backend", "start" | "stop" | "restart"]) => true,
        ("POST", ["plan" | "jobs" | "inputs" | "examples"] | ["projects", "import"]) => true,
        ("POST", ["jobs", _, "cancel"]) => true,
        ("POST", ["private", "clear"]) => true,
        ("POST", ["luts", _, "apply"]) => true,
        ("POST", ["session", "heartbeat" | "release"]) => true,
        // Accounts: the list and changes are admin's (`admin_only`); a password, everyone's own.
        ("GET" | "POST", ["users"]) | ("PATCH" | "DELETE", ["users", _]) => true,
        ("POST", ["account", "password"]) => true,
        ("PATCH", ["gallery", _] | ["loras", _]) => true,
        // LoRAs come as a file sent from the page or a Hugging Face link, never a server path.
        ("POST", ["loras", "upload"] | ["loras", "hf"] | ["loras", "hf", "cancel"]) | ("GET", ["loras", "hf"]) => true,
        ("POST" | "DELETE", ["skills", _]) => true,
        ("DELETE", ["gallery", _] | ["loras", _] | ["luts", _] | ["setup", "legacy-upscalers"]) => true,
        _ => false,
    }
}

/// What only an admin may call (`users.rs`): settings, models and what the computer runs, the
/// shared LoRAs and LUTs, the logs (they hold everyone's prompts) and the accounts. A user still
/// reads the settings (the UI needs them) and uses the models, LoRAs and LUTs.
#[allow(clippy::match_like_matches_macro)]
pub fn admin_only(method: &str, path: &str) -> bool {
    let seg: Vec<&str> = path.trim_matches('/').split('/').collect();
    match (method, seg.as_slice()) {
        ("PUT", ["config"]) => true,
        ("POST", ["setup", "install" | "gpu"] | ["setup", "install", "cancel"]) => true,
        ("DELETE", ["setup", "legacy-upscalers"]) => true,
        ("POST", ["models", ..]) | (_, ["models", "hf", ..]) => true,
        ("POST", ["upscalers", _, "download"]) => true,
        ("POST", ["backend", "stop" | "restart"]) => true,
        ("POST", ["loras", ..]) | ("PATCH" | "DELETE", ["loras", _]) => true,
        ("POST" | "DELETE", ["skills", _]) => true,
        ("POST", ["luts", "import"]) | ("DELETE", ["luts", _]) => true,
        ("GET", ["logs" | "diagnostics"]) => true,
        (_, ["users", ..]) => true,
        _ => false,
    }
}

/// A browser's job or plan may use only images already in Kokon (uploads and results), never
/// a path on the server, and saves to the gallery only.
pub fn stored_sources_only(req: &GenerationRequest, workspace: Option<&str>) -> AppResult<()> {
    let stored = |s: &str| s.starts_with("input:") || s.starts_with("gen:");
    if !req.images.iter().all(|s| stored(s)) || !req.mask.as_deref().is_none_or(stored) {
        return Err(AppError::new(ErrorCode::Forbidden, "From a browser, upload the image first."));
    }
    if req.output_path.is_some() || workspace.is_some_and(|w| !w.trim().is_empty()) {
        return Err(AppError::new(ErrorCode::Forbidden, "From a browser, results go to the gallery."));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn password_is_stored_as_a_hash_only() {
        let dir = tempfile::tempdir().unwrap();
        let f = password_file(dir.path());
        assert!(load_hash(&f).is_none());
        assert!(set_password(&f, "short").is_err(), "fewer than 8 characters");
        set_password(&f, "correct horse").unwrap();
        let text = std::fs::read_to_string(&f).unwrap();
        assert!(!text.contains("correct horse"));
        let hash = load_hash(&f).unwrap();
        assert!(hash.starts_with("$argon2id$"));
        assert!(verify(&hash, "correct horse"));
        assert!(!verify(&hash, "correct horsE"));
        assert!(!verify("not a hash", "correct horse"));
        clear_password(&f).unwrap();
        assert!(load_hash(&f).is_none());
        clear_password(&f).unwrap();
    }

    #[test]
    fn a_broken_password_file_counts_as_no_password() {
        let dir = tempfile::tempdir().unwrap();
        let f = password_file(dir.path());
        std::fs::write(&f, r#"{"password_hash": "plain text"}"#).unwrap();
        assert!(load_hash(&f).is_none());
    }

    #[test]
    fn five_wrong_passwords_lock_the_address_for_longer_each_time() {
        let l = Limiter::default();
        let ip: IpAddr = "192.168.1.30".parse().unwrap();
        let other: IpAddr = "192.168.1.31".parse().unwrap();
        let t = Instant::now();
        for _ in 0..FREE_ATTEMPTS - 1 {
            assert_eq!(l.fail(ip, t), 0);
            assert!(l.check(ip, t).is_ok());
        }
        assert_eq!(l.fail(ip, t), 60);
        assert_eq!(l.check(ip, t + Duration::from_secs(10)), Err(50));
        assert!(l.check(other, t).is_ok(), "other devices are not locked");
        assert!(l.check(ip, t + Duration::from_secs(61)).is_ok());
        assert_eq!(l.fail(ip, t + Duration::from_secs(61)), 120);
        let mut wait = 0;
        for _ in 0..10 {
            wait = l.fail(ip, t);
        }
        assert_eq!(wait, 900, "at most 15 minutes");
        l.succeed(ip);
        assert!(l.check(ip, t).is_ok());
        assert_eq!(l.fail(ip, t), 0, "a login starts the count again");
    }

    #[test]
    fn sessions_expire_and_end_with_a_new_password() {
        let s = Sessions::default();
        let t = SystemTime::now();
        let a = s.create(t, crate::users::ADMIN_ID);
        let b = s.create(t, crate::users::ADMIN_ID);
        assert_ne!(a, b);
        assert_eq!(a.len(), 64);
        assert!(s.valid(&a, t) && s.valid(&b, t));
        assert!(!s.valid("nope", t));
        assert!(!s.valid(&a, t + SESSION_TTL + Duration::from_secs(1)));
        s.remove(&a);
        assert!(!s.valid(&a, t) && s.valid(&b, t));
        s.clear(None);
        assert!(!s.valid(&b, t));
    }

    #[test]
    fn sessions_survive_a_restart_as_hashes_only() {
        let dir = tempfile::tempdir().unwrap();
        let f = sessions_file(dir.path());
        let t = SystemTime::now();
        let s = Sessions::open(f.clone(), Some("hash-1"), t);
        let a = s.create(t, crate::users::ADMIN_ID);
        let b = s.create(t, crate::users::ADMIN_ID);
        s.remove(&b);
        let text = std::fs::read_to_string(&f).unwrap();
        assert!(!text.contains(&a), "the cookie value is never written");
        assert!(!text.contains("hash-1"));
        drop(s);
        let s = Sessions::open(f.clone(), Some("hash-1"), t + Duration::from_secs(3600));
        assert!(s.valid(&a, t) && !s.valid(&b, t));
        // A password set while the service was off ends them, and so does none at all.
        let s = Sessions::open(f.clone(), Some("hash-2"), t);
        assert!(!s.valid(&a, t));
        assert!(!f.exists());
        let c = s.create(t, crate::users::ADMIN_ID);
        assert!(!Sessions::open(f.clone(), None, t).valid(&c, t));
    }

    #[test]
    fn expired_sessions_are_dropped_on_load() {
        let dir = tempfile::tempdir().unwrap();
        let f = sessions_file(dir.path());
        let t = SystemTime::now();
        let s = Sessions::open(f.clone(), Some("h"), t);
        let old = s.create(t, crate::users::ADMIN_ID);
        let new = s.create(t + Duration::from_secs(86_400), crate::users::ADMIN_ID);
        let later = t + SESSION_TTL + Duration::from_secs(60);
        let s = Sessions::open(f.clone(), Some("h"), later);
        assert!(!s.valid(&old, later) && s.valid(&new, later));
        let kept: SessionsFile = serde_json::from_str(&std::fs::read_to_string(&f).unwrap()).unwrap();
        assert_eq!(kept.sessions.len(), 1, "the file is rewritten without the expired one");
        let all_gone = Sessions::open(f.clone(), Some("h"), later + SESSION_TTL);
        assert!(!all_gone.valid(&new, later) && !f.exists());
    }

    #[test]
    fn clear_empties_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let f = sessions_file(dir.path());
        let t = SystemTime::now();
        let s = Sessions::open(f.clone(), Some("h"), t);
        let a = s.create(t, crate::users::ADMIN_ID);
        assert!(f.exists());
        s.clear(Some("new"));
        assert!(!f.exists() && !s.valid(&a, t));
        assert!(!Sessions::open(f.clone(), Some("h"), t).valid(&a, t), "not back after a restart");
        // New sign-ins are kept under the new password.
        let b = s.create(t, crate::users::ADMIN_ID);
        assert!(Sessions::open(f.clone(), Some("new"), t).valid(&b, t));
        std::fs::write(&f, "not json").unwrap();
        assert!(!Sessions::open(f.clone(), Some("new"), t).valid(&b, t), "a broken file counts as none");
        assert!(!f.exists());
    }

    #[test]
    fn sessions_belong_to_an_account_and_end_with_its_password() {
        let dir = tempfile::tempdir().unwrap();
        let f = sessions_file(dir.path());
        let t = SystemTime::now();
        let s = Sessions::open(f.clone(), Some("h"), t);
        let admin = s.create(t, crate::users::ADMIN_ID);
        let ana = s.create(t, "u_ana");
        let ana2 = s.create(t, "u_ana");
        let bob = s.create(t, "u_bob");
        assert_eq!(s.user_of(&admin, t).as_deref(), Some("admin"));
        assert_eq!(s.user_of(&ana, t).as_deref(), Some("u_ana"));
        assert!(!std::fs::read_to_string(&f).unwrap().contains(&ana));
        // Restart: each keeps its account.
        let s = Sessions::open(f.clone(), Some("h"), t);
        assert_eq!(s.user_of(&bob, t).as_deref(), Some("u_bob"));
        s.end_user("u_ana");
        assert!(!s.valid(&ana, t) && !s.valid(&ana2, t) && s.valid(&bob, t) && s.valid(&admin, t));
        // Admin's new password ends admin's sessions only, now and after a restart.
        s.admin_password_changed(Some("h2"));
        assert!(!s.valid(&admin, t) && s.valid(&bob, t));
        let admin2 = s.create(t, crate::users::ADMIN_ID);
        let s = Sessions::open(f.clone(), Some("h3"), t);
        assert!(!s.valid(&admin2, t) && s.valid(&bob, t), "set while off: admin signs in again");
        // No admin password at all: access is closed, nobody stays signed in.
        assert!(!Sessions::open(f.clone(), None, t).valid(&bob, t));
    }

    #[test]
    fn at_most_max_sessions_are_loaded() {
        let dir = tempfile::tempdir().unwrap();
        let f = sessions_file(dir.path());
        let t = SystemTime::now();
        let sessions = (0..MAX_SESSIONS as u64 + 5).map(|i| (format!("{i}"), unix_secs(t) + 1000 + i)).collect();
        std::fs::write(&f, serde_json::to_string(&SessionsFile { password: sha256_hex("h"), sessions, ..Default::default() }).unwrap()).unwrap();
        let s = Sessions::open(f.clone(), Some("h"), t);
        let st = s.state.lock().unwrap();
        assert_eq!(st.sessions.len(), MAX_SESSIONS);
        assert!(!st.sessions.contains_key("0"), "the oldest go first");
    }

    #[test]
    fn browsers_cannot_reach_paths_on_the_server() {
        for (m, p) in [
            ("GET", "/status"),
            ("GET", "/gallery/abc/image"),
            ("GET", "/gallery/abc/preview"),
            ("GET", "/inputs/abc/preview"),
            ("GET", "/projects/abc/records"),
            ("GET", "/events"),
            ("POST", "/jobs"),
            ("POST", "/inputs"),
            ("PUT", "/config"),
            ("POST", "/session/heartbeat"),
            ("DELETE", "/gallery/abc"),
            ("GET", "/projects"),
            ("PUT", "/projects/abc"),
            ("POST", "/projects/import"),
            ("GET", "/segment"),
            ("GET", "/segment/models/mobile_sam_image_encoder.onnx"),
            ("POST", "/segment/download"),
        ] {
            assert!(browser_allowed(m, p), "{m} {p}");
        }
        for (m, p) in [
            ("POST", "/inputs/import"),
            ("POST", "/models/scan"),
            ("POST", "/models/inspect"),
            ("POST", "/models/user"),
            ("POST", "/gallery/abc/export"),
            ("POST", "/image-info"),
            ("POST", "/loras"),
            ("POST", "/luts/import"),
            ("POST", "/generate"),
            ("POST", "/edit"),
            ("POST", "/shutdown"),
            ("GET", "/remote"),
            ("POST", "/remote"),
            ("POST", "/remote/password"),
            ("DELETE", "/jobs"),
            ("GET", "/gallery/a/b/c"),
            ("POST", "/gallery/abc/preview"),
            ("PUT", "/projects/abc/records"),
            ("GET", "/segment/models/a/b"),
            ("DELETE", "/segment"),
        ] {
            assert!(!browser_allowed(m, p), "{m} {p}");
        }
    }

    #[test]
    fn only_admins_change_settings_and_accounts() {
        for (m, p) in [
            ("PUT", "/config"),
            ("POST", "/setup/install"),
            ("POST", "/setup/gpu"),
            ("POST", "/models/use"),
            ("POST", "/upscalers/x/download"),
            ("POST", "/backend/restart"),
            ("PATCH", "/loras/a"),
            ("DELETE", "/luts/a"),
            ("GET", "/logs"),
            ("GET", "/diagnostics"),
            ("GET", "/users"),
            ("POST", "/users"),
            ("PATCH", "/users/u_a"),
            ("DELETE", "/users/u_a"),
            ("GET", "/models/hf"),
            ("POST", "/models/hf"),
            ("DELETE", "/models/hf/hf-a"),
        ] {
            assert!(admin_only(m, p), "{m} {p}");
        }
        for (m, p) in [
            ("GET", "/config"),
            ("POST", "/jobs"),
            ("GET", "/jobs"),
            ("POST", "/backend/start"),
            ("GET", "/loras"),
            ("POST", "/luts/a/apply"),
            ("POST", "/account/password"),
            ("POST", "/segment/download"),
            ("GET", "/gallery"),
        ] {
            assert!(!admin_only(m, p), "{m} {p}");
        }
        assert!(browser_allowed("POST", "/account/password") && browser_allowed("GET", "/users"));
        assert!(browser_allowed("POST", "/models/hf") && browser_allowed("DELETE", "/models/hf/hf-a") && !browser_allowed("DELETE", "/models/use"));
        // LoRAs: sent from the page or a Hugging Face link, never a server path; admins only.
        assert!(browser_allowed("POST", "/loras/upload") && browser_allowed("POST", "/loras/hf") && browser_allowed("GET", "/loras/hf") && browser_allowed("POST", "/loras/hf/cancel"));
        assert!(!browser_allowed("POST", "/loras"));
        assert!(browser_allowed("GET", "/skills") && browser_allowed("POST", "/skills/krea-2") && browser_allowed("DELETE", "/skills/krea-2"));
        assert!(admin_only("POST", "/skills/krea-2") && admin_only("DELETE", "/skills/krea-2") && !admin_only("GET", "/skills"));
        assert!(admin_only("POST", "/loras/upload") && admin_only("POST", "/loras/hf") && !admin_only("GET", "/loras/hf"));
    }

    #[test]
    fn browser_jobs_use_stored_images_only() {
        let ok = GenerationRequest { images: vec!["input:a".into(), "gen:b".into()], mask: Some("input:m".into()), ..Default::default() };
        assert!(stored_sources_only(&ok, None).is_ok());
        let path = GenerationRequest { images: vec!["/etc/passwd".into()], ..Default::default() };
        assert_eq!(stored_sources_only(&path, None).unwrap_err().code, ErrorCode::Forbidden);
        let mask = GenerationRequest { mask: Some("C:\\secret.png".into()), ..Default::default() };
        assert!(stored_sources_only(&mask, None).is_err());
        let out = GenerationRequest { output_path: Some("/tmp/x.png".into()), ..Default::default() };
        assert!(stored_sources_only(&out, None).is_err());
        assert!(stored_sources_only(&GenerationRequest::default(), Some("/home")).is_err());
    }
}
