//! Models an admin adds from Hugging Face links (Settings → Models → Add from Hugging Face).
//!
//! A link names one file of a repository, or a whole repository: then Kokon picks the files
//! from the repository's file list ([`plan_repo`]): Ideogram 4.6 (its transformer and VAE), or
//! the GGUF quantization that fits the GPU. Sizes and SHA-256 come from Hugging Face itself (the
//! model API, or the `X-Linked-Size` / `X-Linked-Etag` headers of a file's download link, what
//! `huggingface_hub` reads too), so the installer checks every downloaded byte as it does for
//! the official files. The files go to `<stable-diffusion.cpp folder>/hf/<owner>--<repo>/`; a
//! diffusion model in .safetensors is converted to GGUF there (convert.rs). Once checked
//! (modelfile.rs) they become a model profile every user can pick (`GenerationRequest::model`).
//!
//! Gated repositories need the admin's Hugging Face token ([`set_token`]): kept in the data
//! folder, readable by this account only, sent to huggingface.co only, never shown again.

use std::path::{Path, PathBuf};
use std::sync::RwLock;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::catalog::{Download, FileKind};
use crate::config::{IDEOGRAM_46, KREA_2, Schedule};
use crate::error::{AppError, AppResult};
use crate::modelfile::Role;

const HOST: &str = "https://huggingface.co";
/// Folder (in the stable-diffusion.cpp folder) the files are saved in.
pub const DIR: &str = "hf";

/// One file of a Hugging Face model repository.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfFile {
    /// "owner/name".
    pub repo: String,
    /// Branch, tag or commit.
    pub revision: String,
    /// Path in the repository, as in the link (already URL-encoded).
    pub path: String,
}

impl HfFile {
    /// Reads a file link as Hugging Face shows it: `https://huggingface.co/<owner>/<repo>/blob/<rev>/<path>`
    /// (the file's page) or `…/resolve/<rev>/<path>` (its download link). `hf.co` and no scheme work too.
    pub fn parse(link: &str) -> AppResult<HfFile> {
        let bad = |why: &str| AppError::invalid(format!("{why} Paste the link of one model file, like https://huggingface.co/owner/repo/blob/main/model.gguf."));
        let s = link.trim();
        let s = s.split(['?', '#']).next().unwrap_or("");
        let s = s.strip_prefix("https://").or_else(|| s.strip_prefix("http://")).unwrap_or(s);
        let s = s.strip_prefix("www.").unwrap_or(s);
        let rest = s.strip_prefix("huggingface.co/").or_else(|| s.strip_prefix("hf.co/")).ok_or_else(|| bad("This is not a Hugging Face link."))?;
        let seg: Vec<&str> = rest.split('/').collect();
        if matches!(seg.first(), Some(&("datasets" | "spaces"))) {
            return Err(bad("This link is to a dataset or a Space, not a model."));
        }
        let [owner, name, kind, revision, path @ ..] = seg.as_slice() else {
            return Err(bad("This link is to a repository, not to one of its files."));
        };
        if !matches!(*kind, "blob" | "resolve") || path.is_empty() {
            return Err(bad("This link is to a repository, not to one of its files."));
        }
        let ok_name = |x: &str| !x.is_empty() && x != "." && x != ".." && x.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c));
        if !ok_name(owner) || !ok_name(name) || revision.is_empty() || revision.contains("..") {
            return Err(bad("This link does not name a repository."));
        }
        if path.iter().any(|p| p.is_empty() || *p == "." || *p == ".." || p.contains('\\')) {
            return Err(bad("This link does not name a file."));
        }
        let path = path.join("/");
        let lower = path.to_ascii_lowercase();
        if !(lower.ends_with(".gguf") || lower.ends_with(".safetensors")) {
            return Err(bad("Kokon uses .gguf and .safetensors model files."));
        }
        Ok(HfFile { repo: format!("{owner}/{name}"), revision: revision.to_string(), path })
    }

    /// Where the file is downloaded from.
    pub fn download_url(&self) -> String {
        format!("{HOST}/{}/resolve/{}/{}", self.repo, self.revision, self.path)
    }

    /// The file's page, for downloading it by hand.
    pub fn page(&self) -> String {
        format!("{HOST}/{}/blob/{}/{}", self.repo, self.revision, self.path)
    }

    /// The file name, decoded (`%20` → space).
    pub fn file_name(&self) -> String {
        percent_decode(self.path.rsplit('/').next().unwrap_or(&self.path))
    }

    /// Where it is saved: `<sdcpp_dir>/hf/<owner>--<repo>/<file name>`.
    pub fn dest(&self, sdcpp_dir: &Path) -> PathBuf {
        sdcpp_dir.join(DIR).join(self.repo.replace('/', "--")).join(self.file_name())
    }

    /// The installer's item for it, with the size and SHA-256 Hugging Face gave ([`file_meta`]).
    pub fn download(&self, sdcpp_dir: &Path, label: &str, size: u64, sha256: &str) -> Download {
        self.download_to(&self.dest(sdcpp_dir), label, size, sha256)
    }

    /// [`download`](Self::download) into `dest`.
    pub fn download_to(&self, dest: &Path, label: &str, size: u64, sha256: &str) -> Download {
        let leak = |s: String| -> &'static str { Box::leak(s.into_boxed_str()) };
        Download {
            id: leak(format!("hf:{}/{}", self.repo, self.path)),
            label: leak(label.to_string()),
            kind: FileKind::Model,
            url: leak(self.download_url()),
            fallback_urls: &[],
            page: leak(self.page()),
            size,
            sha256: leak(sha256.to_ascii_lowercase()),
            dest: leak(dest.to_string_lossy().into_owned()),
            provides: &[],
            engine_tag: None,
        }
    }
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%'
            && i + 2 < b.len()
            && let Ok(v) = u8::from_str_radix(std::str::from_utf8(&b[i + 1..i + 3]).unwrap_or("zz"), 16)
        {
            out.push(v);
            i += 3;
            continue;
        }
        out.push(b[i]);
        i += 1;
    }
    let name = String::from_utf8_lossy(&out).into_owned();
    // Never a path: a decoded "/" or "\" would leave the folder.
    name.replace(['/', '\\'], "_")
}

/// The admin's Hugging Face token, loaded at start ([`load_token`]).
static TOKEN: RwLock<Option<String>> = RwLock::new(None);

fn token_path(data_dir: &Path) -> PathBuf {
    data_dir.join("hf-token")
}

/// Reads the saved token, if any (at start).
pub fn load_token(data_dir: &Path) {
    let t = std::fs::read_to_string(token_path(data_dir))
        .ok()
        .map(|t| t.trim().to_string())
        .filter(|t| valid_token(t));
    *TOKEN.write().unwrap() = t;
}

pub fn has_token() -> bool {
    TOKEN.read().unwrap().is_some()
}

fn valid_token(t: &str) -> bool {
    t.starts_with("hf_")
        && (8..=200).contains(&t.len())
        && t.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Saves the token (None deletes it). The file is readable by this account only.
pub fn set_token(data_dir: &Path, token: Option<&str>) -> AppResult<()> {
    let path = token_path(data_dir);
    match token.map(str::trim).filter(|t| !t.is_empty()) {
        None => {
            let _ = std::fs::remove_file(&path);
            *TOKEN.write().unwrap() = None;
        }
        Some(t) => {
            if !valid_token(t) {
                return Err(AppError::invalid(
                    "This is not a Hugging Face token. Tokens start with hf_ (huggingface.co → Settings → Access Tokens).",
                ));
            }
            let tmp = path.with_extension("tmp");
            std::fs::write(&tmp, t).map_err(|e| AppError::io("save the token", &tmp, e))?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600));
            }
            std::fs::rename(&tmp, &path).map_err(|e| AppError::io("save the token", &path, e))?;
            *TOKEN.write().unwrap() = Some(t.to_string());
        }
    }
    Ok(())
}

/// Adds the token to a request for `url` when it goes to Hugging Face itself. reqwest drops the
/// header when a redirect leaves the host (the file storage links are signed already).
pub fn authorize(req: reqwest::RequestBuilder, url: &str) -> reqwest::RequestBuilder {
    match TOKEN.read().unwrap().as_deref() {
        Some(t) if url.starts_with(&format!("{HOST}/")) => req.bearer_auth(t),
        _ => req,
    }
}

fn client(redirects: bool) -> AppResult<reqwest::Client> {
    reqwest::Client::builder()
        .user_agent(concat!("kokon/", env!("CARGO_PKG_VERSION")))
        .redirect(if redirects {
            reqwest::redirect::Policy::limited(5)
        } else {
            reqwest::redirect::Policy::none()
        })
        .timeout(Duration::from_secs(30))
        .build()
        .map_err(AppError::internal)
}

/// What Hugging Face's 401 / 403 mean for `repo`.
pub fn access_error(status: u16, repo: &str) -> AppError {
    let page = format!("{HOST}/{repo}");
    match (status, has_token()) {
        // Hugging Face answers 401 for a repository that doesn't exist too (it won't say which).
        (401, false) => AppError::invalid(format!(
            "{repo} was not found, or needs a Hugging Face sign-in. Check the link; for a gated or private model, save your Hugging Face token first."
        )),
        (401, true) => AppError::invalid(format!(
            "{repo} was not found, or your Hugging Face token can't open it. Check the link and the token."
        )),
        (_, false) => AppError::invalid(format!(
            "{repo} is a gated model: accept its license at {page} and save your Hugging Face token, then add it again."
        )),
        (_, true) => AppError::invalid(format!(
            "Your Hugging Face account has no access to {repo} yet: accept its license at {page}, then add it again."
        )),
    }
}

/// Size and SHA-256 of a file, as Hugging Face publishes them for large (LFS/Xet) files.
/// Also checks the file can be downloaded (a gated model needs the token and its license accepted).
pub async fn file_meta(f: &HfFile) -> AppResult<(u64, String)> {
    let url = f.download_url();
    let r = authorize(client(false)?.head(&url), &url)
        .send()
        .await
        .map_err(|e| AppError::invalid(format!("Could not reach Hugging Face: {e}")))?;
    let status = r.status().as_u16();
    match status {
        401 | 403 => return Err(access_error(status, &f.repo)),
        404 => {
            return Err(AppError::invalid(format!(
                "Not found on Hugging Face: {}. Check the link.",
                f.page()
            )));
        }
        200..=399 => {}
        _ => return Err(AppError::invalid(format!("Hugging Face answered {status} for {}.", f.page()))),
    }
    let header = |name: &str| r.headers().get(name).and_then(|v| v.to_str().ok()).map(|v| v.trim().trim_start_matches("W/").trim_matches('"').to_string());
    let size = header("x-linked-size").and_then(|v| v.parse::<u64>().ok());
    let sha = header("x-linked-etag").filter(|v| v.len() == 64 && v.chars().all(|c| c.is_ascii_hexdigit()));
    match (size, sha) {
        (Some(size), Some(sha)) => Ok((size, sha.to_ascii_lowercase())),
        _ => Err(AppError::invalid(format!("{} is not a large model file on Hugging Face (no size or checksum published).", f.page()))),
    }
}

/// A repository link: `https://huggingface.co/<owner>/<repo>`, or `…/tree/<revision>`.
pub fn parse_repo_link(link: &str) -> Option<(String, String)> {
    let s = link.trim().split(['?', '#']).next().unwrap_or("");
    let s = s
        .strip_prefix("https://")
        .or_else(|| s.strip_prefix("http://"))
        .unwrap_or(s);
    let s = s.strip_prefix("www.").unwrap_or(s);
    let rest = s
        .strip_prefix("huggingface.co/")
        .or_else(|| s.strip_prefix("hf.co/"))?;
    let seg: Vec<&str> = rest.trim_end_matches('/').split('/').collect();
    let ok_name = |x: &str| {
        !x.is_empty()
            && x != "."
            && x != ".."
            && x.chars()
                .all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c))
    };
    let (owner, name, revision) = match seg.as_slice() {
        [o, n] => (*o, *n, "main"),
        [o, n, "tree", r] if ok_name(r) => (*o, *n, *r),
        _ => return None,
    };
    if !ok_name(owner) || !ok_name(name) || matches!(owner, "datasets" | "spaces" | "models") {
        return None;
    }
    Some((format!("{owner}/{name}"), revision.to_string()))
}

/// A repository as the model API lists it (`/api/models/<repo>/revision/<rev>?blobs=true`).
#[derive(Debug, Clone, Default, Deserialize)]
pub struct RepoInfo {
    pub id: String,
    /// The commit the list is for; files are downloaded from it, so they match the list.
    #[serde(default)]
    pub sha: String,
    /// false, "auto" or "manual".
    #[serde(default)]
    pub gated: serde_json::Value,
    #[serde(default)]
    pub config: serde_json::Value,
    /// The model card's tags ("krea2" on Krea 2 fine-tunes that have no pipeline file).
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub siblings: Vec<RepoFile>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct RepoFile {
    pub rfilename: String,
    #[serde(default)]
    pub size: Option<u64>,
    #[serde(default)]
    pub lfs: Option<Lfs>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct Lfs {
    pub sha256: String,
    pub size: u64,
}

impl RepoInfo {
    /// The diffusers pipeline it declares (model_index.json), e.g. "Ideogram46Pipeline".
    pub fn pipeline(&self) -> Option<&str> {
        self.config.get("diffusers")?.get("_class_name")?.as_str()
    }

    pub fn is_gated(&self) -> bool {
        !matches!(
            self.gated,
            serde_json::Value::Bool(false) | serde_json::Value::Null
        )
    }

    fn license_file(&self) -> Option<&str> {
        self.siblings
            .iter()
            .map(|f| f.rfilename.as_str())
            .find(|f| {
                f.to_ascii_uppercase().contains("LICENSE")
                    && f.to_ascii_uppercase().contains("NON-COMMERCIAL")
            })
    }
}

/// Lists a repository's files.
pub async fn repo_info(repo: &str, revision: &str) -> AppResult<RepoInfo> {
    let url = format!("{HOST}/api/models/{repo}/revision/{revision}?blobs=true");
    let r = authorize(client(true)?.get(&url), &url)
        .send()
        .await
        .map_err(|e| AppError::invalid(format!("Could not reach Hugging Face: {e}")))?;
    let status = r.status().as_u16();
    match status {
        200 => r.json().await.map_err(|e| {
            AppError::invalid(format!(
                "Hugging Face sent a file list Kokon can't read: {e}"
            ))
        }),
        401 | 403 => Err(access_error(status, repo)),
        404 => Err(AppError::invalid(format!(
            "{repo} (revision {revision}) was not found on Hugging Face. Check the link."
        ))),
        _ => Err(AppError::invalid(format!(
            "Hugging Face answered {status} for {repo}."
        ))),
    }
}

/// One file to download, and where to.
#[derive(Debug, Clone, PartialEq)]
pub struct PlannedFile {
    pub role: Role,
    pub file: HfFile,
    pub size: u64,
    pub sha256: String,
    pub dest: PathBuf,
}

/// The GGUF a diffusion model in .safetensors becomes after download (convert.rs).
#[derive(Debug, Clone, PartialEq)]
pub struct ConvertPlan {
    /// One file, or the index of a split model ([`write_index`]).
    pub input: PathBuf,
    /// The downloaded .safetensors files, deleted once converted.
    pub sources: Vec<PathBuf>,
    pub output: PathBuf,
    /// `sd-cli -M convert` options that choose the quantization.
    pub quant_args: Vec<String>,
    /// Shown to the admin, e.g. "Q8_0".
    pub quant: String,
}

/// The files Kokon takes from a repository, and what it does with them.
#[derive(Debug, Clone, PartialEq)]
pub struct RepoPlan {
    /// The model family ([`crate::config::QWEN_IMAGE_21`] or [`IDEOGRAM_46`]).
    pub model: String,
    pub files: Vec<PlannedFile>,
    pub convert: Option<ConvertPlan>,
    /// A suggested name for the model.
    pub name: String,
    /// The repository's non-commercial license file, if it has one.
    pub license: Option<String>,
    /// How it samples ([`qwen_schedule`]; Ideogram's settings are its own).
    pub schedule: Schedule,
}

/// Qwen-Image 2.1 Turbo or the base model, from the repository's or file's name: Qwen's,
/// unsloth's and leejet's all say "Turbo" for Turbo. The base model runs its own 40 steps.
pub fn qwen_schedule(name: &str) -> Schedule {
    if name.to_ascii_lowercase().contains("turbo") {
        Schedule::QwenTurbo
    } else {
        Schedule::QwenBase { steps: 40 }
    }
}

/// How a diffusion model of `bf16_bytes` (16-bit weights) is quantized: Q8_0 when that fits
/// in 85% of the GPU's memory, else Q4_K (the engine streams what doesn't fit). Ideogram:
/// only its transformer layers, as the engine's docs/ideogram4.md converts it.
pub fn quantization(model: &str, bf16_bytes: u64, vram_mib: Option<u64>) -> (String, Vec<String>) {
    let q8_bytes = bf16_bytes / 2 * 17 / 16;
    let fits = vram_mib.is_none_or(|v| q8_bytes <= v * 1024 * 1024 * 85 / 100);
    let (label, t) = if fits {
        ("Q8_0", "q8_0")
    } else {
        ("Q4_K", "q4_K")
    };
    let args = if model == IDEOGRAM_46 {
        let rules = [
            "^layers.*adaln_modulation.*weight",
            "layers.*attention.o.*weight",
            "layers.*attention.qkv.*weight",
            // 4.6 keeps q, k, v and the output apart (attention.to_q … to_out.0); 4.0 fuses them.
            "layers.*attention.to_.*weight",
            "layers.*feed_forward.*weight",
        ]
        .map(|r| format!("{r}={t}"))
        .join(",");
        vec!["--tensor-type-rules".into(), rules]
    } else {
        vec!["--type".into(), t.into()]
    };
    (label.into(), args)
}

/// Picks the files of a repository. `dir` is the model's folder (`<sdcpp>/hf/<owner>--<repo>`).
pub fn plan_repo(info: &RepoInfo, dir: &Path, vram_mib: Option<u64>) -> AppResult<RepoPlan> {
    let revision = if info.sha.is_empty() {
        "main".to_string()
    } else {
        info.sha.clone()
    };
    let repo = info.id.clone();
    let lfs = |f: &RepoFile| {
        f.lfs
            .as_ref()
            .map(|l| (l.size, l.sha256.to_ascii_lowercase()))
    };
    let planned = |role: Role, f: &RepoFile| -> AppResult<PlannedFile> {
        let (size, sha256) = lfs(f).ok_or_else(|| {
            AppError::invalid(format!("{} has no checksum on Hugging Face.", f.rfilename))
        })?;
        let file = HfFile {
            repo: repo.clone(),
            revision: revision.clone(),
            path: f
                .rfilename
                .split('/')
                .map(encode_segment)
                .collect::<Vec<_>>()
                .join("/"),
        };
        // Folders become part of the name: Ideogram's transformer and VAE are both
        // "diffusion_pytorch_model.safetensors". Never a path out of the folder.
        let name = f.rfilename.replace('/', "--").replace('\\', "_");
        if f.rfilename
            .split('/')
            .any(|p| p.is_empty() || p == "." || p == "..")
        {
            return Err(AppError::invalid(format!(
                "{repo} lists a file Kokon won't save: {}",
                f.rfilename
            )));
        }
        let dest = dir.join(name);
        Ok(PlannedFile {
            role,
            file,
            size,
            sha256,
            dest,
        })
    };
    let short = repo.rsplit('/').next().unwrap_or(&repo).to_string();
    let license = info
        .license_file()
        .map(|f| format!("{HOST}/{repo}/blob/main/{f}"));
    let pipeline = info.pipeline().unwrap_or("");
    if pipeline.starts_with("Ideogram") {
        if pipeline != "Ideogram46Pipeline" {
            return Err(AppError::invalid(format!(
                "{repo} is {pipeline}: Kokon runs Ideogram 4.6 (ideogram-ai/Ideogram-4.6-dev)."
            )));
        }
        let shards: Vec<&RepoFile> = info
            .siblings
            .iter()
            .filter(|f| {
                f.rfilename.starts_with("transformer/") && f.rfilename.ends_with(".safetensors")
            })
            .collect();
        let vae = info
            .siblings
            .iter()
            .find(|f| f.rfilename.starts_with("vae/") && f.rfilename.ends_with(".safetensors"));
        let (Some(vae), false) = (vae, shards.is_empty()) else {
            return Err(AppError::invalid(format!(
                "{repo} does not have Ideogram 4.6's transformer and VAE files."
            )));
        };
        let mut files = shards
            .iter()
            .map(|f| planned(Role::Diffusion, f))
            .collect::<AppResult<Vec<_>>>()?;
        files.push(planned(Role::Vae, vae)?);
        let sources: Vec<PathBuf> = files
            .iter()
            .filter(|f| f.role == Role::Diffusion)
            .map(|f| f.dest.clone())
            .collect();
        let total: u64 = files
            .iter()
            .filter(|f| f.role == Role::Diffusion)
            .map(|f| f.size)
            .sum();
        let (quant, quant_args) = quantization(IDEOGRAM_46, total, vram_mib);
        let input = if sources.len() == 1 {
            sources[0].clone()
        } else {
            dir.join("transformer.safetensors.index.json")
        };
        let output = dir.join(format!("{short}-{quant}.gguf"));
        let convert = ConvertPlan {
            input,
            sources,
            output,
            quant_args,
            quant,
        };
        return Ok(RepoPlan {
            model: IDEOGRAM_46.into(),
            files,
            convert: Some(convert),
            name: short.replace(['-', '_'], " "),
            license,
            schedule: Schedule::default(),
        });
    }
    if pipeline.starts_with("Krea2") || info.tags.iter().any(|t| t == "krea2") {
        return plan_krea(info, &short, license, vram_mib, planned, dir);
    }
    if pipeline.starts_with("QwenImage") {
        // Qwen's own release (diffusers): the transformer, converted to GGUF. Its VAE and
        // Qwen3-VL text encoder are the shared files Kokon already uses (the texture-fix VAE,
        // a GGUF encoder), so they are not downloaded again.
        if pipeline != "QwenImage21Pipeline" {
            return Err(AppError::invalid(format!(
                "{repo} is {pipeline}: Kokon runs Qwen-Image 2.1 (Qwen/Qwen-Image-2.1 or Qwen/Qwen-Image-2.1-Turbo)."
            )));
        }
        let files = info
            .siblings
            .iter()
            .filter(|f| {
                f.rfilename.starts_with("transformer/") && f.rfilename.ends_with(".safetensors")
            })
            .map(|f| planned(Role::Diffusion, f))
            .collect::<AppResult<Vec<_>>>()?;
        if files.is_empty() {
            return Err(AppError::invalid(format!(
                "{repo} does not have Qwen-Image 2.1's transformer files."
            )));
        }
        let sources: Vec<PathBuf> = files.iter().map(|f| f.dest.clone()).collect();
        let total: u64 = files.iter().map(|f| f.size).sum();
        let (quant, quant_args) = quantization(crate::config::QWEN_IMAGE_21, total, vram_mib);
        let input = if sources.len() == 1 {
            sources[0].clone()
        } else {
            dir.join("transformer.safetensors.index.json")
        };
        return Ok(RepoPlan {
            model: crate::config::QWEN_IMAGE_21.into(),
            files,
            convert: Some(ConvertPlan {
                input,
                sources,
                output: dir.join(format!("{short}-{quant}.gguf")),
                quant_args,
                quant,
            }),
            name: short.replace(['-', '_'], " "),
            license,
            schedule: qwen_schedule(&repo),
        });
    }
    // A repository of GGUF quantizations (Qwen-Image 2.1): the largest that fits the GPU.
    let skip = |n: &str| {
        ["mmproj", "vae", "text", "encoder", "clip", "lora", "upscal"]
            .iter()
            .any(|k| n.contains(k))
    };
    let mut ggufs: Vec<&RepoFile> = info
        .siblings
        .iter()
        .filter(|f| {
            f.rfilename.to_ascii_lowercase().ends_with(".gguf")
                && !skip(&f.rfilename.to_ascii_lowercase())
                && f.lfs.is_some()
        })
        .collect();
    if !ggufs.is_empty() {
        ggufs.sort_by_key(|f| lfs(f).map(|(s, _)| s).unwrap_or(0));
        let budget = vram_mib
            .map(|v| v * 1024 * 1024 * 85 / 100)
            .unwrap_or(u64::MAX);
        let pick = ggufs
            .iter()
            .rev()
            .find(|f| lfs(f).is_some_and(|(s, _)| s <= budget))
            .unwrap_or(&ggufs[0]);
        let file = planned(Role::Diffusion, pick)?;
        let schedule = qwen_schedule(&format!("{repo}/{}", pick.rfilename));
        return Ok(RepoPlan {
            model: crate::config::QWEN_IMAGE_21.into(),
            files: vec![file],
            convert: None,
            name: short.replace(['-', '_'], " "),
            license,
            schedule,
        });
    }
    Err(AppError::invalid(format!(
        "Kokon can't tell which files of {repo} to use. Paste the link of the model file instead (its page on Hugging Face)."
    )))
}

/// Krea 2: the Turbo transformer (diffusers layout), converted to GGUF. A fine-tune's repository
/// holds several (jimmycarter/krea2-turbo-bbox: turbo/, raw/, EMA copies, training steps): Kokon
/// takes `turbo/transformer`, or `transformer` in a repository named Turbo. Raw needs 50 steps
/// with CFG, which Kokon doesn't run. The Wan 2.1 VAE and Qwen3-VL 4B are shared downloads.
fn plan_krea(
    info: &RepoInfo,
    short: &str,
    license: Option<String>,
    vram_mib: Option<u64>,
    planned: impl Fn(Role, &RepoFile) -> AppResult<PlannedFile>,
    dir: &Path,
) -> AppResult<RepoPlan> {
    let repo = &info.id;
    let in_folder = |folder: &str| -> Vec<&RepoFile> {
        info.siblings
            .iter()
            .filter(|f| {
                f.rfilename
                    .strip_prefix(folder)
                    .is_some_and(|rest| !rest.contains('/') && rest.ends_with(".safetensors"))
            })
            .collect()
    };
    let turbo_repo = repo.to_ascii_lowercase().contains("turbo");
    let shards = [Some("turbo/transformer/"), turbo_repo.then_some("transformer/")]
        .into_iter()
        .flatten()
        .map(in_folder)
        .find(|s| !s.is_empty())
        .ok_or_else(|| {
            AppError::invalid(format!(
                "{repo} has no Krea 2 Turbo transformer (turbo/transformer): Kokon runs Krea 2 Turbo, 8 steps without CFG."
            ))
        })?;
    let files = shards
        .into_iter()
        .map(|f| planned(Role::Diffusion, f))
        .collect::<AppResult<Vec<_>>>()?;
    let sources: Vec<PathBuf> = files.iter().map(|f| f.dest.clone()).collect();
    let total: u64 = files.iter().map(|f| f.size).sum();
    let (quant, quant_args) = quantization(KREA_2, total, vram_mib);
    let input = if sources.len() == 1 {
        sources[0].clone()
    } else {
        dir.join("transformer.safetensors.index.json")
    };
    Ok(RepoPlan {
        model: KREA_2.into(),
        files,
        convert: Some(ConvertPlan {
            input,
            sources,
            output: dir.join(format!("{short}-{quant}.gguf")),
            quant_args,
            quant,
        }),
        name: short.replace(['-', '_'], " "),
        license,
        schedule: Schedule::default(),
    })
}

/// The index a split model is converted from: every tensor of every shard (the engine checks
/// each is in the shard the index names), shards by name, next to it.
pub fn write_index(path: &Path, shards: &[PathBuf]) -> AppResult<()> {
    let mut map = serde_json::Map::new();
    for shard in shards {
        let name = shard.file_name().unwrap_or_default().to_string_lossy().into_owned();
        for tensor in tensor_names(shard).map_err(|e| AppError::io("read", shard, e))? {
            map.insert(tensor, serde_json::Value::String(name.clone()));
        }
    }
    let json = serde_json::json!({ "metadata": {}, "weight_map": map });
    std::fs::write(path, json.to_string()).map_err(|e| AppError::io("write", path, e))
}

/// The tensor names in a .safetensors file's header.
fn tensor_names(path: &Path) -> std::io::Result<Vec<String>> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut len = [0u8; 8];
    f.read_exact(&mut len)?;
    let len = u64::from_le_bytes(len);
    if len > 256 << 20 {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "not a .safetensors file"));
    }
    let mut header = vec![0u8; len as usize];
    f.read_exact(&mut header)?;
    let v: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&header).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    Ok(v.into_iter().map(|(k, _)| k).filter(|k| k != "__metadata__").collect())
}

fn encode_segment(s: &str) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// What the admin asked for: a name and the links; files not given use the official ones.
/// `diffusion` may be a repository link: then the other links are not used.
#[derive(Debug, Clone, Deserialize)]
pub struct AddRequest {
    #[serde(default)]
    pub name: String,
    pub diffusion: String,
    #[serde(default)]
    pub vae: Option<String>,
    #[serde(default)]
    pub text_encoder: Option<String>,
    #[serde(default)]
    pub vision_projector: Option<String>,
}

/// The last model added from Hugging Face: downloading, converting, ready, or why it failed.
#[derive(Debug, Clone, Default, Serialize)]
pub struct AddStatus {
    pub name: String,
    pub running: bool,
    /// "download", then "convert" for a model converted to GGUF.
    pub stage: String,
    /// Conversion progress, in tensors.
    pub convert_done: u32,
    pub convert_total: u32,
    /// The GGUF quantization it is converted to.
    pub quant: Option<String>,
    /// Its non-commercial license, to show while it downloads.
    pub license: Option<String>,
    /// The new profile, once its files are downloaded and checked.
    pub profile: Option<String>,
    pub error: Option<String>,
}

/// A profile id for `name` that no profile in `taken` has: "hf-" and the name's letters and digits.
pub fn profile_id(name: &str, taken: &[&str]) -> String {
    let mut slug = String::new();
    for c in name.to_lowercase().chars() {
        if c.is_ascii_alphanumeric() {
            slug.push(c);
        } else if !slug.ends_with('-') && !slug.is_empty() {
            slug.push('-');
        }
    }
    let slug = slug.trim_end_matches('-');
    let base = format!("hf-{}", if slug.is_empty() { "model" } else { &slug[..slug.len().min(48)] });
    let base = base.trim_end_matches('-').to_string();
    (1..).map(|n| if n == 1 { base.clone() } else { format!("{base}-{n}") }).find(|id| !taken.contains(&id.as_str())).unwrap()
}

/// A file Kokon downloaded from Hugging Face (only those are deleted with their model).
pub fn is_downloaded(sdcpp_dir: &Path, file: &Path) -> bool {
    file.starts_with(sdcpp_dir.join(DIR))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_file_links() {
        let f = HfFile::parse(" https://huggingface.co/city96/Qwen-Image-gguf/blob/main/qwen-image-Q4_K_M.gguf?download=true ").unwrap();
        assert_eq!((f.repo.as_str(), f.revision.as_str(), f.path.as_str()), ("city96/Qwen-Image-gguf", "main", "qwen-image-Q4_K_M.gguf"));
        assert_eq!(f.download_url(), "https://huggingface.co/city96/Qwen-Image-gguf/resolve/main/qwen-image-Q4_K_M.gguf");
        assert_eq!(f.page(), "https://huggingface.co/city96/Qwen-Image-gguf/blob/main/qwen-image-Q4_K_M.gguf");
        let g = HfFile::parse("hf.co/Org/Repo/resolve/abc123/split_files/vae/my%20vae.safetensors").unwrap();
        assert_eq!((g.path.as_str(), g.file_name().as_str()), ("split_files/vae/my%20vae.safetensors", "my vae.safetensors"));
        let dir = Path::new("/models");
        assert_eq!(g.dest(dir), Path::new("/models/hf/Org--Repo/my vae.safetensors"));
        let d = g.download(dir, "VAE", 10, "AB".repeat(32).as_str());
        assert_eq!((d.size, d.sha256.len(), d.path(dir)), (10, 64, PathBuf::from("/models/hf/Org--Repo/my vae.safetensors")));
        assert!(d.sha256.chars().all(|c| !c.is_ascii_uppercase()));
    }

    #[test]
    fn refuses_what_is_not_one_model_file() {
        for bad in [
            "https://example.com/a/b/blob/main/x.gguf",
            "https://huggingface.co/owner/repo",
            "https://huggingface.co/owner/repo/tree/main",
            "https://huggingface.co/datasets/owner/repo/blob/main/x.gguf",
            "https://huggingface.co/owner/repo/blob/main/README.md",
            "https://huggingface.co/owner/repo/blob/main/../x.gguf",
            "https://huggingface.co/../repo/blob/main/x.gguf",
            "https://huggingface.co/owner/repo/blob/main/",
        ] {
            assert!(HfFile::parse(bad).is_err(), "{bad}");
        }
        // A decoded slash never leaves the folder.
        assert_eq!(HfFile::parse("https://huggingface.co/o/r/blob/main/a%2F..%2Fb.gguf").unwrap().file_name(), "a_.._b.gguf");
    }

    #[test]
    fn reads_repository_links() {
        assert_eq!(
            parse_repo_link("https://huggingface.co/ideogram-ai/Ideogram-4.6-dev"),
            Some(("ideogram-ai/Ideogram-4.6-dev".into(), "main".into()))
        );
        assert_eq!(
            parse_repo_link("hf.co/o/r/tree/v2/"),
            Some(("o/r".into(), "v2".into()))
        );
        for not in [
            "https://huggingface.co/o/r/blob/main/x.gguf",
            "https://huggingface.co/datasets/o",
            "https://huggingface.co/o/..",
            "https://example.com/o/r",
            "https://huggingface.co/o",
        ] {
            assert_eq!(parse_repo_link(not), None, "{not}");
        }
    }

    /// ideogram-ai/Ideogram-4.6-dev as the model API lists it (2026-12-16, trimmed).
    const IDEOGRAM: &str = r#"{"id":"ideogram-ai/Ideogram-4.6-dev","sha":"3293483fef40536b15b2edbb9696ecb870432493","gated":"auto",
        "config":{"diffusers":{"_class_name":"Ideogram46Pipeline"}},"siblings":[
        {"rfilename":"README.md","size":26529},
        {"rfilename":"magic_prompt_lora/adapter_model.safetensors","size":1679911936,"lfs":{"sha256":"a73f","size":1679911936}},
        {"rfilename":"model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL","size":20598},
        {"rfilename":"text_encoder/model.safetensors","size":16289676216,"lfs":{"sha256":"25fb","size":16289676216}},
        {"rfilename":"transformer/diffusion_pytorch_model-00001-of-00002.safetensors","size":9968337928,"lfs":{"sha256":"22C7","size":9968337928}},
        {"rfilename":"transformer/diffusion_pytorch_model-00002-of-00002.safetensors","size":8595041952,"lfs":{"sha256":"1b41","size":8595041952}},
        {"rfilename":"transformer/diffusion_pytorch_model.safetensors.index.json","size":49143},
        {"rfilename":"vae/diffusion_pytorch_model.safetensors","size":168121390,"lfs":{"sha256":"ddb5","size":168121390}}]}"#;

    #[test]
    fn picks_ideogram_46_files_and_its_conversion() {
        let info: RepoInfo = serde_json::from_str(IDEOGRAM).unwrap();
        assert!(info.is_gated());
        let dir = Path::new("/m/hf/ideogram-ai--Ideogram-4.6-dev");
        let p = plan_repo(&info, dir, Some(16303)).unwrap();
        assert_eq!(p.model, IDEOGRAM_46);
        let names: Vec<(Role, String)> = p
            .files
            .iter()
            .map(|f| {
                (
                    f.role,
                    f.dest.file_name().unwrap().to_string_lossy().into_owned(),
                )
            })
            .collect();
        assert_eq!(
            names,
            [
                (
                    Role::Diffusion,
                    "transformer--diffusion_pytorch_model-00001-of-00002.safetensors".into()
                ),
                (
                    Role::Diffusion,
                    "transformer--diffusion_pytorch_model-00002-of-00002.safetensors".into()
                ),
                (Role::Vae, "vae--diffusion_pytorch_model.safetensors".into()),
            ],
            "no text encoder (Kokon's Qwen3-VL), no prompt LoRA"
        );
        let f = &p.files[0];
        assert_eq!(
            f.file.download_url(),
            "https://huggingface.co/ideogram-ai/Ideogram-4.6-dev/resolve/3293483fef40536b15b2edbb9696ecb870432493/transformer/diffusion_pytorch_model-00001-of-00002.safetensors"
        );
        assert_eq!((f.size, f.sha256.as_str()), (9968337928, "22c7"));
        let c = p.convert.unwrap();
        assert_eq!(c.input, dir.join("transformer.safetensors.index.json"));
        assert_eq!(c.sources.len(), 2);
        assert_eq!(
            (c.quant.as_str(), c.output.clone()),
            ("Q8_0", dir.join("Ideogram-4.6-dev-Q8_0.gguf")),
            "9.8 GB of Q8_0 fits 16 GB"
        );
        assert!(c.quant_args[1].contains("layers.*feed_forward.*weight=q8_0"));
        assert!(
            p.license
                .unwrap()
                .ends_with("LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL")
        );
        assert_eq!(
            plan_repo(&info, dir, Some(8 * 1024))
                .unwrap()
                .convert
                .unwrap()
                .quant,
            "Q4_K",
            "an 8 GB GPU"
        );
    }

    #[test]
    fn picks_the_largest_gguf_that_fits() {
        let info: RepoInfo = serde_json::from_str(
            r#"{"id":"o/qwen-gguf","sha":"abc","gated":false,"siblings":[
            {"rfilename":"q-Q4_K_M.gguf","lfs":{"sha256":"aa","size":12000000000}},
            {"rfilename":"q-Q8_0.gguf","lfs":{"sha256":"bb","size":21000000000}},
            {"rfilename":"mmproj-F16.gguf","lfs":{"sha256":"cc","size":1000000000}}]}"#,
        )
        .unwrap();
        let p = plan_repo(&info, Path::new("/m"), Some(16303)).unwrap();
        assert_eq!(
            (
                p.files.len(),
                p.files[0].file.path.as_str(),
                p.convert.is_none()
            ),
            (1, "q-Q4_K_M.gguf", true)
        );
        assert_eq!(
            plan_repo(&info, Path::new("/m"), Some(32 * 1024))
                .unwrap()
                .files[0]
                .file
                .path,
            "q-Q8_0.gguf"
        );
        let none: RepoInfo =
            serde_json::from_str(r#"{"id":"o/x","siblings":[{"rfilename":"README.md"}]}"#).unwrap();
        assert!(plan_repo(&none, Path::new("/m"), None).is_err());
        let evil: RepoInfo = serde_json::from_str(
            r#"{"id":"o/x","siblings":[{"rfilename":"../x.gguf","lfs":{"sha256":"aa","size":1}}]}"#,
        )
        .unwrap();
        assert!(plan_repo(&evil, Path::new("/m"), None).is_err());
        // unsloth's GGUFs are Turbo; leejet's base GGUFs run the base model's schedule.
        assert_eq!(p.schedule, Schedule::QwenBase { steps: 40 }, "o/qwen-gguf has no 'turbo': base");
        let mut turbo = info.clone();
        turbo.id = "unsloth/Qwen-Image-2.1-Turbo-GGUF".into();
        assert_eq!(plan_repo(&turbo, Path::new("/m"), None).unwrap().schedule, Schedule::QwenTurbo);
    }

    #[test]
    fn takes_the_turbo_transformer_of_a_krea_2_fine_tune() {
        // jimmycarter/krea2-turbo-bbox: no pipeline file, a "krea2" tag, many transformers.
        let shard = |dir: &str, i: u32, size: u64| {
            format!(r#"{{"rfilename":"{dir}/diffusion_pytorch_model-0000{i}-of-00003.safetensors","lfs":{{"sha256":"s{i}","size":{size}}}}}"#)
        };
        let sizes = [9_808_000_000u64, 9_942_000_000, 5_890_000_000];
        let mut siblings = vec![
            r#"{"rfilename":"LICENSE.md"}"#.to_string(),
            r#"{"rfilename":"krea2-bbox-turbo-comfy-latest.safetensors","lfs":{"sha256":"c","size":26283000000}}"#.into(),
            r#"{"rfilename":"lora/krea2-bbox-lora-r64.safetensors","lfs":{"sha256":"l","size":469000000}}"#.into(),
            r#"{"rfilename":"raw/transformer/diffusion_pytorch_model.safetensors","lfs":{"sha256":"r","size":25640000000}}"#.into(),
        ];
        for dir in ["training/epoch-5-step-26137/transformer", "turbo/ema_0.9995/transformer", "turbo/transformer"] {
            siblings.extend((1..=3).map(|i| shard(dir, i, sizes[i as usize - 1])));
        }
        let json = format!(r#"{{"id":"jimmycarter/krea2-turbo-bbox","sha":"abc","config":{{}},"tags":["diffusers","krea2"],"siblings":[{}]}}"#, siblings.join(","));
        let info: RepoInfo = serde_json::from_str(&json).unwrap();
        let p = plan_repo(&info, Path::new("/m"), Some(16303)).unwrap();
        assert_eq!(p.model, KREA_2);
        let paths: Vec<&str> = p.files.iter().map(|f| f.file.path.as_str()).collect();
        assert_eq!(paths, (1..=3).map(|i| format!("turbo/transformer/diffusion_pytorch_model-0000{i}-of-00003.safetensors")).collect::<Vec<_>>());
        let c = p.convert.unwrap();
        assert_eq!((c.quant.as_str(), c.output), ("Q8_0", Path::new("/m").join("krea2-turbo-bbox-Q8_0.gguf")), "13.6 GB fits 16 GB");
        assert_eq!((p.name.as_str(), p.license), ("krea2 turbo bbox", None), "its license is not non-commercial");
        // Raw only: Kokon runs no 50-step CFG model.
        let raw = json.replace("turbo/transformer", "other/transformer").replace("jimmycarter/krea2-turbo-bbox", "o/krea2-raw-ft");
        let err = plan_repo(&serde_json::from_str(&raw).unwrap(), Path::new("/m"), None).unwrap_err();
        assert!(err.message.contains("Turbo"), "{}", err.message);
    }

    #[test]
    fn converts_qwens_own_release() {
        // Qwen/Qwen-Image-2.1 (diffusers): two transformer shards, its own VAE and encoder.
        let pipe = |id: &str, class: &str| -> RepoInfo {
            serde_json::from_str(&format!(
                r#"{{"id":"{id}","sha":"abc","config":{{"diffusers":{{"_class_name":"{class}"}}}},"siblings":[
                {{"rfilename":"transformer/diffusion_pytorch_model-00001-of-00002.safetensors","lfs":{{"sha256":"aa","size":9970000000}}}},
                {{"rfilename":"transformer/diffusion_pytorch_model-00002-of-00002.safetensors","lfs":{{"sha256":"bb","size":4260000000}}}},
                {{"rfilename":"vae/diffusion_pytorch_model.safetensors","lfs":{{"sha256":"cc","size":1350000000}}}},
                {{"rfilename":"text_encoder/model-00001-of-00004.safetensors","lfs":{{"sha256":"dd","size":4900000000}}}}]}}"#
            ))
            .unwrap()
        };
        let repo = |id: &str| pipe(id, "QwenImage21Pipeline");
        let p = plan_repo(&repo("Qwen/Qwen-Image-2.1"), Path::new("/m"), Some(16303)).unwrap();
        assert_eq!(p.model, crate::config::QWEN_IMAGE_21);
        assert!(p.files.iter().all(|f| f.role == Role::Diffusion) && p.files.len() == 2, "the shared VAE and encoder are used");
        let c = p.convert.unwrap();
        assert_eq!((c.input, c.sources.len(), c.quant.as_str()), (Path::new("/m").join("transformer.safetensors.index.json"), 2, "Q8_0"));
        assert_eq!(c.output, Path::new("/m").join("Qwen-Image-2.1-Q8_0.gguf"));
        assert_eq!((p.name.as_str(), p.schedule), ("Qwen Image 2.1", Schedule::QwenBase { steps: 40 }));
        let t = plan_repo(&repo("Qwen/Qwen-Image-2.1-Turbo"), Path::new("/m"), Some(8192)).unwrap();
        assert_eq!((t.schedule, t.convert.unwrap().quant.as_str()), (Schedule::QwenTurbo, "Q4_K"));
        let err = plan_repo(&pipe("Qwen/Qwen-Image-2512", "QwenImagePipeline"), Path::new("/m"), None).unwrap_err();
        assert!(err.message.contains("Qwen-Image 2.1"), "{}", err.message);
    }

    #[test]
    fn indexes_every_tensor_of_a_split_model() {
        let dir = std::env::temp_dir().join(format!("kokon-hf-index-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let shard = |name: &str, tensors: &[&str]| {
            let mut h = serde_json::Map::new();
            h.insert("__metadata__".into(), serde_json::json!({}));
            for (i, t) in tensors.iter().enumerate() {
                h.insert(t.to_string(), serde_json::json!({"dtype": "BF16", "shape": [1], "data_offsets": [i * 2, i * 2 + 2]}));
            }
            let h = serde_json::Value::Object(h).to_string().into_bytes();
            let mut b = (h.len() as u64).to_le_bytes().to_vec();
            b.extend(h);
            b.extend(vec![0u8; tensors.len() * 2]);
            let p = dir.join(name);
            std::fs::write(&p, b).unwrap();
            p
        };
        let shards = [shard("a-00001-of-00002.safetensors", &["layers.0.w", "input_proj.weight"]), shard("a-00002-of-00002.safetensors", &["layers.1.w"])];
        let index = dir.join("a.index.json");
        write_index(&index, &shards).unwrap();
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&index).unwrap()).unwrap();
        assert_eq!(v["weight_map"]["input_proj.weight"], "a-00001-of-00002.safetensors");
        assert_eq!(v["weight_map"]["layers.1.w"], "a-00002-of-00002.safetensors");
        assert_eq!(v["weight_map"].as_object().unwrap().len(), 3, "no __metadata__");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_token_is_private_and_checked() {
        let dir = std::env::temp_dir().join(format!("kokon-hf-token-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(set_token(&dir, Some("not a token")).is_err());
        set_token(&dir, Some(" hf_abcdefgh123 ")).unwrap();
        assert!(has_token());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                std::fs::metadata(token_path(&dir))
                    .unwrap()
                    .permissions()
                    .mode()
                    & 0o777,
                0o600
            );
        }
        let c = reqwest::Client::new();
        let sent = |url: &str| {
            authorize(c.get(url), url)
                .build()
                .unwrap()
                .headers()
                .contains_key("authorization")
        };
        assert!(sent("https://huggingface.co/o/r/resolve/main/x.gguf"));
        assert!(!sent("https://huggingface.co.evil.example/x") && !sent("https://github.com/x"));
        set_token(&dir, None).unwrap();
        assert!(!has_token() && !token_path(&dir).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn profile_ids_are_unique_and_plain() {
        assert_eq!(profile_id("My Qwen  finetune (Q8)!", &[]), "hf-my-qwen-finetune-q8");
        assert_eq!(profile_id("My Qwen finetune Q8", &["hf-my-qwen-finetune-q8"]), "hf-my-qwen-finetune-q8-2");
        assert_eq!(profile_id("???", &[]), "hf-model");
        assert!(is_downloaded(Path::new("/m"), Path::new("/m/hf/a--b/x.gguf")) && !is_downloaded(Path::new("/m"), Path::new("/m/x.gguf")));
    }
}
