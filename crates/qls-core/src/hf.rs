//! Models an admin adds from Hugging Face links (Settings → Models → Add from Hugging Face).
//!
//! A link names one file of a public repository. Its size and SHA-256 come from Hugging Face
//! itself (the `X-Linked-Size` / `X-Linked-Etag` headers of the file's download link, what
//! `huggingface_hub` reads too), so the installer checks every downloaded byte as it does for
//! the official files. The files go to `<stable-diffusion.cpp folder>/hf/<owner>--<repo>/`,
//! are checked as Qwen-Image 2.1 files (modelfile.rs) once downloaded, and become a model
//! profile every user can pick for their images (`GenerationRequest::model`).

use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::catalog::{Download, FileKind};
use crate::error::{AppError, AppResult};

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
            dest: leak(self.dest(sdcpp_dir).to_string_lossy().into_owned()),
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

/// Size and SHA-256 of a file, as Hugging Face publishes them for large (LFS/Xet) files.
pub async fn file_meta(f: &HfFile) -> AppResult<(u64, String)> {
    let client = reqwest::Client::builder()
        .user_agent(concat!("kokon/", env!("CARGO_PKG_VERSION")))
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(30))
        .build()
        .map_err(AppError::internal)?;
    let r = client.head(f.download_url()).send().await.map_err(|e| AppError::invalid(format!("Could not reach Hugging Face: {e}")))?;
    let status = r.status().as_u16();
    match status {
        // Hugging Face answers 401 for a repository that doesn't exist too (it won't say which).
        401 => return Err(AppError::invalid(format!("{} was not found, or is private. Check the link: Kokon downloads public files only.", f.repo))),
        403 => return Err(AppError::invalid(format!("{} needs a Hugging Face sign-in (a gated model). Kokon downloads public files only.", f.repo))),
        404 => return Err(AppError::invalid(format!("Not found on Hugging Face: {}. Check the link.", f.page()))),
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

/// What the admin asked for: a name and the links; files not given use the official ones.
#[derive(Debug, Clone, Deserialize)]
pub struct AddRequest {
    pub name: String,
    pub diffusion: String,
    #[serde(default)]
    pub vae: Option<String>,
    #[serde(default)]
    pub text_encoder: Option<String>,
    #[serde(default)]
    pub vision_projector: Option<String>,
}

/// The last model added from Hugging Face: downloading, ready, or why it failed.
#[derive(Debug, Clone, Default, Serialize)]
pub struct AddStatus {
    pub name: String,
    pub running: bool,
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
    fn profile_ids_are_unique_and_plain() {
        assert_eq!(profile_id("My Qwen  finetune (Q8)!", &[]), "hf-my-qwen-finetune-q8");
        assert_eq!(profile_id("My Qwen finetune Q8", &["hf-my-qwen-finetune-q8"]), "hf-my-qwen-finetune-q8-2");
        assert_eq!(profile_id("???", &[]), "hf-model");
        assert!(is_downloaded(Path::new("/m"), Path::new("/m/hf/a--b/x.gguf")) && !is_downloaded(Path::new("/m"), Path::new("/m/x.gguf")));
    }
}
