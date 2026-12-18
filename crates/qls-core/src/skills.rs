//! Prompt+ skills: a guide for one model family (how to write its prompts), attached in Settings
//! and put in front of Prompt+'s instructions for every job with that family. A skill is a
//! Markdown file (`SKILL.md`, `.md`, `.txt`) or a skill package (`.skill`, `.zip`): its `SKILL.md`
//! followed by the other Markdown files it carries (references). YAML front matter is dropped.
//!
//! The skill comes first in the system prompt, the same text for every job of that family, so
//! llama.cpp keeps it read in its RAM prompt cache (`writer.rs`): only the job's own words are
//! read again.
//!
//! Stored as `<sdcpp_dir>/skills/<family>.md` with `<family>.json` (name, added).

use std::io::Read;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::config::AppConfig;
use crate::error::{AppError, AppResult};

/// About 20 000 tokens: with the job's words, an image and the answer it fits the writer's
/// context (`writer::CONTEXT`).
pub const MAX_CHARS: usize = 80_000;
/// Largest file taken (a package with pictures is mostly pictures; only its text is kept).
pub const MAX_FILE: usize = 32 << 20;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Skill {
    pub family: String,
    /// The file's name as attached.
    pub name: String,
    pub chars: usize,
    pub added: String,
}

pub fn dir(cfg: &AppConfig) -> PathBuf {
    // Tests never read the user's skills (a test's AppConfig::default() points at the real folder).
    #[cfg(test)]
    if cfg.sdcpp_dir == crate::config::default_sdcpp_dir() {
        return std::env::temp_dir().join("kokon-tests-no-skills");
    }
    cfg.sdcpp_dir.join("skills")
}

fn safe(family: &str) -> bool {
    !family.is_empty() && family.len() <= 64 && family.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '.' | '_')) && !family.starts_with('.')
}

fn paths(cfg: &AppConfig, family: &str) -> AppResult<(PathBuf, PathBuf)> {
    if !safe(family) {
        return Err(AppError::invalid("Unknown model family."));
    }
    let d = dir(cfg);
    Ok((d.join(format!("{family}.md")), d.join(format!("{family}.json"))))
}

/// The skill attached for `family`, if any.
pub fn get(cfg: &AppConfig, family: &str) -> Option<Skill> {
    let (_, meta) = paths(cfg, family).ok()?;
    serde_json::from_slice(&std::fs::read(meta).ok()?).ok()
}

/// Its text (None when there is none).
pub fn text(cfg: &AppConfig, family: &str) -> Option<String> {
    get(cfg, family)?;
    let (md, _) = paths(cfg, family).ok()?;
    std::fs::read_to_string(md).ok().filter(|t| !t.trim().is_empty())
}

/// Every attached skill.
pub fn list(cfg: &AppConfig) -> Vec<Skill> {
    let Ok(rd) = std::fs::read_dir(dir(cfg)) else { return Vec::new() };
    let mut out: Vec<Skill> = rd
        .flatten()
        .filter_map(|e| e.path().file_stem().and_then(|s| s.to_str()).map(str::to_owned).filter(|_| e.path().extension().is_some_and(|x| x == "json")))
        .filter_map(|f| get(cfg, &f))
        .collect();
    out.sort_by(|a, b| a.family.cmp(&b.family));
    out
}

/// Attaches `bytes` (a file named `name`) as the skill for `family`, replacing the one before.
pub fn attach(cfg: &AppConfig, family: &str, name: &str, bytes: &[u8]) -> AppResult<Skill> {
    let (md, meta) = paths(cfg, family)?;
    if bytes.len() > MAX_FILE {
        return Err(AppError::invalid("This file is too large for a skill."));
    }
    let lower = name.to_ascii_lowercase();
    let text = if lower.ends_with(".zip") || lower.ends_with(".skill") || bytes.starts_with(b"PK\x03\x04") { from_package(bytes)? } else { from_markdown(bytes)? };
    if text.chars().count() > MAX_CHARS {
        return Err(AppError::invalid(format!("This skill is too long for Prompt+ ({} characters; at most {MAX_CHARS}).", text.chars().count())));
    }
    let skill = Skill { family: family.to_string(), name: name.trim().chars().take(120).collect(), chars: text.chars().count(), added: crate::store::now_rfc3339() };
    std::fs::create_dir_all(dir(cfg)).map_err(|e| AppError::io("create the skills folder", &dir(cfg), e))?;
    std::fs::write(&md, &text).map_err(|e| AppError::io("save the skill as", &md, e))?;
    std::fs::write(&meta, serde_json::to_vec_pretty(&skill).map_err(AppError::internal)?).map_err(|e| AppError::io("save the skill as", &meta, e))?;
    Ok(skill)
}

pub fn remove(cfg: &AppConfig, family: &str) -> AppResult<()> {
    let (md, meta) = paths(cfg, family)?;
    let _ = std::fs::remove_file(meta);
    let _ = std::fs::remove_file(md);
    Ok(())
}

fn from_markdown(bytes: &[u8]) -> AppResult<String> {
    let s = std::str::from_utf8(bytes).map_err(|_| AppError::invalid("A skill is a text file (Markdown) or a .skill / .zip package."))?;
    let t = strip_front_matter(s).trim().to_string();
    if t.is_empty() {
        return Err(AppError::invalid("This skill is empty."));
    }
    Ok(t)
}

/// `SKILL.md` (the shallowest one), then the package's other Markdown files in path order, each
/// under its path.
fn from_package(bytes: &[u8]) -> AppResult<String> {
    let bad = || AppError::invalid("This package has no SKILL.md.");
    let mut zip = zip::ZipArchive::new(std::io::Cursor::new(bytes)).map_err(|_| AppError::invalid("This file is not a readable .skill / .zip package."))?;
    let mut docs: Vec<(String, String)> = Vec::new();
    let mut total = 0usize;
    for i in 0..zip.len() {
        let mut f = zip.by_index(i).map_err(|_| bad())?;
        let name = f.name().replace('\\', "/");
        if f.is_dir() || !(name.to_ascii_lowercase().ends_with(".md") || name.to_ascii_lowercase().ends_with(".txt")) || name.split('/').any(|p| p.starts_with('.') || p == "__MACOSX") {
            continue;
        }
        let mut s = String::new();
        // Bounded: a hostile package cannot fill memory.
        (&mut f).take((MAX_CHARS * 4) as u64).read_to_string(&mut s).map_err(|_| AppError::invalid(format!("{name} is not UTF-8 text.")))?;
        total += s.len();
        if total > MAX_CHARS * 8 {
            return Err(AppError::invalid(format!("This skill is too long for Prompt+ (at most {MAX_CHARS} characters).")));
        }
        docs.push((name, s));
    }
    let main = docs.iter().enumerate().filter(|(_, (n, _))| n.rsplit('/').next().is_some_and(|f| f.eq_ignore_ascii_case("SKILL.md"))).min_by_key(|(_, (n, _))| (n.matches('/').count(), n.clone())).map(|(i, _)| i).ok_or_else(bad)?;
    let (main_name, main_text) = docs.remove(main);
    let root = main_name.rfind('/').map_or("", |i| &main_name[..=i]).to_string();
    let mut out = strip_front_matter(&main_text).trim().to_string();
    docs.retain(|(n, _)| n.starts_with(&root));
    docs.sort_by(|a, b| a.0.cmp(&b.0));
    for (n, t) in docs {
        let t = strip_front_matter(&t).trim().to_string();
        if !t.is_empty() {
            out.push_str(&format!("\n\n---\n\n# {}\n\n{t}", &n[root.len()..]));
        }
    }
    Ok(out)
}

fn strip_front_matter(s: &str) -> &str {
    let s = s.trim_start_matches('\u{feff}');
    let Some(rest) = s.strip_prefix("---\n").or_else(|| s.strip_prefix("---\r\n")) else { return s };
    for end in ["\n---\n", "\n---\r\n"] {
        if let Some(i) = rest.find(end) {
            return &rest[i + end.len()..];
        }
    }
    rest.strip_suffix("\n---").map_or(s, |_| "")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::path::Path;

    fn cfg(d: &Path) -> AppConfig {
        AppConfig { sdcpp_dir: d.to_path_buf(), ..AppConfig::default() }
    }

    #[test]
    fn markdown_skill_without_its_front_matter() {
        let d = tempfile::tempdir().unwrap();
        let c = cfg(d.path());
        let s = attach(&c, "ideogram-4.6", "SKILL.md", b"---\nname: x\ndescription: y\n---\n# Ideogram\n\nWrite JSON.\n").unwrap();
        assert_eq!((s.name.as_str(), s.chars), ("SKILL.md", "# Ideogram\n\nWrite JSON.".len()));
        assert_eq!(text(&c, "ideogram-4.6").as_deref(), Some("# Ideogram\n\nWrite JSON."));
        assert_eq!(list(&c).len(), 1);
        assert!(text(&c, "krea-2").is_none());
        remove(&c, "ideogram-4.6").unwrap();
        assert!(text(&c, "ideogram-4.6").is_none() && list(&c).is_empty());
    }

    #[test]
    fn package_skill_with_its_references() {
        let d = tempfile::tempdir().unwrap();
        let c = cfg(d.path());
        let mut buf = std::io::Cursor::new(Vec::new());
        {
            let mut z = zip::ZipWriter::new(&mut buf);
            let o = zip::write::SimpleFileOptions::default();
            for (n, t) in [("ideo/references/b.md", "B ref"), ("ideo/SKILL.md", "---\nname: i\n---\nMain"), ("ideo/references/a.md", "A ref"), ("ideo/logo.png", "\u{0}png"), ("other/x.md", "elsewhere")] {
                z.start_file(n, o).unwrap();
                z.write_all(t.as_bytes()).unwrap();
            }
            z.finish().unwrap();
        }
        attach(&c, "ideogram-4.6", "ideogram.skill", buf.get_ref()).unwrap();
        assert_eq!(text(&c, "ideogram-4.6").unwrap(), "Main\n\n---\n\n# references/a.md\n\nA ref\n\n---\n\n# references/b.md\n\nB ref");
    }

    #[test]
    fn refuses_what_is_not_a_skill() {
        let d = tempfile::tempdir().unwrap();
        let c = cfg(d.path());
        assert!(attach(&c, "../x", "a.md", b"x").is_err(), "no paths as family");
        assert!(attach(&c, "krea-2", "a.md", b"  \n").is_err());
        assert!(attach(&c, "krea-2", "a.md", &[0xff, 0xfe, 0]).is_err());
        assert!(attach(&c, "krea-2", "a.zip", b"PK\x03\x04broken").is_err());
        assert!(attach(&c, "krea-2", "a.md", "x".repeat(MAX_CHARS + 1).as_bytes()).unwrap_err().message.contains("too long"));
        assert!(list(&c).is_empty());
    }
}
