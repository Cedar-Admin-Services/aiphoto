//! Converts a downloaded diffusion model from .safetensors to GGUF with the engine's own tool
//! (`sd-cli -M convert`, stable-diffusion.cpp), shown with progress and stoppable.
//!
//! sd-cli writes a progress bar to stdout, `|####   |  12/238 - 1.38GB/s`, redrawn after a
//! carriage return; the tensor counts are read from it. Measured on the RTX 5080 box: the
//! Qwen-Image 2.1 VAE (238 tensors, 675 MB) converts in 0.5 s, about 1.4 GB/s.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use crate::error::{AppError, AppResult};

/// The converter in the engine folder.
pub fn tool(engine_dir: &Path) -> PathBuf {
    engine_dir.join(if cfg!(windows) {
        "sd-cli.exe"
    } else {
        "sd-cli"
    })
}

/// The command line: `input` (a .safetensors file or a split model's index) to `output`.
pub fn args(input: &Path, output: &Path, quant_args: &[String]) -> Vec<String> {
    let mut a = vec![
        "-M".into(),
        "convert".into(),
        "-m".into(),
        input.to_string_lossy().into_owned(),
        "-o".into(),
        output.to_string_lossy().into_owned(),
    ];
    a.extend(quant_args.iter().cloned());
    a
}

/// The last `done/total` of sd-cli's progress output.
pub fn progress(text: &str) -> Option<(u32, u32)> {
    text.split(['\r', '\n']).rev().find_map(|line| {
        let (_, after) = line.rsplit_once('|')?;
        let (counts, _) = after.split_once(" - ")?;
        let (d, t) = counts.trim().split_once('/')?;
        Some((d.trim().parse().ok()?, t.trim().parse().ok()?))
    })
}

/// Runs the conversion. Writes `output` through a `.part` file, so a stopped or failed
/// conversion leaves nothing that looks finished. `on_progress(done, total)` gets the tensor counts.
pub fn run(
    engine_dir: &Path,
    input: &Path,
    output: &Path,
    quant_args: &[String],
    cancel: &Arc<AtomicBool>,
    on_progress: impl Fn(u32, u32) + Send + 'static,
) -> AppResult<()> {
    let exe = tool(engine_dir);
    if !exe.is_file() {
        return Err(AppError::invalid(format!(
            "The model converter ({}) is not installed with the engine.",
            exe.display()
        )));
    }
    let part = output.with_extension("gguf.part");
    let _ = std::fs::remove_file(&part);
    let mut cmd = Command::new(&exe);
    cmd.args(args(input, &part, quant_args))
        .current_dir(engine_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(target_os = "linux")]
    cmd.env("LD_LIBRARY_PATH", engine_dir);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| AppError::internal(format!("Could not start the model converter: {e}")))?;
    let mut out = child.stdout.take().expect("piped");
    let reader = std::thread::spawn(move || {
        let mut buf = [0u8; 8192];
        let mut tail = String::new();
        while let Ok(n) = out.read(&mut buf) {
            if n == 0 {
                break;
            }
            tail.push_str(&String::from_utf8_lossy(&buf[..n]));
            if let Some((d, t)) = progress(&tail) {
                on_progress(d, t);
            }
            if tail.len() > 4096 {
                tail = tail[tail.len() - 512..].to_string();
            }
        }
    });
    let mut err = child.stderr.take().expect("piped");
    let errors = std::thread::spawn(move || {
        let mut s = String::new();
        let _ = err.read_to_string(&mut s);
        s
    });
    let status = loop {
        if cancel.load(Ordering::SeqCst) {
            let _ = child.kill();
            let _ = child.wait();
            let _ = reader.join();
            let _ = std::fs::remove_file(&part);
            return Err(AppError::invalid("The conversion was stopped."));
        }
        match child.try_wait() {
            Ok(Some(s)) => break s,
            Ok(None) => std::thread::sleep(Duration::from_millis(200)),
            Err(e) => return Err(AppError::internal(e)),
        }
    };
    let _ = reader.join();
    let stderr = errors.join().unwrap_or_default();
    if !status.success() || !part.is_file() {
        let _ = std::fs::remove_file(&part);
        let last = stderr
            .lines()
            .rev()
            .find(|l| l.contains("[E]") || l.contains("error"))
            .unwrap_or("")
            .trim()
            .to_string();
        return Err(AppError::invalid(format!(
            "The conversion to GGUF failed ({status}). {last}"
        )));
    }
    std::fs::rename(&part, output).map_err(|e| AppError::io("save", output, e))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_progress_bar() {
        // As sd-cli prints it (kokon-1013-1814814).
        let out = "[I] streaming convert with 6 threads --- convert.cpp:202\n  |#     |   1/238 -   0.02MB/s\x1b[K\r  |##    |  12/238 - 803.44MB/s\x1b[K\r";
        assert_eq!(progress(out), Some((12, 238)));
        assert_eq!(progress("[I] collected 238 tensors for export"), None);
        let a = args(
            Path::new("/m/in.json"),
            Path::new("/m/out.gguf"),
            &["--type".into(), "q8_0".into()],
        );
        assert_eq!(
            a,
            [
                "-M",
                "convert",
                "-m",
                "/m/in.json",
                "-o",
                "/m/out.gguf",
                "--type",
                "q8_0"
            ]
        );
    }

    #[test]
    fn a_missing_converter_is_a_clear_error() {
        let dir = std::env::temp_dir().join("kokon-convert-none");
        let e = run(
            &dir,
            Path::new("a"),
            Path::new("b.gguf"),
            &[],
            &Arc::new(AtomicBool::new(false)),
            |_, _| {},
        )
        .unwrap_err();
        assert!(e.message.contains("not installed"));
    }
}
