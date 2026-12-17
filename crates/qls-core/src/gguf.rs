//! Renames and reshapes the tensors of a GGUF file: the tensor table is rewritten, every tensor's
//! data is copied unchanged (offsets are relative to the data section, so they stay valid).
//! Used for Krea 2, whose diffusers names stable-diffusion.cpp only partly converts (krea2.rs).

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

/// A tensor of the table: its dimensions in GGUF order (innermost first, as ggml's `ne`).
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    pub name: String,
    pub dims: Vec<u64>,
    pub kind: u32,
    pub offset: u64,
}

struct Header {
    version: u32,
    kv: Vec<u8>,
    n_kv: u64,
    tensors: Vec<Tensor>,
    alignment: u64,
    data_start: u64,
}

fn read_u32(r: &mut impl Read) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(r: &mut impl Read) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn bad(why: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, why.to_string())
}

fn read_string(r: &mut impl Read, out: &mut Vec<u8>) -> io::Result<String> {
    let n = read_u64(r)?;
    if n > 1 << 30 {
        return Err(bad("not a GGUF file"));
    }
    let mut b = vec![0u8; n as usize];
    r.read_exact(&mut b)?;
    out.extend(n.to_le_bytes());
    out.extend(&b);
    String::from_utf8(b).map_err(|_| bad("not a GGUF file"))
}

/// Copies one metadata value into `out`; returns it when it is a u32 (the alignment).
fn read_value(r: &mut impl Read, kind: u32, out: &mut Vec<u8>) -> io::Result<Option<u64>> {
    let fixed = match kind {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        8 => {
            read_string(r, out)?;
            return Ok(None);
        }
        9 => {
            let inner = read_u32(r)?;
            let n = read_u64(r)?;
            out.extend(inner.to_le_bytes());
            out.extend(n.to_le_bytes());
            for _ in 0..n {
                read_value(r, inner, out)?;
            }
            return Ok(None);
        }
        _ => return Err(bad("unknown GGUF value type")),
    };
    let mut b = vec![0u8; fixed];
    r.read_exact(&mut b)?;
    out.extend(&b);
    Ok((kind == 4).then(|| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as u64))
}

fn read_header(r: &mut (impl Read + Seek)) -> io::Result<Header> {
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != b"GGUF" {
        return Err(bad("not a GGUF file"));
    }
    let version = read_u32(r)?;
    if !(2..=3).contains(&version) {
        return Err(bad("unsupported GGUF version"));
    }
    let n_tensors = read_u64(r)?;
    let n_kv = read_u64(r)?;
    let mut kv = Vec::new();
    let mut alignment = 32;
    for _ in 0..n_kv {
        let key = read_string(r, &mut kv)?;
        let kind = read_u32(r)?;
        kv.extend(kind.to_le_bytes());
        if let Some(v) = read_value(r, kind, &mut kv)? {
            if key == "general.alignment" && v > 0 {
                alignment = v;
            }
        }
    }
    let mut tensors = Vec::new();
    for _ in 0..n_tensors {
        let name = read_string(r, &mut Vec::new())?;
        let n_dims = read_u32(r)?;
        if n_dims > 8 {
            return Err(bad("not a GGUF file"));
        }
        let dims = (0..n_dims).map(|_| read_u64(r)).collect::<io::Result<Vec<_>>>()?;
        let kind = read_u32(r)?;
        let offset = read_u64(r)?;
        tensors.push(Tensor { name, dims, kind, offset });
    }
    let end = r.stream_position()?;
    Ok(Header { version, kv, n_kv, tensors, alignment, data_start: end.div_ceil(alignment) * alignment })
}

/// The tensor table of a GGUF file.
pub fn tensors(path: &Path) -> io::Result<Vec<Tensor>> {
    Ok(read_header(&mut BufReader::new(File::open(path)?))?.tensors)
}

/// Gives tensors the name and dimensions `change` returns (None: unchanged). A new dimension
/// list must hold as many elements. Writes the file next to it, then replaces it; nothing is
/// written when no tensor changes. Returns whether the file changed.
pub fn rewrite(path: &Path, change: impl Fn(&Tensor) -> Option<(String, Vec<u64>)>) -> io::Result<bool> {
    let mut r = BufReader::new(File::open(path)?);
    let h = read_header(&mut r)?;
    let mut changed = false;
    let mut out_tensors = Vec::with_capacity(h.tensors.len());
    for t in &h.tensors {
        let mut t2 = t.clone();
        if let Some((name, dims)) = change(t) {
            if dims.iter().product::<u64>() != t.dims.iter().product::<u64>() {
                return Err(bad(&format!("{}: a new shape must keep its size", t.name)));
            }
            changed |= name != t.name || dims != t.dims;
            t2.name = name;
            t2.dims = dims;
        }
        out_tensors.push(t2);
    }
    if !changed {
        return Ok(false);
    }
    let tmp = path.with_extension("gguf.rewrite");
    let written = (|| -> io::Result<()> {
        let mut w = BufWriter::with_capacity(1 << 22, File::create(&tmp)?);
        let mut head = b"GGUF".to_vec();
        head.extend(h.version.to_le_bytes());
        head.extend((out_tensors.len() as u64).to_le_bytes());
        head.extend(h.n_kv.to_le_bytes());
        head.extend(&h.kv);
        for t in &out_tensors {
            head.extend((t.name.len() as u64).to_le_bytes());
            head.extend(t.name.as_bytes());
            head.extend((t.dims.len() as u32).to_le_bytes());
            for d in &t.dims {
                head.extend(d.to_le_bytes());
            }
            head.extend(t.kind.to_le_bytes());
            head.extend(t.offset.to_le_bytes());
        }
        let padded = (head.len() as u64).div_ceil(h.alignment) * h.alignment;
        head.resize(padded as usize, 0);
        w.write_all(&head)?;
        r.seek(SeekFrom::Start(h.data_start))?;
        io::copy(&mut r, &mut w)?;
        w.into_inner().map_err(|e| e.into_error())?.sync_all()
    })();
    if let Err(e) = written {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    std::fs::rename(&tmp, path)?;
    Ok(true)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A GGUF file with string metadata, an alignment and F32 tensors holding `data`.
    pub(crate) fn write(path: &Path, tensors: &[(&str, &[u64], &[f32])]) {
        let s = |b: &mut Vec<u8>, x: &str| {
            b.extend((x.len() as u64).to_le_bytes());
            b.extend(x.as_bytes());
        };
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend((tensors.len() as u64).to_le_bytes());
        b.extend(2u64.to_le_bytes());
        s(&mut b, "general.architecture");
        b.extend(8u32.to_le_bytes());
        s(&mut b, "krea2");
        s(&mut b, "general.alignment");
        b.extend(4u32.to_le_bytes());
        b.extend(32u32.to_le_bytes());
        let mut data = Vec::new();
        for (n, dims, values) in tensors {
            s(&mut b, n);
            b.extend((dims.len() as u32).to_le_bytes());
            for d in *dims {
                b.extend(d.to_le_bytes());
            }
            b.extend(0u32.to_le_bytes());
            b.extend((data.len() as u64).to_le_bytes());
            for v in *values {
                data.extend(v.to_le_bytes());
            }
            data.resize(data.len().div_ceil(32) * 32, 0);
        }
        b.resize(b.len().div_ceil(32) * 32, 0);
        b.extend(data);
        std::fs::write(path, b).unwrap();
    }

    /// The F32 values of tensor `name`.
    pub(crate) fn values(path: &Path, name: &str) -> Vec<f32> {
        let mut r = BufReader::new(File::open(path).unwrap());
        let h = read_header(&mut r).unwrap();
        let t = h.tensors.iter().find(|t| t.name == name).unwrap();
        let n = t.dims.iter().product::<u64>() as usize;
        r.seek(SeekFrom::Start(h.data_start + t.offset)).unwrap();
        let mut b = vec![0u8; n * 4];
        r.read_exact(&mut b).unwrap();
        b.chunks(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }

    #[test]
    fn renames_and_reshapes_keeping_the_data() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("m.gguf");
        write(&f, &[("a.weight", &[3, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), ("b", &[2], &[7.0, 8.0])]);
        let a_long_name = "a.much.longer.name.than.before.so.the.table.grows.past.its.padding";
        let changed = rewrite(&f, |t| (t.name == "a.weight").then(|| (a_long_name.to_string(), vec![6]))).unwrap();
        assert!(changed);
        let t = tensors(&f).unwrap();
        assert_eq!((t[0].name.as_str(), t[0].dims.clone(), t[1].name.as_str()), (a_long_name, vec![6], "b"));
        assert_eq!(values(&f, a_long_name), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(values(&f, "b"), vec![7.0, 8.0]);
        // Nothing to change: the file is not written; a wrong size is refused.
        assert!(!rewrite(&f, |_| None).unwrap());
        assert!(rewrite(&f, |t| Some((t.name.clone(), vec![5]))).is_err());
        assert_eq!(values(&f, "b"), vec![7.0, 8.0]);
        assert!(!dir.path().join("m.gguf.rewrite").exists());
    }
}
