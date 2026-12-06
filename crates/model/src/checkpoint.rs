//! The checkpoint of Inkling-2-Mini as it is published (thinkingmachines/Inkling-2-Mini on Hugging Face): the
//! safetensors files of the weights, with config.json, tokenizer.json and chat_template.jinja beside them.
//!
//! The engine uses the weights as the files hold them, in their own formats: BF16 and F32 tensors, and the routed
//! experts in ModelOpt NVFP4 (layers 0-19) and MXFP8 (20-23). Nothing is converted at load. A tensor is read by plain
//! reads at the offsets the file's header gives, into memory of the caller's, and nothing is mapped: a file that
//! another program writes while it is read changes the bytes read, and nothing else.

use std::collections::HashMap;
use std::fs::File;
use std::num::NonZeroU64;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use rustix::fs::{Advice, fadvise};
use serde_json::Value;

use crate::tokenizer::Tokenizer;

/// Element types of the checkpoint's tensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    BF16,
    F16,
    F32,
    /// float8 e4m3fn: the MXFP8 experts' values, the NVFP4 experts' block scales
    F8E4M3,
    /// bytes: the NVFP4 experts' E2M1 pairs, the MXFP8 experts' UE8M0 block scales
    U8,
    /// a type the engine does not read (of tensors it does not use)
    Other,
}

impl Dtype {
    fn parse(s: &str) -> Dtype {
        match s {
            "BF16" => Dtype::BF16,
            "F16" => Dtype::F16,
            "F32" => Dtype::F32,
            "F8_E4M3" => Dtype::F8E4M3,
            "U8" => Dtype::U8,
            _ => Dtype::Other,
        }
    }

    /// Bytes of an element (None for Other).
    pub fn size(self) -> Option<usize> {
        match self {
            Dtype::BF16 | Dtype::F16 => Some(2),
            Dtype::F32 => Some(4),
            Dtype::F8E4M3 | Dtype::U8 => Some(1),
            Dtype::Other => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Tensor {
    pub dtype: Dtype,
    /// dims, outermost first (as PyTorch has them)
    pub shape: Vec<usize>,
    file: usize,
    /// byte range in the file
    start: u64,
    end: u64,
}

impl Tensor {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn nbytes(&self) -> usize {
        (self.end - self.start) as usize
    }
}

pub struct Checkpoint {
    pub dir: PathBuf,
    files: Vec<File>,
    pub tensors: HashMap<String, Tensor>,
    /// config.json
    pub config: Value,
}

impl Checkpoint {
    /// Opens the checkpoint in directory `path`, or in the directory of the .safetensors file `path`.
    pub fn open(path: &Path) -> Result<Checkpoint, String> {
        let dir = dir_of(path);
        // the weight files: those the index names (one or more shards), else model.safetensors
        let index = dir.join("model.safetensors.index.json");
        let names: Vec<String> = if index.is_file() {
            let ix = read_json(&index)?;
            let map = ix["weight_map"]
                .as_object()
                .ok_or_else(|| format!("{}: no weight_map", index.display()))?;
            let mut v: Vec<String> = map
                .values()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect();
            v.sort();
            v.dedup();
            v
        } else {
            vec!["model.safetensors".to_string()]
        };
        for name in &names {
            if name.contains('/') || name.contains("..") {
                return Err(format!(
                    "{}: weight file {name} is not in the checkpoint's directory",
                    index.display()
                ));
            }
        }
        Self::open_files(dir, &names)
    }

    /// The draft model that comes beside the checkpoint's weights (mtp.safetensors; not in the index), if there is one.
    pub fn open_draft(path: &Path) -> Result<Option<Checkpoint>, String> {
        let dir = dir_of(path);
        let name = "mtp.safetensors".to_string();
        if !dir.join(&name).is_file() {
            return Ok(None);
        }
        Self::open_files(dir, &[name]).map(Some)
    }

    /// The weight files `names` of directory `dir`, with its config.json.
    fn open_files(dir: PathBuf, names: &[String]) -> Result<Checkpoint, String> {
        let config = read_json(&dir.join("config.json"))?;
        let mut files = vec![];
        let mut tensors = HashMap::new();
        for name in names {
            let p = dir.join(name);
            let f = File::open(&p).map_err(|e| format!("{}: {e}", p.display()))?;
            let len = f
                .metadata()
                .map_err(|e| format!("{}: {e}", p.display()))?
                .len();
            let header = read_header(&f, len).map_err(|e| format!("{}: {e}", p.display()))?;
            parse_header(&header, files.len(), len, &p, &mut tensors)?;
            files.push(f);
        }
        Ok(Checkpoint {
            dir,
            files,
            tensors,
            config,
        })
    }

    pub fn tensor(&self, name: &str) -> Result<&Tensor, String> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("the checkpoint has no tensor {name}"))
    }

    /// Tensor `name`, which must be of `dtype` and `shape`.
    pub fn of(&self, name: &str, dtype: Dtype, shape: &[usize]) -> Result<&Tensor, String> {
        let t = self.tensor(name)?;
        if t.dtype != dtype || t.shape != shape {
            return Err(format!(
                "{name} is {:?} {:?}, not {dtype:?} {shape:?}",
                t.dtype, t.shape
            ));
        }
        Ok(t)
    }

    /// Reads the bytes of `t` from byte `at` of it into `out`, which it fills.
    pub fn read(&self, t: &Tensor, at: usize, out: &mut [u8]) -> Result<(), String> {
        let end = at.checked_add(out.len()).filter(|&end| end <= t.nbytes());
        let Some(_) = end else {
            return Err(format!(
                "bytes {at}.. of {} are past the tensor's {}",
                out.len(),
                t.nbytes()
            ));
        };
        let file = &self.files[t.file];
        file.read_exact_at(out, t.start + at as u64)
            .map_err(|e| format!("reading the checkpoint: {e}"))
    }

    /// The bytes of tensor `name`, which must be of `dtype` and `shape`.
    pub fn bytes(&self, name: &str, dtype: Dtype, shape: &[usize]) -> Result<Vec<u8>, String> {
        let t = self.of(name, dtype, shape)?;
        let mut v = vec![0; t.nbytes()];
        self.read(t, 0, &mut v)?;
        Ok(v)
    }

    /// The elements of BF16 tensor `name` of `shape`, as their bits.
    pub fn bf16(&self, name: &str, shape: &[usize]) -> Result<Vec<u16>, String> {
        let b = self.bytes(name, Dtype::BF16, shape)?;
        Ok(b.as_chunks()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .collect())
    }

    /// A float tensor's values as f32 (for the host side: tools and checks; the GPU reads the tensors as they are).
    pub fn floats(&self, name: &str) -> Result<Vec<f32>, String> {
        let t = self.tensor(name)?;
        let mut b = vec![0; t.nbytes()];
        self.read(t, 0, &mut b)?;
        Ok(match t.dtype {
            Dtype::F32 => b
                .as_chunks()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect(),
            Dtype::BF16 => b
                .as_chunks()
                .0
                .iter()
                .map(|&c| f32::from_bits(u32::from(u16::from_le_bytes(c)) << 16))
                .collect(),
            Dtype::F16 => b
                .as_chunks()
                .0
                .iter()
                .map(|&c| half::f16::from_le_bytes(c).to_f32())
                .collect(),
            d => return Err(format!("{name} is {d:?}, not a float tensor")),
        })
    }

    /// Lets the system drop the pages of `t` from its cache, once they are copied where they are used: the weights
    /// would take as much memory again there.
    pub fn forget(&self, t: &Tensor) {
        // Advice that is not taken changes nothing but the memory the cache holds.
        let _ = fadvise(
            &self.files[t.file],
            t.start,
            NonZeroU64::new(t.end - t.start),
            Advice::DontNeed,
        );
    }

    /// The text of a file of the checkpoint, such as chat_template.jinja.
    pub fn text(&self, file: &str) -> Result<String, String> {
        let p = self.dir.join(file);
        std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))
    }

    /// The model's name: the checkpoint directory's.
    pub fn name(&self) -> String {
        self.dir
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "inkling".into())
    }

    /// The ids that end a reply: config.json's eos_token_id (a number or a list).
    pub fn eos(&self) -> Vec<u32> {
        match &self.config["eos_token_id"] {
            Value::Array(a) => a
                .iter()
                .filter_map(Value::as_u64)
                .filter_map(|v| u32::try_from(v).ok())
                .collect(),
            v => v
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .into_iter()
                .collect(),
        }
    }

    /// The tokenizer of tokenizer.json.
    pub fn tokenizer(&self) -> Result<Tokenizer, String> {
        Tokenizer::from_hf(&self.text("tokenizer.json")?, &self.eos())
    }
}

/// The header of a safetensors file of `len` bytes: its first 8 bytes, the length of the JSON after them, and the JSON.
fn read_header(f: &File, len: u64) -> Result<Vec<u8>, String> {
    let mut n = [0; 8];
    f.read_exact_at(&mut n, 0)
        .map_err(|e| format!("too short for a safetensors file: {e}"))?;
    let n = u64::from_le_bytes(n);
    let header = n
        .checked_add(8)
        .filter(|&end| end <= len)
        .and_then(|_| usize::try_from(n).ok());
    let header = header.ok_or_else(|| format!("header of {n} bytes past the end"))?;
    let mut v = vec![0; 8 + header];
    f.read_exact_at(&mut v, 0).map_err(|e| e.to_string())?;
    Ok(v)
}

/// The directory of a checkpoint that is given by it or by one of its files.
fn dir_of(path: &Path) -> PathBuf {
    if path.is_dir() {
        path.to_path_buf()
    } else {
        path.parent().map(Path::to_path_buf).unwrap_or_default()
    }
}

fn read_json(p: &Path) -> Result<Value, String> {
    let s = std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
    serde_json::from_str(&s).map_err(|e| format!("{}: {e}", p.display()))
}

/// Reads the header `m` of safetensors file number `file`, of `len` bytes: a u64 of the header's length, then the JSON of
/// the tensors, each with its dtype, shape and byte range after the header.
fn parse_header(
    m: &[u8],
    file: usize,
    len: u64,
    p: &Path,
    tensors: &mut HashMap<String, Tensor>,
) -> Result<(), String> {
    let bad = |what: String| format!("{}: {what}", p.display());
    let base = m.len() as u64;
    let h: serde_json::Map<String, Value> = serde_json::from_slice(m.get(8..).unwrap_or_default())
        .map_err(|e| bad(format!("header: {e}")))?;
    for (name, v) in h {
        if name == "__metadata__" {
            continue;
        }
        let dtype = Dtype::parse(
            v["dtype"]
                .as_str()
                .ok_or_else(|| bad(format!("{name}: no dtype")))?,
        );
        let shape: Vec<usize> = v["shape"]
            .as_array()
            .ok_or_else(|| bad(format!("{name}: no shape")))?
            .iter()
            .map(|d| d.as_u64().map(|d| d as usize))
            .collect::<Option<_>>()
            .ok_or_else(|| bad(format!("{name}: bad shape")))?;
        let off: Vec<u64> = v["data_offsets"]
            .as_array()
            .map(|a| a.iter().filter_map(Value::as_u64).collect())
            .unwrap_or_default();
        let [a, b] = off[..] else {
            return Err(bad(format!("{name}: bad data_offsets")));
        };
        let (start, end) = (base.checked_add(a), base.checked_add(b));
        let (Some(start), Some(end)) = (start, end) else {
            return Err(bad(format!("{name}: bad data_offsets")));
        };
        if b < a || end > len || usize::try_from(b - a).is_err() {
            return Err(bad(format!("{name}: bytes {a}..{b} are not in the file")));
        }
        let numel = shape.iter().try_fold(1usize, |p, &d| p.checked_mul(d));
        if let (Some(sz), Some(numel)) = (dtype.size(), numel)
            && numel.checked_mul(sz).map(|n| n as u64) != Some(b - a)
        {
            return Err(bad(format!(
                "{name}: {} bytes for {dtype:?} {shape:?}",
                b - a
            )));
        }
        tensors.insert(
            name,
            Tensor {
                dtype,
                shape,
                file,
                start,
                end,
            },
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(header: &str, data: &[u8]) -> Vec<u8> {
        let mut v = (header.len() as u64).to_le_bytes().to_vec();
        v.extend_from_slice(header.as_bytes());
        v.extend_from_slice(data);
        v
    }

    #[test]
    fn reads_a_header() {
        let h = r#"{"__metadata__":{"format":"pt"},"a":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]},"b":{"dtype":"F32","shape":[1],"data_offsets":[12,16]},"c":{"dtype":"I64","shape":[1],"data_offsets":[16,24]}}"#;
        let data: Vec<u8> = (0..24).collect();
        let f = file(h, &data);
        let mut t = HashMap::new();
        parse_header(&f[..8 + h.len()], 0, f.len() as u64, Path::new("x"), &mut t).unwrap();
        let a = &t["a"];
        assert_eq!(
            (a.dtype, a.shape.clone(), a.nbytes()),
            (Dtype::BF16, vec![2, 3], 12)
        );
        let bytes = |t: &Tensor| &f[t.start as usize..t.end as usize];
        assert_eq!(bytes(a), &data[..12]);
        assert_eq!(bytes(&t["b"]), &data[12..16]);
        assert_eq!(t["c"].dtype, Dtype::Other);
    }

    #[test]
    fn rejects_bad_ranges() {
        for h in [
            r#"{"a":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,10]}}"#,
            r#"{"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#,
            r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[4,0]}}"#,
        ] {
            let f = file(h, &[0u8; 12]);
            assert!(
                parse_header(
                    &f[..8 + h.len()],
                    0,
                    f.len() as u64,
                    Path::new("x"),
                    &mut HashMap::new()
                )
                .is_err(),
                "{h}"
            );
        }
    }

    #[test]
    fn reads_a_tensor_at_its_offset() {
        let dir = std::env::temp_dir().join(format!("ik-model-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let h = r#"{"a":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]},"b":{"dtype":"F32","shape":[2],"data_offsets":[12,20]}}"#;
        let mut data: Vec<u8> = (0..12).collect();
        data.extend([1.5f32, -2.0].iter().flat_map(|f| f.to_le_bytes()));
        std::fs::write(dir.join("model.safetensors"), file(h, &data)).unwrap();
        std::fs::write(dir.join("config.json"), r#"{"eos_token_id": [7, 9]}"#).unwrap();
        let ck = Checkpoint::open(&dir).unwrap();
        assert_eq!(
            ck.bytes("a", Dtype::BF16, &[2, 3]).unwrap(),
            (0..12).collect::<Vec<u8>>()
        );
        assert!(ck.bytes("a", Dtype::BF16, &[3, 2]).is_err());
        assert_eq!(ck.floats("b").unwrap(), [1.5, -2.0]);
        let mut part = [0; 4];
        ck.read(ck.tensor("a").unwrap(), 8, &mut part).unwrap();
        assert_eq!(part, [8, 9, 10, 11]);
        assert!(ck.read(ck.tensor("a").unwrap(), 9, &mut part).is_err());
        assert_eq!(ck.eos(), [7, 9]);
        // A header longer than its file.
        let mut f = file(h, &data);
        f[0] = 200;
        f[1] = 200;
        std::fs::write(dir.join("model.safetensors"), f).unwrap();
        assert!(Checkpoint::open(&dir).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
