//! Authenticated export of the encoded tensors belonging to a layer range.
//!
//! A trusted caller must distribute the returned descriptor hash separately.
//! This format is an intermediate building block: current workers still load
//! the complete GGUF and do not consume these files.
use crate::symbolic_artifact::{checked_identity, load_directory};
use bml_parser::GgufParser;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{fs, io::Write, ops::Range, path::Path};

const TENSORS: [&str; 9] = [
    "attn_norm.weight",
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_output.weight",
    "ffn_norm.weight",
    "ffn_gate.weight",
    "ffn_up.weight",
    "ffn_down.weight",
];
const MAX_DESCRIPTOR: u64 = 16 * 1024 * 1024;

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    name: String,
    dims: Vec<u64>,
    dtype: u32,
    offset: u64,
    length: u64,
    sha256: String,
}
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Descriptor {
    version: u32,
    artifact_sha256: String,
    source_sha256: String,
    start: u32,
    end: u32,
    payload_sha256: String,
    payload_length: u64,
    tensors: Vec<Entry>,
}
fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn validate_descriptor_len(len: usize, max_descriptor: u64) -> Result<(), String> {
    if len as u64 > max_descriptor {
        return Err("shard descriptor exceeds budget".into());
    }
    Ok(())
}

/// Export encoded GGUF tensor bytes for one nonempty layer range. The output
/// directory must not exist. `max_bytes` applies to the encoded tensor payload.
/// The returned SHA-256 authenticates the descriptor and must be delivered to
/// the consumer over a trusted channel; it is not an embedded signature.
pub fn export_layer_weights(
    directory: &Path,
    source: Option<&Path>,
    layers: Range<u32>,
    output: &Path,
    max_bytes: u64,
) -> Result<String, String> {
    let identity = checked_identity(directory, source)?;
    let artifact = load_directory(directory, source)?;
    let manifest = artifact.manifest.clone();
    drop(artifact);
    if identity != checked_identity(directory, source)? {
        return Err("artifact changed during export".into());
    }
    if layers.start >= layers.end || layers.end > manifest.config.n_layers {
        return Err("invalid layer range".into());
    }
    let parser = GgufParser::open(source.unwrap_or(&manifest.source)).map_err(|e| e.to_string())?;
    if hash(parser.bytes()) != manifest.source_sha256 {
        return Err("source changed during export".into());
    }
    let mut entries = Vec::new();
    let mut total = 0u64;
    let mut payload_hash = Sha256::new();
    for layer in layers.clone() {
        for suffix in TENSORS {
            let name = format!("blk.{layer}.{suffix}");
            let info = parser
                .find_tensor(&name)
                .ok_or_else(|| format!("missing tensor {name}"))?;
            let data = parser
                .tensor_data(info)
                .ok_or_else(|| format!("unsupported tensor {name}"))?;
            let length = u64::try_from(data.len()).map_err(|_| "tensor size overflow")?;
            let offset = total;
            total = total.checked_add(length).ok_or("shard size overflow")?;
            if total > max_bytes {
                return Err("shard exceeds byte budget".into());
            }
            payload_hash.update(data);
            entries.push(Entry {
                name,
                dims: info.dims.clone(),
                dtype: info.data_type as u32,
                offset,
                length,
                sha256: hash(data),
            });
        }
    }
    let desc = Descriptor {
        version: 1,
        artifact_sha256: identity,
        source_sha256: manifest.source_sha256,
        start: layers.start,
        end: layers.end,
        payload_sha256: format!("{:x}", payload_hash.finalize()),
        payload_length: total,
        tensors: entries,
    };
    let encoded = serde_json::to_vec(&desc).map_err(|e| e.to_string())?;
    validate_descriptor_len(encoded.len(), MAX_DESCRIPTOR)?;
    fs::create_dir(output).map_err(|e| e.to_string())?;
    let result = (|| {
        let mut f = fs::File::create(output.join("weights.bin")).map_err(|e| e.to_string())?;
        for entry in &desc.tensors {
            let info = parser
                .find_tensor(&entry.name)
                .ok_or("source tensor disappeared")?;
            let data = parser
                .tensor_data(info)
                .ok_or("source tensor unavailable")?;
            if hash(data) != entry.sha256 {
                return Err("source changed during export".into());
            }
            f.write_all(data).map_err(|e| e.to_string())?;
        }
        f.sync_all().map_err(|e| e.to_string())?;
        fs::write(output.join("weights.json"), &encoded).map_err(|e| e.to_string())?;
        Ok(hash(&encoded))
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(output);
    }
    result
}

/// Verify a shard against an externally trusted descriptor hash and artifact
/// identity, including all bytes, layout, ordering and the exact layer range.
/// Verification currently reads the payload into memory under `max_bytes`.
pub fn verify_layer_weights(
    directory: &Path,
    expected_descriptor: &str,
    expected_artifact: &str,
    layers: Range<u32>,
    max_bytes: u64,
) -> Result<(), String> {
    VerifiedLayerWeights::open(
        directory,
        expected_descriptor,
        expected_artifact,
        layers,
        max_bytes,
    )
    .map(|_| ())
}

/// Owned, authenticated encoded weights. Retaining the verified bytes prevents
/// a file replacement between integrity validation and decoding.
pub struct VerifiedLayerWeights {
    descriptor: Descriptor,
    payload: Vec<u8>,
}

impl VerifiedLayerWeights {
    /// Load and authenticate one range under an explicit encoded-byte budget.
    pub fn open(
        directory: &Path,
        expected_descriptor: &str,
        expected_artifact: &str,
        layers: Range<u32>,
        max_bytes: u64,
    ) -> Result<Self, String> {
        let descriptor_path = directory.join("weights.json");
        let bytes =
            crate::causal_artifact::read_bounded(&descriptor_path, MAX_DESCRIPTOR as usize)?;
        if hash(&bytes) != expected_descriptor {
            return Err("shard descriptor identity mismatch".into());
        }
        let d: Descriptor = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        if d.version != 1
            || d.artifact_sha256 != expected_artifact
            || d.start != layers.start
            || d.end != layers.end
            || layers.start >= layers.end
            || d.payload_length > max_bytes
        {
            return Err("shard identity, range or budget mismatch".into());
        }
        let expected_count = usize::try_from(layers.end - layers.start)
            .ok()
            .and_then(|count| count.checked_mul(TENSORS.len()))
            .ok_or("shard tensor count overflow")?;
        if d.tensors.len() != expected_count {
            return Err("shard tensor count mismatch".into());
        }
        let payload = crate::causal_artifact::read_bounded(
            &directory.join("weights.bin"),
            usize::try_from(max_bytes).unwrap_or(usize::MAX),
        )?;
        if payload.len() as u64 != d.payload_length || hash(&payload) != d.payload_sha256 {
            return Err("shard payload identity mismatch".into());
        }
        let mut offset = 0usize;
        for (i, entry) in d.tensors.iter().enumerate() {
            let layer = layers.start + (i / TENSORS.len()) as u32;
            if entry.name != format!("blk.{layer}.{}", TENSORS[i % TENSORS.len()])
                || entry.offset != offset as u64
                || entry.dims.is_empty()
                || entry.dims.contains(&0)
            {
                return Err("invalid shard tensor layout".into());
            }
            let end = offset
                .checked_add(usize::try_from(entry.length).map_err(|_| "tensor length overflow")?)
                .ok_or("tensor length overflow")?;
            let data = payload.get(offset..end).ok_or("truncated shard tensor")?;
            if hash(data) != entry.sha256 {
                return Err("shard tensor identity mismatch".into());
            }
            offset = end;
        }
        if offset != payload.len() {
            return Err("trailing shard bytes".into());
        }
        Ok(Self {
            descriptor: d,
            payload,
        })
    }

    /// The global layer range included in this verified payload.
    pub fn layers(&self) -> Range<u32> {
        self.descriptor.start..self.descriptor.end
    }

    /// Shape in GGML axis order; axis zero is contiguous.
    pub fn dimensions(&self, name: &str) -> Option<&[u64]> {
        self.descriptor
            .tensors
            .iter()
            .find(|entry| entry.name == name)
            .map(|entry| entry.dims.as_slice())
    }

    /// Decode one contiguous GGML row with the independent GGUF codecs.
    pub fn decode_row_f32(&self, name: &str, row: usize) -> Result<Vec<f32>, String> {
        let entry = self
            .descriptor
            .tensors
            .iter()
            .find(|entry| entry.name == name)
            .ok_or("missing shard tensor")?;
        let (&columns, outer) = entry
            .dims
            .split_first()
            .ok_or("missing tensor dimensions")?;
        let columns = usize::try_from(columns).map_err(|_| "tensor dimension overflow")?;
        let rows = outer.iter().try_fold(1usize, |n, &dimension| {
            n.checked_mul(usize::try_from(dimension).map_err(|_| "tensor dimension overflow")?)
                .ok_or("tensor dimension overflow")
        })?;
        let length = usize::try_from(entry.length).map_err(|_| "tensor length overflow")?;
        if columns == 0 || rows == 0 || row >= rows || !length.is_multiple_of(rows) {
            return Err("invalid shard row layout".into());
        }
        let stride = length / rows;
        let start = usize::try_from(entry.offset)
            .map_err(|_| "tensor offset overflow")?
            .checked_add(row.checked_mul(stride).ok_or("tensor row overflow")?)
            .ok_or("tensor row overflow")?;
        let end = start.checked_add(stride).ok_or("tensor row overflow")?;
        let data = self
            .payload
            .get(start..end)
            .ok_or("tensor row outside payload")?;
        let dtype = bml_gguf::GgufDataType::from_u32(entry.dtype).ok_or("unknown tensor dtype")?;
        bml_gguf::decode_f32(dtype, data, columns).map_err(|error| error.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempDir(std::path::PathBuf);
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn temp_dir(tag: &str) -> TempDir {
        let dir = std::env::temp_dir().join(format!(
            "bml-shard-unit-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        TempDir(dir)
    }

    fn write_synthetic_shard(
        dir: &Path,
        artifact_sha: &str,
        start: u32,
        end: u32,
        override_name: Option<(usize, &str)>,
    ) -> String {
        let mut payload = Vec::new();
        let mut entries = Vec::new();
        // Each tensor is F32 [2, 3] = 6 floats = 24 bytes with distinct values.
        for layer in start..end {
            for (t_idx, suffix) in TENSORS.iter().enumerate() {
                let global_idx = (layer - start) as usize * TENSORS.len() + t_idx;
                let offset = payload.len() as u64;
                let base = (global_idx * 10) as f32;
                let mut bytes = Vec::with_capacity(24);
                for k in 0..6 {
                    bytes.extend_from_slice(&(base + (k + 1) as f32).to_le_bytes());
                }
                payload.extend_from_slice(&bytes);
                let name = match override_name {
                    Some((idx, custom)) if idx == global_idx => custom.to_string(),
                    _ => format!("blk.{layer}.{suffix}"),
                };
                entries.push(Entry {
                    name,
                    dims: vec![2, 3],
                    dtype: bml_gguf::GgufDataType::F32 as u32,
                    offset,
                    length: bytes.len() as u64,
                    sha256: hash(&bytes),
                });
            }
        }
        let desc = Descriptor {
            version: 1,
            artifact_sha256: artifact_sha.into(),
            source_sha256: hash(b"source"),
            start,
            end,
            payload_sha256: hash(&payload),
            payload_length: payload.len() as u64,
            tensors: entries,
        };
        let encoded = serde_json::to_vec(&desc).unwrap();
        fs::write(dir.join("weights.bin"), &payload).unwrap();
        fs::write(dir.join("weights.json"), &encoded).unwrap();
        hash(&encoded)
    }

    #[test]
    fn hash_descriptor_budget_and_open_guards_enforce_exact_contracts() {
        assert_eq!(MAX_DESCRIPTOR, 16_777_216);
        validate_descriptor_len(128, 128).unwrap();
        assert_eq!(
            validate_descriptor_len(129, 128).unwrap_err(),
            "shard descriptor exceeds budget"
        );
        assert_eq!(
            hash(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hash(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        let artifact = hash(b"artifact");
        let dir = temp_dir("open");
        let digest = write_synthetic_shard(&dir.0, &artifact, 0, 2, None);

        // Valid 2-layer shard opens and decodes every row using stride = length / rows.
        let opened = VerifiedLayerWeights::open(&dir.0, &digest, &artifact, 0..2, 100_000).unwrap();
        assert_eq!(opened.layers(), 0..2);
        assert_eq!(
            opened.decode_row_f32("blk.0.attn_norm.weight", 0).unwrap(),
            vec![1.0, 2.0]
        );
        assert_eq!(
            opened.decode_row_f32("blk.0.attn_norm.weight", 1).unwrap(),
            vec![3.0, 4.0]
        );
        assert_eq!(
            opened.decode_row_f32("blk.0.attn_norm.weight", 2).unwrap(),
            vec![5.0, 6.0]
        );
        assert_eq!(
            opened
                .decode_row_f32("blk.0.attn_norm.weight", 3)
                .unwrap_err(),
            "invalid shard row layout"
        );
        assert_eq!(
            opened.decode_row_f32("blk.1.attn_norm.weight", 1).unwrap(),
            vec![93.0, 94.0]
        );

        // Artifact SHA mismatch must fail even when descriptor hash matches.
        assert_eq!(
            VerifiedLayerWeights::open(&dir.0, &digest, &hash(b"other"), 0..2, 100_000)
                .err()
                .as_deref(),
            Some("shard identity, range or budget mismatch")
        );

        // Empty layer range (start == end) with matching descriptor hash must fail.
        let empty_dir = temp_dir("empty_range");
        let empty_digest = write_synthetic_shard(&empty_dir.0, &artifact, 1, 1, None);
        assert_eq!(
            VerifiedLayerWeights::open(&empty_dir.0, &empty_digest, &artifact, 1..1, 100_000)
                .err()
                .as_deref(),
            Some("shard identity, range or budget mismatch")
        );

        // Misnamed tensor in layer 1 (index 9) with valid descriptor hash must fail layout check.
        let bad_name_dir = temp_dir("bad_name");
        let bad_name_digest = write_synthetic_shard(
            &bad_name_dir.0,
            &artifact,
            0,
            2,
            Some((9, "blk.0.attn_norm.weight")),
        );
        assert_eq!(
            VerifiedLayerWeights::open(&bad_name_dir.0, &bad_name_digest, &artifact, 0..2, 100_000)
                .err()
                .as_deref(),
            Some("invalid shard tensor layout")
        );

        // Non-divisible length or zero columns/rows fails decode_row_f32 directly.
        let mut bad_rows = opened;
        bad_rows.descriptor.tensors[0].length = 25;
        assert_eq!(
            bad_rows
                .decode_row_f32("blk.0.attn_norm.weight", 0)
                .unwrap_err(),
            "invalid shard row layout"
        );
        bad_rows.descriptor.tensors[0].length = 24;
        bad_rows.descriptor.tensors[0].dims = vec![0, 3];
        assert_eq!(
            bad_rows
                .decode_row_f32("blk.0.attn_norm.weight", 0)
                .unwrap_err(),
            "invalid shard row layout"
        );
        bad_rows.descriptor.tensors[0].dims = vec![2, 0];
        assert_eq!(
            bad_rows
                .decode_row_f32("blk.0.attn_norm.weight", 0)
                .unwrap_err(),
            "invalid shard row layout"
        );
    }
}
