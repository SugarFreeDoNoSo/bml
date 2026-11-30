//! Test-only admission for identity-pinned external F32 GGUF diagnostics.
//! The original file is read as bounded bytes, then only a private snapshot is
//! mapped. This stage does not execute projections, spawn workers or prove parity.

use super::probe::{validate_initialization, Matrix};
use bml_compiler::gguf_compiler::InferenceCompiler;
use bml_gguf::{GgufDataType, GgufMetadataValue, GgufReader};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::OpenOptions,
    io::{Read, Write},
    os::unix::fs::OpenOptionsExt,
    path::{Path, PathBuf},
};

pub const MAX_SOURCE_BYTES: usize = 128 * 1024 * 1024;
pub const MAX_CONFIG_BYTES: usize = 16 * 1024;
pub const MAX_PROMPT_BYTES: usize = 4096;
pub const MAX_CONTEXT: u32 = 8;
pub const MAX_GENERATED_TOKENS: usize = 2;
pub const MAX_MATRICES: usize = 128;
pub const MAX_MATRIX_VALUES: usize = 100_000;
/// Explicit blocked-initialization profile. This is an aggregate logical-model
/// quota (256 MiB expanded F64), not an increase to the legacy per-frame matrix cap.
pub const MAX_BLOCKED_PROJECTION_VALUES: usize = 32 * 1024 * 1024;
pub const MAX_KV_BYTES: usize = 1 << 20;
const PROJECTION_SUFFIXES: [&str; 7] = [
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_output",
    "ffn_gate",
    "ffn_up",
    "ffn_down",
];

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub model_path: PathBuf,
    pub sha256: String,
    pub prompts: [String; 2],
    pub context: u32,
    pub generated_tokens: usize,
}

impl Request {
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self, String> {
        let bytes = read_bounded(path.as_ref(), MAX_CONFIG_BYTES, "config")?;
        let request: Self =
            serde_json::from_slice(&bytes).map_err(|error| format!("config JSON: {error}"))?;
        request.validate()?;
        Ok(request)
    }

    fn validate(&self) -> Result<(), String> {
        if self.model_path.as_os_str().is_empty() {
            return Err("source: model_path must not be empty".into());
        }
        if self.sha256.len() != 64
            || !self
                .sha256
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        {
            return Err("identity: sha256 must be exactly 64 lowercase hexadecimal digits".into());
        }
        if !(1..=MAX_CONTEXT).contains(&self.context) {
            return Err(format!(
                "context: requested context must be in 1..={MAX_CONTEXT}"
            ));
        }
        if !(1..=MAX_GENERATED_TOKENS).contains(&self.generated_tokens) {
            return Err(format!(
                "generation: generated_tokens must be in 1..={MAX_GENERATED_TOKENS}"
            ));
        }
        for (index, prompt) in self.prompts.iter().enumerate() {
            if prompt.len() > MAX_PROMPT_BYTES {
                return Err(format!(
                    "prompt {index}: UTF-8 input exceeds {MAX_PROMPT_BYTES} bytes"
                ));
            }
        }
        Ok(())
    }
}

pub struct Prepared {
    pub model: InferenceCompiler,
    pub matrices: Vec<Matrix>,
    pub request: Request,
    pub report: serde_json::Value,
    // Retain the snapshot until the model has been dropped. No mapped reference
    // points at the caller's potentially replaced source file.
    _snapshot: tempfile::TempDir,
}

impl Prepared {
    /// Open the CLI's mapped native reference from the same private, verified
    /// snapshot. Never reopen the caller's original path after admission.
    pub fn mapped_native_reference(&self) -> Result<InferenceCompiler, String> {
        InferenceCompiler::open_mapped(self._snapshot.path().join("model.gguf"))
            .map_err(|error| format!("mapped native reference: {error}"))
    }

    pub fn open(request: Request) -> Result<Self, String> {
        Self::open_profile(request, false)
    }

    /// Admit an identity-pinned model for a separately bounded block protocol.
    /// This does not compile graphs or admit execution under GraphLimits.
    pub fn open_blocked(request: Request) -> Result<Self, String> {
        Self::open_profile(request, true)
    }

    fn open_profile(request: Request, blocked: bool) -> Result<Self, String> {
        request.validate()?;
        let bytes = read_bounded(&request.model_path, MAX_SOURCE_BYTES, "source")?;
        let actual_sha256 = format!("{:x}", Sha256::digest(&bytes));
        if actual_sha256 != request.sha256 {
            return Err(format!(
                "identity: SHA-256 mismatch; expected {}, actual {actual_sha256}",
                request.sha256
            ));
        }
        let source_bytes = bytes.len();
        let snapshot = tempfile::Builder::new()
            .prefix("bml-fragment-f32-")
            .tempdir()
            .map_err(|error| format!("snapshot directory: {error}"))?;
        let snapshot_path = snapshot.path().join("model.gguf");
        let mut output = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&snapshot_path)
            .map_err(|error| format!("snapshot create: {error}"))?;
        output
            .write_all(&bytes)
            .map_err(|error| format!("snapshot write: {error}"))?;
        let mut permissions = output
            .metadata()
            .map_err(|error| format!("snapshot metadata: {error}"))?
            .permissions();
        permissions.set_readonly(true);
        output
            .set_permissions(permissions)
            .map_err(|error| format!("snapshot permissions: {error}"))?;
        drop(output);
        drop(bytes);

        let reader =
            GgufReader::open(&snapshot_path).map_err(|error| format!("GGUF snapshot: {error}"))?;
        for tensor in reader.tensor_infos() {
            if tensor.data_type != GgufDataType::F32 {
                return Err(format!(
                    "dtype: {} is {:?}; external diagnostic requires every tensor to be F32",
                    tensor.name, tensor.data_type
                ));
            }
        }
        if !matches!(
            reader.get_metadata("general.architecture"),
            Some(GgufMetadataValue::String(value)) if value == "llama"
        ) {
            return Err("architecture: external diagnostic requires llama".into());
        }
        let layers = metadata_u32(&reader, "llama.block_count")?;
        if layers == 0 {
            return Err("projection budget: at least one transformer layer is required".into());
        }
        let count = usize::try_from(layers)
            .ok()
            .and_then(|value| value.checked_mul(PROJECTION_SUFFIXES.len()))
            .and_then(|value| value.checked_add(1))
            .ok_or("projection budget: matrix count overflow")?;
        if count > MAX_MATRICES {
            return Err(format!(
                "projection budget: {count} matrices exceeds unchanged limit {MAX_MATRICES}"
            ));
        }
        let output_name = if reader.find_tensor("output.weight").is_some() {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let mut names = Vec::with_capacity(count);
        for layer in 0..layers {
            for suffix in PROJECTION_SUFFIXES {
                names.push(format!("blk.{layer}.{suffix}.weight"));
            }
        }
        names.push(output_name.to_owned());
        let mut declared_shapes = Vec::with_capacity(count);
        let mut total_projection_values = 0usize;
        for name in &names {
            let tensor = reader
                .find_tensor(name)
                .ok_or_else(|| format!("projection metadata: missing {name}"))?;
            if tensor.dims.len() != 2 {
                return Err(format!(
                    "projection metadata: {name} must be two-dimensional"
                ));
            }
            let cols = usize::try_from(tensor.dims[0])
                .map_err(|_| format!("projection budget: {name} columns overflow"))?;
            let rows = usize::try_from(tensor.dims[1])
                .map_err(|_| format!("projection budget: {name} rows overflow"))?;
            let values = if blocked {
                validate_blocked_projection_shape(name, rows, cols)?
            } else {
                validate_projection_shape(name, rows, cols)?
            };
            total_projection_values = total_projection_values
                .checked_add(values)
                .ok_or("projection budget: total element count overflow")?;
            if blocked && total_projection_values > MAX_BLOCKED_PROJECTION_VALUES {
                return Err(
                    "blocked projection budget: aggregate logical model exceeds 32 Mi values"
                        .into(),
                );
            }
            declared_shapes.push((name.clone(), rows, cols));
        }
        drop(reader);

        // This validates the real model profile and tensor contents; mapped mode
        // is not a zero-cost metadata-only parse. It avoids preloading all weights
        // before the shape and prompt admission decisions.
        let mapped = InferenceCompiler::open_mapped(&snapshot_path)
            .map_err(|error| format!("model profile: {error}"))?;
        if request.context > mapped.config().context_length {
            return Err(format!(
                "context: request {} exceeds model limit {}",
                request.context,
                mapped.config().context_length
            ));
        }
        let kv_bytes = usize::try_from(mapped.config().n_layers)
            .ok()
            .and_then(|value| value.checked_mul(mapped.n_kv_heads() as usize))
            .and_then(|value| value.checked_mul(mapped.head_dim() as usize))
            .and_then(|value| value.checked_mul(request.context as usize))
            .and_then(|value| value.checked_mul(8))
            .ok_or("KV budget: payload size overflow")?;
        if kv_bytes > MAX_KV_BYTES {
            return Err(format!(
                "KV budget: {kv_bytes} bytes exceeds unchanged limit {MAX_KV_BYTES}"
            ));
        }
        let mut prompt_ids = Vec::with_capacity(request.prompts.len());
        for (index, prompt) in request.prompts.iter().enumerate() {
            let ids = mapped
                .vocab()
                .encode(prompt)
                .map_err(|error| format!("prompt {index}: {error}"))?;
            let positions = ids
                .len()
                .checked_add(request.generated_tokens - 1)
                .ok_or("context: prompt/decode position overflow")?;
            if ids.is_empty() || positions > request.context as usize {
                return Err(format!(
                    "context: prompt {index} has {} encoded IDs and needs {positions} confirmed positions; request limit is {}",
                    ids.len(), request.context
                ));
            }
            prompt_ids.push(ids);
        }
        let config = mapped.config().clone();
        let kv_heads = mapped.n_kv_heads();
        let head_dim = mapped.head_dim();
        let vocabulary = mapped.vocab().len();
        let bos_id = mapped.vocab().bos_token_id;
        let eos_id = mapped.vocab().eos_token_id;
        if mapped.output_weight_name() != output_name {
            return Err(
                "projection metadata: output tensor identity changed during validation".into(),
            );
        }
        drop(mapped);

        let model = InferenceCompiler::open(&snapshot_path)
            .map_err(|error| format!("model preload: {error}"))?;
        let mut matrices = Vec::with_capacity(count);
        for (name, rows, cols) in &declared_shapes {
            if model.tensor_dims().get(name) != Some(&(*cols, *rows)) {
                return Err(format!(
                    "projection metadata: {name} changed dimensions during preload"
                ));
            }
            let start = *model
                .weight_offsets()
                .get(name)
                .ok_or_else(|| format!("model preload: missing offset for {name}"))?
                as usize;
            let values = rows
                .checked_mul(*cols)
                .ok_or("model preload: projection size overflow")?;
            let end = start
                .checked_add(values)
                .ok_or("model preload: projection range overflow")?;
            let weights = model
                .weight_pool()
                .get(start..end)
                .ok_or_else(|| format!("model preload: invalid range for {name}"))?;
            if weights
                .iter()
                .any(|value| !value.is_finite() || value.abs() > 4.0)
            {
                return Err(format!(
                    "numeric domain: {name} contains a non-finite weight or magnitude above unchanged bound 4"
                ));
            }
            matrices.push(Matrix {
                name: name.clone(),
                rows: *rows,
                cols: *cols,
                weights: weights.iter().map(|&value| f64::from(value)).collect(),
            });
        }
        let initialization_frame_bytes = if blocked {
            None
        } else {
            Some(
                validate_initialization(&matrices)
                    .map_err(|error| format!("initialization transport budget: {error}"))?,
            )
        };
        let projection_preload_bytes = total_projection_values
            .checked_mul(std::mem::size_of::<f64>())
            .ok_or("model preload: expanded projection byte count overflow")?;
        let model_preload_bytes = model
            .weight_pool()
            .len()
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or("model preload: model byte count overflow")?;
        let report = serde_json::json!({
            "stage": if blocked { "source_shape_prompt_admitted_block_plan_pending" } else { "source_shape_prompt_and_transport_admitted" },
            "initialization_profile": if blocked { "blocked-v1" } else { "legacy-single-frame" },
            "model_source": "external_identity_pinned_f32_gguf",
            "model_path": request.model_path,
            "source_sha256": actual_sha256,
            "source_bytes": source_bytes,
            "private_readonly_snapshot": true,
            "source_file_reopened_by_compiler": false,
            "config": config,
            "kv_heads": kv_heads,
            "head_dim": head_dim,
            "vocabulary": vocabulary,
            "bos_id": bos_id,
            "eos_id": eos_id,
            "prompts": request.prompts,
            "prompt_ids": prompt_ids,
            "requested_context": request.context,
            "sampled_ids_limit": request.generated_tokens,
            "matrix_count": matrices.len(),
            "matrix_shapes": declared_shapes,
            "projection_values": total_projection_values,
            "projection_preload_bytes_f64": projection_preload_bytes,
            "model_preload_bytes_f32": model_preload_bytes,
            "kv_payload_bytes_per_session": kv_bytes,
            "initialization_frame_bytes": initialization_frame_bytes,
            "limits": {
                "source_bytes": MAX_SOURCE_BYTES,
                "matrix_count": MAX_MATRICES,
                "values_per_matrix": if blocked { None } else { Some(MAX_MATRIX_VALUES) },
                "values_per_block": if blocked { Some(MAX_MATRIX_VALUES) } else { None },
                "blocked_aggregate_logical_values": if blocked { Some(MAX_BLOCKED_PROJECTION_VALUES) } else { None },
                "context": MAX_CONTEXT,
                "generated_tokens": MAX_GENERATED_TOKENS,
                "kv_payload_bytes": MAX_KV_BYTES,
                "weight_magnitude": 4.0,
                "input_magnitude": 4.0
            },
            "graph_budget_checked": false,
            "workers_started": false,
            "inference_executed": false,
            "numeric_parity_claim": false,
            "limits_scope": if blocked {
                "payload byte counts exclude allocator overhead, block-plan copies and future graphs/buffers; a committed block plan is required before weights-ready; initialization-only workers do not prepare execution; complete logical projection graph/work budgets must be checked before PrepareExecution, and activation-domain checks remain mandatory during execution"
            } else {
                "these byte counts exclude allocator overhead and duplicated worker graphs/buffers; Engine::try_new must validate graph/work budgets before spawning workers; activation-domain checks remain mandatory during execution"
            }
        });
        Ok(Self {
            model,
            matrices,
            request,
            report,
            _snapshot: snapshot,
        })
    }
}

/// Logical tensor admission only. Every transmitted block still has its own
/// unchanged 100k-value/2-MiB caps, and execution budgets are checked separately.
pub fn validate_blocked_projection_shape(
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<usize, String> {
    let values = rows
        .checked_mul(cols)
        .ok_or("blocked projection budget: element count overflow")?;
    if rows < 2 || cols == 0 || cols > MAX_MATRIX_VALUES || values > MAX_BLOCKED_PROJECTION_VALUES {
        return Err(format!("blocked projection budget: {name} exceeds logical shape/aggregate or single-row bounds"));
    }
    Ok(values)
}

/// Check the existing per-matrix cap without allocating or compiling a graph.
pub fn validate_projection_shape(name: &str, rows: usize, cols: usize) -> Result<usize, String> {
    let values = rows
        .checked_mul(cols)
        .ok_or_else(|| format!("projection budget: {name} element count overflow"))?;
    if rows < 2 || cols == 0 || values > MAX_MATRIX_VALUES {
        return Err(format!(
            "projection budget: {name} has {rows}x{cols}={values} values; unchanged limits require rows>=2, cols>0, values<={MAX_MATRIX_VALUES}; bounded tensor/chunk loading is not implemented"
        ));
    }
    Ok(values)
}

fn metadata_u32(reader: &GgufReader, name: &str) -> Result<u32, String> {
    match reader.get_metadata(name) {
        Some(GgufMetadataValue::U32(value)) => Ok(*value),
        Some(GgufMetadataValue::I32(value)) if *value >= 0 => Ok(*value as u32),
        _ => Err(format!("model metadata: missing or invalid {name}")),
    }
}

fn read_bounded(path: &Path, maximum: usize, kind: &str) -> Result<Vec<u8>, String> {
    // A FIFO must be rejected by fstat rather than waiting indefinitely in open.
    // O_NONBLOCK has no effect on reads from the accepted regular files.
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK)
        .open(path)
        .map_err(|error| format!("{kind} open: {error}"))?;
    let metadata = file
        .metadata()
        .map_err(|error| format!("{kind} metadata: {error}"))?;
    if !metadata.is_file() {
        return Err(format!("{kind}: expected a regular file"));
    }
    if metadata.len() > maximum as u64 {
        return Err(format!("{kind}: file exceeds {maximum} byte budget"));
    }
    let mut bytes = Vec::new();
    file.take(maximum as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| format!("{kind} read: {error}"))?;
    if bytes.len() > maximum {
        return Err(format!("{kind}: file exceeds {maximum} byte budget"));
    }
    Ok(bytes)
}
