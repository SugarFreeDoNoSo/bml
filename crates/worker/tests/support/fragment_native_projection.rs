//! OPT-IN native F64 projection diagnostic; separate from either BML backend.
//!
//! The literal row fold below matches InferenceCompiler::matmul_f64 in
//! crates/compiler/src/gguf_compiler.rs: GGML axis zero contiguous, initial +0,
//! then `sum + input * f64::from(weight)` in increasing column order. No FMA or
//! reassociation is requested. The public compiler project_rows method owns its
//! model weights and cannot consume these authenticated owned blocks, hence this
//! minimal duplicate must be tested against the actual compiler entry point.
//!
//! Unlike bounded BML, this contract accepts arbitrary finite inputs and has no
//! accumulator<256 declaration. Existing admission still bounds weights to +/-4;
//! all weights must additionally be exact widened F32 values. No old contract or
//! default changes. Quotas count logical MACs, not BML calls or RPN operations.
//! The worker retains only immutable weights and one row of F32 scratch: no KV,
//! input, output, token or session cache is retained between projection requests.

use super::{blocks, probe};
use serde::{Deserialize, Serialize};

pub const PROFILE: &str = "native-f64-left-fold-v1";
pub const MAX_PROJECTION_MACS: usize = 32 * 1024 * 1024;
pub const MAX_ENGINE_MACS: usize = 256 * 1024 * 1024;
pub const MAX_COLUMNS: usize = 4096;
pub const MAX_OUTPUT_ROWS: usize = 32768;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    pub rows: usize,
    pub cols: usize,
    pub logical_macs: usize,
    pub output_bytes: usize,
    pub row_scratch_bytes: usize,
}

pub fn profile(rows: usize, cols: usize) -> Result<Profile, String> {
    if rows == 0 || rows > MAX_OUTPUT_ROWS || cols == 0 || cols > MAX_COLUMNS {
        return Err("native projection dimensions exceed row/column caps".into());
    }
    let logical_macs = rows
        .checked_mul(cols)
        .filter(|&n| n <= MAX_PROJECTION_MACS)
        .ok_or("native full logical projection exceeds 32Mi MACs")?;
    Ok(Profile {
        rows,
        cols,
        logical_macs,
        output_bytes: rows.checked_mul(8).ok_or("native output byte overflow")?,
        row_scratch_bytes: cols.checked_mul(4).ok_or("native scratch byte overflow")?,
    })
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BlockProgress {
    pub row_start: usize,
    pub row_end: usize,
    pub cumulative_macs: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeMeasurement {
    #[serde(rename = "output_bits", with = "f64_bits")]
    pub output: Vec<f64>,
    pub name: String,
    pub source_sha256: String,
    pub context: u32,
    pub part: u8,
    pub full_rows: usize,
    pub cols: usize,
    /// Rows owned by this role, not the logical matrix row count.
    pub rows: usize,
    pub blocks: usize,
    pub repeats: u32,
    /// MACs actually performed by this worker in the request.
    pub macs: usize,
    /// Full logical MAC charge, identical for roles 0, 1 and 2.
    pub logical_macs_reserved: usize,
    pub cumulative_macs: usize,
    pub cumulative_logical_macs_reserved: usize,
    pub pid: u32,
    pub cpu_start: i32,
    pub cpu_end: i32,
    pub cpu_ns: u64,
    pub wall_start_ns: u64,
    pub wall_end_ns: u64,
    pub wall_ns: u64,
    pub progress: Vec<BlockProgress>,
}

mod f64_bits {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    pub fn serialize<S: Serializer>(values: &[f64], serializer: S) -> Result<S::Ok, S::Error> {
        values
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
            .serialize(serializer)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<f64>, D::Error> {
        Ok(Vec::<u64>::deserialize(deserializer)?
            .into_iter()
            .map(f64::from_bits)
            .collect())
    }
}

pub struct Engine {
    loaded: blocks::Loaded,
    profiles: Vec<Profile>,
    row: Vec<f32>,
    budget_limit: usize,
    reserved: usize,
    evaluated: usize,
    preparation_wall_ns: u64,
    weight_validation_ns: u64,
    validated_weight_values: usize,
    invalidated: bool,
}

impl Engine {
    pub fn from_loaded(loaded: blocks::Loaded) -> Result<Self, String> {
        Self::from_loaded_with_budget(loaded, MAX_ENGINE_MACS)
    }

    /// Allows stricter diagnostic budgets only. Preparation performs no MACs.
    pub fn from_loaded_with_budget(loaded: blocks::Loaded, limit: usize) -> Result<Self, String> {
        let started = probe::mono_ns();
        if limit == 0 || limit > MAX_ENGINE_MACS {
            return Err("native lifetime MAC budget must be within 1..=256Mi".into());
        }
        if loaded.manifest.matrices.is_empty()
            || loaded.manifest.matrices.len() > blocks::MAX_LOGICAL_MATRICES
            || loaded.manifest.blocks.is_empty()
            || loaded.manifest.blocks.len() > blocks::MAX_BLOCKS
            || loaded.blocks.len() != loaded.manifest.blocks.len()
        {
            return Err("native manifest matrix/block cardinality invalid".into());
        }
        loaded
            .manifest
            .matrices
            .iter()
            .try_fold(0usize, |sum, matrix| {
                matrix
                    .rows
                    .checked_mul(matrix.cols)
                    .and_then(|n| sum.checked_add(n))
                    .filter(|&n| n <= blocks::MAX_TOTAL_VALUES)
                    .ok_or("native aggregate complete logical weights exceed 32Mi values")
            })?;
        let mut profiles = Vec::with_capacity(loaded.manifest.matrices.len());
        let mut maximum_columns = 0;
        for matrix in &loaded.manifest.matrices {
            let p = profile(matrix.rows, matrix.cols)?;
            maximum_columns = maximum_columns.max(matrix.cols);
            profiles.push(p);
        }
        // The caller supplies Loaded from an identity-bound receiver; revalidate
        // its full manifest, order, coverage, hashes and finite weight domain.
        let digest = blocks::manifest_digest(&loaded.manifest)?;
        let mut receiver = blocks::Receiver::new(
            loaded.manifest.clone(),
            &digest,
            &loaded.manifest.source_sha256,
            loaded.manifest.context,
            loaded.manifest.part,
        )?;
        for block in loaded.blocks {
            receiver.accept_block(block)?;
        }
        let loaded = receiver.finish()?;
        let validation_started = probe::mono_ns();
        let mut validated_weight_values = 0usize;
        for block in &loaded.blocks {
            for (offset, &bits) in block.weights_bits.iter().enumerate() {
                let value = f64::from_bits(bits);
                let narrow = value as f32;
                if !value.is_finite()
                    || value.abs() > 4.0
                    || !narrow.is_finite()
                    || f64::from(narrow).to_bits() != bits
                {
                    return Err(format!("native block {} weight {offset} is not exact finite F32 within admission bound4", block.index));
                }
                validated_weight_values = validated_weight_values
                    .checked_add(1)
                    .ok_or("native validated weight count overflow")?;
            }
        }
        let weight_validation_ns = probe::mono_ns()
            .checked_sub(validation_started)
            .ok_or("native weight validation clock moved backwards")?;
        let row = vec![0.0f32; maximum_columns];
        let preparation_wall_ns = probe::mono_ns()
            .checked_sub(started)
            .ok_or("native preparation clock moved backwards")?;
        Ok(Self {
            loaded,
            profiles,
            row,
            budget_limit: limit,
            reserved: 0,
            evaluated: 0,
            preparation_wall_ns,
            weight_validation_ns,
            validated_weight_values,
            invalidated: false,
        })
    }

    pub fn profiles(&self) -> &[Profile] {
        &self.profiles
    }
    pub fn macs_reserved(&self) -> usize {
        self.reserved
    }
    pub fn macs_evaluated(&self) -> usize {
        self.evaluated
    }

    pub fn stats(&self) -> serde_json::Value {
        serde_json::json!({
            "profile": PROFILE, "source_sha256": self.loaded.manifest.source_sha256,
            "context": self.loaded.manifest.context, "part": self.loaded.manifest.part,
            "profiles": self.profiles, "invalidated": self.invalidated,
            "logical_macs_reserved": self.reserved, "macs_evaluated": self.evaluated,
            "engine_mac_limit": self.budget_limit, "projection_mac_limit": MAX_PROJECTION_MACS,
            "owned_payload_bytes": self.loaded.manifest.total_payload_bytes,
            "row_scratch_bytes": self.row.len() * std::mem::size_of::<f32>(),
            "preparation_wall_ns": self.preparation_wall_ns,
            "weight_validation_ns": self.weight_validation_ns,
            "validated_weight_values": self.validated_weight_values,
            "preparation_scope": "preparation includes receiver revalidation, F32 round-trip scan and scratch allocation; weight_validation_ns is its round-trip scan subset, not additive and not MAC work",
            "units": "ordered native F64 multiply-add steps (separate multiply and add), not BML or graph steps",
            "quota_scope": "full logical projection per request for every role, cumulative per-engine lifetime; no refunds after numerical work starts",
            "timing_scope": "run wall/CPU cover row decoding, native folds, result stores and progress; admission, declaration checks and output allocation excluded",
            "memory_scope": "owned weight payload and one reusable F32 row; output/progress returned per request, no KV/input/output/session cache; not RSS",
            "numerical_contract": "finite inputs; exact F32 weights widened to F64; ordered CLI left fold with initial positive zero; reject nonfinite row result; no BML input/accumulator bounds"
        })
    }

    pub fn run(
        &mut self,
        name: &str,
        inputs: &[f64],
        repeats: u32,
    ) -> Result<NativeMeasurement, String> {
        let result = self.run_inner(name, inputs, repeats);
        if result.is_err() {
            self.invalidated = true;
        }
        // Weight-only persistence: erase staging values even after an error.
        self.row.fill(0.0);
        result
    }

    fn run_inner(
        &mut self,
        name: &str,
        inputs: &[f64],
        repeats: u32,
    ) -> Result<NativeMeasurement, String> {
        if self.invalidated {
            return Err("native projection engine is invalidated".into());
        }
        if repeats != 1 {
            return Err("native projection requires repeats exactly 1".into());
        }
        let matrix_index = self
            .loaded
            .manifest
            .matrices
            .iter()
            .position(|m| m.name == name)
            .ok_or("unknown native projection")?;
        let matrix = &self.loaded.manifest.matrices[matrix_index];
        if inputs.len() != matrix.cols {
            return Err("native projection input shape mismatch".into());
        }
        if inputs.iter().any(|value| !value.is_finite()) {
            return Err("native projection requires finite input values".into());
        }
        let requested = self.profiles[matrix_index].logical_macs;
        let next_reserved = self
            .reserved
            .checked_add(requested)
            .filter(|&n| n <= self.budget_limit)
            .ok_or("native engine lifetime logical MAC budget exhausted")?;
        let rows = matrix.row_end - matrix.row_start;
        let count = self
            .loaded
            .blocks
            .iter()
            .filter(|b| b.matrix_index == matrix_index)
            .count();
        if count == 0 || count > blocks::MAX_BLOCKS {
            return Err("native owned block count invalid".into());
        }
        let mut output = vec![0.0; rows];
        let mut progress = Vec::with_capacity(count);
        self.reserved = next_reserved;
        let before = self.evaluated;
        let cpu_start = current_cpu()?;
        let wall_start_ns = probe::mono_ns();
        let cpu_before = thread_cpu_ns()?;
        for block in self
            .loaded
            .blocks
            .iter()
            .filter(|b| b.matrix_index == matrix_index)
        {
            for lane in 0..block.rows {
                let begin = lane * matrix.cols;
                for (destination, &bits) in self.row[..matrix.cols]
                    .iter_mut()
                    .zip(&block.weights_bits[begin..begin + matrix.cols])
                {
                    *destination = f64::from_bits(bits) as f32;
                }
                // Literal minimal duplicate of InferenceCompiler::matmul_f64.
                // Do not replace with mul_add, SIMD reduction or reassociation.
                let value = inputs
                    .iter()
                    .zip(&self.row[..matrix.cols])
                    .fold(0.0, |sum, (&x, &w)| sum + x * f64::from(w));
                self.evaluated = self
                    .evaluated
                    .checked_add(matrix.cols)
                    .ok_or("native MAC counter overflow")?;
                if !value.is_finite() {
                    return Err(format!(
                        "{name}: non-finite native projection output at row {}",
                        block.row_start + lane
                    ));
                }
                output[block.row_start + lane - matrix.row_start] = value;
            }
            progress.push(BlockProgress {
                row_start: block.row_start,
                row_end: block.row_start + block.rows,
                cumulative_macs: self.evaluated - before,
            });
        }
        let cpu_ns = thread_cpu_ns()?
            .checked_sub(cpu_before)
            .ok_or("native CPU clock moved backwards")?;
        let wall_end_ns = probe::mono_ns();
        let cpu_end = current_cpu()?;
        let actual = self.evaluated - before;
        if actual
            != rows
                .checked_mul(matrix.cols)
                .ok_or("native owned MAC overflow")?
            || actual > requested
            || self.evaluated > self.reserved
        {
            return Err("native MAC accounting mismatch".into());
        }
        Ok(NativeMeasurement {
            output,
            name: name.into(),
            source_sha256: self.loaded.manifest.source_sha256.clone(),
            context: self.loaded.manifest.context,
            part: self.loaded.manifest.part,
            full_rows: matrix.rows,
            cols: matrix.cols,
            rows,
            blocks: count,
            repeats,
            macs: actual,
            logical_macs_reserved: requested,
            cumulative_macs: self.evaluated,
            cumulative_logical_macs_reserved: self.reserved,
            pid: std::process::id(),
            cpu_start,
            cpu_end,
            cpu_ns,
            wall_start_ns,
            wall_end_ns,
            wall_ns: wall_end_ns
                .checked_sub(wall_start_ns)
                .ok_or("native wall clock moved backwards")?,
            progress,
        })
    }
}

fn current_cpu() -> Result<i32, String> {
    // Linux diagnostic; no pointers are passed.
    let cpu = unsafe { libc::sched_getcpu() };
    if cpu < 0 {
        Err(format!(
            "native sched_getcpu: {}",
            std::io::Error::last_os_error()
        ))
    } else {
        Ok(cpu)
    }
}

fn thread_cpu_ns() -> Result<u64, String> {
    let mut stamp = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // Initialized object remains writable and live during the synchronous call.
    if unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut stamp) } != 0 {
        return Err(format!(
            "native thread CPU clock: {}",
            std::io::Error::last_os_error()
        ));
    }
    let seconds = u64::try_from(stamp.tv_sec).map_err(|_| "negative native CPU seconds")?;
    let nanos = u64::try_from(stamp.tv_nsec).map_err(|_| "negative native CPU nanoseconds")?;
    if nanos >= 1_000_000_000 {
        return Err("invalid native CPU nanoseconds".into());
    }
    seconds
        .checked_mul(1_000_000_000)
        .and_then(|n| n.checked_add(nanos))
        .ok_or_else(|| "native CPU clock overflow".into())
}
