//! Opt-in HYBRID diagnostic interpreter, separate from the graph/RPN backend.
//!
//! Structural CSE preserves the bounded DotStep expression and constant indices.
//! Only constant and input-only nodes are hoisted. Every numerical operation is
//! checked Basis::Bml; no native MAC, reassociation or production change occurs.
//! The 100M quotas here count checked BML evaluations, NOT graph execution steps.
//! Reference graph admission remains separately visible and is never overridden.
//!
//! One compiled instruction plan is reused across at most 32 owned row lanes.
//! Columns and dynamic instructions retain canonical order. Hoisted input errors
//! are deferred to their original node, while lane errors are retained until the
//! earliest row/column of the block is known. No partial output escapes an error.

use super::{blocks, probe, scheduler};
use bml_domain::{symbolic::Basis, transformer::BoundedOpConfig, NodeKind};
use serde::Serialize;

pub const MAX_PROJECTION_BML_EVALS: usize = 100_000_000;
pub const MAX_ENGINE_BML_EVALS: usize = 100_000_000;
pub const MAX_COLUMNS: usize = 1024;
pub const MAX_SCRATCH_BYTES: usize = 256 * 1024;
pub const MAX_INPUT_CACHE_BYTES: usize = 2 * 1024 * 1024;
pub const MAX_OUTPUT_BYTES: usize = 256 * 1024;
const MAX_REPEATS: u32 = 2048;
const MAX_PLAN_NODES: usize = 1024;
const LANES: usize = 32;

#[derive(Clone, Debug, Serialize)]
pub struct Profile {
    pub rows: usize,
    pub cols: usize,
    pub plan_nodes: usize,
    /// Mask bits: accumulator=1, input=2, weight=4; includes terminals.
    pub nodes_by_dependency_mask: [usize; 8],
    /// Same masks, counting only checked BML operations.
    pub bml_nodes_by_dependency_mask: [usize; 8],
    pub constant_bml_evals: usize,
    pub input_bml_evals_per_col: usize,
    pub dynamic_bml_evals_per_mac: usize,
    /// Cold single full-logical projection: constants + input hoist + dynamic.
    pub cold_bml_evaluations: usize,
    /// Conservative cold budget covering two workers' duplicated preparation
    /// and input hoists plus the complete logical dynamic work.
    pub partitioned_bml_budget: usize,
    /// Conservative full-logical steps from the separate RPN scheduler.
    pub reference_graph_steps: usize,
    pub reference_graph_admitted: bool,
    pub plan_admitted: bool,
    pub scratch_bytes: usize,
    pub input_cache_bytes: usize,
    pub output_bytes: usize,
    pub first_error: Option<String>,
}

impl Profile {
    /// Conservative reservation for one request. One initialization charge is
    /// already reserved in this engine; reserve another plus two input hoists
    /// so the total covers full and two-worker execution. Actual input-only
    /// work is done once per request and dynamic work once per repeat.
    /// Every role reserves the complete logical work, never only owned rows.
    pub fn run_budget(&self, repeats: u32) -> Result<usize, String> {
        if !(1..=MAX_REPEATS).contains(&repeats) {
            return Err("plan repeats outside 1..=2048".into());
        }
        if let Some(error) = &self.first_error {
            return Err(error.clone());
        }
        let dynamic = self
            .rows
            .checked_mul(self.cols)
            .and_then(|n| n.checked_mul(self.dynamic_bml_evals_per_mac))
            .and_then(|n| n.checked_mul(repeats as usize))
            .ok_or("plan repeated logical BML evaluation overflow")?;
        let input = self
            .cols
            .checked_mul(self.input_bml_evals_per_col)
            .ok_or("plan input BML evaluation overflow")?;
        let requested = dynamic
            .checked_add(
                input
                    .checked_mul(2)
                    .ok_or("plan partition input budget overflow")?,
            )
            .and_then(|n| n.checked_add(self.constant_bml_evals))
            .ok_or("plan request budget overflow")?;
        requested
            .checked_add(self.constant_bml_evals)
            .filter(|&n| n <= MAX_PROJECTION_BML_EVALS)
            .ok_or("full logical projection exceeds 100M checked BML evaluations")?;
        Ok(requested)
    }
}

#[derive(Clone, Copy)]
struct Instruction {
    kind: NodeKind,
    mask: u8,
    left: usize,
    right: usize,
}

struct Plan {
    instructions: Vec<Instruction>,
    constants: Vec<f64>,
    root: usize,
    nodes_by_mask: [usize; 8],
    bml_by_mask: [usize; 8],
}

impl Plan {
    /// Builds topology only. Cost profiling performs no BML evaluation.
    fn new() -> Result<Self, String> {
        let (_, _, dag, root) = scheduler::structural_dot_step()?;
        if dag.is_empty() || dag.len() > MAX_PLAN_NODES || root as usize >= dag.len() {
            return Err("parameterized plan topology exceeds node limit".into());
        }
        let mut instructions: Vec<Instruction> = Vec::with_capacity(dag.len());
        let mut nodes_by_mask = [0usize; 8];
        let mut bml_by_mask = [0usize; 8];
        for (index, &kind) in dag.kinds.iter().enumerate() {
            let left = dag.lefts[index] as usize;
            let right = dag.rights[index] as usize;
            let mask = match kind {
                NodeKind::One | NodeKind::Zero => 0,
                NodeKind::Const(id) if (id as usize) < dag.const_pool.len() => 0,
                NodeKind::Const(_) => return Err("plan constant index invalid".into()),
                NodeKind::Var(id @ 0..=2) => 1u8 << id,
                NodeKind::Var(_) => return Err("plan variable index invalid".into()),
                NodeKind::Bml if left < index && right < index => {
                    instructions[left].mask | instructions[right].mask
                }
                NodeKind::Bml => return Err("plan requires topologically ordered operands".into()),
            };
            nodes_by_mask[mask as usize] += 1;
            if kind == NodeKind::Bml {
                bml_by_mask[mask as usize] += 1;
            }
            instructions.push(Instruction {
                kind,
                mask,
                left,
                right,
            });
        }
        Ok(Self {
            instructions,
            constants: dag.const_pool,
            root: root as usize,
            nodes_by_mask,
            bml_by_mask,
        })
    }

    fn dynamic_bml(&self) -> usize {
        self.bml_by_mask
            .iter()
            .enumerate()
            .filter(|(mask, _)| *mask != 0 && *mask != 2)
            .map(|(_, &count)| count)
            .sum()
    }

    fn profile(&self, rows: usize, cols: usize) -> Result<Profile, String> {
        let values = rows
            .checked_mul(cols)
            .ok_or("plan logical dimensions overflow")?;
        if rows == 0 || cols == 0 || cols > MAX_COLUMNS || values > blocks::MAX_TOTAL_VALUES {
            return Err("plan logical dimensions exceed bounded profile".into());
        }
        let bytes = |n: usize| {
            n.checked_mul(std::mem::size_of::<f64>())
                .ok_or("plan byte count overflow")
        };
        let scratch_bytes = bytes(
            self.instructions
                .len()
                .checked_mul(LANES)
                .ok_or("plan scratch count overflow")?,
        )?;
        let input_cache_bytes = bytes(
            self.instructions
                .len()
                .checked_mul(cols)
                .ok_or("plan input cache count overflow")?,
        )?;
        let output_bytes = bytes(rows)?;
        if scratch_bytes > MAX_SCRATCH_BYTES
            || input_cache_bytes > MAX_INPUT_CACHE_BYTES
            || output_bytes > MAX_OUTPUT_BYTES
        {
            return Err("plan scratch/input-cache/output byte cap exceeded".into());
        }
        let constant = self.bml_by_mask[0];
        let input = self.bml_by_mask[2];
        let dynamic = self.dynamic_bml();
        let cold = values
            .checked_mul(dynamic)
            .and_then(|n| cols.checked_mul(input).and_then(|i| n.checked_add(i)))
            .and_then(|n| n.checked_add(constant))
            .ok_or("plan cold budget overflow")?;
        let partitioned = cold
            .checked_add(
                cols.checked_mul(input)
                    .ok_or("plan partition input budget overflow")?,
            )
            .and_then(|n| n.checked_add(constant))
            .ok_or("plan partitioned budget overflow")?;
        let reference = scheduler::shape_profile(rows, cols)?;
        let first_error = (cold.max(partitioned) > MAX_PROJECTION_BML_EVALS).then(|| format!(
            "full logical projection requires {cold} cold checked BML evaluations and {partitioned} including two-worker overhead; cap is {MAX_PROJECTION_BML_EVALS}"));
        Ok(Profile {
            rows,
            cols,
            plan_nodes: self.instructions.len(),
            nodes_by_dependency_mask: self.nodes_by_mask,
            bml_nodes_by_dependency_mask: self.bml_by_mask,
            constant_bml_evals: constant,
            input_bml_evals_per_col: input,
            dynamic_bml_evals_per_mac: dynamic,
            cold_bml_evaluations: cold,
            partitioned_bml_budget: partitioned,
            reference_graph_steps: reference.budget_steps,
            reference_graph_admitted: reference.first_error.is_none(),
            plan_admitted: first_error.is_none(),
            scratch_bytes,
            input_cache_bytes,
            output_bytes,
            first_error,
        })
    }
}

pub fn profile(rows: usize, cols: usize) -> Result<Profile, String> {
    Plan::new()?.profile(rows, cols)
}

#[derive(Clone, Debug, Serialize)]
pub struct BlockProgress {
    pub row_start: usize,
    pub row_end: usize,
    /// Work for all repeats is completed before this block's one progress entry.
    pub repeat_count: u32,
    pub cumulative_macs: usize,
    /// Cumulative actual checked BML calls in this request, including input hoist.
    pub bml_evaluations: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct PlanMeasurement {
    pub output: Vec<f64>,
    pub bml_evaluations: usize,
    pub macs: usize,
    pub rows: usize,
    pub blocks: usize,
    pub repeats: u32,
    pub work_budget_reserved: usize,
    pub cumulative_bml_evaluations: usize,
    pub cumulative_work_reserved: usize,
    pub wall_ns: u64,
    pub pid: u32,
    pub progress: Vec<BlockProgress>,
}

struct HoistFailure {
    node: usize,
    message: String,
}
struct LaneFailure {
    column: usize,
    message: String,
}

pub struct Engine {
    loaded: blocks::Loaded,
    plan: Plan,
    profiles: Vec<Profile>,
    config: BoundedOpConfig,
    constant_values: Vec<f64>,
    scratch: Vec<f64>,
    input_cache: Vec<f64>,
    budget_limit: usize,
    reserved: usize,
    evaluated: usize,
    completed_macs: usize,
    invalidated: bool,
}

impl Engine {
    pub fn from_loaded(loaded: blocks::Loaded) -> Result<Self, String> {
        Self::from_loaded_with_budget(loaded, MAX_ENGINE_BML_EVALS)
    }

    /// Diagnostics may tighten the lifetime budget, never raise it.
    pub fn from_loaded_with_budget(loaded: blocks::Loaded, limit: usize) -> Result<Self, String> {
        if limit == 0 || limit > MAX_ENGINE_BML_EVALS {
            return Err(
                "plan engine budget must be within 1..=100M checked BML evaluations".into(),
            );
        }
        if loaded.manifest.matrices.is_empty()
            || loaded.manifest.matrices.len() > blocks::MAX_LOGICAL_MATRICES
            || loaded.manifest.blocks.is_empty()
            || loaded.manifest.blocks.len() > blocks::MAX_BLOCKS
            || loaded.blocks.len() != loaded.manifest.blocks.len()
        {
            return Err("plan manifest matrix/block count invalid".into());
        }
        loaded
            .manifest
            .matrices
            .iter()
            .try_fold(0usize, |total, m| {
                m.rows
                    .checked_mul(m.cols)
                    .and_then(|n| total.checked_add(n))
                    .filter(|&n| n <= blocks::MAX_TOTAL_VALUES)
                    .ok_or("plan complete logical weight budget exceeded")
            })?;
        let plan = Plan::new()?;
        let mut profiles = Vec::with_capacity(loaded.manifest.matrices.len());
        let mut max_cache_values = 0;
        for matrix in &loaded.manifest.matrices {
            let profile = plan.profile(matrix.rows, matrix.cols)?;
            if let Some(error) = &profile.first_error {
                return Err(format!("{}: {error}", matrix.name));
            }
            max_cache_values = max_cache_values.max(profile.input_cache_bytes / 8);
            profiles.push(profile);
        }
        // Loaded must originate from a trusted identity-bound receiver. Recheck
        // its complete semantics and hashes before moving payload ownership.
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
        let constant_budget = plan.bml_by_mask[0];
        if constant_budget > limit {
            return Err("plan initialization exceeds engine BML budget".into());
        }
        let mut constant_values = vec![0.0; plan.instructions.len()];
        let mut evaluated = 0usize;
        // Reserve all constant work before the first checked BML call.
        for (node, instruction) in plan.instructions.iter().enumerate() {
            if instruction.mask != 0 {
                continue;
            }
            constant_values[node] = match instruction.kind {
                NodeKind::One => 1.0,
                NodeKind::Zero => 0.0,
                NodeKind::Const(id) => plan.constants[id as usize],
                NodeKind::Bml => checked_bml(
                    constant_values[instruction.left],
                    constant_values[instruction.right],
                    &mut evaluated,
                )
                .map_err(|e| format!("plan constant canonical node {node}: {e}"))?,
                NodeKind::Var(_) => return Err("constant mask contains variable".into()),
            };
        }
        if evaluated != constant_budget {
            return Err("plan constant accounting mismatch".into());
        }
        let scratch_values = plan
            .instructions
            .len()
            .checked_mul(LANES)
            .filter(|&n| n <= MAX_SCRATCH_BYTES / 8)
            .ok_or("plan scratch cap exceeded")?;
        Ok(Self {
            loaded,
            profiles,
            config: BoundedOpConfig::dot_step(4.0, 4.0).map_err(|e| e.to_string())?,
            plan,
            constant_values,
            scratch: vec![0.0; scratch_values],
            input_cache: vec![0.0; max_cache_values],
            budget_limit: limit,
            reserved: constant_budget,
            evaluated,
            completed_macs: 0,
            invalidated: false,
        })
    }

    pub fn profiles(&self) -> &[Profile] {
        &self.profiles
    }
    pub fn work_budget_reserved(&self) -> usize {
        self.reserved
    }
    pub fn bml_evaluations(&self) -> usize {
        self.evaluated
    }

    pub fn stats(&self) -> serde_json::Value {
        serde_json::json!({
            "profile": "hybrid-checked-bml-parameterized-v1",
            "source_sha256": self.loaded.manifest.source_sha256,
            "context": self.loaded.manifest.context, "part": self.loaded.manifest.part,
            "profiles": self.profiles, "invalidated": self.invalidated,
            "work_budget_reserved": self.reserved, "bml_evaluations": self.evaluated,
            "completed_macs": self.completed_macs, "engine_budget_limit": self.budget_limit,
            "projection_budget_limit": MAX_PROJECTION_BML_EVALS,
            "owned_payload_bytes": self.loaded.manifest.total_payload_bytes,
            "scratch_bytes": self.scratch.len() * 8, "input_cache_bytes": self.input_cache.len() * 8,
            "constant_values_bytes": self.constant_values.len() * 8,
            "quota_units": "checked Basis::Bml calls; reference graph steps remain a separate rejected/admitted contract",
            "quota_scope": "conservative full logical dynamic work plus two input hoists/preparations regardless of owned partition; cumulative per-engine lifetime, not a cluster-wide coordinator; failed work does not refund reservations",
            "memory_scope": "bounded payload and working arrays; not RSS or complete allocator/object memory",
            "numerical_scope": "hybrid diagnostic only, original bounded DotStep checks and checked BML operations; no native numerical MAC"
        })
    }

    pub fn run(
        &mut self,
        name: &str,
        inputs: &[f64],
        repeats: u32,
    ) -> Result<PlanMeasurement, String> {
        let result = self.run_inner(name, inputs, repeats);
        if result.is_err() {
            self.invalidated = true;
        }
        result
    }

    fn run_inner(
        &mut self,
        name: &str,
        inputs: &[f64],
        repeats: u32,
    ) -> Result<PlanMeasurement, String> {
        if self.invalidated {
            return Err("parameterized plan engine is invalidated".into());
        }
        let matrix_index = self
            .loaded
            .manifest
            .matrices
            .iter()
            .position(|m| m.name == name)
            .ok_or("unknown parameterized projection")?;
        let matrix = &self.loaded.manifest.matrices[matrix_index];
        let cols = matrix.cols;
        if inputs.len() != cols {
            return Err("parameterized input shape mismatch".into());
        }
        let requested = self.profiles[matrix_index].run_budget(repeats)?;
        let next_reserved = self
            .reserved
            .checked_add(requested)
            .filter(|&n| n <= self.budget_limit)
            .ok_or("parameterized engine lifetime BML budget exhausted")?;
        // Up-front input declarations match the original full-vector preflight;
        // they do not replace the accumulator/input/weight check at each MAC.
        for (column, &input) in inputs.iter().enumerate() {
            self.config
                .validate_values(&[0.0, input, 0.0], &[])
                .map_err(|e| format!("input column {column}: {e}"))?;
        }
        self.reserved = next_reserved;
        let start = probe::mono_ns();
        let evaluated_before = self.evaluated;
        let macs_before = self.completed_macs;
        let mut hoist_failures: Vec<Option<HoistFailure>> = (0..cols).map(|_| None).collect();
        // Cache layout is node-major. Only masks 0 and 2 are hoisted; mask 6
        // remains dynamic in its exact original position after accumulator nodes.
        for column in 0..cols {
            for (node, instruction) in self.plan.instructions.iter().enumerate() {
                let value = if instruction.mask == 0 {
                    self.constant_values[node]
                } else if instruction.mask == 2 {
                    match instruction.kind {
                        NodeKind::Var(1) => inputs[column],
                        NodeKind::Bml => match checked_bml(
                            self.input_cache[instruction.left * cols + column],
                            self.input_cache[instruction.right * cols + column],
                            &mut self.evaluated,
                        ) {
                            Ok(value) => value,
                            Err(message) => {
                                hoist_failures[column] = Some(HoistFailure { node, message });
                                break;
                            }
                        },
                        _ => return Err("input-only mask has unsupported instruction".into()),
                    }
                } else {
                    continue;
                };
                self.input_cache[node * cols + column] = value;
            }
        }
        let output_rows = matrix.row_end - matrix.row_start;
        let mut output = vec![0.0; output_rows];
        let block_count = self
            .loaded
            .blocks
            .iter()
            .filter(|b| b.matrix_index == matrix_index)
            .count();
        if block_count == 0 || block_count > blocks::MAX_BLOCKS {
            return Err("plan owned block count invalid".into());
        }
        let mut progress = Vec::with_capacity(block_count);
        for block in self
            .loaded
            .blocks
            .iter()
            .filter(|b| b.matrix_index == matrix_index)
        {
            for _ in 0..repeats {
                let mut accumulators = [0.0; LANES];
                let mut errors: Vec<Option<LaneFailure>> = (0..block.rows).map(|_| None).collect();
                for column in 0..cols {
                    for lane in 0..block.rows {
                        if errors[lane].is_some() {
                            continue;
                        }
                        let weight = f64::from_bits(block.weights_bits[lane * cols + column]);
                        if let Err(error) = self
                            .config
                            .validate_values(&[accumulators[lane], inputs[column], weight], &[])
                        {
                            errors[lane] = Some(LaneFailure {
                                column,
                                message: error.to_string(),
                            });
                        }
                    }
                    for (node, instruction) in self.plan.instructions.iter().enumerate() {
                        for lane in 0..block.rows {
                            if errors[lane].is_some() {
                                continue;
                            }
                            if let Some(failure) = &hoist_failures[column] {
                                if failure.node == node {
                                    errors[lane] = Some(LaneFailure {
                                        column,
                                        message: format!(
                                            "BML canonical node {node}: {}",
                                            failure.message
                                        ),
                                    });
                                    continue;
                                }
                            }
                            let value = if instruction.mask == 0 {
                                self.constant_values[node]
                            } else if instruction.mask == 2 {
                                self.input_cache[node * cols + column]
                            } else {
                                match instruction.kind {
                                    NodeKind::Var(0) => accumulators[lane],
                                    NodeKind::Var(2) => {
                                        f64::from_bits(block.weights_bits[lane * cols + column])
                                    }
                                    NodeKind::Bml => match checked_bml(
                                        self.scratch[instruction.left * LANES + lane],
                                        self.scratch[instruction.right * LANES + lane],
                                        &mut self.evaluated,
                                    ) {
                                        Ok(value) => value,
                                        Err(error) => {
                                            errors[lane] = Some(LaneFailure {
                                                column,
                                                message: format!(
                                                    "BML canonical node {node}: {error}"
                                                ),
                                            });
                                            continue;
                                        }
                                    },
                                    _ => {
                                        return Err(
                                            "dynamic mask has unsupported instruction".into()
                                        )
                                    }
                                }
                            };
                            self.scratch[node * LANES + lane] = value;
                        }
                    }
                    for lane in 0..block.rows {
                        if errors[lane].is_none() {
                            accumulators[lane] = self.scratch[self.plan.root * LANES + lane];
                            self.completed_macs = self
                                .completed_macs
                                .checked_add(1)
                                .ok_or("completed MAC count overflow")?;
                        }
                    }
                }
                if let Some((lane, failure)) = errors
                    .iter()
                    .enumerate()
                    .find_map(|(lane, e)| e.as_ref().map(|e| (lane, e)))
                {
                    return Err(format!(
                        "{name}: row {}, column {}: {}",
                        block.row_start + lane,
                        failure.column,
                        failure.message
                    ));
                }
                let offset = block.row_start - matrix.row_start;
                output[offset..offset + block.rows].copy_from_slice(&accumulators[..block.rows]);
            }
            progress.push(BlockProgress {
                row_start: block.row_start,
                row_end: block.row_start + block.rows,
                repeat_count: repeats,
                cumulative_macs: self.completed_macs - macs_before,
                bml_evaluations: self.evaluated - evaluated_before,
            });
        }
        let actual = self.evaluated - evaluated_before;
        if actual > requested || self.evaluated > self.reserved {
            return Err("parameterized BML evaluation accounting exceeded reservation".into());
        }
        let wall_ns = probe::mono_ns()
            .checked_sub(start)
            .ok_or("monotonic clock moved backwards")?;
        Ok(PlanMeasurement {
            output,
            bml_evaluations: actual,
            macs: self.completed_macs - macs_before,
            rows: output_rows,
            blocks: block_count,
            repeats,
            work_budget_reserved: requested,
            cumulative_bml_evaluations: self.evaluated,
            cumulative_work_reserved: self.reserved,
            wall_ns,
            pid: std::process::id(),
            progress,
        })
    }
}

fn checked_bml(left: f64, right: f64, count: &mut usize) -> Result<f64, String> {
    *count = count
        .checked_add(1)
        .ok_or("checked BML evaluation count overflow")?;
    Basis::Bml
        .apply_real(left, right)
        .map_err(|error| error.to_string())
}
