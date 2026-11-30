//! Opt-in diagnostic execution after authenticated blocked initialization.
//!
//! The only numerical transformation is exact structural CSE of the original
//! bounded BML dot-step DAG: node kind and ordered canonical operands identify
//! duplicates, while Const nodes remain distinct by pool index. There is no
//! constant folding, operand reordering, native data arithmetic or production edit.
//! Original CheckedMatmulFragment validation remains the numerical preflight.
//!
//! Kernel rows adapt to the unchanged GraphLimits, at most 32 rows/100k values.
//! A conservative full-logical-matrix quota (one graph per row) covers every block
//! partition, full schedule and both halves, and is multiplied by repeats before
//! execution. Payloads stay owned by Loaded blocks; one reusable buffer stages
//! each scheduled slice, without reconstructing a complete F64 matrix.

use super::{blocks, probe};
use bml_compiler::{
    op_fragments::{compile_matmul_fragment_checked, CheckedMatmulFragment, MatmulBounds},
    BmlGraph, Fragment, RpnOp,
};
use bml_domain::{transformer::BoundedOpConfig, BMLTransformer, NodeKind, NodeSoA};
use bml_runtime::{
    buffer::ResultBuffer,
    graph::{GraphLimits, ValidatedGraph},
};
use serde::Serialize;
use std::{collections::HashMap, hint::black_box};

const MAX_OPCODE_BYTES: usize = 32768;
const MAX_REPEATS: u32 = 2048;
const MAX_CSE_NODES: usize = 4096;
const SENTINEL: f64 = -999.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
pub struct Shape {
    pub rows: usize,
    pub cols: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct Profile {
    pub rows: usize,
    pub cols: usize,
    pub original_nodes: usize,
    pub compact_nodes: usize,
    pub original_step_ops: usize,
    pub compact_step_ops: usize,
    /// Expanded opcodes of one original graph spanning the complete logical matrix.
    pub original_steps: usize,
    /// Expanded opcodes of one compact graph spanning the complete logical matrix.
    /// This graph is never run when it exceeds default per-graph limits.
    pub compact_steps: usize,
    pub rows_per_graph: usize,
    /// Ideal schedule ignoring authenticated transport-block boundaries.
    /// Actual owned execution may require additional tail graphs at block edges.
    pub full_schedule_steps: usize,
    /// Ideal two-half schedule, also ignoring internal transport-block boundaries.
    pub split_schedule_steps: usize,
    /// Conservative full-logical cost, at least either full or two-half schedules.
    /// One-row graphs cover extra graph overhead from arbitrary valid block edges.
    pub budget_steps: usize,
    pub max_opcode_bytes: usize,
    pub first_error: Option<String>,
}

/// Canonicalize structural duplicates, retaining the constant pool bit for bit.
/// Terminal identity is kind+index, never the numerical value of a constant.
/// The input must have topologically ordered BML operands and a valid root.
pub fn structural_cse(source: &NodeSoA, root: u32) -> Result<(NodeSoA, u32), String> {
    if source.is_empty()
        || source.len() > MAX_CSE_NODES
        || root as usize >= source.len()
        || source.lefts.len() != source.len()
        || source.rights.len() != source.len()
        || source.values.len() != source.len()
        || source.const_pool.len() > MAX_CSE_NODES
    {
        return Err("structural CSE input/root exceeds bounded DAG shape".into());
    }
    let mut compact = NodeSoA::with_capacity(source.len());
    compact.const_pool = source.const_pool.clone();
    let mut ids = Vec::with_capacity(source.len());
    let mut table: HashMap<(u8, u32, u32), u32> = HashMap::new();
    for (index, kind) in source.kinds.iter().enumerate() {
        let key = match *kind {
            NodeKind::One => (0, 0, 0),
            NodeKind::Zero => (1, 0, 0),
            NodeKind::Var(id) => (2, id, 0),
            NodeKind::Const(id) => {
                if id as usize >= source.const_pool.len() {
                    return Err("structural CSE constant index is out of range".into());
                }
                (3, id, 0)
            }
            NodeKind::Bml => {
                let (left, right) = (source.lefts[index] as usize, source.rights[index] as usize);
                if left >= index || right >= index {
                    return Err("structural CSE requires ordered DAG operands".into());
                }
                (4, ids[left], ids[right])
            }
        };
        let id = if let Some(&id) = table.get(&key) {
            id
        } else {
            let id = match key {
                (0, _, _) => compact.push_one(),
                (1, _, _) => compact.push_zero(),
                (2, index, _) => compact.push_var(index),
                (3, index, _) => compact.push_const(index),
                (4, left, right) => compact.push_bml(left, right),
                _ => unreachable!("key was derived from NodeKind"),
            };
            table.insert(key, id);
            id
        };
        ids.push(id);
    }
    Ok((compact, ids[root as usize]))
}

/// Original and compact versions of the exact dot_step(4,4) template.
pub fn structural_dot_step() -> Result<(NodeSoA, u32, NodeSoA, u32), String> {
    let config = BoundedOpConfig::dot_step(4.0, 4.0).map_err(|error| error.to_string())?;
    let mut builder = BMLTransformer::new();
    let inputs = [builder.var(0), builder.var(1), builder.var(2)];
    let root = builder
        .operation_bounded(&inputs, &[], &config)
        .map_err(|error| error.to_string())?[0];
    let original = builder.into_soa();
    let (compact, compact_root) = structural_cse(&original, root)?;
    Ok((original, root, compact, compact_root))
}

struct Template {
    original_nodes: usize,
    compact_nodes: usize,
    original: Vec<RpnOp>,
    compact: Vec<RpnOp>,
    constants: Vec<f64>,
}
impl Template {
    fn new() -> Result<Self, String> {
        let (original, root, compact, compact_root) = structural_dot_step()?;
        Ok(Self {
            original_nodes: original.len(),
            compact_nodes: compact.len(),
            original: bml_compiler::linearize(&original, root).ops,
            compact: bml_compiler::linearize(&compact, compact_root).ops,
            constants: original.const_pool,
        })
    }
}

/// Pure bounded planning: O(32) candidate shapes, never one graph per logical row.
/// Shape/overflow violations return Err. Executable-shape or 100M quota failures
/// remain visible as `first_error` in an otherwise useful descriptive profile.
pub fn shape_profile(rows: usize, cols: usize) -> Result<Profile, String> {
    profile_with_template(rows, cols, &Template::new()?)
}

fn profile_with_template(rows: usize, cols: usize, template: &Template) -> Result<Profile, String> {
    if rows == 0
        || cols == 0
        || cols > blocks::MAX_BLOCK_VALUES
        || rows
            .checked_mul(cols)
            .filter(|&n| n <= blocks::MAX_TOTAL_VALUES)
            .is_none()
    {
        return Err("scheduler shape exceeds blocked logical value limits".into());
    }
    let original_ops = emit_matmul(rows, cols, 0, &template.original)?;
    let compact_ops = emit_matmul(rows, cols, 0, &template.compact)?;
    let original_steps = expanded_steps(&original_ops)?;
    let compact_steps = expanded_steps(&compact_ops)?;
    let one_steps = expanded_steps(&emit_matmul(1, cols, 0, &template.compact)?)?;
    let max_opcode_bytes = Fragment { ops: compact_ops }.byte_size();
    let limits = GraphLimits::default();
    let mut rows_per_graph = 0usize;
    for candidate in 1..=blocks::MAX_BLOCK_ROWS.min(rows) {
        if candidate
            .checked_mul(cols)
            .filter(|&n| n <= blocks::MAX_BLOCK_VALUES)
            .is_none()
        {
            break;
        }
        let steps = expanded_steps(&emit_matmul(candidate, cols, 0, &template.compact)?)?;
        if steps <= limits.max_steps && max_opcode_bytes <= MAX_OPCODE_BYTES {
            rows_per_graph = candidate;
        }
    }
    let schedule = |count| schedule_steps(count, cols, rows_per_graph, &template.compact);
    let full_schedule_steps = schedule(rows)?;
    let split_schedule_steps = schedule(rows / 2)?
        .checked_add(schedule(rows - rows / 2)?)
        .ok_or("split schedule step count overflow")?;
    let conservative = rows
        .checked_mul(one_steps)
        .ok_or("full logical step quota overflow")?;
    let budget_steps = conservative
        .max(full_schedule_steps)
        .max(split_schedule_steps);
    let first_error = if rows_per_graph == 0 {
        Some(format!("one row requires {one_steps} steps or {max_opcode_bytes} opcode bytes; unchanged graph/opcode limits reject this width"))
    } else if budget_steps > probe::MAX_SAMPLE_STEPS {
        Some(format!(
            "full logical projection budget {budget_steps} exceeds unchanged {} steps",
            probe::MAX_SAMPLE_STEPS
        ))
    } else {
        None
    };
    Ok(Profile {
        rows,
        cols,
        original_nodes: template.original_nodes,
        compact_nodes: template.compact_nodes,
        original_step_ops: template.original.len(),
        compact_step_ops: template.compact.len(),
        original_steps,
        compact_steps,
        rows_per_graph,
        full_schedule_steps,
        split_schedule_steps,
        budget_steps,
        max_opcode_bytes,
        first_error,
    })
}

fn schedule_steps(
    rows: usize,
    cols: usize,
    maximum: usize,
    step: &[RpnOp],
) -> Result<usize, String> {
    if rows == 0 || maximum == 0 {
        return Ok(0);
    }
    let full = rows / maximum;
    let remainder = rows % maximum;
    let body = expanded_steps(&emit_matmul(maximum, cols, 0, step)?)?;
    let tail = if remainder == 0 {
        0
    } else {
        expanded_steps(&emit_matmul(remainder, cols, 0, step)?)?
    };
    full.checked_mul(body)
        .and_then(|n| n.checked_add(tail))
        .ok_or_else(|| "schedule step count overflow".into())
}

// Mirrors op_fragments::emit_matmul's stack frame/addressing exactly. Only its
// dot-step RPN argument differs. FAdd/FMul remain exclusively address arithmetic.
fn emit_matmul(
    rows: usize,
    cols: usize,
    weight_base: u32,
    step: &[RpnOp],
) -> Result<Vec<RpnOp>, String> {
    let rows = u32::try_from(rows).map_err(|_| "rows exceed u32")?;
    let cols = u32::try_from(cols).map_err(|_| "columns exceed u32")?;
    let mut inner = Vec::new();
    let mut height = 0u32;
    for &instruction in step {
        match instruction {
            RpnOp::Var(0) => {
                inner.push(RpnOp::Pick { depth: height + 1 });
                height += 1;
            }
            RpnOp::Var(1) => {
                inner.push(RpnOp::Pick { depth: height });
                inner.push(RpnOp::VarIndexed { base: 0 });
                height += 1;
            }
            RpnOp::Var(2) => {
                inner.push(RpnOp::Pick { depth: height + 2 });
                inner.push(RpnOp::Pick { depth: height + 1 });
                inner.push(RpnOp::FAdd);
                inner.push(RpnOp::VarIndexed { base: weight_base });
                height += 1;
            }
            RpnOp::Const(id) => {
                inner.push(RpnOp::Const(
                    id.checked_add(1).ok_or("constant index overflow")?,
                ));
                height += 1;
            }
            other => {
                match other {
                    RpnOp::One | RpnOp::Zero | RpnOp::Pick { .. } | RpnOp::Dup => height += 1,
                    RpnOp::Bml | RpnOp::Drop => {
                        height = height.checked_sub(1).ok_or("dot-step stack underflow")?
                    }
                    RpnOp::Swap => {}
                    _ => return Err("non-BML data instruction in dot-step template".into()),
                }
                inner.push(other);
            }
        }
    }
    if height != 1 {
        return Err("dot-step result stack mismatch".into());
    }
    inner.extend([RpnOp::Swap, RpnOp::Drop, RpnOp::Swap, RpnOp::Drop]);
    let mut outer = vec![
        RpnOp::Dup,
        RpnOp::Const(0),
        RpnOp::FMul,
        RpnOp::Zero,
        RpnOp::Loop {
            count: cols,
            body_len: u32::try_from(inner.len()).map_err(|_| "inner size overflow")?,
        },
    ];
    outer.extend(inner);
    outer.extend([
        RpnOp::Pick { depth: 2 },
        RpnOp::StoreResult { slot: 2 },
        RpnOp::Drop,
        RpnOp::Drop,
    ]);
    let mut ops = vec![RpnOp::Loop {
        count: rows,
        body_len: u32::try_from(outer.len()).map_err(|_| "outer size overflow")?,
    }];
    ops.extend(outer);
    ops.push(RpnOp::One);
    Ok(ops)
}

fn expanded_steps(ops: &[RpnOp]) -> Result<usize, String> {
    let mut count = 0usize;
    let mut index = 0usize;
    while index < ops.len() {
        count = count.checked_add(1).ok_or("expanded step overflow")?;
        if let RpnOp::Loop {
            count: repeat,
            body_len,
        } = ops[index]
        {
            let end = index
                .checked_add(1)
                .and_then(|n| n.checked_add(body_len as usize))
                .filter(|&n| n <= ops.len())
                .ok_or("expanded loop range invalid")?;
            let body = expanded_steps(&ops[index + 1..end])?
                .checked_add(1)
                .ok_or("loop iteration step overflow")?;
            count = count
                .checked_add(
                    body.checked_mul(repeat as usize)
                        .ok_or("loop repetition step overflow")?,
                )
                .ok_or("expanded step overflow")?;
            index = end;
        } else {
            index += 1;
        }
    }
    Ok(count)
}

struct Kernel {
    checked: CheckedMatmulFragment,
    graph: ValidatedGraph,
    opcode_bytes: usize,
}

#[derive(Clone, Copy)]
struct Slice {
    block: usize,
    offset: usize,
    rows: usize,
    shape: Shape,
}
struct Projection {
    slices: Vec<Slice>,
    output_rows: usize,
    cols: usize,
    actual_steps: usize,
    full_budget_steps: usize,
}

pub struct Engine {
    loaded: blocks::Loaded,
    profiles: Vec<Profile>,
    kernels: HashMap<Shape, Kernel>,
    projections: HashMap<String, Projection>,
    scratch: ResultBuffer,
    invalidated: bool,
}

impl Engine {
    pub fn from_loaded(loaded: blocks::Loaded) -> Result<Self, String> {
        // Loaded is publicly constructible for diagnostics. Bound even the
        // descriptive preflight before allocating profiles or hashing metadata.
        if loaded.manifest.matrices.is_empty()
            || loaded.manifest.matrices.len() > blocks::MAX_LOGICAL_MATRICES
            || loaded.manifest.blocks.is_empty()
            || loaded.manifest.blocks.len() > blocks::MAX_BLOCKS
            || loaded.blocks.len() != loaded.manifest.blocks.len()
        {
            return Err("scheduler manifest matrix/block count exceeds blocked limits".into());
        }
        loaded
            .manifest
            .matrices
            .iter()
            .try_fold(0usize, |total, matrix| {
                matrix
                    .rows
                    .checked_mul(matrix.cols)
                    .and_then(|values| total.checked_add(values))
                    .filter(|&values| values <= blocks::MAX_TOTAL_VALUES)
                    .ok_or("scheduler complete logical matrices exceed blocked value budget")
            })?;
        let template = Template::new()?;
        let mut profiles = Vec::with_capacity(loaded.manifest.matrices.len());
        for matrix in &loaded.manifest.matrices {
            let profile = profile_with_template(matrix.rows, matrix.cols, &template)?;
            if let Some(error) = &profile.first_error {
                return Err(format!("{}: {error}", matrix.name));
            }
            profiles.push(profile);
        }
        // Revalidate the bounded Loaded structure, moving (not cloning) payloads.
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
        let mut projections = HashMap::new();
        let mut shapes = HashMap::new();
        let mut max_values = 0usize;
        for (matrix_index, (matrix, profile)) in
            loaded.manifest.matrices.iter().zip(&profiles).enumerate()
        {
            let mut slices = Vec::new();
            let mut actual_steps = 0usize;
            for (block_index, block) in loaded
                .blocks
                .iter()
                .enumerate()
                .filter(|(_, block)| block.matrix_index == matrix_index)
            {
                for row in (0..block.rows).step_by(profile.rows_per_graph) {
                    let rows = profile.rows_per_graph.min(block.rows - row);
                    let shape = Shape {
                        rows,
                        cols: matrix.cols,
                    };
                    let values = rows
                        .checked_mul(matrix.cols)
                        .ok_or("kernel value count overflow")?;
                    max_values = max_values.max(values).max(matrix.cols).max(rows);
                    let steps =
                        expanded_steps(&emit_matmul(rows, matrix.cols, 0, &template.compact)?)?;
                    actual_steps = actual_steps
                        .checked_add(steps)
                        .ok_or("owned schedule step overflow")?;
                    shapes.insert(shape, steps);
                    slices.push(Slice {
                        block: block_index,
                        offset: row * matrix.cols,
                        rows,
                        shape,
                    });
                }
            }
            if actual_steps > profile.budget_steps || actual_steps > probe::MAX_SAMPLE_STEPS {
                return Err("owned schedule exceeds full logical step budget".into());
            }
            projections.insert(
                matrix.name.clone(),
                Projection {
                    slices,
                    output_rows: matrix.row_end - matrix.row_start,
                    cols: matrix.cols,
                    actual_steps,
                    full_budget_steps: profile.budget_steps,
                },
            );
        }
        if shapes.len() > blocks::MAX_LOGICAL_MATRICES * blocks::MAX_BLOCK_ROWS {
            return Err("kernel cache shape budget exceeded".into());
        }
        let slot_size = max_values.checked_add(8).ok_or("scratch size overflow")?;
        if max_values > blocks::MAX_BLOCK_VALUES {
            return Err("scratch exceeds 100k-value block cap".into());
        }
        let mut kernels = HashMap::new();
        for (shape, expected_steps) in shapes {
            let checked = compile_matmul_fragment_checked(
                "scheduled-owned-block",
                0,
                2,
                u32::try_from(slot_size).map_err(|_| "scratch address overflow")?,
                u32::try_from(shape.rows).map_err(|_| "rows overflow")?,
                u32::try_from(shape.cols).map_err(|_| "columns overflow")?,
                MatmulBounds {
                    input: 4.0,
                    weight: 4.0,
                },
            )?;
            let ops = emit_matmul(shape.rows, shape.cols, slot_size as u32, &template.compact)?;
            let fragment = Fragment { ops };
            let opcode_bytes = fragment.byte_size();
            if opcode_bytes > MAX_OPCODE_BYTES {
                return Err("scheduled kernel exceeds 32768 opcode bytes".into());
            }
            let mut constants = vec![shape.cols as f64];
            constants.extend_from_slice(&template.constants);
            let graph = ValidatedGraph::new(
                BmlGraph {
                    fragments: vec![fragment],
                    const_pool: constants,
                    threshold: MAX_OPCODE_BYTES,
                },
                0,
                3,
                slot_size,
                GraphLimits::default(),
            )
            .map_err(|error| {
                format!(
                    "scheduled kernel {:?} violates unchanged GraphLimits: {error}",
                    shape
                )
            })?;
            if graph.execution_steps() != expected_steps {
                return Err("step estimator disagrees with graph validator".into());
            }
            kernels.insert(
                shape,
                Kernel {
                    checked,
                    graph,
                    opcode_bytes,
                },
            );
        }
        let scratch_values = slot_size
            .checked_mul(3)
            .ok_or("scratch allocation overflow")?;
        let scratch = ResultBuffer::from_vec(3, slot_size, vec![SENTINEL; scratch_values])
            .map_err(|_| "scratch shape mismatch")?;
        Ok(Self {
            loaded,
            profiles,
            kernels,
            projections,
            scratch,
            invalidated: false,
        })
    }

    pub fn profiles(&self) -> &[Profile] {
        &self.profiles
    }

    pub fn stats(&self) -> serde_json::Value {
        let mut names = self.projections.keys().collect::<Vec<_>>();
        names.sort();
        let owned_schedules = names
            .into_iter()
            .map(|name| {
                let projection = &self.projections[name];
                serde_json::json!({
                    "name": name,
                    "owned_rows": projection.output_rows,
                    "graph_count": projection.slices.len(),
                    "actual_steps_per_repeat": projection.actual_steps,
                    "full_logical_budget_per_repeat": projection.full_budget_steps,
                })
            })
            .collect::<Vec<_>>();
        serde_json::json!({
            "profile": "exact-cse-adaptive-rows-v1",
            "source_sha256": self.loaded.manifest.source_sha256,
            "context": self.loaded.manifest.context,
            "part": self.loaded.manifest.part,
            "matrix_count": self.loaded.manifest.matrices.len(),
            "owned_block_count": self.loaded.blocks.len(),
            "owned_payload_bytes": self.loaded.manifest.total_payload_bytes,
            "scratch_payload_bytes": self.scratch.len() * std::mem::size_of::<f64>(),
            "kernel_cache_entries": self.kernels.len(),
            "kernel_opcode_bytes_sum": self.kernels.values().map(|k| k.opcode_bytes).sum::<usize>(),
            "kernel_max_execution_steps": self.kernels.values().map(|k| k.graph.execution_steps()).max(),
            "profiles": self.profiles,
            "owned_schedules": owned_schedules,
            "invalidated": self.invalidated,
            "limits_unchanged": { "graph_steps": GraphLimits::default().max_steps,
                "graph_values": GraphLimits::default().max_values, "graph_ops": GraphLimits::default().max_ops,
                "opcode_bytes": MAX_OPCODE_BYTES, "logical_sample_steps": probe::MAX_SAMPLE_STEPS,
                "block_values": blocks::MAX_BLOCK_VALUES, "block_rows": blocks::MAX_BLOCK_ROWS },
            "byte_scope": "payload and reusable scratch capacities only, not RSS, allocator overhead or kernel/preflight object memory",
            "telemetry_scope": "wall/CPU cover the bounded repeat loop including weight staging, result copies and preservation checks; those sub-times overlap the enclosing measurements and must not be added to them",
            "quota_scope": "full logical conservative one-row-graph upper bound times repeats, never reset by block or worker partition",
            "numerical_policy": "exact structural CSE without folds/reordering; original CheckedMatmulFragment preflight; native arithmetic only for addresses"
        })
    }

    pub fn run(
        &mut self,
        name: &str,
        inputs: &[f64],
        repeats: u32,
    ) -> Result<probe::Measurement, String> {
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
    ) -> Result<probe::Measurement, String> {
        if self.invalidated {
            return Err("scheduler engine is invalidated".into());
        }
        if !(1..=MAX_REPEATS).contains(&repeats) {
            return Err("scheduler repeat count outside 1..=2048".into());
        }
        let projection = self
            .projections
            .get(name)
            .ok_or("unknown scheduled projection")?;
        if inputs.len() != projection.cols {
            return Err("scheduled projection input shape mismatch".into());
        }
        projection
            .full_budget_steps
            .checked_mul(repeats as usize)
            .filter(|&steps| steps <= probe::MAX_SAMPLE_STEPS)
            .ok_or("full logical projection times repeats exceeds unchanged 100M step budget")?;
        let started = probe::mono_ns();
        for slice in &projection.slices {
            stage_weights(&mut self.scratch, &self.loaded.blocks[slice.block], *slice)?;
            self.kernels
                .get(&slice.shape)
                .ok_or("missing scheduled kernel")?
                .checked
                .validate_values(
                    inputs,
                    &self.scratch.slot(1)[..slice.rows * slice.shape.cols],
                )?;
        }
        let validation_ns = probe::mono_ns() - started;
        let begin = probe::mono_ns();
        self.scratch.slot_mut(0).fill(SENTINEL);
        self.scratch.slot_mut(0)[..inputs.len()].copy_from_slice(inputs);
        let mut buffer_fill_ns = probe::mono_ns() - begin;
        let mut output_copy_ns = 0u64;
        let mut preservation_check_ns = 0u64;
        let mut output = vec![0.0; projection.output_rows];
        let cpu_start = current_cpu()?;
        let wall_start_ns = probe::mono_ns();
        let cpu_start_ns = thread_cpu_ns()?;
        for _ in 0..repeats {
            let mut output_offset = 0;
            for slice in &projection.slices {
                let begin = probe::mono_ns();
                stage_weights(&mut self.scratch, &self.loaded.blocks[slice.block], *slice)?;
                self.scratch.slot_mut(2).fill(SENTINEL);
                buffer_fill_ns += probe::mono_ns() - begin;
                let kernel = self
                    .kernels
                    .get(&slice.shape)
                    .ok_or("missing scheduled kernel")?;
                black_box(
                    kernel
                        .graph
                        .execute(&[], &mut self.scratch)
                        .map_err(|error| format!("scheduled graph execution: {error}"))?,
                );
                let begin = probe::mono_ns();
                output[output_offset..output_offset + slice.rows]
                    .copy_from_slice(&self.scratch.slot(2)[..slice.rows]);
                output_offset += slice.rows;
                output_copy_ns += probe::mono_ns() - begin;
                let begin = probe::mono_ns();
                check_preserved(
                    &self.scratch,
                    inputs,
                    &self.loaded.blocks[slice.block],
                    *slice,
                )?;
                preservation_check_ns += probe::mono_ns() - begin;
            }
            if output_offset != output.len() {
                return Err("scheduled output coverage mismatch".into());
            }
        }
        let cpu_ns = thread_cpu_ns()?
            .checked_sub(cpu_start_ns)
            .ok_or("CPU clock moved backwards")?;
        let wall_end_ns = probe::mono_ns();
        let cpu_end = current_cpu()?;
        if output.iter().any(|value| !value.is_finite()) {
            return Err("nonfinite scheduled projection output".into());
        }
        Ok(probe::Measurement {
            output,
            pid: std::process::id(),
            cpu_start,
            cpu_end,
            wall_start_ns,
            wall_end_ns,
            cpu_ns,
            validation_ns,
            buffer_fill_ns,
            output_copy_ns,
            preservation_check_ns,
            repeats,
            chunks: projection.slices.len(),
            execution_steps_per_repeat: projection.actual_steps,
        })
    }
}

fn stage_weights(
    buffer: &mut ResultBuffer,
    block: &blocks::Block,
    slice: Slice,
) -> Result<(), String> {
    let count = slice
        .rows
        .checked_mul(slice.shape.cols)
        .ok_or("staging size overflow")?;
    let end = slice
        .offset
        .checked_add(count)
        .ok_or("staging end overflow")?;
    let bits = block
        .weights_bits
        .get(slice.offset..end)
        .ok_or("staging outside owned block")?;
    buffer.slot_mut(1).fill(SENTINEL);
    for (destination, &bits) in buffer.slot_mut(1)[..count].iter_mut().zip(bits) {
        *destination = f64::from_bits(bits);
    }
    Ok(())
}

fn check_preserved(
    buffer: &ResultBuffer,
    inputs: &[f64],
    block: &blocks::Block,
    slice: Slice,
) -> Result<(), String> {
    let count = slice.rows * slice.shape.cols;
    if buffer.slot(0)[..inputs.len()]
        .iter()
        .zip(inputs)
        .any(|(a, b)| a.to_bits() != b.to_bits())
        || buffer.slot(1)[..count]
            .iter()
            .zip(&block.weights_bits[slice.offset..slice.offset + count])
            .any(|(a, &b)| a.to_bits() != b)
        || buffer.slot(0)[inputs.len()..]
            .iter()
            .chain(&buffer.slot(1)[count..])
            .chain(&buffer.slot(2)[slice.rows..])
            .any(|&v| v != SENTINEL)
    {
        return Err("scheduled graph modified input, weight or guard region".into());
    }
    Ok(())
}

fn current_cpu() -> Result<i32, String> {
    // No pointers are passed and the diagnostic is restricted to Linux by probe.
    let cpu = unsafe { libc::sched_getcpu() };
    if cpu < 0 {
        Err(format!("sched_getcpu: {}", std::io::Error::last_os_error()))
    } else {
        Ok(cpu)
    }
}
fn thread_cpu_ns() -> Result<u64, String> {
    let mut stamp = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // Initialized writable object is live throughout this synchronous libc call.
    if unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut stamp) } != 0 {
        return Err(format!(
            "thread CPU clock: {}",
            std::io::Error::last_os_error()
        ));
    }
    let seconds = u64::try_from(stamp.tv_sec).map_err(|_| "negative CPU seconds")?;
    let nanos = u64::try_from(stamp.tv_nsec).map_err(|_| "negative CPU nanoseconds")?;
    if nanos >= 1_000_000_000 {
        return Err("invalid CPU clock nanoseconds".into());
    }
    seconds
        .checked_mul(1_000_000_000)
        .and_then(|n| n.checked_add(nanos))
        .ok_or_else(|| "CPU clock overflow".into())
}

/// Independent original BML recurrence, never an oversized matrix graph.
/// Each scalar dot-step uses the original non-CSE DAG under default GraphLimits.
/// The original CheckedMatmulFragment validates all rows before computation.
/// Aggregate scalar execution work is also capped at the unchanged 100M steps.
pub fn original_matmul_reference(
    rows: usize,
    cols: usize,
    inputs: &[f64],
    weights: &[f64],
) -> Result<Vec<f64>, String> {
    if rows == 0
        || cols == 0
        || rows.checked_mul(cols) != Some(weights.len())
        || inputs.len() != cols
        || weights.len() > blocks::MAX_TOTAL_VALUES
    {
        return Err("original reference shape invalid".into());
    }
    let config = BoundedOpConfig::dot_step(4.0, 4.0).map_err(|e| e.to_string())?;
    let mut builder = BMLTransformer::new();
    let variables = [builder.var(0), builder.var(1), builder.var(2)];
    let root = builder
        .operation_bounded(&variables, &[], &config)
        .map_err(|e| e.to_string())?[0];
    let dag = builder.into_soa();
    let program = bml_compiler::linearize(&dag, root);
    let graph = ValidatedGraph::new(
        BmlGraph {
            fragments: vec![Fragment { ops: program.ops }],
            const_pool: dag.const_pool,
            threshold: MAX_OPCODE_BYTES,
        },
        3,
        0,
        0,
        GraphLimits::default(),
    )
    .map_err(|error| format!("original scalar reference graph: {error}"))?;
    rows.checked_mul(cols)
        .and_then(|n| n.checked_mul(graph.execution_steps()))
        .filter(|&n| n <= probe::MAX_SAMPLE_STEPS)
        .ok_or("original reference exceeds 100M scalar execution steps")?;
    let checked = compile_matmul_fragment_checked(
        "original-reference",
        0,
        2,
        0,
        u32::try_from(rows).map_err(|_| "reference rows overflow")?,
        u32::try_from(cols).map_err(|_| "reference cols overflow")?,
        MatmulBounds {
            input: 4.0,
            weight: 4.0,
        },
    )?;
    checked.validate_values(inputs, weights)?;
    let mut buffer = ResultBuffer::from_vec(0, 0, vec![]).map_err(|_| "empty reference buffer")?;
    let mut outputs = Vec::with_capacity(rows);
    for row in weights.chunks_exact(cols) {
        let mut accumulator = 0.0;
        for (&input, &weight) in inputs.iter().zip(row) {
            accumulator = graph
                .execute(&[accumulator, input, weight], &mut buffer)
                .map_err(|error| format!("original reference BML step: {error}"))?;
            if !accumulator.is_finite() {
                return Err("nonfinite original reference output".into());
            }
        }
        outputs.push(accumulator);
    }
    Ok(outputs)
}
