//! Single-head attention with explicit storage and finite-real BML arithmetic.

use super::{FragmentMeta, OperationFragment};
use crate::symbolic_bounded::{append_stage, compact_stage, linearize_stage};
use crate::{Fragment, RpnOp, RpnProgram};
use bml_domain::{transformer::BoundedOpConfig, BMLTransformer, NodeKind, NodeSoA};

/// Inclusive absolute operand declarations, never data-dependent clamps.
///
/// Products use the bounded BML templates: operand bounds are in
/// `[1/256,256]`, their product is at most 480, and each dot accumulator must
/// be below 256 before a step. Scores must have bound at most 16. These
/// declarations alone do not certify every intermediate; use preflight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttentionBounds {
    /// Query and key element bound.
    pub attention: f64,
    /// Cached value element bound.
    pub value: f64,
    /// Unscaled query-key dot product bound.
    pub scale_input: f64,
    /// Scaled softmax score bound.
    pub score: f64,
}

impl Default for AttentionBounds {
    fn default() -> Self {
        Self {
            attention: 16.0,
            value: 16.0,
            scale_input: 256.0,
            score: 16.0,
        }
    }
}

/// Optional scratch for linear-work attention. Its first `context` elements
/// hold scores and then probabilities. `base` must equal `slot * slot_size`.
/// Scratch and output must be disjoint from each other and from all operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionScratch {
    /// Result buffer slot to write.
    pub slot: u32,
    /// Absolute result buffer address of that slot's first element.
    pub base: u32,
}

#[derive(Clone, Debug)]
struct Stage {
    dag: NodeSoA,
    root: u32,
    code: RpnProgram,
}

impl Stage {
    fn build(
        pool: &mut Vec<f64>,
        inputs: u32,
        build: impl FnOnce(&mut BMLTransformer, &[u32]) -> Result<u32, String>,
    ) -> Result<Self, String> {
        let mut builder = BMLTransformer::new();
        let variables: Vec<_> = (0..inputs).map(|id| builder.var(id)).collect();
        let root = build(&mut builder, &variables)?;
        let (dag, roots) = compact_stage(builder.into_soa(), vec![root]);
        let root = roots[0];
        let mut code = linearize_stage(&dag, root);
        let base = u32::try_from(pool.len()).map_err(|_| "attention literal overflow")?;
        for op in &mut code.ops {
            if let RpnOp::Const(id) = op {
                *id = id.checked_add(base).ok_or("attention literal overflow")?;
            }
        }
        pool.extend_from_slice(&dag.const_pool);
        Ok(Self { dag, root, code })
    }

    fn emit(
        &self,
        output: &mut Vec<RpnOp>,
        variable: impl FnMut(u32, u32) -> Result<Vec<RpnOp>, String>,
    ) -> Result<(), String> {
        append_stage(output, self.code.clone(), variable)
    }

    fn evaluate(&self, inputs: &[f64], values: &mut [f64]) -> Result<f64, String> {
        for (index, kind) in self.dag.kinds.iter().enumerate() {
            values[index] = match *kind {
                NodeKind::One => 1.0,
                NodeKind::Zero => 0.0,
                NodeKind::Var(id) => inputs[id as usize],
                NodeKind::Const(id) => self.dag.const_pool[id as usize],
                NodeKind::Bml => bml_domain::symbolic::Basis::Bml
                    .apply_real(
                        values[self.dag.lefts[index] as usize],
                        values[self.dag.rights[index] as usize],
                    )
                    .map_err(|error| format!("attention BML node {index}: {error}"))?,
            };
        }
        Ok(values[self.root as usize])
    }
}

#[derive(Clone, Debug)]
struct Stages {
    dot: Stage,
    scale: Stage,
    exp: Stage,
    reduce: Stage,
    inverse: Stage,
    probability: Stage,
    cached_sum: Stage,
    cached_normalize: Stage,
    weighted: Stage,
    dot_config: BoundedOpConfig,
    scale_config: BoundedOpConfig,
    softmax_config: BoundedOpConfig,
    weighted_config: BoundedOpConfig,
}

impl Stages {
    fn new(pool: &mut Vec<f64>, bounds: AttentionBounds, context: u32) -> Result<Self, String> {
        let error = |e: bml_domain::transformer::BoundedBuildError| e.to_string();
        let dot_config =
            BoundedOpConfig::dot_step(bounds.attention, bounds.attention).map_err(error)?;
        let scale_config = BoundedOpConfig::product(bounds.scale_input, 1.0).map_err(error)?;
        let softmax_config =
            BoundedOpConfig::softmax(context as usize, bounds.score).map_err(error)?;
        let weighted_config = BoundedOpConfig::dot_step(1.0, bounds.value).map_err(error)?;
        let ordinary = |pool: &mut Vec<f64>, config: &BoundedOpConfig| {
            Stage::build(pool, config.inputs() as u32, |builder, variables| {
                builder
                    .operation_bounded(variables, &[], config)
                    .map(|roots| roots[0])
                    .map_err(error)
            })
        };
        let dot = ordinary(pool, &dot_config)?;
        let scale = ordinary(pool, &scale_config)?;
        let exp = Stage::build(pool, 2, |builder, inputs| {
            builder
                .softmax_bounded_exp(inputs, &softmax_config)
                .map_err(error)
        })?;
        let reduce = Stage::build(pool, 3, |builder, inputs| {
            builder
                .softmax_bounded_reduce(inputs, &softmax_config)
                .map_err(error)
        })?;
        let inverse = Stage::build(pool, 1, |builder, inputs| {
            builder
                .softmax_bounded_inverse(inputs, &softmax_config)
                .map_err(error)
        })?;
        let probability = Stage::build(pool, 3, |builder, inputs| {
            builder
                .softmax_bounded_output(inputs, &softmax_config)
                .map_err(error)
        })?;
        let cached_sum = Stage::build(pool, 2, |builder, inputs| {
            builder
                .softmax_bounded_sum(inputs, &softmax_config)
                .map_err(error)
        })?;
        let cached_normalize = Stage::build(pool, 2, |builder, inputs| {
            builder
                .softmax_bounded_normalize(inputs, &softmax_config)
                .map_err(error)
        })?;
        let weighted = ordinary(pool, &weighted_config)?;
        Ok(Self {
            dot,
            scale,
            exp,
            reduce,
            inverse,
            probability,
            cached_sum,
            cached_normalize,
            weighted,
            dot_config,
            scale_config,
            softmax_config,
            weighted_config,
        })
    }

    fn capacity(&self) -> usize {
        [
            &self.dot,
            &self.scale,
            &self.exp,
            &self.reduce,
            &self.inverse,
            &self.probability,
            &self.cached_sum,
            &self.cached_normalize,
            &self.weighted,
        ]
        .into_iter()
        .map(|stage| stage.dag.len())
        .max()
        .unwrap()
    }
}

/// Complete single-head `softmax(Q Kᵀ / sqrt(head_dim)) V`.
///
/// Query has `head_dim` elements; keys and values are row-major
/// `[context, head_dim]`. All three bases are absolute result buffer addresses;
/// output is a slot. Constants are owned and bound by the operation runtime.
/// The fragment preserves the caller's stack prefix exactly. Native FAdd/FMul
/// operate only on indices; finite FMax selects a maximum. All data arithmetic
/// (dot, scale, softmax and weighted sum) consists of BML operations.
///
/// Without scratch, scores are recomputed for each output dimension, requiring
/// O(context * head_dim²) work. Explicit scratch reduces work to
/// O(context * head_dim). Both have constant stored code and execution stack.
/// The scratch and singleton programs fit 32 KiB. The general scratch-free
/// program is larger and nests three loops: use `HotLoop` with its own strict
/// preflight, or the scratch constructor with the graph validator's two-loop
/// limit. No historical graph-validation limit is implicitly relaxed.
#[derive(Clone, Debug)]
pub struct CheckedAttentionFragment {
    operation: OperationFragment,
    q_base: u32,
    k_base: u32,
    v_base: u32,
    head_dim: u32,
    context: u32,
    bounds: AttentionBounds,
    scratch: Option<AttentionScratch>,
    stages: Stages,
}

impl CheckedAttentionFragment {
    /// Immutable operation, including bytecode, metadata and owned constants.
    pub fn operation(&self) -> &OperationFragment {
        &self.operation
    }
    /// Consume the wrapper, retaining the operation's constant pool.
    pub fn into_operation(self) -> OperationFragment {
        self.operation
    }
    /// Complete configuration pool, without model operands.
    pub fn constants(&self) -> &[f64] {
        self.operation.const_pool.as_deref().unwrap()
    }
    /// Inclusive absolute declarations used by all arithmetic stages.
    pub fn bounds(&self) -> AttentionBounds {
        self.bounds
    }
    /// Number of elements in the query and each cached key/value row.
    pub fn head_dim(&self) -> u32 {
        self.head_dim
    }
    /// Number of key/value rows included in the normalization.
    pub fn context(&self) -> u32 {
        self.context
    }
    /// Explicit temporary storage, if the linear-work constructor was used.
    pub fn scratch(&self) -> Option<AttentionScratch> {
        self.scratch
    }

    /// Validate capacity, checked address arithmetic and storage separation
    /// against the actual `ResultBuffer` layout before executing any writes.
    /// Read-only Q/K/V ranges may overlap each other.
    pub fn validate_layout(&self, slot_size: usize, slots: usize) -> Result<(), String> {
        let total = slot_size
            .checked_mul(slots)
            .ok_or("attention buffer size overflow")?;
        let width = self.head_dim as usize;
        let cache = width
            .checked_mul(self.context as usize)
            .ok_or("attention cache size overflow")?;
        let range = |base: usize, len: usize| -> Result<std::ops::Range<usize>, String> {
            let end = base.checked_add(len).ok_or("attention address overflow")?;
            if end > total || end as u64 > u64::from(u32::MAX) + 1 {
                return Err("attention operand exceeds buffer".into());
            }
            Ok(base..end)
        };
        let reads = [
            range(self.q_base as usize, width)?,
            range(self.k_base as usize, cache)?,
            range(self.v_base as usize, cache)?,
        ];
        if slot_size < width || self.operation.meta.output_slot as usize >= slots {
            return Err("attention output slot capacity".into());
        }
        let output_base = (self.operation.meta.output_slot as usize)
            .checked_mul(slot_size)
            .ok_or("attention output address overflow")?;
        let output = range(output_base, width)?;
        let overlaps = |a: &std::ops::Range<usize>, b: &std::ops::Range<usize>| {
            a.start < b.end && b.start < a.end
        };
        if reads.iter().any(|read| overlaps(read, &output)) {
            return Err("attention output overlaps operands".into());
        }
        if let Some(scratch) = self.scratch {
            if scratch.slot as usize >= slots
                || slot_size < self.context as usize
                || (scratch.slot as usize).checked_mul(slot_size) != Some(scratch.base as usize)
            {
                return Err("attention scratch slot/base/capacity mismatch".into());
            }
            let temporary = range(scratch.base as usize, self.context as usize)?;
            if overlaps(&temporary, &output) || reads.iter().any(|read| overlaps(read, &temporary))
            {
                return Err("attention scratch overlaps operands or output".into());
            }
        }
        Ok(())
    }

    /// Check actual operand shapes, declared bounds and every BML intermediate.
    /// This performs no buffer writes. Execute the unchanged operation against
    /// the same operands after preflight. Scratch for this check is O(context),
    /// separate from the constant execution stack of the emitted program.
    pub fn validate_values(
        &self,
        query: &[f64],
        keys: &[f64],
        values: &[f64],
    ) -> Result<(), String> {
        let width = self.head_dim as usize;
        let cache = width * self.context as usize;
        if query.len() != width || keys.len() != cache || values.len() != cache {
            return Err("attention operand shape mismatch".into());
        }
        for (name, data, bound) in [
            ("query", query, self.bounds.attention),
            ("key", keys, self.bounds.attention),
            ("value", values, self.bounds.value),
        ] {
            for (index, &value) in data.iter().enumerate() {
                if !value.is_finite() || value.abs() > bound {
                    return Err(format!("attention {name} bound at element {index}"));
                }
            }
        }
        let mut workspace = vec![0.0; self.stages.capacity()];
        let mut scores = Vec::with_capacity(self.context as usize + 1);
        let scale = 1.0 / f64::from(self.head_dim).sqrt();
        for (position, row) in keys.chunks_exact(width).enumerate() {
            let mut sum = 0.0;
            for (&q, &k) in query.iter().zip(row) {
                self.stages
                    .dot_config
                    .validate_values(&[sum, q, k], &[])
                    .map_err(|e| format!("attention dot {position}: {e}"))?;
                sum = self.stages.dot.evaluate(&[sum, q, k], &mut workspace)?;
            }
            self.stages
                .scale_config
                .validate_values(&[sum, scale], &[])
                .map_err(|e| format!("attention scale {position}: {e}"))?;
            scores.push(self.stages.scale.evaluate(&[sum, scale], &mut workspace)?);
        }
        let maximum = scores
            .iter()
            .copied()
            .fold(-self.bounds.score, crate::rpn::finite_max);
        scores.push(maximum);
        self.stages
            .softmax_config
            .validate_values(&scores, &[])
            .map_err(|e| format!("attention softmax: {e}"))?;
        let mut total = self
            .stages
            .exp
            .evaluate(&[scores[0], maximum], &mut workspace)?;
        for &score in &scores[1..self.context as usize] {
            total = self
                .stages
                .reduce
                .evaluate(&[total, score, maximum], &mut workspace)?;
        }
        let inverse = self.stages.inverse.evaluate(&[total], &mut workspace)?;
        let mut probabilities = Vec::with_capacity(self.context as usize);
        for &score in &scores[..self.context as usize] {
            probabilities.push(
                self.stages
                    .probability
                    .evaluate(&[score, maximum, inverse], &mut workspace)?,
            );
        }
        for dimension in 0..width {
            let mut sum = 0.0;
            for (position, &probability) in probabilities.iter().enumerate() {
                let value = values[position * width + dimension];
                self.stages
                    .weighted_config
                    .validate_values(&[sum, probability, value], &[])
                    .map_err(|e| {
                        format!("attention weighted output {dimension}, position {position}: {e}")
                    })?;
                sum = self
                    .stages
                    .weighted
                    .evaluate(&[sum, probability, value], &mut workspace)?;
            }
        }
        Ok(())
    }
}

fn loop_body(output: &mut Vec<RpnOp>, count: u32, body: Vec<RpnOp>) -> Result<(), String> {
    output.push(RpnOp::Loop {
        count,
        body_len: u32::try_from(body.len()).map_err(|_| "attention body length overflow")?,
    });
    output.extend(body);
    Ok(())
}

fn remove_below_top(output: &mut Vec<RpnOp>, count: usize) {
    for _ in 0..count {
        output.extend([RpnOp::Swap, RpnOp::Drop]);
    }
}

struct Emitter<'a> {
    stages: &'a Stages,
    query: u32,
    key: u32,
    value: u32,
    width: u32,
    stride: u32,
    scale: u32,
}

impl Emitter<'_> {
    /// Replace [..., position] by [..., position, scaled_score].
    fn score(&self, output: &mut Vec<RpnOp>) -> Result<(), String> {
        let mut body = Vec::new();
        self.stages.dot.emit(&mut body, |id, height| {
            Ok(match id {
                0 => vec![RpnOp::Pick { depth: height + 1 }],
                1 => vec![
                    RpnOp::Pick { depth: height },
                    RpnOp::VarIndexed { base: self.query },
                ],
                2 => vec![
                    RpnOp::Pick { depth: height },
                    RpnOp::Pick { depth: height + 3 },
                    RpnOp::Const(self.stride),
                    RpnOp::FMul,
                    RpnOp::FAdd,
                    RpnOp::VarIndexed { base: self.key },
                ],
                _ => return Err("attention dot variable".into()),
            })
        })?;
        remove_below_top(&mut body, 2);
        output.push(RpnOp::Zero);
        loop_body(output, self.width, body)?;
        self.stages.scale.emit(output, |id, height| {
            Ok(match id {
                0 => vec![RpnOp::Pick { depth: height }],
                1 => vec![RpnOp::Const(self.scale)],
                _ => return Err("attention scale variable".into()),
            })
        })?;
        remove_below_top(output, 1);
        Ok(())
    }

    /// Cache each exponential once, then retain the original ordered sum and
    /// normalization. Every BML operand is identical to the uncached stages.
    /// Input: [maximum]. Output: empty frame; scratch holds probabilities.
    fn cached_probabilities(
        &self,
        output: &mut Vec<RpnOp>,
        context: u32,
        scratch: AttentionScratch,
    ) -> Result<(), String> {
        let mut exponentials = Vec::new();
        self.stages.exp.emit(&mut exponentials, |id, height| {
            Ok(match id {
                0 => vec![
                    RpnOp::Pick { depth: height },
                    RpnOp::VarIndexed { base: scratch.base },
                ],
                1 => vec![RpnOp::Pick { depth: height + 1 }],
                _ => return Err("attention cached exponential variable".into()),
            })
        })?;
        exponentials.extend([RpnOp::Swap, RpnOp::StoreResult { slot: scratch.slot }]);
        loop_body(output, context, exponentials)?;
        output.extend([
            RpnOp::Drop,
            RpnOp::Zero,
            RpnOp::VarIndexed { base: scratch.base },
        ]);
        let mut reduction = Vec::new();
        self.stages.cached_sum.emit(&mut reduction, |id, height| {
            Ok(match id {
                0 => vec![RpnOp::Pick { depth: height + 1 }],
                1 => vec![
                    RpnOp::Pick { depth: height },
                    RpnOp::One,
                    RpnOp::FAdd,
                    RpnOp::VarIndexed { base: scratch.base },
                ],
                _ => return Err("attention cached sum variable".into()),
            })
        })?;
        remove_below_top(&mut reduction, 2);
        loop_body(output, context - 1, reduction)?;
        self.stages.inverse.emit(output, |id, height| {
            if id != 0 {
                return Err("attention inverse variable".into());
            }
            Ok(vec![RpnOp::Pick { depth: height }])
        })?;
        remove_below_top(output, 1);
        let mut probabilities = Vec::new();
        self.stages
            .cached_normalize
            .emit(&mut probabilities, |id, height| {
                Ok(match id {
                    0 => vec![
                        RpnOp::Pick { depth: height },
                        RpnOp::VarIndexed { base: scratch.base },
                    ],
                    1 => vec![RpnOp::Pick { depth: height + 1 }],
                    _ => return Err("attention cached normalization variable".into()),
                })
            })?;
        probabilities.extend([RpnOp::Swap, RpnOp::StoreResult { slot: scratch.slot }]);
        loop_body(output, context, probabilities)?;
        output.push(RpnOp::Drop);
        Ok(())
    }

    /// The one-token maximum is the score itself. Keep its exponential and
    /// reciprocal on the stack to execute the complete singleton softmax.
    fn singleton(&self, output: &mut Vec<RpnOp>, output_slot: u32) -> Result<(), String> {
        output.push(RpnOp::Zero);
        self.score(output)?;
        remove_below_top(output, 1);
        self.stages.exp.emit(output, |id, height| {
            if id > 1 {
                return Err("attention singleton exponential variable".into());
            }
            Ok(vec![RpnOp::Pick { depth: height }])
        })?;
        remove_below_top(output, 1);
        self.stages.inverse.emit(output, |id, height| {
            if id != 0 {
                return Err("attention singleton inverse variable".into());
            }
            Ok(vec![RpnOp::Pick { depth: height }])
        })?;
        self.stages.cached_normalize.emit(output, |id, height| {
            Ok(vec![RpnOp::Pick {
                depth: match id {
                    0 => height + 1,
                    1 => height,
                    _ => return Err("attention singleton normalization variable".into()),
                },
            }])
        })?;
        remove_below_top(output, 2);
        let mut row = Vec::new();
        self.stages.weighted.emit(&mut row, |id, height| {
            Ok(match id {
                0 => vec![RpnOp::Zero],
                1 => vec![RpnOp::Pick { depth: height + 1 }],
                2 => vec![
                    RpnOp::Pick { depth: height },
                    RpnOp::VarIndexed { base: self.value },
                ],
                _ => return Err("attention singleton weighted variable".into()),
            })
        })?;
        row.extend([RpnOp::Swap, RpnOp::StoreResult { slot: output_slot }]);
        loop_body(output, self.width, row)?;
        output.push(RpnOp::Drop);
        Ok(())
    }

    /// Initialize total from the first score, then reduce in token order.
    /// Input: [maximum]. Output: [maximum, inverse_total].
    fn denominator(&self, output: &mut Vec<RpnOp>, context: u32) -> Result<(), String> {
        output.push(RpnOp::Zero);
        self.score(output)?;
        remove_below_top(output, 1);
        self.stages.exp.emit(output, |id, height| {
            Ok(vec![RpnOp::Pick {
                depth: match id {
                    0 => height,
                    1 => height + 1,
                    _ => return Err("attention exp variable".into()),
                },
            }])
        })?;
        remove_below_top(output, 1);
        let mut reduction = vec![RpnOp::One, RpnOp::FAdd];
        self.score(&mut reduction)?;
        self.stages.reduce.emit(&mut reduction, |id, height| {
            Ok(vec![RpnOp::Pick {
                depth: match id {
                    0 => height + 2,
                    1 => height,
                    2 => height + 3,
                    _ => return Err("attention softmax reduction variable".into()),
                },
            }])
        })?;
        remove_below_top(&mut reduction, 3);
        loop_body(output, context - 1, reduction)?;
        self.stages.inverse.emit(output, |id, height| {
            if id != 0 {
                return Err("attention inverse variable".into());
            }
            Ok(vec![RpnOp::Pick { depth: height }])
        })?;
        remove_below_top(output, 1);
        Ok(())
    }

    fn weighted_outputs(
        &self,
        output: &mut Vec<RpnOp>,
        context: u32,
        output_slot: u32,
        scratch: Option<AttentionScratch>,
    ) -> Result<(), String> {
        let mut row = vec![RpnOp::Zero];
        let mut terms = Vec::new();
        if scratch.is_none() {
            self.score(&mut terms)?;
            self.stages.probability.emit(&mut terms, |id, height| {
                Ok(vec![RpnOp::Pick {
                    depth: match id {
                        0 => height,
                        1 => height + 5,
                        2 => height + 4,
                        _ => return Err("attention probability variable".into()),
                    },
                }])
            })?;
            remove_below_top(&mut terms, 1);
        }
        self.stages.weighted.emit(&mut terms, |id, height| {
            let extra = u32::from(scratch.is_none());
            Ok(match id {
                0 => vec![RpnOp::Pick {
                    depth: height + 1 + extra,
                }],
                1 => match scratch {
                    Some(scratch) => vec![
                        RpnOp::Pick { depth: height },
                        RpnOp::VarIndexed { base: scratch.base },
                    ],
                    None => vec![RpnOp::Pick { depth: height }],
                },
                2 => vec![
                    RpnOp::Pick {
                        depth: height + extra,
                    },
                    RpnOp::Const(self.stride),
                    RpnOp::FMul,
                    RpnOp::Pick {
                        depth: height + 3 + extra,
                    },
                    RpnOp::FAdd,
                    RpnOp::VarIndexed { base: self.value },
                ],
                _ => return Err("attention weighted variable".into()),
            })
        })?;
        remove_below_top(&mut terms, if scratch.is_some() { 2 } else { 3 });
        loop_body(&mut row, context, terms)?;
        row.extend([RpnOp::Swap, RpnOp::StoreResult { slot: output_slot }]);
        loop_body(output, self.width, row)?;
        if scratch.is_none() {
            output.extend([RpnOp::Drop, RpnOp::Drop]);
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn compile(
    name: &str,
    q_base: u32,
    k_base: u32,
    v_base: u32,
    output_slot: u32,
    head_dim: u32,
    context: u32,
    bounds: AttentionBounds,
    scratch: Option<AttentionScratch>,
) -> Result<CheckedAttentionFragment, String> {
    if head_dim == 0 || head_dim > 65536 || context == 0 || context > 65536 {
        return Err("attention dimensions must be in 1..=65536".into());
    }
    let cache = head_dim
        .checked_mul(context)
        .ok_or("attention cache size overflow")?;
    for (base, len) in [(q_base, head_dim), (k_base, cache), (v_base, cache)] {
        base.checked_add(len - 1)
            .ok_or("attention operand address overflow")?;
    }
    if let Some(scratch) = scratch {
        scratch
            .base
            .checked_add(context - 1)
            .ok_or("attention scratch address overflow")?;
        if scratch.slot == output_slot {
            return Err("attention scratch is the output slot".into());
        }
    }
    let mut pool = Vec::new();
    let stages = Stages::new(&mut pool, bounds, context)?;
    let stride = pool.len() as u32;
    pool.push(f64::from(head_dim));
    let scale = pool.len() as u32;
    pool.push(1.0 / f64::from(head_dim).sqrt());
    let initial_max = pool.len() as u32;
    pool.push(-bounds.score);
    let emitter = Emitter {
        stages: &stages,
        query: q_base,
        key: k_base,
        value: v_base,
        width: head_dim,
        stride,
        scale,
    };
    let mut ops = Vec::new();
    if context == 1 && scratch.is_none() {
        emitter.singleton(&mut ops, output_slot)?;
    } else {
        ops.push(RpnOp::Const(initial_max));
        let mut maximum = Vec::new();
        emitter.score(&mut maximum)?;
        if let Some(scratch) = scratch {
            maximum.extend([
                RpnOp::Dup,
                RpnOp::Pick { depth: 2 },
                RpnOp::StoreResult { slot: scratch.slot },
            ]);
        }
        remove_below_top(&mut maximum, 1);
        maximum.push(RpnOp::FMax);
        loop_body(&mut ops, context, maximum)?;
        if let Some(scratch) = scratch {
            emitter.cached_probabilities(&mut ops, context, scratch)?;
        } else {
            emitter.denominator(&mut ops, context)?;
        }
        emitter.weighted_outputs(&mut ops, context, output_slot, scratch)?;
    }
    let operation = OperationFragment {
        fragment: Fragment { ops },
        const_pool: Some(pool),
        meta: FragmentMeta {
            name: name.into(),
            input_slot: q_base,
            output_slot,
            weight_base: k_base,
            n_rows: head_dim,
            n_cols: context,
        },
    };
    Ok(CheckedAttentionFragment {
        operation,
        q_base,
        k_base,
        v_base,
        head_dim,
        context,
        bounds,
        scratch,
        stages,
    })
}

/// Compile attention without external scratch. This preserves compatibility
/// with callers supplying only operand bases and an output slot. See
/// [`CheckedAttentionFragment`] for the recomputation cost and preconditions.
#[allow(clippy::too_many_arguments)]
pub fn compile_attention_fragment_checked(
    name: &str,
    q_base: u32,
    k_base: u32,
    v_base: u32,
    output_slot: u32,
    head_dim: u32,
    context: u32,
    bounds: AttentionBounds,
) -> Result<CheckedAttentionFragment, String> {
    compile(
        name,
        q_base,
        k_base,
        v_base,
        output_slot,
        head_dim,
        context,
        bounds,
        None,
    )
}

/// Compile linear-work attention with explicit scratch for `context` values.
/// The scratch base/slot correspondence and all buffer capacities are checked
/// by [`CheckedAttentionFragment::validate_layout`], using the actual layout.
#[allow(clippy::too_many_arguments)]
pub fn compile_attention_fragment_with_scratch_checked(
    name: &str,
    q_base: u32,
    k_base: u32,
    v_base: u32,
    output_slot: u32,
    head_dim: u32,
    context: u32,
    bounds: AttentionBounds,
    scratch: AttentionScratch,
) -> Result<CheckedAttentionFragment, String> {
    compile(
        name,
        q_base,
        k_base,
        v_base,
        output_slot,
        head_dim,
        context,
        bounds,
        Some(scratch),
    )
}

/// Historical signature: one query head and exactly one cached key/value token.
/// All bases are absolute buffer addresses; `n_elems` is the head dimension.
/// This executes dot, scale, singleton softmax and weighted values through BML
/// under [`AttentionBounds::default`]. It owns its constants and needs no extra
/// buffer slots. Zero width is a no-op. For explicit bounds, multiple tokens,
/// errors and finite-real preflight, use the checked constructors.
///
/// # Panics
/// Nonzero unsupported dimensions or overflowing bases require the checked API.
pub fn compile_attention_fragment(
    name: &str,
    q_base: u32,
    k_base: u32,
    v_base: u32,
    output_slot: u32,
    n_elems: u32,
) -> OperationFragment {
    if n_elems == 0 {
        return OperationFragment {
            fragment: Fragment { ops: Vec::new() },
            const_pool: Some(Vec::new()),
            meta: FragmentMeta {
                name: name.into(),
                input_slot: q_base,
                output_slot,
                weight_base: k_base,
                n_rows: 0,
                n_cols: 1,
            },
        };
    }
    compile_attention_fragment_checked(
        name,
        q_base,
        k_base,
        v_base,
        output_slot,
        n_elems,
        1,
        AttentionBounds::default(),
    )
    .expect("unsupported default attention; use the checked constructor")
    .into_operation()
}

#[cfg(test)]
mod tests {
    use super::*;
    use bml_domain::symbolic::Basis;

    fn exec_ops(
        ops: &[RpnOp],
        const_pool: &[f64],
        stack: &mut Vec<f64>,
        buffer: &mut [f64],
        slot_size: usize,
    ) {
        let mut pc = 0usize;
        while pc < ops.len() {
            match ops[pc] {
                RpnOp::One => stack.push(1.0),
                RpnOp::Zero => stack.push(0.0),
                RpnOp::Const(id) => stack.push(const_pool[id as usize]),
                RpnOp::Bml => {
                    let b = stack.pop().expect("bml right operand");
                    let a = stack.pop().expect("bml left operand");
                    let out = Basis::Bml.apply_real(a, b).expect("finite real BML");
                    stack.push(out);
                }
                RpnOp::Dup => {
                    let top = *stack.last().expect("dup operand");
                    stack.push(top);
                }
                RpnOp::Drop => {
                    stack.pop().expect("drop operand");
                }
                RpnOp::Swap => {
                    let len = stack.len();
                    stack.swap(len - 2, len - 1);
                }
                RpnOp::Pick { depth } => {
                    let idx = stack.len() - 1 - depth as usize;
                    stack.push(stack[idx]);
                }
                RpnOp::FAdd => {
                    let b = stack.pop().expect("fadd right");
                    let a = stack.pop().expect("fadd left");
                    stack.push(a + b);
                }
                RpnOp::FMul => {
                    let b = stack.pop().expect("fmul right");
                    let a = stack.pop().expect("fmul left");
                    stack.push(a * b);
                }
                RpnOp::FMax => {
                    let b = stack.pop().expect("fmax right");
                    let a = stack.pop().expect("fmax left");
                    stack.push(crate::rpn::finite_max(a, b));
                }
                RpnOp::VarIndexed { base } => {
                    let offset = stack.pop().expect("var_indexed offset") as usize;
                    stack.push(buffer[base as usize + offset]);
                }
                RpnOp::StoreResult { slot } => {
                    let offset = stack.pop().expect("store offset") as usize;
                    let value = stack.pop().expect("store value");
                    buffer[slot as usize * slot_size + offset] = value;
                }
                RpnOp::Loop { count, body_len } => {
                    let start = pc + 1;
                    let end = start + body_len as usize;
                    let body = &ops[start..end];
                    for iter in 0..count {
                        stack.push(f64::from(iter));
                        exec_ops(body, const_pool, stack, buffer, slot_size);
                    }
                    pc = end;
                    continue;
                }
                other => panic!("unexpected RpnOp in attention fragment: {other:?}"),
            }
            pc += 1;
        }
    }

    fn reference_attention(
        query: &[f64],
        keys: &[f64],
        values: &[f64],
        head_dim: usize,
        context: usize,
    ) -> (Vec<f64>, Vec<f64>) {
        let scale = 1.0 / (head_dim as f64).sqrt();
        let scores: Vec<f64> = (0..context)
            .map(|pos| {
                let row = &keys[pos * head_dim..(pos + 1) * head_dim];
                query.iter().zip(row).map(|(q, k)| q * k).sum::<f64>() * scale
            })
            .collect();
        let max_score = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = scores.iter().map(|&s| (s - max_score).exp()).collect();
        let denom: f64 = exps.iter().sum();
        let probs: Vec<f64> = exps.iter().map(|&e| e / denom).collect();
        let mut out = vec![0.0; head_dim];
        for (pos, &p) in probs.iter().enumerate() {
            let row = &values[pos * head_dim..(pos + 1) * head_dim];
            for d in 0..head_dim {
                out[d] += p * row[d];
            }
        }
        (probs, out)
    }

    #[test]
    fn stage_evaluate_computes_exact_values_and_propagates_domain_errors() {
        let mut pool = Vec::new();
        let stages = Stages::new(&mut pool, AttentionBounds::default(), 2).unwrap();
        let mut workspace = vec![0.0; stages.capacity()];

        let dot = stages
            .dot
            .evaluate(&[1.5, 2.0, 3.0], &mut workspace)
            .unwrap();
        assert!((dot - 7.5).abs() < 1e-9, "unexpected dot={dot}");

        let scaled = stages.scale.evaluate(&[6.0, 0.5], &mut workspace).unwrap();
        assert!((scaled - 3.0).abs() < 1e-9, "unexpected scale={scaled}");

        let exp = stages.exp.evaluate(&[1.0, 2.0], &mut workspace).unwrap();
        assert!(
            (exp - (-1.0_f64).exp()).abs() < 1e-9,
            "unexpected exp={exp}"
        );

        let err = stages
            .dot
            .evaluate(&[f64::NAN, 1.0, 1.0], &mut workspace)
            .unwrap_err();
        assert!(err.contains("attention BML node"), "unexpected err: {err}");
    }

    #[test]
    fn compile_dimensions_and_constants_enforce_exact_boundaries() {
        let bounds = AttentionBounds::default();
        for (head_dim, context) in [(0, 1), (65537, 1), (1, 0), (1, 65537)] {
            let err =
                compile_attention_fragment_checked("bad", 0, 0, 0, 1, head_dim, context, bounds)
                    .unwrap_err();
            assert_eq!(err, "attention dimensions must be in 1..=65536");
        }

        let max_dim = compile_attention_fragment_checked("max_dim", 0, 0, 0, 1, 65536, 1, bounds)
            .expect("head_dim == 65536 is inclusive");
        assert_eq!(max_dim.head_dim(), 65536);
        assert_eq!(max_dim.context(), 1);

        let max_ctx = compile_attention_fragment_checked("max_ctx", 0, 0, 0, 1, 1, 65536, bounds)
            .expect("context == 65536 is inclusive");
        assert_eq!(max_ctx.head_dim(), 1);
        assert_eq!(max_ctx.context(), 65536);

        let frag = compile_attention_fragment_checked("d4", 0, 4, 16, 4, 4, 3, bounds).unwrap();
        let constants = frag.constants();
        assert_eq!(constants, frag.operation().const_pool.as_deref().unwrap());
        assert!(constants.len() >= 3);
        assert_eq!(constants[constants.len() - 3], 4.0);
        assert_eq!(constants[constants.len() - 2], 0.5);
        assert_eq!(constants[constants.len() - 1], -bounds.score);
    }

    #[test]
    fn validate_layout_enforces_exact_capacity_u32_limit_and_overlap_boundaries() {
        let bounds = AttentionBounds::default();

        // Exact end == u32::MAX + 1 must succeed while total == u32::MAX fails.
        let high = compile_attention_fragment_checked(
            "u32_edge",
            u32::MAX,
            u32::MAX,
            u32::MAX,
            0,
            1,
            1,
            bounds,
        )
        .unwrap();
        high.validate_layout(1, (u32::MAX as usize) + 1)
            .expect("end == u32::MAX + 1 is addressable");
        assert_eq!(
            high.validate_layout(1, u32::MAX as usize).unwrap_err(),
            "attention operand exceeds buffer"
        );

        // Output exceeding u32::MAX + 1 even when end <= total must be rejected.
        let wide_out =
            compile_attention_fragment_checked("u32_over", 0, 0, 0, u32::MAX, 2, 1, bounds)
                .unwrap();
        assert_eq!(
            wide_out
                .validate_layout(2, (u32::MAX as usize) + 1)
                .unwrap_err(),
            "attention operand exceeds buffer"
        );

        // Adjacent non-overlapping read ranges on both sides of output [2..4] must succeed.
        let left_adj =
            compile_attention_fragment_checked("left_adj", 0, 0, 0, 1, 2, 1, bounds).unwrap();
        left_adj
            .validate_layout(2, 4)
            .expect("read [0..2] touching output [2..4] does not overlap");

        let right_adj =
            compile_attention_fragment_checked("right_adj", 4, 4, 4, 1, 2, 1, bounds).unwrap();
        right_adj
            .validate_layout(2, 4)
            .expect("read [4..6] touching output [2..4] does not overlap");

        // 1-element overlaps on left [1..3] and right [3..5] against output [2..4] must fail.
        for base in [1u32, 3u32] {
            let overlapping =
                compile_attention_fragment_checked("ov", base, 0, 0, 1, 2, 1, bounds).unwrap();
            assert_eq!(
                overlapping.validate_layout(2, 4).unwrap_err(),
                "attention output overlaps operands"
            );
        }

        // Scratch adjacent to output [2..4] at slot 2 [4..5] succeeds; overlapping fails.
        let with_scratch = compile_attention_fragment_with_scratch_checked(
            "scratch_adj",
            0,
            0,
            0,
            1,
            2,
            1,
            bounds,
            AttentionScratch { slot: 2, base: 4 },
        )
        .unwrap();
        with_scratch.validate_layout(2, 4).unwrap();

        let scratch_overlap = compile_attention_fragment_with_scratch_checked(
            "scratch_ov",
            4,
            0,
            0,
            1,
            2,
            1,
            bounds,
            AttentionScratch { slot: 2, base: 4 },
        )
        .unwrap();
        assert_eq!(
            scratch_overlap.validate_layout(2, 4).unwrap_err(),
            "attention scratch overlaps operands or output"
        );
    }

    #[test]
    fn validate_values_checks_product_cache_shape_and_inclusive_bounds() {
        let bounds = AttentionBounds {
            attention: 4.0,
            value: 3.0,
            scale_input: 64.0,
            score: 16.0,
        };
        // head_dim = 2, context = 3 -> cache = 2 * 3 = 6 (distinct from 2 + 3 = 5 and 2 / 3 = 0).
        let frag = compile_attention_fragment_checked("shape", 0, 2, 8, 7, 2, 3, bounds).unwrap();

        // Exact inclusive bounds on query and value (with zero keys so intermediates stay in range).
        frag.validate_values(&[4.0, -4.0], &[0.0; 6], &[3.0, -3.0, 0.0, 0.0, 3.0, -3.0])
            .expect("exact inclusive query and value bounds must succeed");
        // Exact inclusive bounds on keys (with zero query).
        frag.validate_values(&[0.0, 0.0], &[4.0, -4.0, 0.0, 0.0, 4.0, -4.0], &[0.0; 6])
            .expect("exact inclusive key bounds must succeed");

        for (q, k, v) in [
            (vec![0.0; 1], vec![0.0; 6], vec![0.0; 6]),
            (vec![0.0; 3], vec![0.0; 6], vec![0.0; 6]),
            (vec![0.0; 2], vec![0.0; 5], vec![0.0; 6]),
            (vec![0.0; 2], vec![0.0; 7], vec![0.0; 6]),
            (vec![0.0; 2], vec![0.0; 6], vec![0.0; 5]),
            (vec![0.0; 2], vec![0.0; 6], vec![0.0; 7]),
        ] {
            assert_eq!(
                frag.validate_values(&q, &k, &v).unwrap_err(),
                "attention operand shape mismatch"
            );
        }

        for bad in [4.001, -4.001, f64::NAN, f64::INFINITY] {
            let err_q = frag
                .validate_values(&[bad, 0.0], &[0.0; 6], &[0.0; 6])
                .unwrap_err();
            assert!(err_q.contains("attention query bound"), "{err_q}");

            let err_k = frag
                .validate_values(&[0.0, 0.0], &[0.0, bad, 0.0, 0.0, 0.0, 0.0], &[0.0; 6])
                .unwrap_err();
            assert!(err_k.contains("attention key bound"), "{err_k}");
        }
        for bad in [3.001, -3.001, f64::NAN, f64::NEG_INFINITY] {
            let err_v = frag
                .validate_values(&[0.0, 0.0], &[0.0; 6], &[0.0, 0.0, bad, 0.0, 0.0, 0.0])
                .unwrap_err();
            assert!(err_v.contains("attention value bound"), "{err_v}");
        }
    }

    #[test]
    fn remove_below_top_and_compiled_attention_match_softmax_oracle() {
        let mut ops = vec![RpnOp::One];
        remove_below_top(&mut ops, 0);
        assert_eq!(ops, vec![RpnOp::One]);
        remove_below_top(&mut ops, 1);
        assert_eq!(ops, vec![RpnOp::One, RpnOp::Swap, RpnOp::Drop]);
        remove_below_top(&mut ops, 2);
        assert_eq!(
            ops,
            vec![
                RpnOp::One,
                RpnOp::Swap,
                RpnOp::Drop,
                RpnOp::Swap,
                RpnOp::Drop,
                RpnOp::Swap,
                RpnOp::Drop,
            ]
        );

        let head_dim = 4usize;
        let context = 3usize;
        let query = [1.0, -0.5, 0.75, 0.25];
        let keys = [
            0.5, 1.0, -0.25, 0.75, // token 0
            -1.0, 0.25, 1.5, -0.5, // token 1
            1.25, -0.75, 0.5, 1.0, // token 2
        ];
        let values = [
            1.0, -2.0, 0.5, 3.0, // token 0
            -1.5, 0.75, 2.5, -0.5, // token 1
            0.25, 1.5, -1.0, 2.0, // token 2
        ];
        let (expected_probs, expected_out) =
            reference_attention(&query, &keys, &values, head_dim, context);

        let slot_size = 12usize;
        let slots = 5usize;
        let q_base = 0u32;
        let k_base = slot_size as u32;
        let v_base = (2 * slot_size) as u32;
        let output_slot = 3u32;
        let scratch = AttentionScratch {
            slot: 4,
            base: (4 * slot_size) as u32,
        };
        let bounds = AttentionBounds::default();

        let uncached = compile_attention_fragment_checked(
            "attn_uncached",
            q_base,
            k_base,
            v_base,
            output_slot,
            head_dim as u32,
            context as u32,
            bounds,
        )
        .unwrap();
        let cached = compile_attention_fragment_with_scratch_checked(
            "attn_cached",
            q_base,
            k_base,
            v_base,
            output_slot,
            head_dim as u32,
            context as u32,
            bounds,
            scratch,
        )
        .unwrap();

        uncached.validate_layout(slot_size, slots).unwrap();
        uncached.validate_values(&query, &keys, &values).unwrap();
        cached.validate_layout(slot_size, slots).unwrap();
        cached.validate_values(&query, &keys, &values).unwrap();

        let make_buffer = || {
            let mut buf = vec![0.0; slot_size * slots];
            buf[q_base as usize..q_base as usize + head_dim].copy_from_slice(&query);
            buf[k_base as usize..k_base as usize + keys.len()].copy_from_slice(&keys);
            buf[v_base as usize..v_base as usize + values.len()].copy_from_slice(&values);
            buf
        };

        let mut buf_uncached = make_buffer();
        let mut stack = vec![42.0];
        exec_ops(
            &uncached.operation().fragment.ops,
            uncached.constants(),
            &mut stack,
            &mut buf_uncached,
            slot_size,
        );
        assert_eq!(stack, vec![42.0], "uncached attention must preserve stack");
        let out_uncached = &buf_uncached
            [output_slot as usize * slot_size..output_slot as usize * slot_size + head_dim];

        let mut buf_cached = make_buffer();
        let mut stack_cached = vec![42.0];
        exec_ops(
            &cached.operation().fragment.ops,
            cached.constants(),
            &mut stack_cached,
            &mut buf_cached,
            slot_size,
        );
        assert_eq!(
            stack_cached,
            vec![42.0],
            "cached attention must preserve stack"
        );
        let out_cached = &buf_cached
            [output_slot as usize * slot_size..output_slot as usize * slot_size + head_dim];
        let scratch_probs = &buf_cached[scratch.base as usize..scratch.base as usize + context];

        for (i, (&got, &want)) in scratch_probs.iter().zip(&expected_probs).enumerate() {
            assert!(
                (got - want).abs() < 1e-8,
                "prob[{i}]: got={got}, want={want}"
            );
        }
        for d in 0..head_dim {
            assert!(
                (out_uncached[d] - expected_out[d]).abs() < 1e-8,
                "uncached[{d}]: got={}, want={}",
                out_uncached[d],
                expected_out[d]
            );
            assert!(
                (out_cached[d] - expected_out[d]).abs() < 1e-8,
                "cached[{d}]: got={}, want={}",
                out_cached[d],
                expected_out[d]
            );
            assert!(
                (out_uncached[d] - out_cached[d]).abs() < 1e-9,
                "uncached/cached mismatch at {d}"
            );
        }
    }
}
