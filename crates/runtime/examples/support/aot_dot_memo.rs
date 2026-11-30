//! Diagnostic-only consumer of an authenticated, persisted bounded Dot288 program.
//! No transformer construction, native arithmetic replacement, KV or production hook.
use bml_compiler::{
    symbolic_artifact::{load_directory_authenticated, BOUNDED_PROFILE},
    symbolic_bounded::BoundedProfile,
    symbolic_kernels::{Operation, OutputLayout},
    BmlGraph, RpnOp,
};
use bml_runtime::{
    buffer::ResultBuffer,
    graph::{GraphLimits, ValidatedGraph},
};
use std::{mem::size_of, path::Path};

pub const WIDTH: usize = 288;
pub const MAX_LOGICAL_STEPS: usize = 2_195_720;
pub const MAX_AUX_BYTES: usize = 512 * 1024;
const ROW_STEPS: usize = 548_930;
const MAX_OPS: usize = 2000;

#[derive(Clone, Copy, Debug)]
pub struct Budgets {
    pub logical_steps: usize,
    pub aux_bytes: usize,
}
impl Default for Budgets {
    fn default() -> Self {
        Self {
            logical_steps: MAX_LOGICAL_STEPS,
            aux_bytes: MAX_AUX_BYTES,
        }
    }
}
impl Budgets {
    fn check(self) -> Result<(), String> {
        if self.logical_steps > MAX_LOGICAL_STEPS || self.aux_bytes > MAX_AUX_BYTES {
            return Err("diagnostic hard budget exceeded".into());
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub logical_steps: usize,
    pub nodes_visited: usize,
    pub bml_evaluated: usize,
    pub cache_hits: usize,
}
#[derive(Debug)]
pub struct Report {
    pub values: Vec<f64>,
    pub stats: Stats,
    pub aux_bytes: usize,
    pub cache_bytes: usize,
}
#[derive(Debug)]
pub struct Failure {
    pub message: String,
    pub stats: Stats,
    pub row: usize,
    pub column: Option<usize>,
    pub instruction: Option<usize>,
}
fn failure(
    message: impl Into<String>,
    stats: Stats,
    row: usize,
    column: Option<usize>,
    instruction: Option<usize>,
) -> Failure {
    Failure {
        message: message.into(),
        stats,
        row,
        column,
        instruction,
    }
}
fn product(a: usize, b: usize) -> Result<usize, String> {
    a.checked_mul(b)
        .ok_or_else(|| "diagnostic size/work overflow".into())
}
fn sum(a: usize, b: usize) -> Result<usize, String> {
    a.checked_add(b)
        .ok_or_else(|| "diagnostic size/work overflow".into())
}
fn filled<T: Clone>(len: usize, value: T) -> Result<Vec<T>, String> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| "diagnostic allocation failed")?;
    out.resize(len, value);
    Ok(out)
}

#[derive(Clone, Copy, Debug)]
enum Expr {
    Acc,
    Index,
    One,
    Fixed(usize),
    Activation,
    Weight,
    Bml(usize, usize),
}
#[derive(Clone, Copy, Debug)]
enum Cache {
    None,
    Fixed(usize),
    Column(usize),
}
#[derive(Clone, Copy, Debug)]
struct Node {
    expr: Expr,
    mask: u8,
    cache: Cache,
    pc: usize,
}
struct Plan {
    nodes: Box<[Node]>,
    output: usize,
    body_len: usize,
    fixed_slots: usize,
    column_slots: usize,
    parse_peak_payload: usize,
}
impl Plan {
    // Stack effects are interpreted symbolically, not numerically. Keep every
    // produced value in original instruction order, even if later discarded.
    fn parse(body: &[RpnOp], fixed_count: usize) -> Result<Self, String> {
        if body.is_empty() || body.len() > MAX_OPS || fixed_count > 32 {
            return Err("unsupported diagnostic body size".into());
        }
        let capacity = sum(body.len(), 2)?;
        let parse_peak_payload = sum(
            product(product(capacity, size_of::<Node>())?, 2)?,
            product(capacity, size_of::<usize>())?,
        )?;
        if parse_peak_payload > MAX_AUX_BYTES {
            return Err("diagnostic parse budget".into());
        }
        let mut nodes = Vec::new();
        nodes
            .try_reserve_exact(capacity)
            .map_err(|_| "diagnostic allocation failed")?;
        nodes.extend([
            Node {
                expr: Expr::Acc,
                mask: 1,
                cache: Cache::None,
                pc: 0,
            },
            Node {
                expr: Expr::Index,
                mask: 8,
                cache: Cache::None,
                pc: 0,
            },
        ]);
        let mut stack = Vec::new();
        stack
            .try_reserve_exact(capacity)
            .map_err(|_| "diagnostic allocation failed")?;
        // Actual capacities, with room for both old and trimmed node buffers
        // during into_boxed_slice. The runtime payload adds live bindings too.
        let parse_peak_payload = sum(
            sum(
                product(product(nodes.capacity(), size_of::<Node>())?, 2)?,
                product(stack.capacity(), size_of::<usize>())?,
            )?,
            size_of::<Vec<Node>>() + size_of::<Vec<usize>>(),
        )?;
        if parse_peak_payload > MAX_AUX_BYTES {
            return Err("diagnostic parse capacity budget".into());
        }
        stack.extend([0usize, 1]);
        let mut fixed_slots = 0;
        let mut column_slots = 0;
        for (pc, op) in body.iter().enumerate() {
            let leaf = match *op {
                RpnOp::One => Some((Expr::One, 0)),
                RpnOp::Const(id) if (id as usize) < fixed_count => {
                    Some((Expr::Fixed(id as usize), 0))
                }
                RpnOp::ContextVarIndexed { base: 0 } => {
                    if stack.pop() != Some(1) {
                        return Err("unsupported activation index dependency".into());
                    }
                    Some((Expr::Activation, 2 | 8))
                }
                RpnOp::ContextConstIndexed { base } if base as usize == fixed_count => {
                    if stack.pop() != Some(1) {
                        return Err("unsupported weight index dependency".into());
                    }
                    Some((Expr::Weight, 4 | 8))
                }
                RpnOp::Bml => {
                    let right = stack.pop().ok_or("diagnostic stack underflow")?;
                    let left = stack.pop().ok_or("diagnostic stack underflow")?;
                    Some((Expr::Bml(left, right), nodes[left].mask | nodes[right].mask))
                }
                RpnOp::Pick { depth } => {
                    let offset = sum(depth as usize, 1)?;
                    let id = stack
                        .len()
                        .checked_sub(offset)
                        .ok_or("diagnostic stack reference")?;
                    stack.push(stack[id]);
                    None
                }
                RpnOp::Dup => {
                    stack.push(*stack.last().ok_or("diagnostic stack underflow")?);
                    None
                }
                RpnOp::Drop => {
                    stack.pop().ok_or("diagnostic stack underflow")?;
                    None
                }
                RpnOp::Swap => {
                    let len = stack.len();
                    if len < 2 {
                        return Err("diagnostic stack underflow".into());
                    }
                    stack.swap(len - 1, len - 2);
                    None
                }
                _ => return Err("unsupported diagnostic opcode or binding".into()),
            };
            if let Some((expr, mask)) = leaf {
                let cache = if matches!(expr, Expr::Bml(..)) {
                    if mask == 0 {
                        let slot = fixed_slots;
                        fixed_slots += 1;
                        Cache::Fixed(slot)
                    } else if mask & !(2 | 8) == 0 {
                        let slot = column_slots;
                        column_slots += 1;
                        Cache::Column(slot)
                    } else {
                        Cache::None
                    }
                } else {
                    Cache::None
                };
                stack.push(nodes.len());
                nodes.push(Node {
                    expr,
                    mask,
                    cache,
                    pc,
                });
            }
        }
        if stack.len() != 1 {
            return Err("diagnostic body must leave one accumulator".into());
        }
        let output = stack[0];
        drop(stack);
        Ok(Self {
            nodes: nodes.into_boxed_slice(),
            output,
            body_len: body.len(),
            fixed_slots,
            column_slots,
            parse_peak_payload,
        })
    }
    fn slots(&self) -> Result<usize, String> {
        sum(self.fixed_slots, product(WIDTH, self.column_slots)?)
    }
    fn payload(
        &self,
        fixed_count: usize,
        cache_capacity: usize,
        values_capacity: usize,
        output_capacity: usize,
    ) -> Result<usize, String> {
        let mut bytes = product(cache_capacity, size_of::<Option<f64>>())?;
        bytes = sum(bytes, product(self.nodes.len(), size_of::<Node>())?)?;
        bytes = sum(
            bytes,
            product(
                sum(sum(fixed_count, output_capacity)?, values_capacity)?,
                size_of::<f64>(),
            )?,
        )?;
        // Owned identity strings are bounded SHA-256 hex. Structs/Vec headers
        // are included; allocator bookkeeping, baseline graph and RSS are not.
        bytes = sum(
            bytes,
            128 + size_of::<Consumer>() + size_of::<Run<'_>>() + size_of::<Report>(),
        )?;
        let parse_live = sum(
            self.parse_peak_payload,
            sum(
                product(fixed_count, size_of::<f64>())?,
                128 + size_of::<Consumer>(),
            )?,
        )?;
        Ok(bytes.max(parse_live))
    }
}

pub struct Consumer {
    identity: Box<str>,
    program_digest: Box<str>,
    fixed: Vec<f64>,
    seed: f64,
    profile: BoundedProfile,
    epsilon: f64,
    graph: ValidatedGraph,
    plan: Plan,
    budgets: Budgets,
}
impl Consumer {
    /// The pin must already have been checked against the complete source by
    /// a trusted caller, as required by load_directory_authenticated.
    pub fn open(
        directory: &Path,
        expected_identity: &str,
        budgets: Budgets,
    ) -> Result<Self, String> {
        budgets.check()?;
        if expected_identity.len() != 64
            || !expected_identity.bytes().all(|c| c.is_ascii_hexdigit())
        {
            return Err("invalid trusted artifact identity".into());
        }
        let mut loaded = load_directory_authenticated(directory, expected_identity)?;
        if loaded.manifest.profile != BOUNDED_PROFILE {
            return Err("diagnostic requires bounded v4".into());
        }
        let profile = loaded
            .manifest
            .bounded_profile
            .ok_or("missing bounded profile")?;
        let epsilon = loaded.manifest.rms_norm_epsilon;
        let index = loaded
            .kernels
            .iter()
            .position(|k| k.operation == Operation::Dot && k.width == WIDTH)
            .ok_or("missing authenticated Dot288")?;
        let descriptor = &loaded.manifest.kernels[index];
        if descriptor.programs.len() != 1 {
            return Err("unsupported diagnostic program count".into());
        }
        let program_digest = descriptor.programs[0].clone().into_boxed_str();
        let kernel = loaded.kernels.remove(index);
        if kernel.signature.inputs != WIDTH
            || kernel.signature.external != WIDTH
            || kernel.signature.outputs != 1
            || kernel.layout != OutputLayout::Scalars
            || kernel.graphs.len() != 1
            || kernel.signature.fixed.len() > 32
        {
            return Err("unsupported diagnostic signature".into());
        }
        let fixed = kernel.signature.fixed;
        let graph = kernel.graphs.into_iter().next().ok_or("missing program")?;
        let (plan, seed) = Self::lower(&graph, &fixed)?;
        let graph = ValidatedGraph::new_with_external_constants(
            graph,
            WIDTH,
            fixed.len() + WIDTH,
            0,
            0,
            GraphLimits {
                max_ops: MAX_OPS,
                max_steps: ROW_STEPS,
                max_values: 4096,
            },
        )
        .map_err(|e| e.to_string())?;
        if graph.execution_steps() != ROW_STEPS {
            return Err("unexpected Dot288 logical cost".into());
        }
        let aux_bytes = plan.payload(fixed.capacity(), plan.slots()?, plan.nodes.len(), 4)?;
        if aux_bytes > budgets.aux_bytes {
            return Err("diagnostic auxiliary byte budget exceeded".into());
        }
        // Drop all other kernels/model metadata. This consumer retains no GGUF.
        drop(loaded);
        Ok(Self {
            identity: expected_identity.into(),
            program_digest,
            fixed,
            seed,
            profile,
            epsilon,
            graph,
            plan,
            budgets,
        })
    }
    fn lower(graph: &BmlGraph, fixed: &[f64]) -> Result<(Plan, f64), String> {
        if graph.fragments.len() != 1 || !graph.const_pool.is_empty() {
            return Err("unsupported diagnostic fragments or constant mode".into());
        }
        let ops = &graph.fragments[0].ops;
        if ops.len() > MAX_OPS || ops.len() < 3 || fixed.iter().any(|v| !v.is_finite()) {
            return Err("unsupported diagnostic program size/constants".into());
        }
        let seed = match ops[0] {
            RpnOp::Const(id) => *fixed.get(id as usize).ok_or("diagnostic seed binding")?,
            _ => return Err("unsupported diagnostic prefix".into()),
        };
        match ops[1] {
            RpnOp::Loop { count, body_len }
                if count as usize == WIDTH && sum(body_len as usize, 2)? == ops.len() => {}
            _ => return Err("unsupported diagnostic loop shape".into()),
        }
        let steps = sum(2, product(WIDTH, sum(ops.len() - 2, 1)?)?)?;
        if steps != ROW_STEPS {
            return Err("unexpected Dot288 logical cost".into());
        }
        Ok((Plan::parse(&ops[2..], fixed.len())?, seed))
    }
    pub fn identity(&self) -> &str {
        &self.identity
    }
    pub fn program_digest(&self) -> &str {
        &self.program_digest
    }
    fn request(&self, x: &[f64], rows: &[Vec<f64>]) -> Result<(), String> {
        if x.len() != WIDTH || rows.is_empty() || rows.len() > 4 {
            return Err("diagnostic requires 1..4 rows and activation width288".into());
        }
        if product(rows.len(), ROW_STEPS)? > self.budgets.logical_steps {
            return Err("diagnostic logical step budget exceeded".into());
        }
        Ok(())
    }
    pub fn baseline(&self, x: &[f64], rows: &[Vec<f64>]) -> Result<Vec<f64>, String> {
        self.request(x, rows)?;
        let mut out = Vec::with_capacity(rows.len());
        for w in rows {
            self.profile
                .validate_values(Operation::Dot, WIDTH, self.epsilon, x, w)?;
            let constants: Vec<_> = self.fixed.iter().chain(w).copied().collect();
            out.push(
                self.graph
                    .execute_indexed_symbolic_with_constants(
                        x,
                        &constants,
                        &mut ResultBuffer::new(0, 0),
                    )
                    .map_err(|e| e.to_string())?,
            );
        }
        Ok(out)
    }
    pub fn run(&self, x: &[f64], rows: &[Vec<f64>], memoize: bool) -> Result<Report, Failure> {
        self.request(x, rows)
            .map_err(|e| failure(e, Stats::default(), 0, None, None))?;
        // No session/cache is exposed or reused. It borrows the fixed activation
        // for exactly this call and cannot change the program/literals/profile.
        let mut run = Run::new(&self.plan, x, &self.fixed, memoize)
            .map_err(|e| failure(e, Stats::default(), 0, None, None))?;
        let mut out = Vec::new();
        out.try_reserve_exact(4).map_err(|_| {
            failure(
                "diagnostic allocation failed",
                Stats::default(),
                0,
                None,
                None,
            )
        })?;
        // Recheck real Vec capacities after allocation, before the first BML.
        let aux_bytes = self
            .plan
            .payload(
                self.fixed.capacity(),
                run.cache.capacity(),
                run.values.capacity(),
                out.capacity(),
            )
            .map_err(|e| failure(e, Stats::default(), 0, None, None))?;
        if aux_bytes > self.budgets.aux_bytes {
            return Err(failure(
                "diagnostic auxiliary byte budget exceeded",
                Stats::default(),
                0,
                None,
                None,
            ));
        }
        let cache_bytes = run.cache.capacity() * size_of::<Option<f64>>();
        for (row, w) in rows.iter().enumerate() {
            self.profile
                .validate_values(Operation::Dot, WIDTH, self.epsilon, x, w)
                .map_err(|e| failure(e, run.stats, row, None, None))?;
            let mut acc = self.seed;
            run.stats.logical_steps += 2;
            for column in 0..WIDTH {
                acc = run.step(acc, w, column, row)?;
            }
            out.push(acc);
        }
        Ok(Report {
            values: out,
            stats: run.stats,
            aux_bytes,
            cache_bytes,
        })
    }
}

struct Run<'a> {
    plan: &'a Plan,
    activation: &'a [f64],
    fixed: &'a [f64],
    values: Vec<f64>,
    cache: Vec<Option<f64>>,
    memoize: bool,
    stats: Stats,
}
impl<'a> Run<'a> {
    fn new(
        plan: &'a Plan,
        activation: &'a [f64],
        fixed: &'a [f64],
        memoize: bool,
    ) -> Result<Self, String> {
        Ok(Self {
            plan,
            activation,
            fixed,
            values: filled(plan.nodes.len(), 0.0)?,
            cache: filled(if memoize { plan.slots()? } else { 0 }, None)?,
            memoize,
            stats: Stats::default(),
        })
    }
    fn step(
        &mut self,
        acc: f64,
        weights: &[f64],
        column: usize,
        row: usize,
    ) -> Result<f64, Failure> {
        let beginning = self.stats.logical_steps;
        self.values[0] = acc;
        self.values[1] = column as f64; // 0..288, exactly represented.
        for (id, node) in self.plan.nodes.iter().enumerate().skip(2) {
            self.stats.nodes_visited += 1;
            self.stats.logical_steps = beginning + 1 + node.pc + 1;
            let slot = if !self.memoize {
                None
            } else {
                match node.cache {
                    Cache::None => None,
                    Cache::Fixed(slot) => Some(slot),
                    Cache::Column(slot) => {
                        Some(self.plan.fixed_slots + column * self.plan.column_slots + slot)
                    }
                }
            };
            if let Some(value) = slot.and_then(|slot| self.cache[slot]) {
                self.values[id] = value;
                self.stats.cache_hits += 1;
                continue;
            }
            let value = match node.expr {
                Expr::One => 1.0,
                Expr::Fixed(index) => self.fixed[index],
                Expr::Activation => self.activation[column],
                Expr::Weight => weights[column],
                Expr::Bml(left, right) => {
                    self.stats.bml_evaluated += 1;
                    bml_domain::symbolic::Basis::Bml
                        .apply_real(self.values[left], self.values[right])
                        .map_err(|_| {
                            failure(
                                bml_runtime::graph::GraphError::Numerical.to_string(),
                                self.stats,
                                row,
                                Some(column),
                                Some(node.pc + 2),
                            )
                        })?
                }
                Expr::Acc | Expr::Index => unreachable!("only initialized nodes have these kinds"),
            };
            self.values[id] = value;
            if let Some(slot) = slot {
                self.cache[slot] = Some(value);
            }
        }
        self.stats.logical_steps = beginning + 1 + self.plan.body_len;
        Ok(self.values[self.plan.output])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn toy_baseline(body: &[RpnOp], fixed: &[f64], seed: u32) -> Result<f64, String> {
        let mut ops = vec![
            RpnOp::Const(seed),
            RpnOp::Loop {
                count: 1,
                body_len: body.len() as u32,
            },
        ];
        ops.extend_from_slice(body);
        let graph = BmlGraph {
            fragments: vec![bml_compiler::Fragment { ops }],
            const_pool: vec![],
            threshold: 32768,
        };
        let graph = ValidatedGraph::new_with_external_constants(
            graph,
            0,
            fixed.len(),
            0,
            0,
            GraphLimits::default(),
        )
        .unwrap();
        graph
            .execute_indexed_symbolic_with_constants(&[], fixed, &mut ResultBuffer::new(0, 0))
            .map_err(|e| e.to_string())
    }
    #[test]
    fn checked_arithmetic_and_unsupported_bindings_fail_closed() {
        assert!(product(usize::MAX, 2).is_err());
        assert!(sum(usize::MAX, 1).is_err());
        for body in [
            vec![RpnOp::Const(2)],
            vec![RpnOp::FAdd],
            vec![RpnOp::Loop {
                count: u32::MAX,
                body_len: 0,
            }],
            vec![RpnOp::ContextConstIndexed { base: 0 }],
            vec![RpnOp::Drop, RpnOp::ContextVarIndexed { base: 0 }],
            vec![RpnOp::Pick { depth: u32::MAX }],
        ] {
            assert!(Plan::parse(&body, 2).is_err());
        }
    }
    #[test]
    fn discarded_bml_failure_is_not_eliminated_or_reordered() {
        // Drop index; invalid BML(constants0,1) is computed then discarded.
        let body = [
            RpnOp::Drop,
            RpnOp::Const(0),
            RpnOp::Const(1),
            RpnOp::Bml,
            RpnOp::Drop,
        ];
        let plan = Plan::parse(&body, 2).unwrap();
        let fixed = [1.0, 0.0, -0.0];
        let expected_error = toy_baseline(&body, &fixed, 2).unwrap_err();
        assert!(bml_domain::symbolic::Basis::Bml
            .apply_real(1.0, 0.0)
            .is_err());
        for memo in [false, true] {
            let mut run = Run::new(&plan, &[0.0], &fixed, memo).unwrap();
            let err = run.step(-0.0, &[0.0], 0, 0).unwrap_err();
            assert_eq!(err.instruction, Some(5));
            assert_eq!(err.stats.bml_evaluated, 1);
            assert_eq!(err.stats.cache_hits, 0);
            assert_eq!(err.message, expected_error);
        }
    }
    #[test]
    fn stack_only_plan_preserves_signed_accumulator_zero() {
        let plan = Plan::parse(&[RpnOp::Drop], 0).unwrap();
        for zero in [0.0_f64, -0.0_f64] {
            assert_eq!(
                toy_baseline(&[RpnOp::Drop], &[zero], 0).unwrap().to_bits(),
                zero.to_bits()
            );
            for memo in [false, true] {
                let mut run = Run::new(&plan, &[0.0], &[], memo).unwrap();
                assert_eq!(
                    run.step(zero, &[0.0], 0, 0).unwrap().to_bits(),
                    zero.to_bits()
                );
            }
        }
    }
}
