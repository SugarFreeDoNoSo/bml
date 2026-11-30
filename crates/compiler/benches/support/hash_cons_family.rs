//! Structural repetition families with dynamic input and zero constant folding.
//!
//! Every expression depends on runtime `Var(0)` and uses only pure BML (`One`,
//! `Var`, `Bml`). The closed-form integer oracles on `x in {1.0, 2.0}` verify
//! exact bit parity before any timing is taken.

use bml_compiler::{linearize, HashConsRegistry, RpnProgram};
use bml_domain::{bml_base_op, NodeId, NodeKind, NodeSoA};
use std::hint::black_box;
use std::time::Instant;

/// Compiled program plus structural counts and separate build timing.
#[allow(dead_code)]
pub struct BuiltCase {
    pub program: RpnProgram,
    pub logical_bml_ops: usize,
    pub unique_bml_nodes: usize,
    pub total_dag_nodes: usize,
    pub rpn_ops: usize,
    pub build_ns: u64,
}

fn count_bml_nodes(soa: &NodeSoA) -> usize {
    soa.kinds.iter().filter(|&&k| k == NodeKind::Bml).count()
}

/// Exact number of logical BML operations in `square_repeated_chain(s)`.
///
/// `s` independent copies of an `s`-step dynamic chain plus `s - 1` folds of
/// `G(u, v) = B(u, B(v, 1))` (2 BML ops each).
pub const fn square_logical_bml_ops(s: usize) -> usize {
    s * s + 2 * (s - 1)
}

/// Exact closed-form oracle for `square_repeated_chain(s)` on `x in {1.0, 2.0}`.
///
/// `C_s(x)` alternates `1 <-> 2` at each step; `G(u, u) = 2^u - u` fixes both
/// `1.0` and `2.0`, so folding `s` copies preserves `C_s(x)`.
pub fn square_oracle(s: usize, x: f64) -> f64 {
    if s.is_multiple_of(2) {
        x
    } else {
        3.0 - x
    }
}

/// Direct unshared scalar evaluation of the exact `square_repeated_chain(s)` tree.
///
/// Uses `black_box` per copy so LLVM cannot hoist `eval_chain(x)` out of the
/// loop and silently defeat the unshared linear-in-`n` baseline.
#[inline(never)]
pub fn eval_square_direct_unshared(s: usize, x: f64) -> f64 {
    let eval_chain = |input: f64| -> f64 {
        let mut v = black_box(input);
        for _ in 0..s {
            v = bml_base_op(1.0, v);
        }
        v
    };
    let mut acc = eval_chain(x);
    for _ in 1..s {
        let copy = eval_chain(x);
        acc = bml_base_op(acc, bml_base_op(copy, 1.0));
    }
    acc
}

/// Build and linearize `square_repeated_chain(s)` with or without Hash Consing.
pub fn build_square_program(s: usize, deduplicate: bool) -> BuiltCase {
    assert!(s >= 1, "square family size must be positive");
    let start = Instant::now();
    let (soa, root) = if deduplicate {
        let mut reg = HashConsRegistry::new();
        let build_chain = |reg: &mut HashConsRegistry| -> NodeId {
            let mut node = reg.var(0);
            let one = reg.one();
            for _ in 0..s {
                node = reg.bml(one, node);
            }
            node
        };
        let mut acc = build_chain(&mut reg);
        for _ in 1..s {
            let copy = build_chain(&mut reg);
            let one = reg.one();
            let rhs = reg.bml(copy, one);
            acc = reg.bml(acc, rhs);
        }
        (reg.into_soa(), acc)
    } else {
        let mut soa = NodeSoA::new();
        let build_chain = |soa: &mut NodeSoA| -> NodeId {
            let mut node = soa.push_var(0);
            for _ in 0..s {
                let one = soa.push_one();
                node = soa.push_bml(one, node);
            }
            node
        };
        let mut acc = build_chain(&mut soa);
        for _ in 1..s {
            let copy = build_chain(&mut soa);
            let one = soa.push_one();
            let rhs = soa.push_bml(copy, one);
            acc = soa.push_bml(acc, rhs);
        }
        (soa, acc)
    };
    let unique_bml_nodes = count_bml_nodes(&soa);
    let total_dag_nodes = soa.len();
    let program = linearize(&soa, root);
    let build_ns = start.elapsed().as_nanos() as u64;
    let rpn_ops = program.len();
    BuiltCase {
        program,
        logical_bml_ops: square_logical_bml_ops(s),
        unique_bml_nodes,
        total_dag_nodes,
        rpn_ops,
        build_ns,
    }
}

/// Exact number of logical BML operations in `binary_repeated_tree(d)`.
///
/// Each internal node expands `F(u, v) = B(1, B(u, B(v, 1)))` (3 BML ops) over
/// two recursively constructed subtrees of depth `d - 1`.
pub const fn binary_logical_bml_ops(d: usize) -> usize {
    3 * ((1usize << d) - 1)
}

/// Exact closed-form oracle for `binary_repeated_tree(d)` on `x in {1.0, 2.0}`.
///
/// `F(1, 1) = 2` and `F(2, 2) = 1`, forming an exact 2-cycle at every depth.
pub fn binary_oracle(d: usize, x: f64) -> f64 {
    if d.is_multiple_of(2) {
        x
    } else {
        3.0 - x
    }
}

/// Direct unshared recursive scalar evaluation of `binary_repeated_tree(d)`.
///
/// Uses `black_box` on recursive inputs so LLVM cannot silently CSE the two
/// identical subtrees and collapse the unshared O(n) baseline to O(log n).
#[inline(never)]
pub fn eval_binary_direct_unshared(d: usize, x: f64) -> f64 {
    if d == 0 {
        return x;
    }
    let left = eval_binary_direct_unshared(d - 1, black_box(x));
    let right = eval_binary_direct_unshared(d - 1, black_box(x));
    bml_base_op(1.0, bml_base_op(left, bml_base_op(right, 1.0)))
}

fn build_binary_cons(reg: &mut HashConsRegistry, d: usize) -> NodeId {
    if d == 0 {
        return reg.var(0);
    }
    let left = build_binary_cons(reg, d - 1);
    let right = build_binary_cons(reg, d - 1);
    let one = reg.one();
    let rhs = reg.bml(right, one);
    let mid = reg.bml(left, rhs);
    reg.bml(one, mid)
}

fn build_binary_raw(soa: &mut NodeSoA, d: usize) -> NodeId {
    if d == 0 {
        return soa.push_var(0);
    }
    let left = build_binary_raw(soa, d - 1);
    let right = build_binary_raw(soa, d - 1);
    let one_inner = soa.push_one();
    let rhs = soa.push_bml(right, one_inner);
    let mid = soa.push_bml(left, rhs);
    let one_outer = soa.push_one();
    soa.push_bml(one_outer, mid)
}

/// Build and linearize `binary_repeated_tree(d)` with or without Hash Consing.
pub fn build_binary_program(d: usize, deduplicate: bool) -> BuiltCase {
    assert!(d >= 1, "binary tree depth must be positive");
    let start = Instant::now();
    let (soa, root) = if deduplicate {
        let mut reg = HashConsRegistry::new();
        let root = build_binary_cons(&mut reg, d);
        (reg.into_soa(), root)
    } else {
        let mut soa = NodeSoA::new();
        let root = build_binary_raw(&mut soa, d);
        (soa, root)
    };
    let unique_bml_nodes = count_bml_nodes(&soa);
    let total_dag_nodes = soa.len();
    let program = linearize(&soa, root);
    let build_ns = start.elapsed().as_nanos() as u64;
    let rpn_ops = program.len();
    BuiltCase {
        program,
        logical_bml_ops: binary_logical_bml_ops(d),
        unique_bml_nodes,
        total_dag_nodes,
        rpn_ops,
        build_ns,
    }
}
