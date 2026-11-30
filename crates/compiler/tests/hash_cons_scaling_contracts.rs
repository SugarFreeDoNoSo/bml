//! Structural and numerical contracts for the Hash Consing sublinear scaling families.

#[path = "../benches/support/hash_cons_family.rs"]
mod family;

use bml_domain::EvalContext;
use family::{
    binary_logical_bml_ops, binary_oracle, build_binary_program, build_square_program,
    eval_binary_direct_unshared, eval_square_direct_unshared, square_logical_bml_ops,
    square_oracle,
};

#[test]
fn square_repeated_chain_deduplicates_quadratic_ops_to_linear_sqrt_n_without_folding() {
    for s in [1usize, 2, 3, 4, 8, 16, 32] {
        let cons = build_square_program(s, true);
        let raw = build_square_program(s, false);
        let logical = square_logical_bml_ops(s);
        assert_eq!(cons.logical_bml_ops, logical);
        assert_eq!(raw.logical_bml_ops, logical);
        assert_eq!(raw.unique_bml_nodes, logical);
        let expected_cons_bml = if s == 1 { 1 } else { 2 * s };
        assert_eq!(cons.unique_bml_nodes, expected_cons_bml);
        assert_eq!(cons.total_dag_nodes, expected_cons_bml + 2);
        if s >= 2 {
            assert_eq!(cons.rpn_ops, 10 * s + 4);
            assert!(cons.rpn_ops < raw.rpn_ops);
        }
        assert!(cons.program.const_pool.is_empty());
        assert!(raw.program.const_pool.is_empty());

        let y1 = square_oracle(s, 1.0);
        let y2 = square_oracle(s, 2.0);
        assert_ne!(y1.to_bits(), y2.to_bits());
        for (x, expected) in [(1.0, y1), (2.0, y2)] {
            assert_eq!(
                eval_square_direct_unshared(s, x).to_bits(),
                expected.to_bits()
            );
            for built in [&cons, &raw] {
                let inputs = [x];
                let ctx = EvalContext::new(&inputs, &built.program.const_pool);
                assert_eq!(
                    built.program.evaluate_with_ctx(&ctx).to_bits(),
                    expected.to_bits()
                );
            }
        }
    }
}

#[test]
fn binary_repeated_tree_deduplicates_exponential_ops_to_logarithmic_without_folding() {
    for d in [1usize, 2, 3, 4, 6, 8, 10] {
        let cons = build_binary_program(d, true);
        let raw = build_binary_program(d, false);
        let logical = binary_logical_bml_ops(d);
        assert_eq!(cons.logical_bml_ops, logical);
        assert_eq!(raw.logical_bml_ops, logical);
        assert_eq!(raw.unique_bml_nodes, logical);
        assert_eq!(cons.unique_bml_nodes, 3 * d);
        assert_eq!(cons.total_dag_nodes, 3 * d + 2);
        assert_eq!(cons.rpn_ops, 15 * d + 4);
        assert!(cons.rpn_ops < raw.rpn_ops);
        assert!(cons.program.const_pool.is_empty());
        assert!(raw.program.const_pool.is_empty());

        let y1 = binary_oracle(d, 1.0);
        let y2 = binary_oracle(d, 2.0);
        assert_ne!(y1.to_bits(), y2.to_bits());
        for (x, expected) in [(1.0, y1), (2.0, y2)] {
            assert_eq!(
                eval_binary_direct_unshared(d, x).to_bits(),
                expected.to_bits()
            );
            for built in [&cons, &raw] {
                let inputs = [x];
                let ctx = EvalContext::new(&inputs, &built.program.const_pool);
                assert_eq!(
                    built.program.evaluate_with_ctx(&ctx).to_bits(),
                    expected.to_bits()
                );
            }
        }
    }
}
