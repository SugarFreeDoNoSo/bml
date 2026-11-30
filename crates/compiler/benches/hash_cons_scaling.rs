//! Criterion benchmark for sublinear Hash Consing scaling (OpenSpec 2.8).
//!
//! Compares direct unshared evaluation, unshared RPN, and Hash-Consed RPN over
//! two dynamic pure-BML structural repetition families with zero constant folding.

#[path = "support/hash_cons_family.rs"]
mod family;

use bml_domain::EvalContext;
use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use family::{
    binary_logical_bml_ops, binary_oracle, build_binary_program, build_square_program,
    eval_binary_direct_unshared, eval_square_direct_unshared, square_logical_bml_ops,
    square_oracle,
};

fn bench_square_family(c: &mut Criterion) {
    let mut group = c.benchmark_group("hash_cons_square_repeated_chain");
    for s in [4usize, 8, 16, 32, 64, 128] {
        let n = square_logical_bml_ops(s);
        let cons = build_square_program(s, true);
        let raw = build_square_program(s, false);
        for x in [1.0f64, 2.0] {
            let expected = square_oracle(s, x);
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
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::new("direct_unshared", n), &s, |b, &s| {
            b.iter(|| black_box(eval_square_direct_unshared(black_box(s), black_box(1.0))))
        });
        for (name, built) in [("rpn_unshared", &raw), ("rpn_hash_cons", &cons)] {
            group.bench_with_input(BenchmarkId::new(name, n), built, |b, built| {
                b.iter(|| {
                    let inputs = [black_box(1.0f64)];
                    let ctx = EvalContext::new(&inputs, black_box(&built.program.const_pool));
                    black_box(black_box(&built.program).evaluate_with_ctx(&ctx))
                })
            });
        }
    }
    group.finish();
}

fn bench_binary_family(c: &mut Criterion) {
    let mut group = c.benchmark_group("hash_cons_binary_repeated_tree");
    for d in [2usize, 4, 6, 8, 10, 12] {
        let n = binary_logical_bml_ops(d);
        let cons = build_binary_program(d, true);
        let raw = build_binary_program(d, false);
        for x in [1.0f64, 2.0] {
            let expected = binary_oracle(d, x);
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
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::new("direct_unshared", n), &d, |b, &d| {
            b.iter(|| black_box(eval_binary_direct_unshared(black_box(d), black_box(1.0))))
        });
        for (name, built) in [("rpn_unshared", &raw), ("rpn_hash_cons", &cons)] {
            group.bench_with_input(BenchmarkId::new(name, n), built, |b, built| {
                b.iter(|| {
                    let inputs = [black_box(1.0f64)];
                    let ctx = EvalContext::new(&inputs, black_box(&built.program.const_pool));
                    black_box(black_box(&built.program).evaluate_with_ctx(&ctx))
                })
            });
        }
    }
    group.finish();
}

criterion_group!(benches, bench_square_family, bench_binary_family);
criterion_main!(benches);
