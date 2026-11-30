//! Conservative dependencies for independently executable operation fragments.
//!
//! Metadata is descriptive: indexed loads use absolute buffer addresses and
//! may cross slot boundaries. Only bytecode and the actual buffer layout prove
//! independence. Unknown indices read every reachable slot. Stack-carrying or
//! malformed fragments retain the historical sequential execution path.

use crate::buffer::{PartitionedBuffer, ResultBuffer};
use bml_compiler::{op_fragments::OperationFragment, RpnOp};
use bml_domain::EvalContext;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IndexRange {
    Known(u32, u32),
    Unknown,
}
impl IndexRange {
    fn constant(value: f64) -> Self {
        if value.is_finite() && value >= 0.0 && value <= f64::from(u32::MAX) && value.fract() == 0.0
        {
            Self::Known(value as u32, value as u32)
        } else {
            Self::Unknown
        }
    }

    fn arithmetic(self, other: Self, multiply: bool) -> Self {
        if let (Self::Known(a, b), Self::Known(c, d)) = (self, other) {
            let lower = if multiply {
                a.checked_mul(c)
            } else {
                a.checked_add(c)
            };
            let upper = if multiply {
                b.checked_mul(d)
            } else {
                b.checked_add(d)
            };
            if let (Some(lower), Some(upper)) = (lower, upper) {
                return Self::Known(lower, upper);
            }
        }
        Self::Unknown
    }
}

pub(crate) struct Access {
    reads: Vec<bool>,
    writes: Vec<bool>,
    pub(crate) stack_capacity: usize,
}
impl Access {
    fn conflicts(&self, other: &Self) -> bool {
        (0..self.reads.len()).any(|i| {
            (self.writes[i] && (other.reads[i] || other.writes[i]))
                || (self.reads[i] && other.writes[i])
        })
    }

    fn read(&mut self, base: u32, offset: IndexRange, buffer: &ResultBuffer) {
        if buffer.len() == 0 || buffer.slot_size() == 0 {
            return;
        }
        let (low, high) = match offset {
            IndexRange::Known(low, high) => (low, high),
            // Match the legacy saturating f64 -> u32 conversion, including
            // NaN/negative values -> zero. Do not use context_index here.
            IndexRange::Unknown => (0, u32::MAX),
        };
        let Some(start) = base.checked_add(low).map(|n| n as usize) else {
            return;
        };
        let end = base.saturating_add(high) as usize;
        let end = end.min(buffer.len() - 1);
        if start <= end {
            for slot in start / buffer.slot_size()..=end / buffer.slot_size() {
                self.reads[slot] = true;
            }
        }
    }
}

struct Analyzer<'a> {
    context: &'a EvalContext<'a>,
    buffer: &'a ResultBuffer,
    access: Access,
    fuel: usize,
}
impl Analyzer<'_> {
    fn visit(&mut self, ops: &[RpnOp], stack: &mut Vec<IndexRange>, depth: usize) -> Option<()> {
        if depth > 32 {
            return None;
        }
        let mut pc = 0;
        while pc < ops.len() {
            self.fuel = self.fuel.checked_sub(1)?;
            match ops[pc] {
                RpnOp::Zero => stack.push(IndexRange::Known(0, 0)),
                RpnOp::One => stack.push(IndexRange::Known(1, 1)),
                RpnOp::Const(id) => stack.push(IndexRange::constant(self.context.get_const(id))),
                RpnOp::Var(id) => stack.push(IndexRange::constant(self.context.get_var(id))),
                RpnOp::ContextVarIndexed { .. } | RpnOp::ContextConstIndexed { .. } => {
                    stack.pop()?;
                    stack.push(IndexRange::Unknown);
                }
                RpnOp::VarIndexed { base } => {
                    self.access.read(base, stack.pop()?, self.buffer);
                    stack.push(IndexRange::Unknown);
                }
                RpnOp::StoreResult { slot } => {
                    stack.pop()?;
                    stack.pop()?;
                    if let Some(write) = self.access.writes.get_mut(slot as usize) {
                        *write = true;
                    }
                }
                RpnOp::Bml | RpnOp::FAdd | RpnOp::FMul | RpnOp::FMax => {
                    let right = stack.pop()?;
                    let left = stack.pop()?;
                    stack.push(match ops[pc] {
                        RpnOp::FAdd => left.arithmetic(right, false),
                        RpnOp::FMul => left.arithmetic(right, true),
                        _ => IndexRange::Unknown,
                    });
                }
                RpnOp::Dup => stack.push(*stack.last()?),
                RpnOp::Pick { depth } => {
                    let index = stack.len().checked_sub(depth as usize + 1)?;
                    stack.push(stack[index]);
                }
                RpnOp::Drop => {
                    stack.pop()?;
                }
                RpnOp::Swap => {
                    let len = stack.len();
                    let second = len.checked_sub(2)?;
                    stack.swap(second, len - 1);
                }
                RpnOp::Loop { count, body_len } => {
                    let end = (pc + 1).checked_add(body_len as usize)?;
                    let body = ops.get(pc + 1..end)?;
                    if count > 0 {
                        // Widen changing loop-carried values to Unknown. Each
                        // stack position widens at most once; the fixed point
                        // includes the entry and every possible iteration.
                        loop {
                            let mut next = stack.clone();
                            next.push(IndexRange::Known(0, count - 1));
                            self.access.stack_capacity = self.access.stack_capacity.max(next.len());
                            self.visit(body, &mut next, depth + 1)?;
                            if next.len() != stack.len() {
                                return None;
                            }
                            if count == 1 {
                                *stack = next;
                                break;
                            }
                            let mut changed = false;
                            for (old, new) in stack.iter_mut().zip(next) {
                                if *old != new && *old != IndexRange::Unknown {
                                    *old = IndexRange::Unknown;
                                    changed = true;
                                }
                            }
                            if !changed {
                                break;
                            }
                        }
                    }
                    pc = end;
                    continue;
                }
            }
            self.access.stack_capacity = self.access.stack_capacity.max(stack.len());
            pc += 1;
        }
        Some(())
    }
}

pub(crate) fn analyze(
    fragments: &[OperationFragment],
    context: &EvalContext<'_>,
    buffer: &ResultBuffer,
) -> Option<Vec<Access>> {
    fragments
        .iter()
        .map(|fragment| {
            let context = fragment.context(context);
            let mut analyzer = Analyzer {
                context: &context,
                buffer,
                access: Access {
                    reads: vec![false; buffer.n_slots()],
                    writes: vec![false; buffer.n_slots()],
                    stack_capacity: 0,
                },
                // Analysis is bounded independently of loop trip counts. Programs
                // exceeding this proof budget can still execute sequentially.
                fuel: fragment.fragment.ops.len().checked_mul(8)?.max(64),
            };
            let mut stack = Vec::new();
            analyzer.visit(&fragment.fragment.ops, &mut stack, 0)?;
            stack.is_empty().then_some(analyzer.access)
        })
        .collect()
}

/// Yield contiguous waves so RAW, WAR and WAW preserve program order.
/// Each candidate boundary is visited once, independently of wave sizes.
pub(crate) fn wave_ranges(
    accesses: &[Access],
    cores: usize,
) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
    let mut start = 0;
    (1..=accesses.len()).filter_map(move |end| {
        if end == accesses.len()
            || end - start == cores.max(1)
            || accesses[start..end]
                .iter()
                .any(|old| old.conflicts(&accesses[end]))
        {
            let range = start..end;
            start = end;
            Some(range)
        } else {
            None
        }
    })
}

/// Scoped workers borrow input slots and own disjoint output slices. They
/// neither clone tensor data nor hold a per-fragment mutex during arithmetic.
pub(crate) fn run_wave<F>(
    fragments: &[OperationFragment],
    accesses: &[Access],
    buffer: &mut ResultBuffer,
    execute: F,
) where
    F: Fn(usize, &OperationFragment, &mut PartitionedBuffer<'_>) + Sync,
{
    let mut owners = vec![None; buffer.n_slots()];
    for (worker, access) in accesses.iter().enumerate() {
        for (slot, &write) in access.writes.iter().enumerate() {
            if write {
                assert!(owners[slot].replace(worker).is_none());
            }
        }
    }
    std::thread::scope(|scope| {
        let execute = &execute;
        let handles: Vec<_> = buffer
            .partition(&owners, fragments.len())
            .into_iter()
            .zip(fragments)
            .enumerate()
            .map(|(worker, (mut view, fragment))| {
                scope.spawn(move || execute(worker, fragment, &mut view))
            })
            .collect();
        for handle in handles {
            handle.join().unwrap();
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::HotLoop;
    use bml_compiler::{op_fragments::FragmentMeta, Fragment};
    use std::sync::{Condvar, Mutex};
    use std::time::Duration;

    fn operation(base: u32, output: u32) -> OperationFragment {
        OperationFragment {
            const_pool: None,
            fragment: Fragment {
                ops: vec![
                    RpnOp::Zero,
                    RpnOp::VarIndexed { base },
                    RpnOp::One,
                    RpnOp::FAdd,
                    RpnOp::Zero,
                    RpnOp::StoreResult { slot: output },
                ],
            },
            meta: FragmentMeta {
                name: "test".into(),
                input_slot: 0,
                output_slot: 0,
                weight_base: 0,
                n_rows: 0,
                n_cols: 0,
            },
        }
    }

    #[test]
    fn independent_workers_overlap_and_write_the_original_storage() {
        let fragments = [operation(0, 1), operation(0, 2)];
        let context = EvalContext::new(&[], &[]);
        let mut buffer = ResultBuffer::new(3, 1);
        buffer.write(0, 0, 10.0);
        let address = buffer.data().as_ptr();
        let accesses = analyze(&fragments, &context, &buffer).unwrap();
        assert_eq!(
            wave_ranges(&accesses, 2).collect::<Vec<_>>(),
            [std::ops::Range { start: 0, end: 2 }]
        );
        let arrived = Mutex::new(0);
        let ready = Condvar::new();
        run_wave(
            &fragments,
            &accesses,
            &mut buffer,
            |worker, fragment, view| {
                let mut count = arrived.lock().unwrap();
                *count += 1;
                ready.notify_all();
                // A serial/mutex-held executor fails instead of hanging forever.
                let (count, _) = ready
                    .wait_timeout_while(count, Duration::from_secs(10), |count| *count != 2)
                    .unwrap();
                assert_eq!(*count, 2, "both workers must enter before either leaves");
                drop(count);
                let mut hot = HotLoop::with_capacity(accesses[worker].stack_capacity);
                hot.execute_fragment_store(&fragment.fragment, &context, view);
                assert_eq!(hot.stack_depth(), 0);
            },
        );
        assert_eq!(buffer.data(), &[10.0, 11.0, 11.0]);
        assert_eq!(buffer.data().as_ptr(), address);
    }

    #[test]
    fn all_three_conflict_directions_end_the_wave() {
        let context = EvalContext::new(&[], &[]);
        let buffer = ResultBuffer::new(4, 1);
        for fragments in [
            [operation(0, 1), operation(1, 2)], // RAW
            [operation(1, 2), operation(0, 1)], // WAR
            [operation(0, 1), operation(2, 1)], // WAW
        ] {
            let accesses = analyze(&fragments, &context, &buffer).unwrap();
            assert_eq!(wave_ranges(&accesses, 2).collect::<Vec<_>>(), [0..1, 1..2]);
        }
    }

    #[test]
    fn dependency_analysis_uses_each_operations_actual_constant_context() {
        let context = EvalContext::new(&[], &[0.0]);
        let buffer = ResultBuffer::new(4, 2);
        let first = operation(0, 2);
        let mut next = operation(0, 3);
        next.fragment.ops[0] = RpnOp::Const(0);
        next.const_pool = Some(vec![4.0]); // Actual read is slot 2, not slot 0.
        let accesses = analyze(&[first, next], &context, &buffer).unwrap();
        assert_eq!(wave_ranges(&accesses, 2).collect::<Vec<_>>(), [0..1, 1..2]);
    }

    #[test]
    fn wave_ranges_preserve_greedy_boundaries_and_core_limits() {
        let context = EvalContext::new(&[], &[]);
        let buffer = ResultBuffer::new(6, 1);
        assert!(wave_ranges(&[], 2).next().is_none());

        let independent: Vec<_> = (1..=5).map(|slot| operation(0, slot)).collect();
        let accesses = analyze(&independent, &context, &buffer).unwrap();
        assert_eq!(
            wave_ranges(&accesses, 2).collect::<Vec<_>>(),
            [0..2, 2..4, 4..5]
        );
        assert_eq!(
            wave_ranges(&accesses, usize::MAX).collect::<Vec<_>>(),
            [std::ops::Range { start: 0, end: 5 }]
        );

        // The third operation reads the first one's output. The fourth can
        // share its wave, so ending every wave at the core cap is incorrect.
        let fragments = [
            operation(0, 1),
            operation(0, 2),
            operation(1, 3),
            operation(0, 4),
        ];
        let accesses = analyze(&fragments, &context, &buffer).unwrap();
        for cores in [2, 3, usize::MAX] {
            assert_eq!(
                wave_ranges(&accesses, cores).collect::<Vec<_>>(),
                [0..2, 2..4],
                "cores={cores}"
            );
        }
        for cores in [0, 1] {
            assert_eq!(
                wave_ranges(&accesses, cores).collect::<Vec<_>>(),
                [0..1, 1..2, 2..3, 3..4],
                "cores={cores}"
            );
        }
    }

    fn computed_index_operation(arithmetic: RpnOp, constants: [f64; 2]) -> OperationFragment {
        let mut fragment = operation(0, 4);
        fragment.const_pool = Some(constants.to_vec());
        fragment.fragment.ops = vec![
            RpnOp::Const(0),
            RpnOp::Const(1),
            arithmetic,
            RpnOp::VarIndexed { base: 0 },
            RpnOp::Zero,
            RpnOp::StoreResult { slot: 4 },
        ];
        fragment
    }

    #[test]
    fn computed_integer_indices_preserve_independence_and_actual_conflicts() {
        let context = EvalContext::new(&[], &[]);
        // Literal addresses 2 + 3 = 5 and 2 * 3 = 6 straddle a slot boundary.
        // Metadata deliberately stays unrelated to the actual indexed reads.
        for (arithmetic, read_slot, value) in [(RpnOp::FAdd, 2, 17.0), (RpnOp::FMul, 3, 23.0)] {
            let mut buffer = ResultBuffer::from_vec(
                6,
                2,
                vec![
                    11.0, -1.0, -1.0, -1.0, -1.0, 17.0, 23.0, -1.0, -1.0, -1.0, -1.0, -1.0,
                ],
            )
            .unwrap();
            let mut fragments = [
                computed_index_operation(arithmetic, [2.0, 3.0]),
                operation(0, 5),
            ];
            let accesses = analyze(&fragments, &context, &buffer).unwrap();
            let mut reads = vec![false; 6];
            reads[read_slot] = true;
            assert_eq!(accesses[0].reads, reads, "arithmetic={arithmetic:?}");
            assert_eq!(
                accesses[0].writes,
                [false, false, false, false, true, false]
            );
            assert_eq!(
                wave_ranges(&accesses, 2).collect::<Vec<_>>(),
                [std::ops::Range { start: 0, end: 2 }]
            );
            run_wave(
                &fragments,
                &accesses,
                &mut buffer,
                |worker, fragment, view| {
                    let bound = fragment.context(&context);
                    let mut hot = HotLoop::with_capacity(accesses[worker].stack_capacity);
                    hot.execute_fragment_store(&fragment.fragment, &bound, view);
                    assert_eq!(hot.stack_depth(), 0);
                },
            );
            assert_eq!(
                buffer.data(),
                &[11.0, -1.0, -1.0, -1.0, -1.0, 17.0, 23.0, -1.0, value, -1.0, 12.0, -1.0]
            );

            // A later write to the actual input slot must still end the wave.
            fragments[1] = operation(0, read_slot as u32);
            let accesses = analyze(&fragments, &context, &buffer).unwrap();
            assert_eq!(wave_ranges(&accesses, 2).collect::<Vec<_>>(), [0..1, 1..2]);
        }
    }

    #[test]
    fn overflowing_and_fractional_index_arithmetic_keeps_conservative_dependencies() {
        let context = EvalContext::new(&[], &[]);
        let buffer = ResultBuffer::new(6, 2);
        for (arithmetic, constants) in [
            (RpnOp::FAdd, [f64::from(u32::MAX), 1.0]),
            (RpnOp::FMul, [65536.0, 65536.0]),
            (RpnOp::FAdd, [0.5, 1.0]),
            (RpnOp::FMul, [0.5, 3.0]),
        ] {
            let fragments = [
                computed_index_operation(arithmetic, constants),
                operation(0, 5),
            ];
            let accesses = analyze(&fragments, &context, &buffer).unwrap();
            assert_eq!(
                accesses[0].reads, [true; 6],
                "arithmetic={arithmetic:?}, constants={constants:?}"
            );
            assert_eq!(wave_ranges(&accesses, 2).collect::<Vec<_>>(), [0..1, 1..2]);
        }
    }

    #[test]
    fn supported_loop_bodies_preserve_independent_waves_and_literal_outputs() {
        let context = EvalContext::new(&[], &[]);
        for count in [0, 3] {
            let fragments = [1, 2].map(|output| {
                let mut fragment = operation(0, output);
                fragment.fragment.ops = vec![
                    RpnOp::One,
                    RpnOp::Drop,
                    // The five-instruction body follows this header at pc=2.
                    RpnOp::Loop { count, body_len: 5 },
                    RpnOp::Drop,
                    RpnOp::Zero,
                    RpnOp::VarIndexed { base: 0 },
                    RpnOp::Zero,
                    RpnOp::StoreResult { slot: output },
                    RpnOp::One,
                    RpnOp::Drop,
                ];
                fragment
            });
            let mut buffer = ResultBuffer::from_vec(3, 1, vec![13.0, -1.0, -2.0]).unwrap();
            let accesses = analyze(&fragments, &context, &buffer)
                .expect("independent, balanced, one-level loop bodies are analyzable");
            for (worker, access) in accesses.iter().enumerate() {
                assert_eq!(access.reads, [count != 0, false, false]);
                let mut writes = [false; 3];
                writes[worker + 1] = count != 0;
                assert_eq!(access.writes, writes);
            }
            assert_eq!(
                wave_ranges(&accesses, 2).collect::<Vec<_>>(),
                [std::ops::Range { start: 0, end: 2 }]
            );
            run_wave(
                &fragments,
                &accesses,
                &mut buffer,
                |worker, fragment, view| {
                    let mut hot = HotLoop::with_capacity(accesses[worker].stack_capacity);
                    hot.execute_fragment_store(&fragment.fragment, &context, view);
                    assert_eq!(hot.stack_depth(), 0);
                },
            );
            assert_eq!(
                buffer.data(),
                if count == 0 {
                    &[13.0, -1.0, -2.0]
                } else {
                    &[13.0, 13.0, 13.0]
                },
                "count={count}"
            );
        }
    }

    #[test]
    fn malformed_and_stack_carrying_programs_are_not_partitioned() {
        let context = EvalContext::new(&[], &[]);
        let buffer = ResultBuffer::new(4, 1);
        for ops in [
            vec![RpnOp::One],
            vec![RpnOp::Dup],
            vec![
                RpnOp::Loop {
                    count: 2,
                    body_len: 1,
                },
                RpnOp::One,
            ],
            vec![RpnOp::Loop {
                count: 0,
                body_len: 50,
            }],
        ] {
            let mut fragment = operation(0, 1);
            fragment.fragment.ops = ops;
            assert!(analyze(&[fragment], &context, &buffer).is_none());
        }
    }

    #[test]
    fn index_range_read_pick_and_nesting_depth_enforce_exact_boundaries() {
        assert_eq!(IndexRange::constant(0.0), IndexRange::Known(0, 0));
        assert_eq!(IndexRange::constant(-0.0), IndexRange::Known(0, 0));
        assert_eq!(
            IndexRange::constant(f64::from(u32::MAX)),
            IndexRange::Known(u32::MAX, u32::MAX)
        );
        assert_eq!(
            IndexRange::constant(f64::from(u32::MAX) + 1.0),
            IndexRange::Unknown
        );
        assert_eq!(IndexRange::constant(-1.0), IndexRange::Unknown);
        assert_eq!(IndexRange::constant(1.5), IndexRange::Unknown);
        assert_eq!(IndexRange::constant(f64::NAN), IndexRange::Unknown);
        assert_eq!(IndexRange::constant(f64::INFINITY), IndexRange::Unknown);

        assert_eq!(
            IndexRange::Known(1, 2).arithmetic(IndexRange::Known(3, 4), false),
            IndexRange::Known(4, 6)
        );
        assert_eq!(
            IndexRange::Known(1, 2).arithmetic(IndexRange::Known(3, 4), true),
            IndexRange::Known(3, 8)
        );

        // Multi-slot range read: slot_size = 4, addresses [2..=9] span slots 0, 1, 2 (not 3).
        let buffer = ResultBuffer::new(4, 4);
        let mut access = Access {
            reads: vec![false; 4],
            writes: vec![false; 4],
            stack_capacity: 0,
        };
        access.read(2, IndexRange::Known(0, 7), &buffer);
        assert_eq!(access.reads, [true, true, true, false]);

        // Pick { depth: 1 } must read the deeper constant (2.0 -> slot 1), not top (4.0 -> slot 2).
        let context = EvalContext::new(&[], &[]);
        let slot_buf = ResultBuffer::new(4, 2);
        let mut pick_frag = operation(0, 3);
        pick_frag.const_pool = Some(vec![2.0, 4.0]);
        pick_frag.fragment.ops = vec![
            RpnOp::Const(0),
            RpnOp::Const(1),
            RpnOp::Pick { depth: 1 },
            RpnOp::VarIndexed { base: 0 },
            RpnOp::Zero,
            RpnOp::StoreResult { slot: 3 },
            RpnOp::Drop,
            RpnOp::Drop,
        ];
        let picked = analyze(&[pick_frag], &context, &slot_buf).unwrap();
        assert_eq!(picked[0].reads, [false, true, false, false]);

        let mut bad_pick = operation(0, 3);
        bad_pick.fragment.ops = vec![
            RpnOp::One,
            RpnOp::Pick { depth: 1 },
            RpnOp::Drop,
            RpnOp::Drop,
        ];
        assert!(analyze(&[bad_pick], &context, &slot_buf).is_none());

        // Exact loop nesting depth 32 must be accepted; depth 33 must return None.
        let nested_loops = |levels: usize| {
            let mut body = vec![RpnOp::Drop];
            for _ in 1..levels {
                let mut outer = vec![RpnOp::Loop {
                    count: 1,
                    body_len: body.len() as u32,
                }];
                outer.extend(body);
                outer.push(RpnOp::Drop);
                body = outer;
            }
            let mut ops = vec![RpnOp::Loop {
                count: 1,
                body_len: body.len() as u32,
            }];
            ops.extend(body);
            let mut frag = operation(0, 1);
            frag.fragment.ops = ops;
            frag
        };
        assert!(analyze(&[nested_loops(32)], &context, &slot_buf).is_some());
        assert!(analyze(&[nested_loops(33)], &context, &slot_buf).is_none());
    }
}
