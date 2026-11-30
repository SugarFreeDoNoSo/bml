//! Scheduler de waves: ejecuta sub-fragmentos en paralelo respetando
//! dependencias del DAG del transformer.
//!
//! # Modelo
//!
//! El transformer tiene etapas paralelas (Q, K, V, gate, up) y seriales
//! (attention, output, residual). El scheduler agrupa sub-fragmentos
//! sin dependencias entre sí en "waves" que se ejecutan en paralelo,
//! con barreras entre waves.
//!
//! Actualmente se distribuyen todos los fragmentos entre los workers, pero
//! el acceso al buffer compartido serializa su ejecución mediante un mutex.
//! Esta implementación garantiza cobertura de la wave y barreras; no acredita
//! aceleración paralela del cálculo.
//!
//! ```text
//! Wave 1 (paralela): Q, K, V, gate, up    → 4 threads
//! ─── barrera ───
//! Wave 2 (serial):   attention            → 1 thread
//! ─── barrera ───
//! Wave 3 (serial):   output + residual    → 1 thread
//! ```

use crate::buffer::ResultBuffer;
use crate::hot_loop::HotLoop;
use bml_compiler::distributed::SubFragment;
use bml_domain::EvalContext;
use std::sync::{Arc, Barrier, Mutex};
use std::thread;

mod requests;
pub use requests::{
    AdmissionError, BatchConfigError, RequestBatch, RequestBatchConfig, RequestBatcher,
    RequestSubmitter,
};

/// Scheduler de waves para sub-fragmentos con dependencias.
pub struct WaveScheduler {
    /// Sub-fragmentos a ejecutar.
    sub_fragments: Vec<SubFragment>,
    /// Mapa: sub_id → índice en sub_fragments.
    id_to_idx: std::collections::HashMap<u32, usize>,
}

impl WaveScheduler {
    /// Crea un scheduler a partir de una lista de sub-fragmentos.
    pub fn new(sub_fragments: Vec<SubFragment>) -> Self {
        let id_to_idx = sub_fragments
            .iter()
            .enumerate()
            .map(|(i, sf)| (sf.sub_id, i))
            .collect();
        Self {
            sub_fragments,
            id_to_idx,
        }
    }

    /// Calcula las waves de ejecución.
    ///
    /// Una wave es un conjunto de sub-fragmentos cuyas dependencias
    /// ya fueron completadas por waves anteriores.
    ///
    /// # Retorna
    ///
    /// `Vec<Vec<u32>>` donde cada Vec interno es una wave de sub_ids.
    pub fn compute_waves(&self) -> Vec<Vec<u32>> {
        let mut waves = Vec::new();
        let mut completed: std::collections::HashSet<u32> = std::collections::HashSet::new();
        let mut remaining: std::collections::HashSet<u32> =
            self.sub_fragments.iter().map(|sf| sf.sub_id).collect();

        while !remaining.is_empty() {
            // Sub-fragmentos cuyas dependencias ya están completadas
            let mut wave: Vec<u32> = remaining
                .iter()
                .filter(|&&sid| {
                    let idx = self.id_to_idx[&sid];
                    let sf = &self.sub_fragments[idx];
                    sf.depends_on.iter().all(|dep| completed.contains(dep))
                })
                .copied()
                .collect();

            wave.sort_unstable();
            if wave.is_empty() {
                // Deadlock: dependencias circulares
                panic!(
                    "Deadlock: dependencias circulares en sub-fragmentos: {:?}",
                    remaining
                );
            }

            for sid in &wave {
                completed.insert(*sid);
                remaining.remove(sid);
            }

            waves.push(wave);
        }

        waves
    }

    /// Ejecuta los sub-fragmentos respetando las waves.
    ///
    /// Cada wave se ejecuta en paralelo con `n_cores` threads.
    /// Barrera entre waves.
    pub fn execute(&self, n_cores: usize, ctx: &EvalContext, buf: &mut ResultBuffer) {
        let waves = self.compute_waves();

        for wave in &waves {
            if wave.len() <= 1 || n_cores <= 1 {
                // Ejecución serial
                for &sid in wave {
                    let sf = &self.sub_fragments[self.id_to_idx[&sid]];
                    let frag = bml_compiler::Fragment {
                        ops: sf.ops.clone(),
                    };
                    let mut hot = HotLoop::with_capacity(8192);
                    hot.execute_fragment_full(&frag, ctx, buf);
                }
            } else {
                // Ejecución paralela con barrera
                self.execute_wave_parallel(wave, n_cores, ctx, buf);
            }
        }
    }

    fn execute_wave_parallel(
        &self,
        wave: &[u32],
        n_cores: usize,
        ctx: &EvalContext,
        buf: &mut ResultBuffer,
    ) {
        let n_threads = wave.len().min(n_cores);
        let barrier = Arc::new(Barrier::new(n_threads));
        let buf_arc = Arc::new(Mutex::new(std::mem::replace(buf, ResultBuffer::new(0, 0))));

        let ctx_inputs = ctx.inputs.to_vec();
        let ctx_weights = ctx.weights.to_vec();

        let handles: Vec<_> = (0..n_threads)
            .map(|tid| {
                let fragments: Vec<_> = wave
                    .iter()
                    .skip(tid)
                    .step_by(n_threads)
                    .map(|sid| bml_compiler::Fragment {
                        ops: self.sub_fragments[self.id_to_idx[sid]].ops.clone(),
                    })
                    .collect();
                let barrier = Arc::clone(&barrier);
                let buf = Arc::clone(&buf_arc);
                let inputs = ctx_inputs.clone();
                let weights = ctx_weights.clone();

                thread::spawn(move || {
                    let ctx = EvalContext::new(&inputs, &weights);

                    // Barrera: todos listos
                    barrier.wait();

                    // Every fragment in the wave runs exactly once, including
                    // waves wider than the worker count. Buffer writes remain
                    // serialized until disjoint access can be established.
                    for frag in fragments {
                        let mut hot = HotLoop::with_capacity(8192);
                        let mut buf_guard = buf.lock().unwrap();
                        hot.execute_fragment_full(&frag, &ctx, &mut buf_guard);
                    }
                })
            })
            .collect();

        for h in handles {
            h.join().unwrap();
        }

        // Recuperar buf del Mutex
        let recovered = Arc::try_unwrap(buf_arc)
            .map_err(|_| "buf_arc aún compartido")
            .unwrap()
            .into_inner()
            .unwrap();
        *buf = recovered;
    }

    /// Número de waves.
    pub fn num_waves(&self) -> usize {
        self.compute_waves().len()
    }

    /// Número máximo de sub-fragmentos en una wave (paralelismo máximo).
    pub fn max_parallelism(&self) -> usize {
        self.compute_waves()
            .iter()
            .map(|w| w.len())
            .max()
            .unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bml_compiler::distributed::SubFragment;
    use bml_compiler::rpn::RpnOp;

    fn make_sub(sub_id: u32, depends_on: Vec<u32>) -> SubFragment {
        SubFragment {
            fragment_id: 0,
            sub_id,
            layer_start: 0,
            layer_end: 1,
            ops: vec![RpnOp::One],
            weight_refs: vec![],
            depends_on,
        }
    }

    #[test]
    fn wave_serial_chain() {
        // A → B → C (todo serial)
        let subs = vec![
            make_sub(0, vec![]),
            make_sub(1, vec![0]),
            make_sub(2, vec![1]),
        ];
        let sched = WaveScheduler::new(subs);
        let waves = sched.compute_waves();

        assert_eq!(waves.len(), 3);
        assert_eq!(waves[0], vec![0]);
        assert_eq!(waves[1], vec![1]);
        assert_eq!(waves[2], vec![2]);
    }

    #[test]
    fn wave_parallel() {
        // A, B independientes → C depende de ambos
        let subs = vec![
            make_sub(0, vec![]),
            make_sub(1, vec![]),
            make_sub(2, vec![0, 1]),
        ];
        let sched = WaveScheduler::new(subs);
        let waves = sched.compute_waves();

        assert_eq!(waves.len(), 2);
        assert!(waves[0].contains(&0));
        assert!(waves[0].contains(&1));
        assert_eq!(waves[1], vec![2]);
    }

    #[test]
    fn wave_all_parallel() {
        // A, B, C, D todos independientes
        let subs = vec![
            make_sub(0, vec![]),
            make_sub(1, vec![]),
            make_sub(2, vec![]),
            make_sub(3, vec![]),
        ];
        let sched = WaveScheduler::new(subs);
        let waves = sched.compute_waves();

        assert_eq!(waves.len(), 1);
        assert_eq!(waves[0].len(), 4);
        assert_eq!(sched.max_parallelism(), 4);
    }

    #[test]
    fn wave_diamond() {
        // A → B, A → C, B → D, C → D (diamond)
        let subs = vec![
            make_sub(0, vec![]),
            make_sub(1, vec![0]),
            make_sub(2, vec![0]),
            make_sub(3, vec![1, 2]),
        ];
        let sched = WaveScheduler::new(subs);
        let waves = sched.compute_waves();

        assert_eq!(waves.len(), 3);
        assert_eq!(waves[0], vec![0]);
        assert_eq!(waves[1].len(), 2); // B y C en paralelo
        assert_eq!(waves[2], vec![3]);
        assert_eq!(sched.max_parallelism(), 2);
    }

    #[test]
    fn wave_num_waves() {
        let subs = vec![
            make_sub(0, vec![]),
            make_sub(1, vec![0]),
            make_sub(2, vec![0]),
            make_sub(3, vec![1, 2]),
        ];
        let sched = WaveScheduler::new(subs);
        assert_eq!(sched.num_waves(), 3);
    }

    #[test]
    fn wide_wave_executes_every_fragment_before_dependents() {
        // Seven independent writes exceed two/three workers, including a tail.
        let mut subs = Vec::new();
        for id in 0..7 {
            let mut sub = make_sub(id, vec![]);
            sub.ops = vec![
                RpnOp::Var(id),
                RpnOp::Const(0),
                RpnOp::StoreResult { slot: id },
            ];
            subs.push(sub);
        }
        let mut dependent = make_sub(7, (0..7).collect());
        dependent.ops = (0..7)
            .flat_map(|id| {
                [
                    RpnOp::Const(0),
                    RpnOp::VarIndexed { base: id },
                    RpnOp::Const(0),
                    RpnOp::StoreResult { slot: id + 7 },
                ]
            })
            .collect();
        subs.push(dependent);
        let scheduler = WaveScheduler::new(subs);
        let inputs = [11., 22., 33., 44., 55., 66., 77.];
        let ctx = EvalContext::new(&inputs, &[0.]);
        for workers in [0, 1, 2, 3, 7, 12] {
            let mut buffer = ResultBuffer::new(14, 1);
            scheduler.execute(workers, &ctx, &mut buffer);
            assert_eq!(&buffer.data()[..7], &inputs, "workers={workers}");
            assert_eq!(&buffer.data()[7..], &inputs, "workers={workers}");
        }
    }
}

#[cfg(test)]
mod wave8_tests {
    use super::*;
    use bml_compiler::distributed::SubFragment;
    use bml_compiler::rpn::RpnOp;

    fn sub_with_ops(sub_id: u32, depends_on: Vec<u32>, ops: Vec<RpnOp>) -> SubFragment {
        SubFragment {
            fragment_id: 0,
            sub_id,
            layer_start: 0,
            layer_end: 1,
            ops,
            weight_refs: vec![],
            depends_on,
        }
    }

    #[test]
    fn compute_waves_sorts_non_contiguous_ids_and_parallel_execute_produces_exact_slots() {
        let empty = WaveScheduler::new(vec![]);
        assert!(empty.compute_waves().is_empty());
        assert_eq!(empty.num_waves(), 0);
        assert_eq!(empty.max_parallelism(), 0);

        let sub10 = sub_with_ops(
            10,
            vec![],
            vec![
                RpnOp::Var(0),
                RpnOp::Const(0),
                RpnOp::StoreResult { slot: 0 },
            ],
        );
        let sub20 = sub_with_ops(
            20,
            vec![],
            vec![
                RpnOp::Var(1),
                RpnOp::Const(0),
                RpnOp::StoreResult { slot: 1 },
            ],
        );
        let sub30 = sub_with_ops(
            30,
            vec![10, 20],
            vec![
                RpnOp::Const(0),
                RpnOp::VarIndexed { base: 0 },
                RpnOp::Const(0),
                RpnOp::VarIndexed { base: 1 },
                RpnOp::FAdd,
                RpnOp::Const(0),
                RpnOp::StoreResult { slot: 2 },
            ],
        );
        // Supply sub-fragments out of order to verify deterministic wave ordering.
        let sched = WaveScheduler::new(vec![sub30, sub20, sub10]);
        assert_eq!(sched.compute_waves(), vec![vec![10, 20], vec![30]]);
        assert_eq!(sched.num_waves(), 2);
        assert_eq!(sched.max_parallelism(), 2);

        let ctx = EvalContext::new(&[2.0, 4.0], &[0.0]);
        for cores in [1, 2] {
            let mut buf = ResultBuffer::new(3, 1);
            sched.execute(cores, &ctx, &mut buf);
            assert_eq!(buf.data(), &[2.0, 4.0, 6.0], "cores={cores}");
        }
    }
}
