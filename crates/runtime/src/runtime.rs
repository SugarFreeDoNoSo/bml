//! Runtime BML: encapsula el hot loop con inicialización única de buffers.
//!
//! El `Runtime` se crea una sola vez al arrancar. Pre-asigna todos los
//! buffers necesarios (pila del hot loop y buffer circular histórico).
//! Durante la ejecución, no se hacen allocs.
//!
//! # Almacenamiento de resultados
//!
//! `execute` conserva el buffer circular histórico, que sobrescribe al rotar.
//! Para resultados sin sobrescritura, `execute_append_only` publica en un
//! `AppendOnlyResults` compartido y devuelve error cuando se llena.

use crate::buffer::ResultBuffer;
use crate::hot_loop::HotLoop;
use bml_compiler::op_fragments::OperationFragment;
use bml_compiler::{BmlGraph, Fragment, RpnProgram};

/// Runtime BML con buffers pre-asignados.
///
/// # Inicialización única
///
/// Todos los buffers se asignan en el constructor. Durante la
/// ejecución (`execute`), no se hacen allocs.
///
/// # Append-only
///
/// Los resultados se escriben a un buffer circular pre-asignado.
/// Cada evaluación escribe a la siguiente posición, nunca sobrescribe
/// hasta que el buffer se llena y rota.
pub struct Runtime {
    /// Hot loop con pila pre-asignada.
    hot_loop: HotLoop,
    /// Buffer de resultados append-only (pre-asignado).
    results: Vec<f64>,
    /// Índice actual en el buffer de resultados.
    result_idx: usize,
}

impl Runtime {
    /// Crea un `Runtime` con la capacidad dada.
    ///
    /// - `stack_capacity`: capacidad de la pila del hot loop.
    /// - `result_capacity`: número de resultados a almacenar (append-only).
    pub fn new(stack_capacity: usize, result_capacity: usize) -> Self {
        Self {
            hot_loop: HotLoop::with_capacity(stack_capacity),
            results: vec![f64::NAN; result_capacity],
            result_idx: 0,
        }
    }

    /// Ejecuta un programa RPN y almacena el resultado (append-only).
    ///
    /// # Cero allocs
    ///
    /// No hace allocs. El resultado se escribe al buffer pre-asignado.
    pub fn execute(&mut self, program: &RpnProgram) -> f64 {
        let result = self.hot_loop.execute(program);
        self.write_result(result);
        result
    }

    /// Execute into shared immutable result storage rather than the legacy ring.
    /// Each runtime retains its own evaluation stack. Output slots are never
    /// reused; full capacity returns the computed value without changing slots.
    pub fn execute_append_only(
        &mut self,
        program: &RpnProgram,
        output: &crate::append_only::AppendOnlyResults,
    ) -> Result<usize, f64> {
        output.append(self.hot_loop.execute(program))
    }

    /// Ejecuta un `BmlGraph` (fragmentos) y almacena el resultado.
    pub fn execute_graph(&mut self, graph: &BmlGraph) -> f64 {
        let ctx = bml_domain::EvalContext::new(&[], &graph.const_pool);
        let result = self
            .hot_loop
            .execute_fragments_with_ctx(&graph.fragments, &ctx);
        self.write_result(result);
        result
    }

    /// Ejecuta un `BmlGraph` con contexto de inputs y pesos.
    pub fn execute_graph_with_ctx(
        &mut self,
        graph: &BmlGraph,
        ctx: &bml_domain::EvalContext,
    ) -> f64 {
        let result = self
            .hot_loop
            .execute_fragments_with_ctx(&graph.fragments, ctx);
        self.write_result(result);
        result
    }

    /// Ejecuta un fragmento individual sobre la pila actual.
    pub fn execute_fragment(&mut self, fragment: &Fragment) {
        self.hot_loop.execute_fragment(fragment);
    }

    /// Escribe un resultado al buffer append-only.
    ///
    /// Si el buffer se llena, rota al inicio (siempre pre-asignado).
    fn write_result(&mut self, value: f64) {
        if self.results.is_empty() {
            return;
        }
        self.results[self.result_idx] = value;
        self.result_idx = (self.result_idx + 1) % self.results.len();
    }

    /// Retorna los resultados almacenados (append-only).
    pub fn results(&self) -> &[f64] {
        &self.results
    }

    /// Número de resultados almacenados.
    pub fn result_count(&self) -> usize {
        self.results.len()
    }

    /// Profundidad actual de la pila del hot loop.
    pub fn stack_depth(&self) -> usize {
        self.hot_loop.stack_depth()
    }

    /// Capacidad de la pila del hot loop.
    pub fn stack_capacity(&self) -> usize {
        self.hot_loop.stack_capacity()
    }

    /// Ejecuta subfragmentos secuencialmente sobre la misma pila del intérprete.
    ///
    /// Los opcodes se leen como datos mediante slices prestados. Su tamaño
    /// no mide el código máquina del dispatcher ni acredita residencia en L1i.
    /// El contexto y el buffer de resultados también se prestan.
    ///
    /// # Cero allocs
    ///
    /// La pila se reutiliza entre subfragmentos. Con capacidad de pila
    /// suficiente, no se hacen asignaciones durante la ejecución.
    pub fn execute_sub_fragments(
        &mut self,
        sub_fragments: &[bml_compiler::distributed::SubFragment],
        ctx: &bml_domain::EvalContext,
        buf: &mut ResultBuffer,
    ) -> f64 {
        self.hot_loop.stack_clear();
        for sf in sub_fragments {
            self.hot_loop.execute_ops_full(&sf.ops, ctx, buf);
        }
        self.hot_loop.stack_pop().unwrap_or(f64::NAN)
    }

    /// Ejecuta una lista de `OperationFragment` secuencialmente.
    ///
    /// Cada fragmento lee del `ResultBuffer` y escribe a él.
    /// Los fragmentos se ejecutan en orden, pasando resultados via slots.
    ///
    /// # Cambio de fragmento
    ///
    /// Cuando hay más fragmentos que cores, un core ejecuta varios
    /// fragmentos secuencialmente. El mismo dispatcher recibe otro slice
    /// de bytecode; ese cambio de datos no implica cargar nuevo código en L1i.
    pub fn execute_fragments_sequential(
        &mut self,
        fragments: &[OperationFragment],
        ctx: &bml_domain::EvalContext,
        buf: &mut ResultBuffer,
    ) {
        for frag in fragments {
            let context = frag.context(ctx);
            self.hot_loop
                .execute_fragment_full(&frag.fragment, &context, buf);
        }
    }

    /// Execute independent fragments concurrently and preserve all buffer
    /// dependencies in list order. Indexed reads are analyzed against the real
    /// slot layout; descriptive metadata is not trusted for synchronization.
    ///
    /// The caller's mutex excludes other buffer users for the whole execution.
    /// Workers borrow disjoint output slices and shared inputs without copying
    /// tensors or holding the mutex individually. Planning and thread setup
    /// allocate; sequential execution allocates nothing when the interpreter
    /// stack has sufficient preallocated capacity.
    pub fn execute_fragments_parallel(
        &mut self,
        fragments: &[OperationFragment],
        inputs: &[f64],
        weights: &[f64],
        buf: &std::sync::Arc<std::sync::Mutex<ResultBuffer>>,
        n_cores: usize,
    ) {
        let context = bml_domain::EvalContext::new(inputs, weights);
        let mut buffer = buf.lock().unwrap();
        self.execute_with_cores(fragments, &context, &mut buffer, n_cores);
    }

    /// Execute with at most `n_cores` workers, joining each independent wave
    /// before its dependents. Zero/one core, shared interpreter stack, or
    /// bytecode whose independence cannot be proved uses sequential execution.
    pub fn execute_with_cores(
        &mut self,
        fragments: &[OperationFragment],
        ctx: &bml_domain::EvalContext,
        buf: &mut ResultBuffer,
        n_cores: usize,
    ) {
        if n_cores <= 1 || fragments.len() <= 1 || self.hot_loop.stack_depth() != 0 {
            self.execute_fragments_sequential(fragments, ctx, buf);
            return;
        }
        let Some(accesses) = crate::operation_schedule::analyze(fragments, ctx, buf) else {
            self.execute_fragments_sequential(fragments, ctx, buf);
            return;
        };
        for range in crate::operation_schedule::wave_ranges(&accesses, n_cores) {
            let fragments = &fragments[range.clone()];
            if fragments.len() == 1 {
                let context = fragments[0].context(ctx);
                self.hot_loop
                    .execute_fragment_full(&fragments[0].fragment, &context, buf);
            } else {
                let accesses = &accesses[range];
                crate::operation_schedule::run_wave(
                    fragments,
                    accesses,
                    buf,
                    |worker, fragment, view| {
                        let mut hot = HotLoop::with_capacity(accesses[worker].stack_capacity);
                        let context = fragment.context(ctx);
                        hot.execute_fragment_store(&fragment.fragment, &context, view);
                    },
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bml_compiler::{fragment_program, linearize, HashConsRegistry, DEFAULT_L1_THRESHOLD};
    use bml_domain::BMLTransformer;

    fn build_program() -> RpnProgram {
        let mut t = BMLTransformer::new();
        let two = t.two();
        let two2 = t.two();
        let three = t.bml(two, two2);
        let root = t.exp2(three);
        let soa = t.into_soa();
        linearize(&soa, root)
    }

    #[test]
    fn execute_returns_correct_result() {
        let program = build_program();
        let mut runtime = Runtime::new(256, 16);
        let result = runtime.execute(&program);
        assert!((result - 8.0).abs() < 1e-9);
    }

    #[test]
    fn results_are_append_only() {
        let program = build_program();
        let mut runtime = Runtime::new(256, 4);
        for _ in 0..6 {
            runtime.execute(&program);
        }
        // El buffer rota pero todos los valores deben ser 8.0
        for &r in runtime.results() {
            assert!(
                (r - 8.0).abs() < 1e-9,
                "resultado append-only incorrecto: {r}"
            );
        }
    }

    #[test]
    fn zero_allocs_during_execution() {
        let program = build_program();
        let mut runtime = Runtime::new(256, 16);
        let stack_cap = runtime.stack_capacity();
        let result_cap = runtime.result_count();
        for _ in 0..1000 {
            runtime.execute(&program);
        }
        assert_eq!(runtime.stack_capacity(), stack_cap);
        assert_eq!(runtime.result_count(), result_cap);
    }

    #[test]
    fn execute_graph_works() {
        let program = build_program();
        let graph = fragment_program(&program, DEFAULT_L1_THRESHOLD);
        let mut runtime = Runtime::new(256, 16);
        let result = runtime.execute_graph(&graph);
        assert!((result - 8.0).abs() < 1e-9);
    }

    #[test]
    fn execute_large_program() {
        let mut reg = HashConsRegistry::new();
        let one = reg.one();
        let two = reg.bml(one, one);
        let mut node = two;
        for _ in 0..500 {
            node = reg.bml(node, two);
        }
        let soa = reg.into_soa();
        let program = linearize(&soa, node);
        let mut runtime = Runtime::new(4096, 16);
        let _ = runtime.execute(&program);
    }

    // =====================================================================
    // Tests de ejecucion secuencial y paralela con OperationFragment
    // =====================================================================

    fn rms_chain(count: usize) -> (Vec<OperationFragment>, ResultBuffer, Vec<f64>) {
        use bml_compiler::op_fragments::compile_rmsnorm_fragment;
        let mut buffer = ResultBuffer::new(count + 2, 4);
        let mut expected = vec![3.0, -4.0, 0.0, 1.0];
        let weights = [1.5, 0.5, -0.25, 2.0];
        buffer.slot_mut(0).copy_from_slice(&expected);
        buffer.slot_mut(count + 1).copy_from_slice(&weights);
        let fragments = (0..count)
            .map(|i| {
                let rms = (expected.iter().map(|x| x * x).sum::<f64>() / 4.0 + 1e-5).sqrt();
                for (value, weight) in expected.iter_mut().zip(weights) {
                    *value = *value * weight / rms;
                }
                compile_rmsnorm_fragment(
                    "norm",
                    (i * 4) as u32,
                    (i + 1) as u32,
                    ((count + 1) * 4) as u32,
                    4,
                )
            })
            .collect();
        (fragments, buffer, expected)
    }

    fn assert_normalization(buffer: &ResultBuffer, slot: usize, expected: &[f64]) {
        for (&actual, &expected) in buffer.slot(slot).iter().zip(expected) {
            assert!(
                actual.is_finite() && (actual - expected).abs() < 2e-7,
                "actual={actual}, expected={expected}"
            );
        }
    }

    #[test]
    fn execute_fragments_sequential_basic() {
        let (fragments, mut buffer, expected) = rms_chain(1);
        let mut runtime = Runtime::new(2048, 16);
        let context = bml_domain::EvalContext::new(&[], &[]);
        runtime.execute_fragments_sequential(&fragments, &context, &mut buffer);
        assert_normalization(&buffer, 1, &expected);
        assert_eq!(runtime.stack_depth(), 0);
    }

    #[test]
    fn execute_with_cores_sequential() {
        let (fragments, mut buffer, expected) = rms_chain(3);
        let mut runtime = Runtime::new(2048, 16);
        let context = bml_domain::EvalContext::new(&[], &[]);
        runtime.execute_with_cores(&fragments, &context, &mut buffer, 1);
        assert_normalization(&buffer, 3, &expected);
    }

    #[test]
    fn execute_with_cores_parallel() {
        let (fragments, mut buffer, expected) = rms_chain(4);
        let mut runtime = Runtime::new(2048, 16);
        let context = bml_domain::EvalContext::new(&[], &[]);
        runtime.execute_with_cores(&fragments, &context, &mut buffer, 4);
        assert_normalization(&buffer, 4, &expected);
    }

    #[test]
    fn execute_with_cores_more_fragments_than_cores() {
        let (fragments, mut buffer, expected) = rms_chain(8);
        let mut runtime = Runtime::new(2048, 16);
        let context = bml_domain::EvalContext::new(&[], &[]);
        runtime.execute_with_cores(&fragments, &context, &mut buffer, 2);
        assert_normalization(&buffer, 8, &expected);
    }
}

#[cfg(test)]
mod wave9_tests {
    use super::*;
    use crate::append_only::AppendOnlyResults;
    use bml_compiler::distributed::SubFragment;
    use bml_compiler::{RpnOp, RpnProgram};

    #[test]
    fn execute_append_only_publishes_distinct_indices_and_reports_full_storage() {
        let mut rt = Runtime::new(1024, 16);
        let output = AppendOnlyResults::new(2).unwrap();

        let mut two = RpnProgram::new();
        two.ops = vec![RpnOp::One, RpnOp::One, RpnOp::Bml];
        let mut three = RpnProgram::new();
        three.ops = vec![
            RpnOp::One,
            RpnOp::One,
            RpnOp::Bml,
            RpnOp::One,
            RpnOp::One,
            RpnOp::Bml,
            RpnOp::Bml,
        ];

        assert_eq!(rt.execute_append_only(&two, &output), Ok(0));
        assert_eq!(rt.execute_append_only(&three, &output), Ok(1));
        assert_eq!(output.get(0), Some(2.0));
        assert_eq!(output.get(1), Some(3.0));
        assert_eq!(rt.execute_append_only(&two, &output), Err(2.0));
    }

    #[test]
    fn execute_sub_fragments_clears_stale_stack_and_returns_top_value() {
        let mut rt = Runtime::new(1024, 16);
        let ctx = bml_domain::EvalContext::new(&[], &[]);
        let mut buf = ResultBuffer::new(1, 1);

        let leave_two_items = SubFragment {
            fragment_id: 0,
            sub_id: 0,
            layer_start: 0,
            layer_end: 1,
            ops: vec![RpnOp::One, RpnOp::One, RpnOp::Bml, RpnOp::One],
            weight_refs: vec![],
            depends_on: vec![],
        };
        assert_eq!(
            rt.execute_sub_fragments(&[leave_two_items], &ctx, &mut buf),
            1.0
        );
        // The previous call left 2.0 on the stack; clearing the stack makes an empty run yield NaN.
        assert!(rt.execute_sub_fragments(&[], &ctx, &mut buf).is_nan());

        let compute_two = SubFragment {
            fragment_id: 0,
            sub_id: 1,
            layer_start: 0,
            layer_end: 1,
            ops: vec![RpnOp::One, RpnOp::One, RpnOp::Bml],
            weight_refs: vec![],
            depends_on: vec![],
        };
        assert_eq!(
            rt.execute_sub_fragments(&[compute_two], &ctx, &mut buf),
            2.0
        );
    }
}
