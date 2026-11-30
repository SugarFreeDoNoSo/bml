//! Opt-in, local generation diagnosis with preloaded projection workers.
//! The original hybrid uses bounded BML matrix projections. Explicit native
//! controls instead use the CLI's ordered F64 projection contract. RMSNorm,
//! RoPE, attention and SwiGLU retain the native model path in both profiles.
//! The instrumented test worker is not the production bml-worker daemon.

#[allow(dead_code)]
#[path = "support/fragment_model_admission.rs"]
mod admission;
#[allow(dead_code)]
#[path = "support/fragment_block_worker.rs"]
mod block_worker;
#[allow(dead_code)]
#[path = "support/fragment_block_initialization.rs"]
mod blocks;
#[allow(dead_code)]
#[path = "support/fragment_native_projection.rs"]
mod native;
#[allow(dead_code)]
#[path = "support/fragment_native_fixture.rs"]
mod native_fixture;
#[allow(dead_code)]
#[path = "support/fragment_parameterized_plan.rs"]
mod parameterized;
#[allow(dead_code)]
#[path = "support/fragment_compute_probe.rs"]
mod probe;
#[allow(dead_code)]
#[path = "support/fragment_bounded_scheduler.rs"]
mod scheduler;
#[allow(dead_code)]
#[path = "../../runtime/tests/support/symbolic_fixture.rs"]
mod symbolic_fixture;

use admission::{Prepared, Request};
use bml_compiler::{gguf_compiler::InferenceCompiler, HashConsedKV};
use probe::{Engine, Exchange, Measurement, Remote};
use serde::Serialize;
use std::sync::{Barrier, Mutex};

const REPEATS: usize = 6;

#[test]
#[ignore = "helper for the exact opt-in generation diagnostic"]
fn fragment_compute_child() {
    probe::child_main();
}

#[test]
#[ignore = "helper for the exact authenticated block-loading diagnostic"]
fn fragment_block_child() {
    block_worker::child_main().expect("bounded block worker rejected its protocol");
}

#[derive(Debug, Serialize)]
struct Stage {
    input_ids: Vec<u32>,
    forward_ns: u64,
    confirmed_position: u32,
    logits_bits: Vec<u64>,
    kv_bits: Vec<u32>,
}

#[derive(Debug, Serialize)]
struct Session {
    prompt: String,
    prompt_ids: Vec<u32>,
    generated_ids: Vec<u32>,
    generated_bytes: Vec<u8>,
    first_sampled_id_ns: u64,
    first_new_token_ns: Option<u64>,
    sampled_ids_count: usize,
    excluded_bos_count: usize,
    excluded_eos_count: usize,
    new_token_count: usize,
    session_new_tokens_per_second: f64,
    elapsed_ns: u64,
    confirmed_position: u32,
    stages: Vec<Stage>,
}

#[derive(Debug, Default, Serialize)]
struct ProjectionTiming {
    projections: usize,
    worker_cpu_ns: u64,
    worker_wall_sum_ns: u64,
    validation_ns: u64,
    buffer_fill_ns: u64,
    output_copy_ns: u64,
    preservation_check_ns: u64,
    request_pack_ns: u64,
    response_pack_ns: u64,
    response_decode_ns: u64,
    rpc_roundtrip_sum_ns: u64,
    pair_call_and_barrier_ns: u64,
    pair_slowest_compute_ns: u64,
    pair_compute_makespan_ns: u64,
    pair_compute_completion_gap_ns: u64,
    connection_lock_wait_sum_ns: u64,
    recombination_ns: u64,
}

impl ProjectionTiming {
    fn measurement(&mut self, value: &Measurement) {
        self.worker_cpu_ns += value.cpu_ns;
        self.worker_wall_sum_ns += value.wall_end_ns - value.wall_start_ns;
        self.validation_ns += value.validation_ns;
        self.buffer_fill_ns += value.buffer_fill_ns;
        self.output_copy_ns += value.output_copy_ns;
        self.preservation_check_ns += value.preservation_check_ns;
    }

    fn exchange(&mut self, value: &Exchange) {
        self.measurement(&value.measurement);
        self.request_pack_ns += value.request_pack_ns;
        self.response_pack_ns += value.response_pack_ns;
        self.response_decode_ns += value.response_decode_ns;
        self.rpc_roundtrip_sum_ns += value.roundtrip_ns;
    }
}

fn cache_bits(model: &InferenceCompiler, cache: &HashConsedKV) -> Vec<u32> {
    let mut bits = Vec::new();
    for layer in 0..model.config().n_layers {
        for position in 0..cache.current_pos() {
            for head in 0..model.n_kv_heads() {
                bits.extend(
                    cache
                        .load_k(layer, position, head)
                        .iter()
                        .map(|v| v.to_bits()),
                );
                bits.extend(
                    cache
                        .load_v(layer, position, head)
                        .iter()
                        .map(|v| v.to_bits()),
                );
            }
        }
    }
    bits
}

// Only output positions count. Repeated prompt vocabulary IDs remain new tokens.
fn new_token_count(generated_ids: &[u32], bos: u32, eos: u32) -> usize {
    generated_ids
        .iter()
        .filter(|&&id| id != bos && id != eos)
        .count()
}

#[test]
fn new_token_counter_excludes_bos_without_excluding_repeated_vocabulary_ids() {
    assert_eq!(new_token_count(&[], 1, 2), 0);
    assert_eq!(new_token_count(&[1, 1], 1, 2), 0);
    assert_eq!(new_token_count(&[1, 69], 1, 2), 1);
    assert_eq!(new_token_count(&[69, 69], 1, 2), 2);
    assert_eq!(new_token_count(&[1, 69, 2], 1, 2), 1);
}

fn session(
    model: &InferenceCompiler,
    prompt: &str,
    request: &Request,
    mut forward: impl FnMut(&[u32], &mut HashConsedKV) -> Result<Vec<f64>, String>,
) -> Session {
    // Weights and graphs are already loaded. Session latency includes tokenization,
    // cache allocation, generation, output bytes and diagnostic snapshot copying.
    let started = probe::mono_ns();
    let ids = model.vocab().encode(prompt).unwrap();
    let mut cache = HashConsedKV::try_new(
        model.config().n_layers,
        model.n_kv_heads(),
        model.head_dim(),
        request.context,
        1 << 20,
    )
    .unwrap();
    assert!(ids.len() + request.generated_tokens - 1 <= request.context as usize);
    let mut generated_ids = Vec::new();
    let mut generated_bytes = Vec::new();
    let mut stages = Vec::new();
    let mut first_sampled_id_ns = 0;
    let mut first_new_token_ns = None;
    for step in 0..request.generated_tokens {
        let input = if step == 0 {
            ids.clone()
        } else {
            vec![generated_ids[step - 1]]
        };
        let begin = probe::mono_ns();
        let logits = forward(&input, &mut cache).unwrap();
        let forward_ns = probe::mono_ns() - begin;
        assert_eq!(logits.len(), model.vocab().len());
        assert!(logits.iter().all(|v| v.is_finite()));
        let token = bml_compiler::sampler::sample(&logits, 0.0, step as u64).unwrap();
        if step == 0 {
            first_sampled_id_ns = probe::mono_ns() - started;
        }
        if token != model.vocab().bos_token_id
            && token != model.vocab().eos_token_id
            && first_new_token_ns.is_none()
        {
            first_new_token_ns = Some(probe::mono_ns() - started);
        }
        generated_ids.push(token);
        if token != model.vocab().bos_token_id && token != model.vocab().eos_token_id {
            generated_bytes.extend(model.vocab().token_piece_bytes(token).unwrap());
        }
        stages.push(Stage {
            input_ids: input,
            forward_ns,
            confirmed_position: cache.current_pos(),
            logits_bits: logits.iter().map(|v| v.to_bits()).collect(),
            kv_bits: cache_bits(model, &cache),
        });
        if token == model.vocab().eos_token_id {
            break;
        }
    }
    // The last sampled token, including EOS, needs no extra decode.
    assert_eq!(
        cache.current_pos() as usize,
        ids.len() + generated_ids.len() - 1
    );
    let elapsed_ns = probe::mono_ns() - started;
    let sampled_ids_count = generated_ids.len();
    let new_token_count = new_token_count(
        &generated_ids,
        model.vocab().bos_token_id,
        model.vocab().eos_token_id,
    );
    let excluded_bos_count = generated_ids
        .iter()
        .filter(|&&id| id == model.vocab().bos_token_id && id != model.vocab().eos_token_id)
        .count();
    let excluded_eos_count = generated_ids
        .iter()
        .filter(|&&id| id == model.vocab().eos_token_id)
        .count();
    assert_eq!(
        sampled_ids_count,
        new_token_count + excluded_bos_count + excluded_eos_count
    );
    Session {
        prompt: prompt.into(),
        prompt_ids: ids,
        generated_ids,
        generated_bytes,
        first_sampled_id_ns,
        first_new_token_ns,
        sampled_ids_count,
        excluded_bos_count,
        excluded_eos_count,
        new_token_count,
        session_new_tokens_per_second: new_token_count as f64 * 1e9 / elapsed_ns as f64,
        elapsed_ns,
        confirmed_position: cache.current_pos(),
        stages,
    }
}

fn projected_session(
    model: &InferenceCompiler,
    prompt: &str,
    request: &Request,
    mut project: impl FnMut(&[f64], &str) -> Result<Vec<f64>, String>,
) -> Session {
    session(model, prompt, request, |ids, cache| {
        model.forward_cached_with_projection(ids, cache, &mut project)
    })
}

fn parity(actual: &Session, expected: &Session) {
    assert_eq!(actual.prompt_ids, expected.prompt_ids);
    assert_eq!(actual.generated_ids, expected.generated_ids);
    assert_eq!(actual.generated_bytes, expected.generated_bytes);
    assert_eq!(actual.new_token_count, expected.new_token_count);
    assert_eq!(actual.excluded_bos_count, expected.excluded_bos_count);
    assert_eq!(actual.excluded_eos_count, expected.excluded_eos_count);
    assert_eq!(actual.confirmed_position, expected.confirmed_position);
    assert_eq!(actual.stages.len(), expected.stages.len());
    for (actual, expected) in actual.stages.iter().zip(&expected.stages) {
        assert_eq!(actual.input_ids, expected.input_ids);
        assert_eq!(actual.confirmed_position, expected.confirmed_position);
        assert_eq!(
            actual.logits_bits, expected.logits_bits,
            "all vocabulary logits"
        );
        assert_eq!(actual.kv_bits, expected.kv_bits, "all confirmed KV entries");
    }
}

fn pair_projection(
    first: &Mutex<&mut Remote>,
    second: &Mutex<&mut Remote>,
    input: &[f64],
    name: &str,
    timing: &mut ProjectionTiming,
) -> Result<Vec<f64>, String> {
    let started = probe::mono_ns();
    // Connection locks preserve request/response ownership when two sessions share
    // the pair. Neither lock covers the other connection or the recombination.
    let (left, right) = std::thread::scope(|scope| {
        let call = |remote: &Mutex<&mut Remote>, part| {
            let begin = probe::mono_ns();
            let mut guard = remote.lock().unwrap();
            let lock_wait = probe::mono_ns() - begin;
            (guard.run(name, part, input, 1), lock_wait)
        };
        let a = scope.spawn(move || call(first, 1));
        let b = scope.spawn(move || call(second, 2));
        (a.join().unwrap(), b.join().unwrap())
    });
    timing.pair_call_and_barrier_ns += probe::mono_ns() - started;
    timing.connection_lock_wait_sum_ns += left.1 + right.1;
    let (left, right) = (left.0, right.0);
    timing.projections += 1;
    timing.exchange(&left);
    timing.exchange(&right);
    timing.pair_slowest_compute_ns += (left.measurement.wall_end_ns
        - left.measurement.wall_start_ns)
        .max(right.measurement.wall_end_ns - right.measurement.wall_start_ns);
    timing.pair_compute_makespan_ns += left
        .measurement
        .wall_end_ns
        .max(right.measurement.wall_end_ns)
        - left
            .measurement
            .wall_start_ns
            .min(right.measurement.wall_start_ns);
    timing.pair_compute_completion_gap_ns += left
        .measurement
        .wall_end_ns
        .abs_diff(right.measurement.wall_end_ns);
    let recombine = probe::mono_ns();
    let mut output = left.measurement.output;
    output.extend(right.measurement.output);
    timing.recombination_ns += probe::mono_ns() - recombine;
    Ok(output)
}

#[derive(Serialize)]
struct IndividualRun {
    mode: &'static str,
    warmup: bool,
    repetition: usize,
    session: Session,
    projection_timing: ProjectionTiming,
}

#[derive(Serialize)]
struct AggregateRun {
    mode: &'static str,
    warmup: bool,
    repetition: usize,
    elapsed_ns: u64,
    sampled_ids_count: usize,
    excluded_bos_count: usize,
    excluded_eos_count: usize,
    new_token_count: usize,
    aggregate_fixture_new_tokens_per_second: f64,
    sessions: Vec<Session>,
    projection_timing: Vec<ProjectionTiming>,
}

fn native_comparison(actual: &Session, native: &Session) -> serde_json::Value {
    assert_eq!(
        actual.generated_ids, native.generated_ids,
        "native greedy IDs"
    );
    let mut max_abs = 0.0_f64;
    let mut max_rel_nonzero = 0.0_f64;
    let mut max_abs_zero_reference = 0.0_f64;
    let mut compared_logits = 0;
    for (a, b) in actual.stages.iter().zip(&native.stages) {
        for (&a, &b) in a.logits_bits.iter().zip(&b.logits_bits) {
            let (a, b) = (f64::from_bits(a), f64::from_bits(b));
            let error = (a - b).abs();
            max_abs = max_abs.max(error);
            if b != 0.0 {
                max_rel_nonzero = max_rel_nonzero.max(error / b.abs());
            } else {
                max_abs_zero_reference = max_abs_zero_reference.max(error);
            }
            compared_logits += 1;
        }
    }
    serde_json::json!({
        "prompt": actual.prompt, "compared_logits": compared_logits,
        "greedy_ids_match": true, "max_abs_error": max_abs,
        "max_relative_error_nonzero_reference": max_rel_nonzero,
        "max_abs_error_zero_reference": max_abs_zero_reference,
        "numeric_tolerance": null, "numeric_parity_pass_claim": false,
        "meaning": "descriptive native comparison; exact bits required only between the same projection backend modes"
    })
}

#[test]
#[ignore = "bounded local generation diagnosis; run this exact test only"]
fn persistent_projection_workers_generate_tokens_with_comparable_session_metrics() {
    let (prepared, mut engine) =
        selected_case().expect("source and graph admission before workers");
    let model = &prepared.model;
    let matrices = &prepared.matrices;
    let request = &prepared.request;
    let cpu = |key: &str, default: usize| {
        std::env::var(key)
            .map(|value| value.parse().unwrap())
            .unwrap_or(default)
    };
    let mut first = Remote::spawn(matrices, cpu("BML_PROBE_CPU0", 0));
    let mut second = Remote::spawn(matrices, cpu("BML_PROBE_CPU1", 1));
    assert_ne!(first.ready.pid, second.ready.pid);
    let ready = serde_json::json!([&first.ready, &second.ready]);
    let prompts = request.prompts.each_ref().map(String::as_str);
    let mut reference = Vec::new();
    let mut native = Vec::new();
    for prompt in prompts {
        reference.push(projected_session(model, prompt, request, |input, name| {
            Ok(engine.run(name, 0, input, 1).output)
        }));
        native.push(session(model, prompt, request, |ids, cache| {
            model.forward_cached(ids, cache)
        }));
    }
    let comparisons: Vec<_> = reference
        .iter()
        .zip(&native)
        .map(|(actual, native)| native_comparison(actual, native))
        .collect();
    let expected_sampled: usize = reference.iter().map(|s| s.sampled_ids_count).sum();
    let expected_bos: usize = reference.iter().map(|s| s.excluded_bos_count).sum();
    let expected_eos: usize = reference.iter().map(|s| s.excluded_eos_count).sum();
    let expected_new: usize = reference.iter().map(|s| s.new_token_count).sum();
    let mut individual = Vec::new();
    // One warmup and six measured sessions per mode; balanced rotated mode order.
    for repetition in 0..=REPEATS {
        for offset in 0..3 {
            let mode = (offset + repetition) % 3;
            let mut timing = ProjectionTiming::default();
            let (name, result) = match mode {
                0 => (
                    "local-preloaded-full",
                    projected_session(model, prompts[0], request, |input, name| {
                        let result = engine.run(name, 0, input, 1);
                        timing.projections += 1;
                        timing.measurement(&result);
                        Ok(result.output)
                    }),
                ),
                1 => (
                    "one-preloaded-worker-full",
                    projected_session(model, prompts[0], request, |input, name| {
                        let result = first.run(name, 0, input, 1);
                        timing.projections += 1;
                        timing.exchange(&result);
                        Ok(result.measurement.output)
                    }),
                ),
                _ => {
                    let a = Mutex::new(&mut first);
                    let b = Mutex::new(&mut second);
                    (
                        "two-preloaded-workers-row-parts",
                        projected_session(model, prompts[0], request, |input, name| {
                            pair_projection(&a, &b, input, name, &mut timing)
                        }),
                    )
                }
            };
            parity(&result, &reference[0]);
            individual.push(IndividualRun {
                mode: name,
                warmup: repetition == 0,
                repetition,
                session: result,
                projection_timing: timing,
            });
        }
    }
    let mut aggregate = Vec::new();
    for repetition in 0..=REPEATS {
        for offset in 0..2 {
            let shared_pair = (offset + repetition) % 2 == 1;
            let first = Mutex::new(&mut first);
            let second = Mutex::new(&mut second);
            let start = Barrier::new(3);
            let (elapsed_ns, results) = std::thread::scope(|scope| {
                let tasks: Vec<_> = prompts
                    .iter()
                    .enumerate()
                    .map(|(index, prompt)| {
                        let (first, second, start) = (&first, &second, &start);
                        scope.spawn(move || {
                            let mut timing = ProjectionTiming::default();
                            start.wait();
                            let result =
                                projected_session(model, prompt, request, |input, name| {
                                    if shared_pair {
                                        pair_projection(first, second, input, name, &mut timing)
                                    } else {
                                        let worker = if index == 0 { first } else { second };
                                        let begin = probe::mono_ns();
                                        let mut guard = worker.lock().unwrap();
                                        timing.connection_lock_wait_sum_ns +=
                                            probe::mono_ns() - begin;
                                        let result = guard.run(name, 0, input, 1);
                                        timing.projections += 1;
                                        timing.exchange(&result);
                                        Ok(result.measurement.output)
                                    }
                                });
                            (result, timing)
                        })
                    })
                    .collect();
                let begin = probe::mono_ns();
                start.wait();
                let results: Vec<_> = tasks.into_iter().map(|task| task.join().unwrap()).collect();
                (probe::mono_ns() - begin, results)
            });
            for ((session, _), expected) in results.iter().zip(&reference) {
                parity(session, expected);
            }
            let (sessions, projection_timing): (Vec<_>, Vec<_>) = results.into_iter().unzip();
            let sampled_ids_count = sessions.iter().map(|s| s.sampled_ids_count).sum();
            let excluded_bos_count = sessions.iter().map(|s| s.excluded_bos_count).sum();
            let excluded_eos_count = sessions.iter().map(|s| s.excluded_eos_count).sum();
            let new_token_count = sessions.iter().map(|s| s.new_token_count).sum();
            assert_eq!(sampled_ids_count, expected_sampled);
            assert_eq!(excluded_bos_count, expected_bos);
            assert_eq!(excluded_eos_count, expected_eos);
            assert_eq!(new_token_count, expected_new);
            aggregate.push(AggregateRun {
                mode: if shared_pair {
                    "two-sessions-sharing-two-row-workers"
                } else {
                    "two-sessions-one-full-worker-each"
                },
                warmup: repetition == 0,
                repetition,
                elapsed_ns,
                sampled_ids_count,
                excluded_bos_count,
                excluded_eos_count,
                new_token_count,
                aggregate_fixture_new_tokens_per_second: new_token_count as f64 * 1e9
                    / elapsed_ns as f64,
                sessions,
                projection_timing,
            });
        }
    }
    let report = serde_json::json!({
        "kind": "identity-pinned hybrid causal generation with diagnostic projection workers",
        "admission": prepared.report,
        "production_daemon_instrumented": false,
        "model_layers": model.config().n_layers, "embedding": model.config().n_embd,
        "query_heads": model.config().n_heads, "kv_heads": model.n_kv_heads(),
        "vocabulary": model.vocab().len(), "context": request.context,
        "maximum_sampled_ids_per_session": request.generated_tokens,
        "new_token_definition": "only generated positions excluding BOS and EOS; prompt positions never enter numerator; repeated vocabulary IDs count; EOS stops generation",
        "head_chunking": "all modes use preloaded chunks <=32 rows to retain default GraphLimits",
        "worker_ready": ready, "warmups_per_mode": 1, "measured_repetitions_per_mode": REPEATS,
        "individual_latency_scope": "tokenization, fresh KV allocation, prefill, bounded incremental decode, sampled IDs up to EOS, detokenization and diagnostic snapshots; weights/graphs/startup excluded",
        "aggregate_scope": "two concurrent sessions, actual new non-BOS/non-EOS output tokens divided by cohort wall time; includes queue waits, barriers and snapshots",
        "clock": "CLOCK_MONOTONIC shared across local processes",
        "parity": "all logits, confirmed KV bits, prompt/generated IDs and output bytes match the local identical-projection backend",
        "native_comparison": comparisons,
        "reference_sessions": reference, "native_sessions": native,
        "individual_runs": individual, "aggregate_runs": aggregate,
        "limitations": ["external source may be synthetic; identity and dimensions do not prove trained-model parity; build profile recorded externally", "RMSNorm/RoPE/attention/SwiGLU are native, not full symbolic inference", "no PMU or cache-residency claim", "no production configuration/default changes", "last sampled token is not fed to an unnecessary decode", "worker execution still allocates through ValidatedGraph; preloaded is not allocation-free"]
    });
    let directory =
        std::env::var_os("BML_PROBE_OUTPUT_DIR").expect("set evidence output directory");
    let path = std::path::Path::new(&directory).join("generation-diagnostic.json");
    assert!(
        !path.exists(),
        "preserve previous evidence: choose a new output directory"
    );
    std::fs::write(&path, serde_json::to_vec_pretty(&report).unwrap()).unwrap();
    println!("generation diagnosis: 3 individual modes, 2 concurrent-session modes; exact backend logits/KV/IDs; report={}", path.display());
}

fn save_diagnostic(name: &str, value: &serde_json::Value) -> Result<(), String> {
    use std::io::Write;
    let directory = std::env::var_os("BML_PROBE_OUTPUT_DIR")
        .ok_or("set BML_PROBE_OUTPUT_DIR to a new evidence directory")?;
    let path = std::path::Path::new(&directory).join(name);
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .map_err(|error| format!("preserve evidence {}: {error}", path.display()))?;
    let bytes = serde_json::to_vec_pretty(value).map_err(|error| error.to_string())?;
    file.write_all(&bytes).map_err(|error| error.to_string())
}

fn selected_case() -> Result<(Prepared, Engine), String> {
    let outcome = (|| {
        // The default remains a small synthetic control with a fixed known digest.
        // External selection always requires an explicit request and expected SHA.
        let fixture;
        let request = if let Some(path) = std::env::var_os("BML_PROBE_CONFIG") {
            Request::from_path(path)?
        } else {
            fixture = symbolic_fixture::fixture_layers(0.25, 2);
            Request {
                model_path: fixture.0.clone(),
                sha256: "9e5087b0970864516daf076ef39b8536391d510c8311b1caff13617d3c951d96".into(),
                prompts: ["AB".into(), "BA".into()],
                context: 8,
                generated_tokens: 2,
            }
        };
        let mut prepared = Prepared::open(request)?;
        let engine = Engine::try_new(&prepared.matrices)?;
        prepared.report["graph_budget_checked"] = true.into();
        prepared.report["stage"] = "source_and_bounded_graphs_admitted_before_workers".into();
        prepared.report["graph_count"] = engine.graph_count.into();
        prepared.report["max_graph_execution_steps"] = engine.max_execution_steps.into();
        prepared.report["max_graph_opcode_bytes"] = engine.max_opcode_bytes.into();
        Ok((prepared, engine))
    })();
    match &outcome {
        Ok((prepared, _)) => save_diagnostic("admission.json", &prepared.report)?,
        Err(error) => save_diagnostic(
            "admission.json",
            &serde_json::json!({
                "stage":"rejected_before_workers", "error":error,
                "workers_started":false, "inference_executed":false,
                "numeric_parity_claim":false
            }),
        )?,
    }
    outcome
}

#[test]
#[ignore = "source/graph admission only; set optional BML_PROBE_CONFIG and new output directory"]
fn selected_external_gguf_preflight() {
    let (_prepared, _engine) =
        selected_case().expect("external GGUF admission rejected; no workers started");
    println!("source and graph admission complete; no workers or inference executed");
}

#[test]
#[ignore = "one bounded functional pass per selected prompt and backend; no benchmark repetitions"]
fn selected_external_gguf_matches_preloaded_local_and_workers() {
    let (prepared, mut engine) =
        selected_case().expect("source and graph admission before workers");
    let model = &prepared.model;
    let request = &prepared.request;
    let cpu = |key: &str, default: usize| {
        std::env::var(key)
            .map(|value| value.parse().unwrap())
            .unwrap_or(default)
    };
    let mut first = Remote::spawn(&prepared.matrices, cpu("BML_PROBE_CPU0", 0));
    let mut second = Remote::spawn(&prepared.matrices, cpu("BML_PROBE_CPU1", 1));
    assert_ne!(first.ready.pid, second.ready.pid);
    let mut results = Vec::new();
    for prompt in &request.prompts {
        let local = projected_session(model, prompt, request, |input, name| {
            Ok(engine.run(name, 0, input, 1).output)
        });
        let native = session(model, prompt, request, |ids, cache| {
            model.forward_cached(ids, cache)
        });
        let one = projected_session(model, prompt, request, |input, name| {
            Ok(first.run(name, 0, input, 1).measurement.output)
        });
        let a = Mutex::new(&mut first);
        let b = Mutex::new(&mut second);
        let mut timing = ProjectionTiming::default();
        let two = projected_session(model, prompt, request, |input, name| {
            pair_projection(&a, &b, input, name, &mut timing)
        });
        parity(&one, &local);
        parity(&two, &local);
        results.push(serde_json::json!({
            "prompt":prompt, "local":local, "one_worker":one, "two_workers":two,
            "pair_projection_timing":timing,
            "native_comparison":native_comparison(&local, &native),
            "exact_projection_backend_parity":true
        }));
    }
    save_diagnostic(
        "selected-functional.json",
        &serde_json::json!({
            "kind":"bounded external-source functional diagnostic; not a throughput benchmark",
            "admission":prepared.report, "worker_ready":[first.ready, second.ready],
            "results":results, "production_daemon_instrumented":false,
            "full_symbolic_inference":false, "trained_model_parity_claim":false
        }),
    )
    .unwrap();
}

#[test]
fn eos_stops_without_extra_decode_or_counting_control_ids() {
    let fixture = symbolic_fixture::fixture_layers_with_output(0.25, 2, 2);
    let model = InferenceCompiler::open(&fixture.0).unwrap();
    let request = Request {
        model_path: fixture.0.clone(),
        sha256: "0".repeat(64),
        prompts: ["BA".into(), "AB".into()],
        context: 8,
        generated_tokens: 2,
    };
    let mut calls = 0;
    let result = session(&model, "BA", &request, |ids, cache| {
        calls += 1;
        model.forward_cached(ids, cache)
    });
    assert_eq!(result.generated_ids, [model.vocab().eos_token_id]);
    assert_eq!(calls, 1);
    assert_eq!(result.confirmed_position as usize, result.prompt_ids.len());
    assert_eq!(result.new_token_count, 0);
    assert_eq!(result.excluded_eos_count, 1);
    assert_eq!(result.first_new_token_ns, None);
    assert!(result.generated_bytes.is_empty());
}

// These entry points deliberately separate authenticated weight loading from
// execution admission. They never call the repeated throughput benchmark.
fn selected_block_case() -> Result<Prepared, String> {
    let outcome = (|| {
        let fixture;
        let request = if let Some(path) = std::env::var_os("BML_PROBE_CONFIG") {
            Request::from_path(path)?
        } else {
            fixture = symbolic_fixture::fixture_layers(0.25, 2);
            Request {
                model_path: fixture.0.clone(),
                sha256: "9e5087b0970864516daf076ef39b8536391d510c8311b1caff13617d3c951d96".into(),
                prompts: ["ABA".into(), "BAB".into()],
                context: 7,
                generated_tokens: 2,
            }
        };
        Prepared::open_blocked(request)
    })();
    match &outcome {
        Ok(prepared) => save_diagnostic("blocked-admission.json", &prepared.report)?,
        Err(error) => save_diagnostic(
            "blocked-admission.json",
            &serde_json::json!({
                "stage":"rejected_before_workers", "error":error,
                "workers_started":false, "inference_executed":false
            }),
        )?,
    }
    outcome
}

fn block_cpu(key: &str, default: usize) -> usize {
    std::env::var(key)
        .map(|value| value.parse().unwrap())
        .unwrap_or(default)
}

fn selected_plan(prepared: &Prepared, part: u8) -> Result<blocks::Plan, String> {
    blocks::Plan::from_matrices(
        &prepared.matrices,
        &prepared.request.sha256,
        prepared.request.context,
        part,
    )
}

#[test]
#[ignore = "authenticated weights only; never prepares graphs or executes inference"]
fn selected_external_gguf_block_initialization() {
    let prepared = selected_block_case().expect("blocked source admission");
    let outcome = (|| -> Result<Vec<serde_json::Value>, String> {
        let mut receipts = Vec::new();
        // Sequential workers avoid retaining three copies while checking all roles.
        for part in [0, 1, 2] {
            let plan = selected_plan(&prepared, part)?;
            let remote = block_worker::Remote::spawn(&plan, block_cpu("BML_PROBE_CPU0", 0))?;
            receipts.push(serde_json::json!({
                "part":part, "manifest":plan.manifest, "manifest_digest":plan.digest,
                "expected_payload_digest":block_worker::payload_digest(&plan.blocks),
                "receipt":remote.receipt
            }));
            remote.finish()?;
        }
        Ok(receipts)
    })();
    save_diagnostic(
        "blocked-initialization.json",
        &serde_json::json!({
            "kind":"authenticated diagnostic worker weight initialization only",
            "source":prepared.report, "result":outcome,
            "execution_prepared":false, "inference_executed":false,
            "trained_model_parity_claim":false, "production_protocol_changed":false
        }),
    )
    .unwrap();
    outcome.expect("weight initialization rejected; see preserved result");
}

#[test]
#[ignore = "one small functional control for the new block protocol; no repeated benchmark"]
fn selected_external_gguf_blocked_functional_control() {
    let prepared = selected_block_case().expect("blocked source admission");
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
        || -> Result<serde_json::Value, String> {
            // The small execution profile remains independently limited. A large
            // model can pass initialization-only and fail here without any inference.
            let mut local = Engine::try_new(&prepared.matrices)?;
            let cpu0 = block_cpu("BML_PROBE_CPU0", 0);
            let cpu1 = block_cpu("BML_PROBE_CPU1", 1);
            let mut full = block_worker::Remote::spawn(&selected_plan(&prepared, 0)?, cpu0)?;
            full.prepare_execution()?;
            let mut references = Vec::new();
            let mut single = Vec::new();
            for prompt in &prepared.request.prompts {
                let expected =
                    projected_session(&prepared.model, prompt, &prepared.request, |input, name| {
                        Ok(local.run(name, 0, input, 1).output)
                    });
                let actual =
                    projected_session(&prepared.model, prompt, &prepared.request, |input, name| {
                        Ok(full.run(name, input, 1)?.output)
                    });
                parity(&actual, &expected);
                references.push(expected);
                single.push(actual);
            }
            let full_receipt = full.receipt.clone();
            full.finish()?;
            let mut first = block_worker::Remote::spawn(&selected_plan(&prepared, 1)?, cpu0)?;
            let mut second = block_worker::Remote::spawn(&selected_plan(&prepared, 2)?, cpu1)?;
            first.prepare_execution()?;
            second.prepare_execution()?;
            let mut pairs = Vec::new();
            for (index, prompt) in prepared.request.prompts.iter().enumerate() {
                let actual =
                    projected_session(&prepared.model, prompt, &prepared.request, |input, name| {
                        let (left, right) = std::thread::scope(|scope| {
                            let a = scope.spawn(|| first.run(name, input, 1));
                            let b = scope.spawn(|| second.run(name, input, 1));
                            (a.join().unwrap(), b.join().unwrap())
                        });
                        let mut values = left?.output;
                        values.extend(right?.output);
                        Ok(values)
                    });
                parity(&actual, &references[index]);
                pairs.push(actual);
            }
            let receipts = serde_json::json!([full_receipt, first.receipt, second.receipt]);
            first.finish()?;
            second.finish()?;
            Ok(serde_json::json!({
                "worker_receipts":receipts, "local":references,
                "one_worker":single, "two_workers":pairs,
                "all_logits_kv_ids_match_bits":true
            }))
        },
    ))
    .unwrap_or_else(|payload| {
        let message = payload
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| payload.downcast_ref::<&str>().copied())
            .unwrap_or("non-string panic");
        Err(format!("functional control rejected: {message}"))
    });
    save_diagnostic(
        "blocked-functional.json",
        &serde_json::json!({
            "kind":"single functional control of authenticated block loading",
            "source":prepared.report, "result":outcome,
            "full_symbolic_inference":false, "trained_model_parity_claim":false,
            "throughput_claim":false, "production_protocol_changed":false
        }),
    )
    .unwrap();
    outcome.expect("small execution control rejected; see preserved result");
}

#[test]
#[ignore = "source and complete logical scheduled budgets only; never inference"]
fn selected_external_gguf_scheduled_preflight() {
    let prepared = selected_block_case().expect("identity-pinned blocked admission");
    let profiles: Vec<_> = prepared
        .matrices
        .iter()
        .map(|matrix| {
            let profile = scheduler::shape_profile(matrix.rows, matrix.cols);
            serde_json::json!({"name":matrix.name,"profile":profile})
        })
        .collect();
    let first_error = prepared.matrices.iter().find_map(|matrix| {
        match scheduler::shape_profile(matrix.rows, matrix.cols) {
            Ok(profile) => profile
                .first_error
                .map(|error| format!("{}: {error}", matrix.name)),
            Err(error) => Some(format!("{}: {error}", matrix.name)),
        }
    });
    save_diagnostic(
        "scheduled-preflight.json",
        &serde_json::json!({
            "source_admission":prepared.report, "profiles":profiles,
            "first_error":first_error, "workers_started":false,
            "inference_executed":false, "trained_model_parity_claim":false,
            "profile":"exact-cse-adaptive-rows-v1"
        }),
    )
    .unwrap();
    assert!(
        first_error.is_none(),
        "scheduled execution rejected: {first_error:?}"
    );
}

#[test]
#[ignore = "bounded dense submatrix control at Stories widths; not a model run or benchmark"]
fn synthetic_stories_widths_scheduled_workers_match_original_bml() {
    use sha2::{Digest, Sha256};
    let matrices: Vec<_> = [("dense_288_columns", 6, 288), ("dense_768_columns", 3, 768)]
        .into_iter()
        .map(|(name, rows, cols)| probe::Matrix {
            name: name.into(),
            rows,
            cols,
            weights: vec![0.25; rows * cols],
        })
        .collect();
    let source_sha = format!(
        "{:x}",
        Sha256::digest(serde_json::to_vec(&matrices).unwrap())
    );
    let context = 8;
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<serde_json::Value, String> {
        let plan = |part| blocks::Plan::from_matrices(&matrices, &source_sha, context, part);
        let cpu0 = block_cpu("BML_PROBE_CPU0", 0);
        let cpu1 = block_cpu("BML_PROBE_CPU1", 1);
        let full_plan = plan(0)?;
        let mut receiver = blocks::Receiver::new(full_plan.manifest.clone(), &full_plan.digest,
            &source_sha, context, 0)?;
        for block in &full_plan.blocks { receiver.accept_block(block.clone())?; }
        let mut local = scheduler::Engine::from_loaded(receiver.finish()?)?;
        let mut full = block_worker::Remote::spawn(&full_plan, cpu0)?;
        let full_prepared = full.prepare_scheduled_execution()?;
        let mut references = Vec::new();
        let mut one_results = Vec::new();
        let mut local_results = Vec::new();
        for matrix in &matrices {
            let input = vec![0.25; matrix.cols];
            let expected = scheduler::original_matmul_reference(matrix.rows, matrix.cols,
                &input, &matrix.weights)?;
            let local_value = local.run(&matrix.name, &input, 1)?;
            let remote_value = full.run(&matrix.name, &input, 1)?;
            let expected_bits:Vec<_> = expected.iter().map(|v| v.to_bits()).collect();
            assert_eq!(local_value.output.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), expected_bits);
            assert_eq!(remote_value.output.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), expected_bits);
            references.push(expected_bits);
            local_results.push(local_value);
            one_results.push(remote_value);
        }
        let full_receipt = full.receipt.clone();
        full.finish()?;
        let mut first = block_worker::Remote::spawn(&plan(1)?, cpu0)?;
        let mut second = block_worker::Remote::spawn(&plan(2)?, cpu1)?;
        let first_prepared = first.prepare_scheduled_execution()?;
        let second_prepared = second.prepare_scheduled_execution()?;
        let mut pair_results = Vec::new();
        for (index, matrix) in matrices.iter().enumerate() {
            let input = vec![0.25; matrix.cols];
            let (left, right) = std::thread::scope(|scope| {
                let a = scope.spawn(|| first.run(&matrix.name, &input, 1));
                let b = scope.spawn(|| second.run(&matrix.name, &input, 1));
                (a.join().unwrap(), b.join().unwrap())
            });
            let (left, right) = (left?, right?);
            let combined:Vec<_> = left.output.iter().chain(&right.output).map(|v| v.to_bits()).collect();
            assert_eq!(combined, references[index]);
            pair_results.push(serde_json::json!({"left":left,"right":right,"combined_bits":combined}));
        }
        let receipts = serde_json::json!([full_receipt,first.receipt,second.receipt]);
        first.finish()?;second.finish()?;
        Ok(serde_json::json!({
            "loaded_receipts":receipts, "prepared_receipts":[full_prepared,first_prepared,second_prepared],
            "profiles":local.profiles(), "stats":local.stats(),
            "reference_bits":references,"local":local_results,"one_worker":one_results,
            "two_workers":pair_results,"all_checked_bits_match":true
        }))
    })).unwrap_or_else(|payload| {
        let message=payload.downcast_ref::<String>().map(String::as_str)
            .or_else(||payload.downcast_ref::<&str>().copied()).unwrap_or("non-string panic");
        Err(format!("bounded scheduler diagnostic rejected: {message}"))
    });
    save_diagnostic("synthetic-scheduled-workers.json", &serde_json::json!({
        "kind":"dense submatrix diagnostic only", "source_kind":"synthetic_matrix_payload_not_gguf",
        "source_sha256":source_sha, "matrices":matrices, "fixed_context":context,
        "result":outcome, "trained_model_loaded":false, "full_projection_shapes":false,
        "full_generation":false, "throughput_claim":false, "production_changed":false
    })).unwrap();
    outcome.expect("scheduled dense control failed; see preserved report");
}

#[test]
#[ignore = "single local fixture generation control for the parameterized plan; not trained-model parity"]
fn synthetic_parameterized_generation_matches_original_bml() {
    let fixture = symbolic_fixture::fixture_layers(0.25, 2);
    let request = Request {
        model_path: fixture.0.clone(),
        sha256: "9e5087b0970864516daf076ef39b8536391d510c8311b1caff13617d3c951d96".into(),
        prompts: ["ABA".into(), "BAB".into()],
        context: 7,
        generated_tokens: 2,
    };
    let prepared = Prepared::open_blocked(request).expect("fixed synthetic fixture admission");
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
        || -> Result<serde_json::Value, String> {
            let plan = selected_plan(&prepared, 0)?;
            let mut receiver = blocks::Receiver::new(
                plan.manifest.clone(),
                &plan.digest,
                &prepared.request.sha256,
                prepared.request.context,
                0,
            )?;
            for block in plan.blocks {
                receiver.accept_block(block)?;
            }
            let mut candidate = parameterized::Engine::from_loaded(receiver.finish()?)?;
            let mut reference = Engine::try_new(&prepared.matrices)?;
            let mut sessions = Vec::new();
            for prompt in &prepared.request.prompts {
                let expected =
                    projected_session(&prepared.model, prompt, &prepared.request, |input, name| {
                        Ok(reference.run(name, 0, input, 1).output)
                    });
                let actual =
                    projected_session(&prepared.model, prompt, &prepared.request, |input, name| {
                        Ok(candidate.run(name, input, 1)?.output)
                    });
                parity(&actual, &expected);
                sessions.push(serde_json::json!({"prompt":prompt,"original_bml":expected,
                "parameterized":actual,"logits_kv_tokens_match_bits":true}));
            }
            Ok(serde_json::json!({"sessions":sessions,"stats":candidate.stats()}))
        },
    ))
    .unwrap_or_else(|payload| {
        let message = payload
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| payload.downcast_ref::<&str>().copied())
            .unwrap_or("non-string panic");
        Err(format!(
            "parameterized fixture generation failed: {message}"
        ))
    });
    save_diagnostic("parameterized-fixture-generation.json", &serde_json::json!({
        "source_admission":prepared.report,"result":outcome,
        "kind":"local hybrid fixture generation, bounded checked BML projections",
        "projection_backend":"parameterized checked plan; not stored RPN execution",
        "native_coordinator_operations":["embeddings","normalization","RoPE","attention","SwiGLU"],
        "workers_started":false,"trained_model_parity_claim":false,
        "full_DAG_8_6_claim":false,"throughput_claim":false,"production_changed":false
    })).unwrap();
    outcome.expect("fixture generation rejected; preserved result includes failure");
}

fn value_digest(values: &[f64]) -> String {
    use sha2::{Digest, Sha256};
    let mut digest = Sha256::new();
    for value in values {
        digest.update(value.to_bits().to_le_bytes());
    }
    format!("{:x}", digest.finalize())
}

fn native_summary(value: &native::NativeMeasurement) -> serde_json::Value {
    serde_json::json!({"name":value.name,"source_sha256":value.source_sha256,
        "context":value.context,"part":value.part,"full_rows":value.full_rows,
        "rows":value.rows,"cols":value.cols,"blocks":value.blocks,
        "macs":value.macs,"logical_macs_reserved":value.logical_macs_reserved,
        "cumulative_macs":value.cumulative_macs,
        "cumulative_logical_macs_reserved":value.cumulative_logical_macs_reserved,
        "repeats":value.repeats,"pid":value.pid,"cpu_start":value.cpu_start,
        "cpu_end":value.cpu_end,"cpu_ns":value.cpu_ns,"wall_start_ns":value.wall_start_ns,
        "wall_end_ns":value.wall_end_ns,"wall_ns":value.wall_ns,
        "output_sha256":value_digest(&value.output),"progress_blocks":value.progress.len()})
}

fn native_one(
    remote: &mut block_worker::Remote,
    name: &str,
    input: &[f64],
) -> Result<(Vec<f64>, serde_json::Value), String> {
    let start = probe::mono_ns();
    let value = remote.run_native(name, input, 1)?;
    let elapsed = probe::mono_ns() - start;
    let trace = serde_json::json!({"input_sha256":value_digest(input),
        "worker":native_summary(&value),"rpc_wall_ns":elapsed});
    Ok((value.output, trace))
}

fn native_pair(
    first: &mut block_worker::Remote,
    second: &mut block_worker::Remote,
    name: &str,
    input: &[f64],
) -> Result<(Vec<f64>, serde_json::Value), String> {
    let start = probe::mono_ns();
    let (left, right) = std::thread::scope(|scope| {
        let a = scope.spawn(|| first.run_native(name, input, 1));
        let b = scope.spawn(|| second.run_native(name, input, 1));
        (a.join().unwrap(), b.join().unwrap())
    });
    let elapsed = probe::mono_ns() - start;
    let (left, right) = (left?, right?);
    assert_eq!((left.part, right.part), (1, 2));
    assert_ne!(left.pid, right.pid);
    assert_eq!(
        (left.name.as_str(), left.cols, left.full_rows),
        (right.name.as_str(), right.cols, right.full_rows)
    );
    assert_eq!(left.rows + right.rows, left.full_rows);
    let overlap = left
        .wall_end_ns
        .min(right.wall_end_ns)
        .saturating_sub(left.wall_start_ns.max(right.wall_start_ns));
    let mut trace = serde_json::json!({"input_sha256":value_digest(input),
        "workers":[native_summary(&left),native_summary(&right)],
        "pair_rpc_and_barrier_ns":elapsed,"compute_wall_overlap_ns":overlap,
        "slowest_compute_ns":left.wall_ns.max(right.wall_ns),
        "completion_gap_ns":left.wall_end_ns.abs_diff(right.wall_end_ns),
        "clock_scope":"same-host CLOCK_MONOTONIC; interval overlap alone is not proof of simultaneous CPU execution"});
    let start = probe::mono_ns();
    let mut output = left.output;
    output.extend(right.output);
    trace["recombination_ns"] = serde_json::json!(probe::mono_ns() - start);
    Ok((output, trace))
}

// Build both plans before this call. Preparing the two equally scoped children
// concurrently avoids leaving one idle while its peer's large payload is built
// and transmitted. Existing socket timeouts remain unchanged.
fn native_prepared_pair(
    first: &blocks::Plan,
    second: &blocks::Plan,
    cpu0: usize,
    cpu1: usize,
    label: &str,
) -> Result<
    (
        block_worker::Remote,
        block_worker::Remote,
        block_worker::NativeReceipt,
        block_worker::NativeReceipt,
    ),
    String,
> {
    let (left, right) = std::thread::scope(|scope| {
        let start = |plan: &blocks::Plan, cpu| -> Result<_, String> {
            let mut remote = block_worker::Remote::spawn(plan, cpu)
                .map_err(|e| format!("{label} load part {}: {e}", plan.manifest.part))?;
            save_diagnostic(
                &format!("native-{label}-part-{}-loaded.json", plan.manifest.part),
                &serde_json::to_value(&remote.receipt).unwrap(),
            )?;
            let receipt = remote
                .prepare_native_execution()
                .map_err(|e| format!("{label} prepare part {}: {e}", plan.manifest.part))?;
            save_diagnostic(
                &format!("native-{label}-part-{}-prepared.json", plan.manifest.part),
                &serde_json::to_value(&receipt).unwrap(),
            )?;
            Ok((remote, receipt))
        };
        let a = scope.spawn(move || start(first, cpu0));
        let b = scope.spawn(move || start(second, cpu1));
        (a.join().unwrap(), b.join().unwrap())
    });
    let ((first, a), (second, b)) = (left?, right?);
    Ok((first, second, a, b))
}

fn native_projected_session(
    model: &InferenceCompiler,
    prompt: &str,
    request: &Request,
    label: &str,
    prompt_index: usize,
    mut project: impl FnMut(&str, &[f64]) -> Result<(Vec<f64>, serde_json::Value), String>,
) -> Session {
    let mut stage_index = 0;
    let mut event_count = 0;
    session(model, prompt, request, |ids, cache| {
        let before = cache.current_pos();
        let mut projections = Vec::new();
        let result = model.forward_cached_with_projection(ids, cache, &mut |input, name| {
            event_count += 1;
            if event_count > 2048 {
                return Err("native diagnostic projection event cap exceeded".into());
            }
            let (output, trace) = project(name, input).map_err(|e| {
                format!("{label} prompt {prompt_index} stage {stage_index} projection {name}: {e}")
            })?;
            projections.push(trace);
            Ok(output)
        });
        save_diagnostic(
            &format!("native-{label}-prompt-{prompt_index}-stage-{stage_index}.json"),
            &serde_json::json!({"phase":if before==0 {"prefill"}else{"decode"},
                "input_ids":ids,"confirmed_position_before":before,
                "confirmed_position_after":cache.current_pos(),"projections":projections,
                "logits_bits":result.as_ref().ok().map(|v|v.iter().map(|x|x.to_bits()).collect::<Vec<_>>()),
                "committed_kv_bits":cache_bits(model,cache),"error":result.as_ref().err(),
                "profile":native::PROFILE,"repetitions":1}),
        )?;
        stage_index += 1;
        result
    })
}

#[test]
#[ignore = "full synthetic 32000x288 native head; no trained model and no benchmark repetitions"]
fn synthetic_full_native_head_matches_cli_and_tcp_workers() {
    let outcome = std::panic::catch_unwind(|| -> Result<serde_json::Value, String> {
        use sha2::{Digest, Sha256};
        use std::io::Read;
        let fixture = native_fixture::full_head_fixture();
        let mut file = std::fs::File::open(&fixture.0).map_err(|e| e.to_string())?;
        let size = file.metadata().map_err(|e| e.to_string())?.len();
        assert!(size <= admission::MAX_SOURCE_BYTES as u64);
        let mut hash = Sha256::new();
        let mut buffer = [0; 65536];
        loop {
            let n = file.read(&mut buffer).map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            hash.update(&buffer[..n]);
        }
        let source = format!("{:x}", hash.finalize());
        let model = InferenceCompiler::open_mapped(&fixture.0)?;
        assert_eq!(
            model.tensor_dims().get(model.output_weight_name()),
            Some(&(288, 32000))
        );
        let cache = || {
            HashConsedKV::try_new(
                model.config().n_layers,
                model.n_kv_heads(),
                model.head_dim(),
                8,
                1 << 20,
            )
            .unwrap()
        };
        let mut reference_cache = cache();
        // This invokes the private native fold through the actual CLI engine.
        let expected = model.forward_cached(&[1, 69], &mut reference_cache)?;
        assert!(
            expected.iter().any(|value| value.abs() > 1e-12),
            "full-head control must not be a zero-output smoke test"
        );
        let mut capture_cache = cache();
        let mut head_input = Vec::new();
        let mut weights = Vec::new();
        let capture = model.forward_cached_with_projection(
            &[1, 69],
            &mut capture_cache,
            &mut |input, name| {
                let head = name == model.output_weight_name();
                if head {
                    head_input = input.to_vec();
                    weights.reserve(32000 * 288);
                }
                model.project_rows(input, name, |x, row| {
                    if head {
                        weights.extend(row.iter().map(|&w| f64::from(w)));
                    }
                    Ok(x.iter()
                        .zip(row)
                        .fold(0.0, |sum, (&x, &w)| sum + x * f64::from(w)))
                })
            },
        )?;
        assert_eq!(
            capture.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            cache_bits(&model, &capture_cache),
            cache_bits(&model, &reference_cache)
        );
        assert_eq!(weights.len(), 32000 * 288);
        let matrices = [probe::Matrix {
            name: model.output_weight_name().into(),
            rows: 32000,
            cols: 288,
            weights,
        }];
        let plan = |part| blocks::Plan::from_matrices(&matrices, &source, 8, part);
        let cpu0 = block_cpu("BML_PROBE_CPU0", 0);
        let cpu1 = block_cpu("BML_PROBE_CPU1", 1);
        let mut full = block_worker::Remote::spawn(&plan(0)?, cpu0)?;
        save_diagnostic(
            "native-head-full-loaded.json",
            &serde_json::to_value(&full.receipt).unwrap(),
        )?;
        let full_prepared = full.prepare_native_execution()?;
        save_diagnostic(
            "native-head-full-prepared.json",
            &serde_json::to_value(&full_prepared).unwrap(),
        )?;
        let (single, single_trace) =
            native_one(&mut full, model.output_weight_name(), &head_input)?;
        assert_eq!(
            single.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        let full_loaded = full.receipt.clone();
        full.finish()?;
        let first_plan = plan(1)?;
        let second_plan = plan(2)?;
        let (mut first, mut second, a, b) =
            native_prepared_pair(&first_plan, &second_plan, cpu0, cpu1, "head-pair")?;
        let preparations = [a, b];
        let (paired, pair_trace) = native_pair(
            &mut first,
            &mut second,
            model.output_weight_name(),
            &head_input,
        )?;
        assert_eq!(
            paired.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        let halves = serde_json::json!([first.receipt, second.receipt]);
        first.finish()?;
        second.finish()?;
        Ok(
            serde_json::json!({"source_sha256":source,"source_bytes":size,
            "source_kind":"generated synthetic F32 GGUF","shape":[32000,288],
            "native_reference":"open_mapped.forward_cached([1,69]); original private matmul_f64",
            "reference_logits_bits":expected.iter().map(|v|v.to_bits()).collect::<Vec<_>>(),
            "head_input_bits":head_input.iter().map(|v|v.to_bits()).collect::<Vec<_>>(),
            "all_32000_rows_match_bits":true,"head_logical_macs":9216000,
            "full_loaded":full_loaded,"full_prepared":full_prepared,"halves_loaded":halves,
            "halves_prepared":preparations,"one_worker":single_trace,"two_workers":pair_trace}),
        )
    })
    .unwrap_or_else(|_| Err("native full-head diagnostic panicked; see assertion output".into()));
    save_diagnostic(
        "native-full-head.json",
        &serde_json::json!({"result":outcome,
        "trained_model_loaded":false,"full_symbolic_DAG":false,"throughput_claim":false}),
    )
    .unwrap();
    outcome.expect("native full-head control failed; report preserved");
}

#[test]
#[ignore = "explicit native hybrid GGUF generation, local reference versus one and two preloaded TCP workers"]
fn selected_external_gguf_native_generation() {
    let prepared = selected_block_case().expect("pinned source admission");
    native_generation_control(prepared);
}

#[test]
#[ignore = "full 32000-vocabulary synthetic native generation; no trained model or benchmark repetitions"]
fn synthetic_full_native_model_generation() {
    let fixture = native_fixture::full_head_fixture();
    let prepared = Prepared::open_blocked(Request {
        model_path: fixture.0.clone(),
        sha256: "88c4a9d8ffd75d54ef0d57d30b666ca75416d2d2f3c68262c3e19ee8ee065843".into(),
        prompts: ["ABA".into(), "BAB".into()],
        context: 8,
        generated_tokens: 2,
    })
    .expect("fixed full-head synthetic source admission");
    native_generation_control(prepared);
}

#[test]
#[ignore = "small asymmetric GGUF: distinct row halves through TCP and complete native generation"]
fn synthetic_asymmetric_native_generation() {
    use bml_gguf::GgufReader;
    use sha2::{Digest, Sha256};
    let fixture = symbolic_fixture::fixture_layers(0.25, 2);
    // Collect offsets before editing our new private fixture. No mapped reader
    // or preserved diagnostic input remains live during this edit.
    let locations = {
        let reader = GgufReader::open(&fixture.0).unwrap();
        reader
            .tensor_infos()
            .iter()
            .filter(|tensor| tensor.dims.len() == 2 && tensor.name != "token_embd.weight")
            .map(|tensor| {
                let bytes = reader.tensor_data(tensor).unwrap();
                (
                    bytes.as_ptr() as usize - reader.bytes().as_ptr() as usize,
                    tensor.dims[0] as usize,
                    tensor.dims[1] as usize,
                )
            })
            .collect::<Vec<_>>()
    };
    let mut bytes = std::fs::read(&fixture.0).unwrap();
    for (offset, cols, rows) in locations {
        for row in 0..rows {
            for col in 0..cols {
                let value = (row + 1) as f32 / 512.0 + col as f32 / 4096.0;
                let start = offset + 4 * (row * cols + col);
                bytes[start..start + 4].copy_from_slice(&value.to_le_bytes());
            }
        }
    }
    std::fs::write(&fixture.0, &bytes).unwrap();
    let prepared = Prepared::open_blocked(Request {
        model_path: fixture.0.clone(),
        sha256: format!("{:x}", Sha256::digest(&bytes)),
        prompts: ["ABA".into(), "BAB".into()],
        context: 8,
        generated_tokens: 2,
    })
    .unwrap();
    let head = prepared.matrices.last().unwrap();
    assert_eq!(head.name, prepared.model.output_weight_name());
    let input = vec![1.0; head.cols];
    let expected = prepared
        .model
        .project_rows(&input, &head.name, |x, row| {
            Ok(x.iter()
                .zip(row)
                .fold(0.0, |sum, (&x, &w)| sum + x * f64::from(w)))
        })
        .unwrap();
    // Strictly increasing outputs make reversing or duplicating either half
    // observable, unlike the repeated-row full-size fixture.
    assert!(expected.windows(2).all(|pair| pair[0] < pair[1]));
    let plan = |part| {
        blocks::Plan::from_matrices(
            std::slice::from_ref(head),
            &prepared.request.sha256,
            prepared.request.context,
            part,
        )
        .unwrap()
    };
    let (first_plan, second_plan) = (plan(1), plan(2));
    let (mut first, mut second, _, _) = native_prepared_pair(
        &first_plan,
        &second_plan,
        block_cpu("BML_PROBE_CPU0", 0),
        block_cpu("BML_PROBE_CPU1", 1),
        "asymmetric-head-pair",
    )
    .unwrap();
    let (actual, trace) = native_pair(&mut first, &mut second, &head.name, &input).unwrap();
    assert_eq!(
        actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
    assert_ne!(
        trace["workers"][0]["output_sha256"],
        trace["workers"][1]["output_sha256"]
    );
    save_diagnostic(
        "native-asymmetric-head.json",
        &serde_json::json!({"source_sha256":prepared.request.sha256,
            "strictly_increasing_reference":true,"all_rows_match_bits":true,
            "pair":trace,"reference_logits_bits":expected.iter().map(|x|x.to_bits()).collect::<Vec<_>>()}),
    )
    .unwrap();
    first.finish().unwrap();
    second.finish().unwrap();
    native_generation_control(prepared);
}

fn native_generation_control(prepared: Prepared) {
    let outcome=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||->Result<serde_json::Value,String>{
        // Reject every unsupported complete projection before opening or running
        // the independent native reference, not just at worker preparation.
        for matrix in &prepared.matrices {
            native::profile(matrix.rows,matrix.cols)
                .map_err(|error| format!("native profile {}: {error}",matrix.name))?;
        }
        let reference=prepared.mapped_native_reference()?;
        let head=prepared.matrices.last().ok_or("missing head")?;
        let head_macs=head.rows.checked_mul(head.cols).ok_or("head MAC overflow")?;
        let total=prepared.matrices.iter().try_fold(0usize,|sum,m|m.rows.checked_mul(m.cols).and_then(|n|sum.checked_add(n)).ok_or("model MAC overflow"))?;
        let positions=prepared.request.prompts.iter().try_fold(0usize,|sum,p| {
            let ids=reference.vocab().encode(p).map_err(|e|e.to_string())?;
            sum.checked_add(ids.len()+prepared.request.generated_tokens-1).ok_or_else(|| "position overflow".to_owned())
        })?;
        let upper=(total-head_macs).checked_mul(positions).and_then(|n|head_macs.checked_mul(prepared.request.generated_tokens*2).and_then(|h|n.checked_add(h))).ok_or("session MAC overflow")?;
        if upper>native::MAX_ENGINE_MACS {return Err(format!("two-prompt native work upper bound {upper} exceeds lifetime MAC limit"));}
        let mut references=Vec::new();
        for (index,prompt) in prepared.request.prompts.iter().enumerate() {
            let result=session(&reference,prompt,&prepared.request,|ids,cache|reference.forward_cached(ids,cache));
            save_diagnostic(&format!("native-local-prompt-{index}.json"),&serde_json::to_value(&result).unwrap())?;
            references.push(result);
        }
        let cpu0=block_cpu("BML_PROBE_CPU0",0);let cpu1=block_cpu("BML_PROBE_CPU1",1);
        let mut full=block_worker::Remote::spawn(&selected_plan(&prepared,0)?,cpu0)?;
        let full_prepared=full.prepare_native_execution()?;
        let mut singles=Vec::new();
        for (index,prompt) in prepared.request.prompts.iter().enumerate() {
            let result=native_projected_session(&prepared.model,prompt,&prepared.request,"one",index,|name,input|native_one(&mut full,name,input));
            parity(&result,&references[index]);singles.push(result);
        }
        let full_loaded=full.receipt.clone();full.finish()?;
        let first_plan=selected_plan(&prepared,1)?;let second_plan=selected_plan(&prepared,2)?;
        let (mut first,mut second,first_prepared,second_prepared)=native_prepared_pair(&first_plan,&second_plan,cpu0,cpu1,"generation-pair")?;
        let mut pairs=Vec::new();
        for (index,prompt) in prepared.request.prompts.iter().enumerate() {
            let result=native_projected_session(&prepared.model,prompt,&prepared.request,"two",index,|name,input|native_pair(&mut first,&mut second,name,input));
            parity(&result,&references[index]);pairs.push(result);
        }
        let receipts=serde_json::json!([full_loaded,first.receipt,second.receipt]);first.finish()?;second.finish()?;
        Ok(serde_json::json!({"native_profile":native::PROFILE,"two_prompt_logical_MAC_upper_bound":upper,
            "local_reference":references,"one_worker":singles,"two_workers":pairs,
            "loaded_receipts":receipts,"prepared_receipts":[full_prepared,first_prepared,second_prepared],
            "all_logits_KV_ids_match_bits":true,"fresh_coordinator_KV_per_session":true,
            "worker_KV_state":false,"repetitions":1}))
    })).unwrap_or_else(|payload| {
        let message=payload.downcast_ref::<String>().map(String::as_str).or_else(||payload.downcast_ref::<&str>().copied()).unwrap_or("non-string panic");
        Err(format!("native generation failed: {message}"))
    });
    save_diagnostic("native-generation.json",&serde_json::json!({"admission":prepared.report,
        "result":outcome,"profile":"explicit native hybrid diagnostic; all projections including FFN native",
        "native_input_domain":"finite F64, distinct from legacy BML input bound in admission metadata",
        "full_symbolic_DAG":false,"production_changed":false,"throughput_claim":false})).unwrap();
    outcome.expect("native generation rejected; preserve stage reports and error");
}
