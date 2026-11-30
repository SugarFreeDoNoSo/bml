//! Opt-in, test-only CPU diagnostic. It does not modify the production worker.
#![cfg(target_os = "linux")]

#[allow(dead_code)]
#[path = "support/fragment_compute_probe.rs"]
mod probe;

use probe::{Engine, Matrix, Remote};
use serde_json::{json, Value};
use std::path::PathBuf;

const NAME: &str = "signed-3x4";
const INPUT: [f64; 4] = [-1.0, 2.0, -3.0, 0.5];

#[test]
#[ignore = "child process for the explicit CPU diagnostic"]
fn fragment_compute_child() {
    probe::child_main();
}

fn check(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), 3);
    assert_eq!(
        actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
    for (&a, e) in actual.iter().zip([-7.75, -3.25, 5.5]) {
        assert!(a.is_finite() && (a - e).abs() < 2e-7);
    }
}

fn local(engine: &mut Engine, repeats: u32, expected: &[f64]) -> Value {
    let start = probe::mono_ns();
    let measurement = engine.run(NAME, 0, &INPUT, repeats);
    let end = probe::mono_ns();
    check(&measurement.output, expected);
    json!({"mode":"local_preloaded", "outer_ns":end-start,
        "measurement":measurement})
}

fn single(worker: &mut Remote, repeats: u32, expected: &[f64]) -> Value {
    let start = probe::mono_ns();
    let exchange = worker.run(NAME, 0, &INPUT, repeats);
    let end = probe::mono_ns();
    check(&exchange.measurement.output, expected);
    json!({"mode":"single_worker_preloaded", "outer_ns":end-start,
        "exchange":exchange})
}

fn pair(
    first: &mut Remote,
    second: &mut Remote,
    repeats: u32,
    expected: &[f64],
    same_cpu: bool,
) -> Value {
    let start = probe::mono_ns();
    let (a, b) = std::thread::scope(|scope| {
        let task = scope.spawn(|| first.run(NAME, 1, &INPUT, repeats));
        let b = second.run(NAME, 2, &INPUT, repeats);
        (task.join().unwrap(), b)
    });
    let responses_done = probe::mono_ns();
    let recombine_start = probe::mono_ns();
    let combined: Vec<_> = a
        .measurement
        .output
        .iter()
        .chain(&b.measurement.output)
        .copied()
        .collect();
    let recombine_end = probe::mono_ns();
    check(&combined, expected);
    let ma = &a.measurement;
    let mb = &b.measurement;
    assert_eq!(ma.cpu_start, ma.cpu_end);
    assert_eq!(mb.cpu_start, mb.cpu_end);
    assert_eq!(ma.cpu_start == mb.cpu_start, same_cpu);
    let intersection = ma
        .wall_end_ns
        .min(mb.wall_end_ns)
        .saturating_sub(ma.wall_start_ns.max(mb.wall_start_ns));
    let union =
        (ma.wall_end_ns - ma.wall_start_ns) + (mb.wall_end_ns - mb.wall_start_ns) - intersection;
    let cpu_sum = ma.cpu_ns + mb.cpu_ns;
    // Diagnostic sensitivity, not a claimed formal bound on clock accuracy.
    let sensitivity: Vec<_> = [0u64, 100_000, 1_000_000, 5_000_000]
        .into_iter()
        .map(|margin| {
            json!({"margin_ns":margin,
            "positive_cpu_excess_ns":cpu_sum.saturating_sub(union+margin)})
        })
        .collect();
    json!({
        "mode":if same_cpu {"two_workers_same_cpu_control"} else {"two_workers_distinct_cpus"},
        "outer_ns":recombine_end-start,
        "responses_done_ns":responses_done-start,
        "recombination_ns":recombine_end-recombine_start,
        "compute_wall_intersection_ns":intersection,
        "compute_wall_union_ns":union,
        "compute_cpu_sum_ns":cpu_sum,
        "cpu_excess_ns":(cpu_sum as i128)-(union as i128),
        "excess_sensitivity":sensitivity,
        "compute_barrier_ns":ma.wall_end_ns.max(mb.wall_end_ns)-ma.wall_start_ns.min(mb.wall_start_ns),
        "fast_fragment_wait_ns":ma.wall_end_ns.abs_diff(mb.wall_end_ns),
        "request_pack_sum_ns":a.request_pack_ns+b.request_pack_ns,
        "response_pack_sum_ns":a.response_pack_ns+b.response_pack_ns,
        "response_decode_sum_ns":a.response_decode_ns+b.response_decode_ns,
        "workers":[a,b],
        "output":combined
    })
}

#[test]
#[ignore = "bounded repeated CPU diagnostic; explicitly invoke this exact test"]
fn measure_persistent_fragment_compute() {
    let output =
        PathBuf::from(std::env::var_os("BML_PROBE_OUTPUT_DIR").expect("evidence directory"));
    std::fs::create_dir_all(&output).unwrap();
    let matrices = [Matrix {
        name: NAME.into(),
        rows: 3,
        cols: 4,
        weights: vec![
            0.0, -1.0, 2.0, 0.5, 3.0, 0.0, -0.25, -2.0, -2.0, 4.0, 1.5, 0.0,
        ],
    }];
    let mut engine = Engine::new(&matrices);
    let expected = engine.run(NAME, 0, &INPUT, 1).output;
    check(&expected, &expected);
    let cpu0 = std::env::var("BML_PROBE_CPU0")
        .unwrap_or("0".into())
        .parse()
        .unwrap();
    let cpu1 = std::env::var("BML_PROBE_CPU1")
        .unwrap_or("1".into())
        .parse()
        .unwrap();
    assert_ne!(cpu0, cpu1);
    let mut first = Remote::spawn(&matrices, cpu0);
    let mut second = Remote::spawn(&matrices, cpu1);
    let mut same_core = Remote::spawn(&matrices, cpu0);
    let ready = json!([first.ready, second.ready, same_core.ready]);
    let calibration = engine.run(NAME, 0, &INPUT, 16);
    let duration = calibration.wall_end_ns - calibration.wall_start_ns;
    assert!(duration > 0);
    // One bounded calibration; freeze work before collecting all trial modes.
    let calibrated_repeats = ((40_000_000u64 * 16 / duration).clamp(8, 512) / 8 * 8) as u32;
    let fixed_repeats = std::env::var("BML_PROBE_REPEATS").ok();
    let repeats = fixed_repeats
        .as_deref()
        .map(|value| value.parse::<u32>().expect("fixed repetition count"))
        .unwrap_or(calibrated_repeats);
    assert!((8..=512).contains(&repeats) && repeats.is_multiple_of(8));
    for _ in 0..2 {
        local(&mut engine, repeats, &expected);
        single(&mut first, repeats, &expected);
        pair(&mut first, &mut second, repeats, &expected, false);
        pair(&mut first, &mut same_core, repeats, &expected, true);
    }
    let before = std::fs::read_to_string("/sys/fs/cgroup/cpu.stat").unwrap();
    let run_start = probe::mono_ns();
    let mut trials = Vec::new();
    for repetition in 0..9 {
        // Rotate modes to avoid assigning every early/late observation to one mode.
        for offset in 0..3 {
            let mut trial = match (repetition + offset) % 3 {
                0 => local(&mut engine, repeats, &expected),
                1 => single(&mut first, repeats, &expected),
                _ => pair(&mut first, &mut second, repeats, &expected, false),
            };
            assert!(trial["outer_ns"].as_u64().unwrap() < 2_000_000_000);
            trial["repetition"] = repetition.into();
            trials.push(trial);
        }
        assert!(probe::mono_ns() - run_start < 30_000_000_000);
    }
    for repetition in 0..3 {
        let mut trial = pair(&mut first, &mut same_core, repeats, &expected, true);
        trial["repetition"] = repetition.into();
        trials.push(trial);
    }
    let after = std::fs::read_to_string("/sys/fs/cgroup/cpu.stat").unwrap();
    let evidence = json!({
        "schema_version":1, "fixture":matrices, "inputs":INPUT,
        "processes":ready, "calibration":calibration, "frozen_repeats":repeats,
        "repeat_source":if fixed_repeats.is_some() {"explicit count from prior calibration"} else {"current bounded calibration"},
        "warmup_rounds_per_mode":2, "trials":trials,
        "cpu_stat_before":before, "cpu_stat_after":after,
        "profile":"unoptimized test build; instrumentation-only process harness",
        "notes":[
            "Production bml-worker has not been modified or instrumented.",
            "Each worker preloads every full/split graph, weight and buffer before READY.",
            "Execution spans include ValidatedGraph evaluator allocation and loop overhead.",
            "Clock resolutions are not formal accuracy bounds; excess margins are sensitivity analysis.",
            "CPU excess concerns execution work under the guest kernel accounting, not particular floating-point instructions.",
            "This is a projection diagnostic, not tokens/s or a cache measurement."
        ]
    });
    let path = output.join("compute-trials.json");
    std::fs::write(&path, serde_json::to_vec_pretty(&evidence).unwrap()).unwrap();
    println!(
        "compute diagnostic: repeats={repeats}, 27 main trials, 3 same-CPU controls; {}",
        path.display()
    );
}
