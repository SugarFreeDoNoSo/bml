//! Separate packing/allocation/RSS and opt-in FMA experiment for native F32 projections.
//!
//! Keeps preparation/packing, copies, allocations, RSS vs payload, reuse,
//! invalidation, and execution strictly separated, and evaluates FMA under its
//! own numerical policy without conflating it with the exact non-FMA AVX path.
#![deny(unsafe_op_in_unsafe_fn)]

use bml_kernels::native_f32::{project, Backend, PackedHead};
use bml_kernels::native_f32_fma_experimental as fma_exp;
use std::{
    alloc::{GlobalAlloc, Layout, System},
    hint::black_box,
    sync::atomic::{AtomicUsize, Ordering},
    time::Instant,
};

struct MeasuredAllocator;

static CALLS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

fn record_alloc(size: usize) {
    CALLS.fetch_add(1, Ordering::Relaxed);
    BYTES.fetch_add(size, Ordering::Relaxed);
    let live = LIVE.fetch_add(size, Ordering::Relaxed) + size;
    PEAK.fetch_max(live, Ordering::Relaxed);
}

// SAFETY: every pointer and layout is forwarded unchanged to System; only atomic
// counters are updated. No callback allocates or reads user memory.
unsafe impl GlobalAlloc for MeasuredAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: caller supplies a valid Layout; System owns returned memory.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            record_alloc(layout.size());
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: same GlobalAlloc contract forwarded to System.
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            record_alloc(layout.size());
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: caller returns a live System allocation with its original layout.
        unsafe { System.dealloc(ptr, layout) };
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: caller meets GlobalAlloc realloc preconditions.
        let result = unsafe { System.realloc(ptr, layout, new_size) };
        if !result.is_null() {
            LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
            record_alloc(new_size);
        }
        result
    }
}

#[global_allocator]
static ALLOCATOR: MeasuredAllocator = MeasuredAllocator;

#[derive(Clone, Copy)]
struct AllocSnapshot {
    calls: usize,
    bytes: usize,
    live: usize,
}

#[derive(Clone, Copy)]
struct AllocDelta {
    ns: u128,
    allocation_calls: usize,
    requested_bytes: usize,
    peak_additional_live_bytes: usize,
    net_live_delta_bytes: isize,
}

fn snapshot() -> AllocSnapshot {
    AllocSnapshot {
        calls: CALLS.load(Ordering::Relaxed),
        bytes: BYTES.load(Ordering::Relaxed),
        live: LIVE.load(Ordering::Relaxed),
    }
}

fn begin() -> (Instant, AllocSnapshot) {
    let before = snapshot();
    PEAK.store(before.live, Ordering::Relaxed);
    (Instant::now(), before)
}

fn finish(start: (Instant, AllocSnapshot)) -> AllocDelta {
    let ns = start.0.elapsed().as_nanos();
    let after = snapshot();
    let peak = PEAK.load(Ordering::Relaxed).saturating_sub(start.1.live);
    let net_live_delta_bytes = after.live as isize - start.1.live as isize;
    AllocDelta {
        ns,
        allocation_calls: after.calls - start.1.calls,
        requested_bytes: after.bytes - start.1.bytes,
        peak_additional_live_bytes: peak,
        net_live_delta_bytes,
    }
}

fn read_proc_status_bytes(key: &str) -> Option<u64> {
    let content = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix(key) {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return kb.checked_mul(1024);
        }
    }
    None
}

fn opt_u64_json(v: Option<u64>) -> String {
    match v {
        Some(n) => n.to_string(),
        None => "null".to_string(),
    }
}

fn synthetic_weights(rows: usize, cols: usize) -> Vec<u8> {
    let palette: [f32; 8] = [
        -0.0,
        0.125,
        -0.25,
        0.5,
        -0.75,
        2.0f32.powi(-23),
        f32::from_bits(1),
        1.0,
    ];
    let mut raw = Vec::with_capacity(rows * cols * 4);
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15 ^ ((rows as u64) << 16) ^ (cols as u64);
    for _ in 0..(rows * cols) {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let value = palette[((state >> 56) as usize) & 7];
        raw.extend_from_slice(&value.to_le_bytes());
    }
    raw
}

fn synthetic_input(cols: usize) -> Vec<f32> {
    (0..cols)
        .map(|c| [1.0f32, -0.5, 0.25, 1.0 + 2.0f32.powi(-23), -0.125][c % 5])
        .collect()
}

fn bits_checksum(values: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &v in values {
        h ^= u64::from(v.to_bits());
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn report_json(report: &fma_exp::FmaDivergenceReport, groups: usize, scalar_rows: usize) -> String {
    let first = match report.first_divergence {
        None => "null".to_string(),
        Some(d) => format!(
            "{{\"row\":{},\"exact_bits\":{},\"fma_bits\":{},\"abs_diff_f64\":{:.17e}}}",
            d.row, d.exact_bits, d.fma_bits, d.abs_diff_f64
        ),
    };
    format!(
        "{{\"total_outputs\":{},\"exact_bit_matches\":{},\"finite_bit_divergences\":{},\"non_finite_bit_divergences\":{},\"is_bit_exact\":{},\"vector_groups\":{},\"scalar_rows\":{},\"first_divergence\":{}}}",
        report.total_outputs,
        report.exact_bit_matches,
        report.finite_bit_divergences,
        report.non_finite_bit_divergences,
        report.is_bit_exact(),
        groups,
        scalar_rows,
        first
    )
}

#[derive(Clone, Copy)]
enum Variant {
    Scalar,
    AvxRowMajor,
    AvxPacked,
    AvxFmaExperimental,
    AvxPackedFmaExperimental,
}

impl Variant {
    fn name(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::AvxRowMajor => "avx_row_major",
            Self::AvxPacked => "avx_packed",
            Self::AvxFmaExperimental => "avx_fma_experimental",
            Self::AvxPackedFmaExperimental => "avx_packed_fma_experimental",
        }
    }

    fn run_once(
        self,
        raw: &[u8],
        packed: &PackedHead,
        input: &[f32],
        out: &mut [f32],
    ) -> (usize, usize) {
        match self {
            Self::Scalar => {
                let w = project(raw, input, out, Backend::Scalar).unwrap();
                (w.vector_groups, w.scalar_rows)
            }
            Self::AvxRowMajor => {
                let w = project(raw, input, out, Backend::Avx).unwrap();
                (w.vector_groups, w.scalar_rows)
            }
            Self::AvxPacked => {
                let w = packed.run(input, out).unwrap();
                (w.vector_groups, w.scalar_rows)
            }
            Self::AvxFmaExperimental => {
                let w = fma_exp::project(raw, input, out).unwrap();
                (w.vector_groups, w.scalar_rows)
            }
            Self::AvxPackedFmaExperimental => {
                let w = fma_exp::run_packed(packed, input, out).unwrap();
                (w.vector_groups, w.scalar_rows)
            }
        }
    }
}

fn main() {
    // Positive allocator control: verify MeasuredAllocator observes alloc and dealloc.
    let ctrl_before = snapshot();
    let ctrl_buf = black_box(vec![0u8; black_box(4096)]);
    let ctrl_live = snapshot();
    assert!(ctrl_live.calls > ctrl_before.calls);
    assert!(ctrl_live.live >= ctrl_before.live + 4096);
    drop(ctrl_buf);
    assert_eq!(snapshot().live, ctrl_before.live);

    let avx_available = Backend::Avx.available();
    let fma_available = fma_exp::FmaMode::AvxFma.available();
    let repetitions: usize = 7;

    // Task 3.1: failure-before-allocation, reuse, and invalidation lifecycle checks.
    let lifecycle_rows = 259usize;
    let lifecycle_cols = 64usize;
    let lifecycle_raw = synthetic_weights(lifecycle_rows, lifecycle_cols);
    let lifecycle_input = synthetic_input(lifecycle_cols);
    let lifecycle_payload = lifecycle_raw.len();

    let s_short = begin();
    let short_err = PackedHead::new(
        &lifecycle_raw,
        lifecycle_cols,
        lifecycle_rows,
        lifecycle_payload - 1,
    )
    .is_err();
    let d_short = finish(s_short);
    assert!(short_err);

    let s_overflow = begin();
    let overflow_err = PackedHead::new(&[], usize::MAX / 4 + 1, 2, usize::MAX).is_err();
    let d_overflow = finish(s_overflow);
    assert!(overflow_err);

    let mut reuse_out = vec![0.0f32; lifecycle_rows];
    let live_before_pack = snapshot().live;
    let s_pack = begin();
    let lifecycle_packed = PackedHead::new(
        &lifecycle_raw,
        lifecycle_cols,
        lifecycle_rows,
        lifecycle_payload,
    )
    .unwrap();
    let d_pack = finish(s_pack);
    let reserved_bytes = lifecycle_packed.bytes();
    let mut reuse_alloc_calls = 0usize;
    let mut reuse_requested_bytes = 0usize;
    let mut reuse_runs = 0usize;
    let mut reuse_checksums_equal = true;
    let mut first_checksum = None;
    if avx_available {
        for _ in 0..4 {
            let s_reuse = begin();
            let _ = lifecycle_packed
                .run(black_box(&lifecycle_input), black_box(&mut reuse_out))
                .unwrap();
            let d_reuse = finish(s_reuse);
            reuse_alloc_calls += d_reuse.allocation_calls;
            reuse_requested_bytes += d_reuse.requested_bytes;
            reuse_runs += 1;
            let chk = bits_checksum(&reuse_out);
            match first_checksum {
                None => first_checksum = Some(chk),
                Some(prev) => {
                    if prev != chk {
                        reuse_checksums_equal = false;
                    }
                }
            }
        }
    }
    drop(lifecycle_packed);
    let live_after_drop = snapshot().live;
    let live_delta_after_drop = live_after_drop as isize - live_before_pack as isize;

    // Task 3.4: genuine 32-bit FMA divergence control.
    let fma_ctrl = fma_exp::f32_fma_divergence_control();

    let mut variants = vec![Variant::Scalar];
    if avx_available {
        variants.push(Variant::AvxRowMajor);
        variants.push(Variant::AvxPacked);
    }
    if fma_available {
        variants.push(Variant::AvxFmaExperimental);
        variants.push(Variant::AvxPackedFmaExperimental);
    }

    let shapes: [(&str, usize, usize, usize); 3] = [
        ("small_259x64", 259, 64, 200),
        ("medium_4096x288", 4096, 288, 10),
        ("stories15m_head_32000x288", 32000, 288, 2),
    ];

    println!("{{");
    println!("  \"arch\": \"{}\",", std::env::consts::ARCH);
    println!("  \"os\": \"{}\",", std::env::consts::OS);
    println!("  \"repetitions\": {repetitions},");
    println!("  \"avx_available\": {avx_available},");
    println!("  \"fma_available\": {fma_available},");
    println!("  \"fma_policy\": \"{}\",", fma_exp::NUMERICAL_POLICY);
    println!("  \"allocator_positive_control_ok\": true,");
    println!(
        "  \"fma_divergence_control\": {{\"separate_bits\":{},\"fused_bits\":{},\"report\":{}}},",
        fma_ctrl.separate_bits,
        fma_ctrl.fused_bits,
        report_json(&fma_ctrl.report, 0, 1)
    );
    println!("  \"lifecycle_contracts\": {{");
    println!(
        "    \"budget_short_by_one\": {{\"rejected\":true,\"payload_bytes\":{},\"allocation_calls\":{},\"requested_bytes\":{},\"peak_additional_live_bytes\":{},\"net_live_delta_bytes\":{}}},",
        lifecycle_payload,
        d_short.allocation_calls,
        d_short.requested_bytes,
        d_short.peak_additional_live_bytes,
        d_short.net_live_delta_bytes
    );
    println!(
        "    \"shape_overflow\": {{\"rejected\":true,\"allocation_calls\":{},\"requested_bytes\":{},\"peak_additional_live_bytes\":{},\"net_live_delta_bytes\":{}}},",
        d_overflow.allocation_calls,
        d_overflow.requested_bytes,
        d_overflow.peak_additional_live_bytes,
        d_overflow.net_live_delta_bytes
    );
    println!(
        "    \"pack_reuse_invalidation\": {{\"payload_bytes\":{lifecycle_payload},\"reserved_bytes\":{reserved_bytes},\"pack_allocation_calls\":{},\"pack_requested_bytes\":{},\"pack_peak_additional_live_bytes\":{},\"pack_net_live_delta_bytes\":{},\"reuse_runs\":{reuse_runs},\"reuse_allocation_calls\":{reuse_alloc_calls},\"reuse_requested_bytes\":{reuse_requested_bytes},\"reuse_checksums_equal\":{reuse_checksums_equal},\"live_delta_after_drop_bytes\":{live_delta_after_drop}}}",
        d_pack.allocation_calls,
        d_pack.requested_bytes,
        d_pack.peak_additional_live_bytes,
        d_pack.net_live_delta_bytes
    );
    println!("  }},");
    println!("  \"workloads\": [");

    for (w_idx, &(name, rows, cols, eval_iters)) in shapes.iter().enumerate() {
        if w_idx != 0 {
            println!("    ,");
        }
        let raw = synthetic_weights(rows, cols);
        let input = synthetic_input(cols);
        let payload_bytes = raw.len();

        // Separate preparation / packing / copy / RSS measurements.
        let mut prep_json = Vec::with_capacity(repetitions);
        let mut kept_packed: Option<PackedHead> = None;
        for rep in 0..repetitions {
            let rss_before = read_proc_status_bytes("VmRSS:");
            let hwm_before = read_proc_status_bytes("VmHWM:");
            let live_before = snapshot().live;
            let s = begin();
            let head = PackedHead::new(black_box(&raw), cols, rows, payload_bytes).unwrap();
            let delta = finish(s);
            let reserved = head.bytes();
            let rss_live = read_proc_status_bytes("VmRSS:");
            let hwm_live = read_proc_status_bytes("VmHWM:");
            if rep + 1 == repetitions {
                kept_packed = Some(head);
            } else {
                drop(head);
            }
            let live_after = if rep + 1 == repetitions {
                None
            } else {
                Some(snapshot().live as isize - live_before as isize)
            };
            let drop_delta = match live_after {
                Some(v) => v.to_string(),
                None => "null".to_string(),
            };
            prep_json.push(format!(
                "{{\"ns\":{},\"payload_bytes\":{payload_bytes},\"reserved_bytes\":{reserved},\"copied_weight_bytes\":{payload_bytes},\"allocation_calls\":{},\"requested_bytes\":{},\"peak_additional_live_bytes\":{},\"net_live_delta_bytes\":{},\"live_delta_after_drop_bytes\":{drop_delta},\"vm_rss_before_bytes\":{},\"vm_rss_while_live_bytes\":{},\"vm_hwm_before_bytes\":{},\"vm_hwm_while_live_bytes\":{}}}",
                delta.ns,
                delta.allocation_calls,
                delta.requested_bytes,
                delta.peak_additional_live_bytes,
                delta.net_live_delta_bytes,
                opt_u64_json(rss_before),
                opt_u64_json(rss_live),
                opt_u64_json(hwm_before),
                opt_u64_json(hwm_live),
            ));
        }
        let packed = kept_packed.unwrap();

        // Exact scalar reference + numerical parity / divergence reports for every active variant.
        let mut ref_out = vec![0.0f32; rows];
        let _ = Variant::Scalar.run_once(&raw, &packed, &input, &mut ref_out);
        let mut parity_entries = Vec::with_capacity(variants.len());
        let mut scratch_out = vec![0.0f32; rows];
        for &variant in &variants {
            let (groups, scalar_rows) = variant.run_once(&raw, &packed, &input, &mut scratch_out);
            let report = fma_exp::compare_against_exact(&ref_out, &scratch_out).unwrap();
            parity_entries.push(format!(
                "\"{}\": {}",
                variant.name(),
                report_json(&report, groups, scalar_rows)
            ));
        }

        // Execution measurements with alternating variant order across repetitions.
        let mut samples_by_variant: Vec<Vec<String>> =
            vec![Vec::with_capacity(repetitions); variants.len()];
        for rep in 0..repetitions {
            let indices: Vec<usize> = if rep.is_multiple_of(2) {
                (0..variants.len()).collect()
            } else {
                (0..variants.len()).rev().collect()
            };
            for idx in indices {
                let variant = variants[idx];
                let s = begin();
                let mut checksum = 0u64;
                for _ in 0..eval_iters {
                    let _ = variant.run_once(
                        black_box(&raw),
                        black_box(&packed),
                        black_box(&input),
                        black_box(&mut scratch_out),
                    );
                    checksum = checksum.wrapping_add(bits_checksum(&scratch_out));
                }
                let delta = finish(s);
                let per_eval_ns = delta.ns as f64 / eval_iters as f64;
                samples_by_variant[idx].push(format!(
                    "{{\"rep\":{rep},\"order\":\"{}\",\"ns\":{},\"per_eval_ns\":{per_eval_ns:.2},\"allocation_calls\":{},\"requested_bytes\":{},\"peak_additional_live_bytes\":{},\"checksum\":{checksum}}}",
                    if rep.is_multiple_of(2) { "forward" } else { "reverse" },
                    delta.ns,
                    delta.allocation_calls,
                    delta.requested_bytes,
                    delta.peak_additional_live_bytes,
                ));
            }
        }

        println!("    {{");
        println!("      \"name\": \"{name}\",");
        println!("      \"rows\": {rows},");
        println!("      \"cols\": {cols},");
        println!("      \"payload_bytes\": {payload_bytes},");
        println!("      \"eval_iters_per_sample\": {eval_iters},");
        println!("      \"preparation_samples\": [");
        for (i, line) in prep_json.iter().enumerate() {
            let comma = if i + 1 == prep_json.len() { "" } else { "," };
            println!("        {line}{comma}");
        }
        println!("      ],");
        println!(
            "      \"parity_vs_scalar\": {{{}}},",
            parity_entries.join(", ")
        );
        println!("      \"execution_backends\": [");
        for (idx, variant) in variants.iter().enumerate() {
            let b_comma = if idx + 1 == variants.len() { "" } else { "," };
            println!("        {{");
            println!("          \"backend\": \"{}\",", variant.name());
            println!("          \"samples\": [");
            for (si, sline) in samples_by_variant[idx].iter().enumerate() {
                let s_comma = if si + 1 == samples_by_variant[idx].len() {
                    ""
                } else {
                    ","
                };
                println!("            {sline}{s_comma}");
            }
            println!("          ]");
            println!("        }}{b_comma}");
        }
        println!("      ]");
        println!("    }}");

        drop(packed);
    }

    println!("  ]");
    println!("}}");
}
