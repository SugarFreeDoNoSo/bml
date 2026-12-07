# Phase 1 · MoE 0 on CPU and L4 in Ohio

Two fixed post-attention inputs from the pinned 20b fixture, batch one. Include RMSNorm, routing, four gate/up and down projections, biases, activation, mixture and residual. Attention, embedding, sampling, other layers, token latency, 120b and the Lambda campaign are outside this measurement.

## Local artifacts and parity

Run from the isolated checkout, with the original prepared fixture and its projection packs. Preserve sparse files with GNU tar --sparse. Verify the archive digest after transport before extracting into an empty directory. The two compact NPZ files alone suffice as data for the GPU. Use the exact committed scripts in both images. Preserve build hash, Cargo.lock, CPU flags, OS, AMI, compiler, Python/NumPy/PyTorch versions, CUDA driver, BLAS thread count and nvidia-smi output with the results.

```sh
export OPENBLAS_NUM_THREADS=1
f=target/expert-layout-fixture
python3 -B tools/bmlx_l4.py prepare "$f"
(cd "$f" && sha256sum -c ../../openspec/changes/pilot-distributed-bmlx/l4-fixtures.sha256)
python3 -B tools/test_bmlx_l4_fixture.py "$f"
cargo build --release --locked -p bml-worker --example bmlx_projection
python3 -B tools/check_bmlx_20b_layer.py "$f" --rust-worker target/release/examples/bmlx_projection
# After both parity gates, repeat for CPU measurements and save the second JSON.
python3 -B tools/check_bmlx_20b_layer.py "$f" --rust-worker target/release/examples/bmlx_projection
python3 -B tools/compare_bmlx_expert_layout.py "$f" expert --input 0
python3 -B tools/compare_bmlx_expert_layout.py "$f" expert --input 1
# GPU host only: pin torch 2.5.1+cu124, compatible driver, disable TF32.
CUBLAS_WORKSPACE_CONFIG=:4096:8 python3 -B tools/bmlx_l4.py gpu "$f"
```

The CPU primary numbers are the summed eight Rust resident MXFP4 projections, one worker, FP64 ordered reduction, five recorded rounds. Report group 8 combined and hot kernel separately as in rust-projection.md. The mixed Python/Rust checker launches a process per projection and runs repeated inner measurements. Its total wall time includes that overhead. For a complete CPU sublayer wall-time comparator use the explicitly labeled Python resident fallback above, reporting its own load and execution separately. Do not divide that number into the L4 result to claim a Rust speedup.

CUDA pre-expands original packed E2M1 nibbles and E8M0 scales into dense FP32 once per route on the GPU. The independent reference reads source planes by slabs and accumulates FP32 on CPU. Fixed gates are exact route, finite values and elementwise atol 0.001 / rtol 0.01 for output and residual delta, on both inputs before reporting any inference timing. PyTorch eager torch.mv dispatches the installed CUDA GEMV implementation; record an untimed profiler trace separately if an exact device kernel symbol is required. Resident execution includes router top-4 transfer to host for expert dispatch, synchronization and allocations. Ten wall-clock samples follow one warmup. Ten separate CUDA-event samples sum only the eight matrix-vector multiplies. Keep wall and device timings distinct. Record raw arrays and medians. Load covers opening NPZ, copying, decoding and synchronizing; file integrity scan and device discovery precede it, so cache may be warm. Expanded matrices use 398,131,200 bytes per route; both routes stay resident, plus scales, indices, activations, biases and CUDA allocator workspace. Host peak RSS and GPU allocated/reserved peaks are process-wide. CPU temporaries include block partials and ordered gather.

## Operational estimate and launch gates

Read-only Ohio preflight, 2026-12-07 (AWS MCP): Service Quotas returned
16 Standard and 0 G/VT On-Demand vCPUs. EC2 returned no pending or running
instances, three default subnets with public-IP assignment, no VPC endpoints,
and a single route table with local and internet-gateway routes only. There
were no account-owned AMIs. The G6 and C7i offerings checked were listed in
all three AZs; this does not establish capacity or a usable private artifact
path. The L4 quota and private-network gates were not met. No resources
were provisioned and no CUDA or billing result was collected.

Use the current regional price list for both instance types, boot volumes, storage, requests, logs, transfer and cleanup. Reconcile the proposed upper bound with the private ledger before starting.

1. Confirm connected account, region, available Standard On-Demand vCPUs >=8 and G/VT On-Demand vCPUs >=4 after existing use. Check SKU offering, AZ/subnet and actual start result. Quota and dry-run do not prove available capacity.
2. Pin bootable x86_64 AMIs with preinstalled offline dependencies, matching GPU driver and torch build. Confirm private subnet, no public IP or inbound SG rules, IMDSv2, encrypted delete-on-termination disks and private artifact read/results write scoped to one prefix. Verify existing private S3/management path and authorized control-plane terminate/list/delete permissions. Preflight must demonstrate independent external deadline control even if guest never boots.
3. Assign unique run ID, record resource IDs and baseline, set instance-initiated shutdown to terminate. Arm external watchdog before each creation; target guest shutdown by 90 min, controller termination by 110 min, verify by 120 min. Use one launch per type, sequentially. Abort on incompatible image, parity mismatch, capacity failure, unreachable private path, insufficient balance or uncleared resources. Never substitute another SKU or retry a failed campaign automatically. Budget alerts do not impose a stop.
4. Save bounded result JSON and checksums privately. Terminate each instance, wait for terminated state and confirm tagged volume and ENI removal before advancing. Delete only run-owned residual disks, security group if created and temporary objects including versions/delete markers and bounded temporary logs. Re-list by run ID and recorded IDs, confirm zero residual billable resources, preserve cleanup evidence and later reconcile the bill. Keep the 36-attempt Lambda campaign unchanged.

## Cross-host cache control

Run `OPENBLAS_NUM_THREADS=1 python3 -B tools/bmlx_l4.py cpu-cache target/expert-layout-fixture` on the CPU host and the GPU command above on L4. For each mode both disjoint routes stay resident. Use A repeated, then B repeated, then alternating A/B, each with two excluded warmups and ten measured host-input to host-output calls. No cache flush. Report raw samples per sequence; the alternating sequence has five samples per input. CPU runs the validated serial Python BMLX fallback for this whole-sublayer control. The Rust projection-only comparison remains a distinct result. GPU includes per-call activation host-to-device, route IDs device-to-host and output device-to-host. Blocking host copies complete before the timer stops. Report resident-device wall time, the eight GEMV CUDA events and paired standalone activation-sized H2D/D2H control samples separately. These controls use the actual data shape but do not attribute router synchronization or sum to whole-call time.

BMLX per route: 52,971,840 B including stored headers and BF16 biases (50.517 MiB); two disjoint routes use 105,943,680 B (101.036 MiB). The FP32 matrices occupy 398,131,200 B per route (379.6875 MiB), excluding 138,240 B of expanded FP32 expert biases. GPU reports matrix footprint from tensor sizes. Record sysfs level, kind, size and shared CPU list, /proc/cpuinfo and CUDA L2 when exposed. For missing GPU L2 metadata use deviceQuery on the actual L4. Cache visibility and footprint alone cannot establish hits. If CPU affinity or topology changes, record it.

Transfer only the versioned code and checked fixtures in the private staging prefix. For a compact CPU bundle, from the fixture directory:
```sh
tar --sparse -cf ../phase1-cpu.tar selected.sparse ready.json layout expert-*
sha256sum ../phase1-cpu.tar
```
GPU needs only the two l4-input NPZ files plus the same checkout and its hash manifest. Verify all checksums before benchmarking. Use separate one-time result keys for each host. Stop on mismatched hashes.

Offline preparation used CPython 3.12.16, NumPy 2.3.5, one OpenBLAS thread, and the existing release binary of bmlx_projection. The two fixture hashes are in l4-fixtures.sha256. The local CPU transport tar SHA-256 is 58baadd95d240bebed6bff0c9214d6a5a3a09d90326f177f92e8ecc5a6cb2c0e and release worker SHA-256 is 395ca2f1f018df3069a6e413c52a146b605715500c4ca8120f256c0ede3d8614. The fixture test also verifies 52,876,800 B of source block/scale planes and 398,131,200 B of materialized FP32 matrices for each route. The CPU BMLX representation adds 69,120 B of BF16 biases and 25,920 B of block headers. In the local sandbox sysfs cache topology was unavailable; /proc/cpuinfo reported 266240 KB and Intel Xeon Platinum 8573C. Obtain fresh metadata on each Ohio host. Local timings are diagnostic and can include scheduling noise from verification on the same machine.
