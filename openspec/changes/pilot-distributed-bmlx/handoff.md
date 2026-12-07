# Distributed BMLX handoff

[Resultados CPU y comparación con GPU a igual coste](resultados-cpu-gpu.md):
mediciones locales, precios de Ohio, umbral de rendimiento y estado del preflight.

The local reference covers two deterministic inputs to the first 20b MoE sublayer. Both routes and outputs passed the independent FP32 check. Rust covers the projections; the whole-sublayer resident CPU cache control uses Python. The L4, optional RTX 3050 parity check and cloud microprobe require independent execution. This branch contains reproducible methods and grants no authority to provision resources.

From the repository root, use an empty fixture path and the pinned Rust toolchain:

```sh
export OPENBLAS_NUM_THREADS=1
mkdir -p target
f=target/expert-layout-fixture
python3 tools/prepare_bmlx_20b_layer.py "$f"
python3 tools/check_bmlx_20b_layer.py "$f"
python3 tools/compare_bmlx_expert_layout.py "$f" prepare
python3 tools/bmlx_l4.py prepare "$f"
(cd "$f" && sha256sum -c ../../openspec/changes/pilot-distributed-bmlx/l4-fixtures.sha256)
python3 tools/test_bmlx_l4_fixture.py "$f"
```

Follow [CPU and L4 comparison](ec2-comparison.md) for the host-to-host schedules, resident timing and transfer controls. On a single visible RTX 3050 with sm_86 and torch 2.5.1+cu124, use the same verified files and run
`CUBLAS_WORKSPACE_CONFIG=:4096:8 python3 tools/bmlx_l4.py parity-3050 "$f"`.
Both routes must pass with finite outputs and residual deltas at atol 0.001 and rtol 0.01. This mode ends before timing.

The [microprobe](microprobe.md) has its own offline build, loopback tests and hash manifest. Check private limits, current pricing, permissions and cleanup independently before considering cloud execution. Full-model and 120b inference remain outside the validated scope.
