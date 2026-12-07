# Reproduce the complete layer-0 MoE check

Use an unused directory on a filesystem with sparse-file support. The preparation command reads the pinned official shard with verified HTTP 206 responses of at most 1 MiB, then stores only the header, normalization, router and selected expert ranges. The sparse file's logical length preserves Safetensors offsets. A completed acquisition writes `ready.json`. The checker requires this manifest and rejects routing outside the acquired set.

```sh
export OPENBLAS_NUM_THREADS=1
python3 tools/prepare_bmlx_20b_layer.py /tmp/bmlx-layer-check
python3 tools/check_bmlx_20b_layer.py /tmp/bmlx-layer-check
python3 -m unittest discover -s tools -p 'test_bmlx*.py'
```

Inputs represent two post-attention residual vectors with element i equal to ((i × multiplier mod 101) − 50) / 64, using multipliers 37 and 19. Compute the post-attention RMSNorm with checkpoint scale and epsilon 1e-5. Select four experts by router logits and softmax over the selected logits. For each expert, project every gate/up row, add bias, take interleaved gate and linear channels, apply the checkpoint's clamped SwiGLU (alpha 1.702, limit 7, linear offset 1), project all down rows and add bias. Weight the four outputs and add the residual input.

The candidate uses the local BMLX stage, Python binary64 accumulation and one range per block per worker invocation. The NumPy FP32 reference separately computes normalization, routing, activation, mixing and residual and decodes 16-row slabs directly from the original Safetensors byte planes. Its MXFP4 decoder derives E2M1 magnitudes from the exponent and mantissa. No reference projection reads BMLX. Both paths use the same source ranges. This compares the checkpoint math across precisions; hardware-specific BF16 rounding and an end-to-end tokenizer/model run are outside this measurement.

Acceptance requires identical ordered top four, finite outputs and per-element absolute error at most 0.001 + 0.01 × |reference|, fixed before measurement. The checker applies this to the complete MoE contribution and to all 2880 residual outputs. Each of the eight projections per input rereads and recomputes its first block, resubmits the duplicate and reverses the other deliveries. Replay must reconstruct the identical projection. Separate fixture tests cover missing or conflicting results.

The results file records successful acquisition body bytes and elapsed time, local packing time, and per-projection BMLX bytes, index bytes, peak process RSS, replay bytes and timing. Layer time sums local candidate sections, excluding acquisition, packing, reference computation and the injected replay check. It includes normalization, routing, gate and down projections, activations and mixing. RSS is a process lifetime high-water mark including the checker, reference and temporaries. It does not isolate L1 or per-worker residency.

## Observed results

The recorded run in layer-results.json passed both inputs. The ordered expert IDs were (4, 9, 21, 26) and (13, 6, 1, 29). Maximum absolute output errors were 0.000401176 and 0.000329821. Local layer times were 9.328 s and 10.870 s. Repository tests ran concurrently, so these are individual observations under load. Peak checker RSS was 36,368 KiB. Each input dispatched 2,160 blocks containing 52,876,800 valid bytes, 25,920 header bytes and zero padding. Each index set occupied 462,252 bytes. Eight additional block reads per input transferred 196,480 bytes in the replay check, with zero change to any partial projection output. Aggregate acquisition of the union of selected data used 106,104,232 successful HTTP body bytes in 133 ranges.

This completes the numerical check for layer 0 on the two specified activations. A larger-model run requires a separate decision.
