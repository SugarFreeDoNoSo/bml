## ADDED Requirements

### Requirement: Remote expert evaluation
The Qwen4 adapter SHALL preserve all 40 layers and dispatch all eight routed experts per token per layer to either 4 or 16 resident workers without fallback.

#### Scenario: Successful dispatch
- **WHEN** all 10,240 experts have complete quantized gate, up and down projections
- **THEN** each worker shall own an equal share of the experts and each response shall match the selected expert and request sequence.

#### Scenario: Bad worker data
- **WHEN** row coverage, type, reply identity or finiteness checks fail
- **THEN** the run shall fail before its measurements are accepted.

### Requirement: Validated decode timing
The benchmark SHALL compare local and distributed greedy output and measure actual decode independently from prefill.

#### Scenario: Publish throughput
- **WHEN** all nine warm-up positions match reference IDs and logits within tolerance
- **THEN** publish three samples of the selected length (8 or 64 steps), tokens, prefill time, wall time for decode and participation per worker, with aggregate tokens divided by aggregate seconds.

### Requirement: One computation thread per worker
The four-worker deployment SHALL allocate one vCPU per worker and check the thread count after loading and before exit.

#### Scenario: Four-worker run
- **WHEN** each of four tasks has loaded 2,560 experts and reports one thread
- **THEN** the coordinator shall time three 64-step continuations after validating the nine-position warm-up and shall fail on incomplete replies.
