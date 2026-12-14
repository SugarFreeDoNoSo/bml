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

### Requirement: Concurrent text benchmark
The suite SHALL assign every prompt an independent sequence ID, position and history. Every decode round SHALL contain one token per active sequence, and SHALL stop submitting each sequence on end-of-generation or its configured limit.

#### Scenario: Synchronized generation
- **WHEN** two or four prompts finish prefill
- **THEN** generate in a shared batch and report time for prefill, aggregate decode throughput, throughput contribution by lane, p50 and p95 step latency, CPU time and major faults. Check 320 remote replies per processed token, and compare prefixes against available individual runs.

#### Scenario: Repeated owner
- **WHEN** two or more routed experts in a layer belong to one worker and activation reuse is enabled
- **THEN** send the first input vector once to that worker and reference its sequence ID for the remaining experts in that round. Reject invalid references, stale layers and invalid lengths.

### Requirement: Fragment cost attribution
The offline probe SHALL measure the size of the same sampled BMLX records with and without a shared One/Magma dictionary and with and without entropy coding.

#### Scenario: Reversible reconstruction
- **WHEN** probing quantized fragments
- **THEN** validate byte equality, include headers, code tables and dictionary costs, and keep uncompressed data when an entropy-coded frame would grow.
