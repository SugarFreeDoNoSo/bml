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

### Requirement: Group expert calls by worker
The adapter SHALL place the routed jobs of up to two activation rows in one bounded request per participating worker and preserve the original router order when scattering replies.

#### Scenario: Non-contiguous input and reversed order
- **WHEN** two rows use different activations, tensor strides and routing orders
- **THEN** each evaluated slot shall use the corresponding row, return exactly once and reach the correct destination. The worker shall reject invalid lengths, repeated slot indices and misrouted requests.

### Requirement: Fixed long generation
The adapter SHALL support independent fixed-length trials of 1,024 and 2,048 decode steps per sequence and record suppressed end-of-generation choices.

#### Scenario: Two sequences and long context
- **WHEN** fixed-length mode is active for a two-sequence test
- **THEN** both lanes must complete the requested decode steps with one additional token from the prompt, 320 expert replies per processed token and a timing record every 256 rounds.

### Requirement: Reversible macro prediction
The offline experiment SHALL evaluate a One/Magma predictor on Q4_K parameters, encode residues, include the serialized program and compare with arithmetic and entropy-only controls.

#### Scenario: Reconstruct original matrices
- **WHEN** the archive of sampled matrices is decoded
- **THEN** the full input must match byte for byte, including headers, and malformed or incomplete rows shall be rejected.

### Requirement: Bounded weight transport and grouped plan
The benchmark SHALL support 24, 256 and 1024 KiB weight records including headers, keep activation records within 24 KiB and send the busiest participating owner first in grouped mode.

#### Scenario: Reassemble a Q4_K projection
- **WHEN** a complete projection is transported with each supported limit
- **THEN** reconstruct identical quantized bytes with complete row coverage and reject oversized records for each message kind.

### Requirement: Shared expert bank
The suite SHALL provide a single-process mode using the GGML threads and the same expert kernel as TCP.

#### Scenario: Local batch
- **WHEN** multiple lanes share a resident bank
- **THEN** evaluate each routed slot once, check 320 evaluations per processed token, report per-thread participation and zero transport requests, and leave the remote operator timing fraction undefined.

### Requirement: Optional bulk transfer
The TCP coordinator SHALL optionally bundle validated weight records for a single destination in envelopes of at most 256 MiB including headers. The receiver SHALL stream each record to the resident bank without allocating the envelope.

#### Scenario: Oversized, malformed or incomplete bundle
- **WHEN** a record exceeds the remaining payload, targets the wrong worker, contains a nested envelope, or leaves unconsumed bytes
- **THEN** reject the transfer before acknowledging the bank.

### Requirement: Offline artifact compilation and direct S3 loading
The Qwen4 adapter SHALL support an offline expert compiler, independent publication and inference from a pinned immutable manifest. The coordinator SHALL send only the manifest digest and routing assignment for weight initialization. The historical control keeps using GGUF for the remaining components.

#### Scenario: Publish a complete bank
- **WHEN** compiling the verified Q4_K_M shards for four workers
- **THEN** emit 17 BMLX bundles per worker of at most 256 MiB per object, preserve quantized rows, include lengths and SHA-256 digests and publish the manifest after the objects.

#### Scenario: Reuse the same artifacts
- **WHEN** a new group of workers connects with a pinned manifest
- **THEN** each worker shall GET the manifest and only its assigned bundles from S3 and stream them into its own expert bank. The coordinator shall wait for all acknowledgements and report elapsed time, bytes, object counts and per-worker metrics.

#### Scenario: Reject a bad artifact
- **WHEN** the topology, assignment, manifest, body length, hash or row coverage is invalid
- **THEN** the worker shall exit without acknowledging readiness. The coordinator shall not silently rebuild or transfer weights over TCP.

### Requirement: Self-contained Qwen4 text deployment and scheduling

The full compiler SHALL generate a BMLX graph image and an expert bank from verified input. The scheduler SHALL assign slots and cohorts without running tensor operations or proxying activations.

#### Scenario: Standalone inference
- **WHEN** only the native image and graph executable are accessible to the graph worker and the expert workers receive the pinned S3 bank
- **THEN** the graph worker shall tokenize, run the text model and generate tokens without a GGUF reader, including after handoff of all expert sockets by the scheduler.

#### Scenario: Wrong image or wrong bank
- **WHEN** an input has the wrong magic, malformed tensor extent or another manifest digest
- **THEN** reject it before executing the graph without falling back to the source model.

### Requirement: Compile and partition the text graph

The Rust compiler SHALL derive layer operations, explicit residual dependencies and fragment ownership from the BMLX image. The runtime SHALL lower the generated layer graph to the pinned CPU kernels and support one or two graph processes without a persistent local model.

#### Scenario: S3 deployment
- **WHEN** publishing after the expert bank is complete
- **THEN** store the remaining model in parts up to 256 MiB and commit a digest-bound DAG and part inventory last.

#### Scenario: Two graph processes
- **WHEN** splitting after layer 19
- **THEN** each process loads only its assigned parts, checks their hashes and executes its portion. Residuals and selected token IDs travel directly between the processes, without scheduler intervention.

#### Scenario: Greedy output in two stages
- **WHEN** a prompt finishes or an active sequence takes a decode step
- **THEN** the final stage selects locally and returns one 32-bit token ID per requested output in logical order. Intermediate prompt rows return no ID. No logits cross the channel. Account for control traffic separately.
- **AND** preserve first-index tie breaking and natural or fixed-length EOG behavior. Reject invalid or incomplete IDs.

#### Scenario: Corrupted deployment
- **WHEN** a digest, length, assignment, dependency or bank identity fails validation
- **THEN** reject the deployment before decoding. Do not silently fall back to GGUF.
