## ADDED Requirements

### Requirement: L1 Standalone resident bank

The local execution mode SHALL use a verified BMLX graph and its complete matching expert bank without access to a GGUF reader, expert network sockets or an implicit fallback.

#### Scenario: One process with multiple compute threads
- **WHEN** all 10,240 experts and the graph are present in a validated deployment
- **THEN** open the bank once, make one immutable copy available to all compute threads, check every routed slot and report zero expert RPCs, per-thread work and a non-applicable remote timing fraction.

#### Scenario: Partial or incompatible input
- **WHEN** any digest, projection, type, extent, owner, row or memory requirement is invalid
- **THEN** reject readiness before evaluation and identify the failure without switching execution mode.

### Requirement: L2 Selective prefill output

A distinct selective mode SHALL advance all required positions and states, request only declared output rows and preserve the exact logical token stream and end-of-generation policy.

#### Scenario: Two prompts in chunks of eight
- **WHEN** sequences of 34 and 22 tokens are processed
- **THEN** report 56 input positions and two selected IDs, and identify whether the backend computed two output rows or eight including explicitly permitted auxiliary rows.
- **AND** no auxiliary row consumes an ID, changes a mask counter or advances a generated position.

#### Scenario: Missing expert hidden by output cropping
- **WHEN** the observed routed identities differ from the expected layer and row set established before execution
- **THEN** fail coverage even if the aggregate count matches or the missing position would not emit a token.
- **AND** retain 320 evaluations per position in the full control and ordinary decode.

#### Scenario: Unsupported empty-output block
- **WHEN** a backend cannot execute an intermediate block with zero requested logits
- **THEN** use only a separately selected and reported auxiliary-row policy or reject the configuration before benchmarking.

### Requirement: L3 Deterministic selection and CPU specialization

The local runtime SHALL identify the effective kernel, capabilities, precision, packing and allocation policy and validate specialized execution against a portable control.

#### Scenario: Forced unsupported instruction set
- **WHEN** a forced kernel requires unavailable CPU or operating system support
- **THEN** reject before executing that kernel and allow a separately requested automatic mode to select and report a compatible implementation.

#### Scenario: Tied or suppressed maximum
- **WHEN** eligible maxima lie in different reduction blocks or an end token is excluded in a fixed-length trial
- **THEN** select the smallest eligible maximizing ID, record suppression once and reject non-finite scores or an empty eligible set.

#### Scenario: Cached shape changes
- **WHEN** a reusable plan encounters a different batch shape, state layout or kernel policy
- **THEN** verify compatibility or rebuild before use and account separately for preparation, reuse, peak memory and steady-state performance.

### Requirement: L4 Comparable CPU execution routes

The evaluation SHALL distinguish the original model reference, local TCP with BMLX, shared-memory BMLX and remote BMLX under matched logical workloads.

#### Scenario: Comparing placements
- **WHEN** a result is presented for two placements
- **THEN** report all graph and expert CPU allocations, actual thread participation, model residency, transfer bytes and same-history parity, and identify hardware changes separately from transport effects.
