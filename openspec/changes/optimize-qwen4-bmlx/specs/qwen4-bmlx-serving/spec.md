## ADDED Requirements

### Requirement: S1 Iteration scheduling and completion

The serving experiment SHALL support bounded admission per round, independent request lifecycles, configurable prefill work and a closed-cohort control.

#### Scenario: A slot becomes free
- **WHEN** one request ends, reaches its limit or is cancelled while a second continues
- **THEN** retire its state before reuse, admit a waiting request under a fresh generation and preserve the continuing request's identity, history and token order.

#### Scenario: Queue saturation
- **WHEN** demand exceeds the configured queue or wait budget
- **THEN** report admission, rejection and timeout outcomes without silently dropping requests or counting unissued tokens as generated.

### Requirement: S2 Safe state and prefix reuse

Prefix reuse SHALL require a complete compatible hybrid state and access scope, private mutable continuations and accounting for cache resources.

#### Scenario: Similar prefix with incompatible state
- **WHEN** a tokenizer, model, token sequence, position, policy, access scope or required recurrent component differs
- **THEN** treat it as a miss and reconstruct state from authorized inputs without exposing another request's contents.

#### Scenario: Divergent continuations
- **WHEN** two requests share a verified prefix and one is cancelled or evicted
- **THEN** preserve the other's KV, recurrent and PLE state and compare its continuation with an uncached control.

### Requirement: S3 Replicas and independent batches in flight

The serving evaluation SHALL distinguish replicated execution from stage pipelining, record actual concurrent progress and retain one validated 32-bit ID per selected token without returning logits over the stage channel.

#### Scenario: Two independent batches
- **WHEN** stages operate on distinct requests concurrently
- **THEN** bind every residual, job and ID to its originating work, bound outstanding batches, preserve per-text token dependencies and report actual overlap, queue time and utilization.

#### Scenario: Late token after cancellation
- **WHEN** a reply targets a retired request generation, a previous step or another replica
- **THEN** reject it before state mutation and never accept it for a reused slot or retry.

#### Scenario: Scaling comparison
- **WHEN** worker count, stage cut or replica count changes
- **THEN** compare matched demand under declared aggregate resources and report active owners, tail waits, work per destination, replica affinity and end-to-end service outcomes.

### Requirement: S4 Sustained useful output

The long-run evaluation SHALL distinguish generated tokens from accepted responses, record latency distributions and report repetition and early stops independently of throughput.

#### Scenario: Fixed and natural termination
- **WHEN** a two-text workload is scheduled for 1,024 or 2,048 steps per text
- **THEN** record actual lengths, masked stops, 256-round windows and any partial final window, and separate fixed-length trials from natural completions.

#### Scenario: Repetitive continuation
- **WHEN** a response repeats token spans or fails the declared quality rubric
- **THEN** retain the raw timing and repetition rate but exclude failed responses from useful output and report the rejection reason.

### Requirement: S5 Optional research decisions

Each research track SHALL have a predeclared control, eligibility condition and recorded disposition, and SHALL remain outside the default execution path unless independently accepted.

#### Scenario: Reversible EML candidate
- **WHEN** a held-out layer or expert is compressed with a predictor and residues
- **THEN** require byte-exact restoration including metadata, reject malformed data and compare all serialized bytes, decode time and peak memory with arithmetic, entropy-only and uncompressed controls.

#### Scenario: Speculative rejection
- **WHEN** the target rejects a draft token or encounters end of generation
- **THEN** discard the unaccepted suffix, restore all affected hybrid state and count only verified output while charging draft, verification and rollback costs.

#### Scenario: Experimental compute mode
- **WHEN** a generated kernel, additional quantization, approximate reduction or accelerator is evaluated
- **THEN** record actual execution placement, preparation and transfer costs, and evaluate the declared numerical and quality contract without representing an approximate path as exact.

#### Scenario: Research trigger absent
- **WHEN** compatible weights, hardware, measured bottleneck or budget are missing
- **THEN** record the limiting evidence and condition for reconsideration without claiming a speedup or blocking independently validated modes.
