## ADDED Requirements

### Requirement: E1 Reproducible experiment identity

The benchmark SHALL bind each observation to immutable model, tokenizer, graph, expert bank, backend and executable identities, the effective hardware and settings, workload, run order, phase and validity status.

#### Scenario: Repeat an archived workload
- **WHEN** an operator requests the paired two-text workload
- **THEN** the report identifies prompt IDs, positions, token counts, cohort, policy, topology, thread counts and warm-up separately from measured trials.

#### Scenario: Non-comparable controls
- **WHEN** model identity, logical inputs, output policy or measured work differ outside the declared intervention
- **THEN** the report labels the comparison unmatched and excludes it from the paired adoption result.

### Requirement: E2 Forced-history diagnosis and isolation

The diagnostic mode SHALL replay the same prior IDs by logical position independently of each observed prediction, distinguish natural and masked choices, and detect differences in logits, expert routing, output IDs and decoded bytes.

#### Scenario: First discrepancy under a batch change
- **WHEN** a single sequence and a reordered batch disagree at one position
- **THEN** preserve both choices, top-two eligible logits, margin, maximum absolute error, vector hashes and row identity, continue the common history and report the earliest differing layer or an explicitly unresolved cause.

#### Scenario: A slot changes owner
- **WHEN** an unrelated neighbor is changed, cancelled or replaced and the target is replayed with identical inputs
- **THEN** compare against an isolated run with the same declared numerical policy and fail the isolation check if state from another request is observed.

#### Scenario: Invalid exact result
- **WHEN** a candidate produces non-finite values, exceeds its declared reference tolerance or changes an eligible greedy ID or output byte against its matched exact control
- **THEN** mark exact parity failed and exclude it from promotion even if throughput improves.

### Requirement: E3 Attributable timing and resource usage

The profiler SHALL expose separate timings for preparation, readiness, prefill, generation, graph operations, expert work, I/O, wait and selection, and SHALL distinguish wall time from accumulated process CPU time.

#### Scenario: Concurrent work
- **WHEN** intervals overlap across workers or graph stages
- **THEN** retain correlated phase, stage, layer and step identities, report overlap and uncovered time and count elapsed time once in throughput.

#### Scenario: Profiling perturbs timing
- **WHEN** the detailed profile adds at least three percent to the matched uninstrumented duration
- **THEN** flag the overhead and exclude instrumented timings from performance claims while preserving the diagnostic trace.

### Requirement: E4 Paired decisions and reporting

The evaluation SHALL distinguish measurements, analytical bounds and hypotheses, report latency and cost alongside valid output rates, and keep unsuccessful trials visible.

#### Scenario: Throughput with unequal durations
- **WHEN** measured trials differ in length
- **THEN** divide the total actual decode tokens by total decode wall seconds, exclude warm-up and first prompt tokens, and calculate a separate rate covering prefill and its first tokens.

#### Scenario: Evidence is insufficient
- **WHEN** the declared pair count, uncertainty, workload coverage or quality checks fail the decision protocol
- **THEN** mark the result exploratory, inconclusive or rejected with a reason and preserve the baseline.

### Requirement: E5 Bounded Ohio experiments

An AWS run SHALL have an aggregate hourly ceiling of USD 5 across simultaneous resources, a finite lifetime, an inventory of owned resources and a verified termination report.

#### Scenario: Unbounded estimate
- **WHEN** combined estimated hourly costs exceed the ceiling or required pricing, quota or duration information is missing
- **THEN** prevent launch and record the limiting condition.

#### Scenario: Completion or failure
- **WHEN** an experiment finishes, times out or aborts
- **THEN** stop new work, retain diagnostics, account for elapsed usage, remove only authorized temporary resources and report outstanding resources or unverified cleanup explicitly.
