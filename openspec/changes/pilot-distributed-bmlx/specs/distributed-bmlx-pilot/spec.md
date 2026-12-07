## ADDED Requirements

### Requirement: Bounded conversion
The converter SHALL select complete MXFP4 groups by expert, read bounded windows and emit indexed serialized blocks of at most 24576 bytes.
#### Scenario: Selected slice crosses block boundary
- **WHEN** a selected slice exceeds one block
- **THEN** each indexed range includes the full header and complete groups with corresponding scales and preserves source order.

### Requirement: Stage completeness
The orchestrator SHALL dispatch only selected expert blocks and assemble complete stages deterministically.
#### Scenario: Out-of-order retry
- **WHEN** results arrive reordered, duplicated or incomplete
- **THEN** matching duplicates count once, conflicting duplicates fail and a missing partition prevents advancement.

### Requirement: Model admission
The pilot SHALL gate 120b on an independent real 20b layer comparison.
#### Scenario: Fixture passes
- **WHEN** only local byte conservation has passed
- **THEN** numeric routing and output parity remain pending.

### Requirement: Aggregate spending limit
The pilot SHALL enforce a private operator-configured cumulative ceiling including outstanding commitments and cleanup margin.
#### Scenario: Insufficient remaining budget
- **WHEN** a proposed run exceeds available unreserved funds or has unknown upper bounds
- **THEN** reject dispatch before provisioning.

### Requirement: Local Rust projection comparison
The pilot SHALL compare single-block dispatch with groups of eight consecutive unchanged blocks using identical arithmetic and ordered assembly.
#### Scenario: Real checkpoint projection
- **WHEN** the same packed projection and activation run through both modes
- **THEN** the outputs must match bitwise and pass the existing independent numerical tolerance, and measurements must distinguish hot arithmetic, local dispatch and gathering, and combined projection wall time.

### Requirement: Private manually invoked microprobe
The optional Ohio microprobe SHALL accept only a fixed fixture slice, issue one exact S3 byte-range GET per invocation, verify the returned group partials, and report process-first and reused samples separately.
#### Scenario: Compare equal work
- **WHEN** the operator compares eight single-block invocations with one contiguous eight-block invocation
- **THEN** the eight partials must match the independent oracle, each record stays within 24576 bytes, and the manifest counts every attempt before sending it.
#### Scenario: Admission fails
- **WHEN** the aggregate budget reservation, privacy checks, deadline or attempt limit fails
- **THEN** stop invoking and clean up only the identified temporary resources.

### Requirement: Expert-contiguous local range comparison
The pilot SHALL compare up-to-eight-block projection ranges with one contiguous range per selected expert across its two projections, preserving complete records and deterministic outputs.
#### Scenario: Two verified layer-0 routes
- **WHEN** each layout loads only the experts selected for each verified activation and repeats inference from resident weights
- **THEN** report measured read calls, returned bytes, framing, overread, initialization and resident timings separately and match the previously verified output hashes.

### Requirement: Reproducible private CPU and L4 comparison
The pilot SHALL gate timing on both fixed layer-zero routes and outputs against the independent FP32 reference, distinguish preload from resident execution, and bound two sequential private Ohio instances to two hours each and a separately configured reservation within the cumulative budget.

#### Scenario: Offline preparation without a CUDA device
- **WHEN** the fixture is prepared on a CPU host
- **THEN** freeze and hash the two inputs, source planes and independent expected outputs, and report actual CUDA parity and timing as pending until a real L4 passes both cases.

#### Scenario: Disjoint expert routes resident together
- **WHEN** both fixed routes pass parity and both sets of weights are resident
- **THEN** record A repeated, B repeated and A/B alternating with two warmups and ten synchronous host-to-host samples each, and report packed/expanded footprint, visible cache, device events and transfer controls separately.
