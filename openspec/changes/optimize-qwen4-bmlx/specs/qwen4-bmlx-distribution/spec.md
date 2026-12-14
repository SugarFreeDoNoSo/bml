## ADDED Requirements

### Requirement: D1 Concurrent verified readiness

The distributed deployment SHALL support overlapping graph and expert preparation under one immutable publication identity, with a single readiness decision after all participants verify their assigned content.

#### Scenario: Expert bank arrives first
- **WHEN** all workers acknowledge their assignments while a graph part is still downloading
- **THEN** keep admission closed until both graph and bank checks pass, expose the actual critical path and keep the planner free of tensor payloads.

#### Scenario: Mismatched generation
- **WHEN** a participant fails, times out or acknowledges a different publication
- **THEN** cancel pending preparation, isolate partial files and prevent reuse as a ready deployment.

### Requirement: D2 Integrity under parallel restore and reuse

The artifact loader SHALL bound concurrent I/O and transient memory, preserve offsets and content digests, and prevent unverified, missing or obsolete extents from being treated as valid data.

#### Scenario: Shared overlapping parts
- **WHEN** two stages request the same verified part on one host
- **THEN** permit reuse only within the authorized scope, keep live readers safe during eviction and report logical, downloaded and reused bytes separately.

#### Scenario: Interrupted restore
- **WHEN** a concurrent read is short, overlaps the wrong range or fails its digest
- **THEN** discard or quarantine the candidate and retain the previous valid publication unchanged.

#### Scenario: Alternative object geometry
- **WHEN** a publisher changes object size or tensor placement
- **THEN** require a compatible declared layout with objects at most 256 MiB, exact projection coverage, independent verification and manifest publication last.

### Requirement: D3 Correlated expert responses

An opt-in response mode SHALL allow grouped writes and out-of-order arrival while retaining bounded frames, exact ordered reduction, explicit protocol compatibility and one terminal outcome per job.

#### Scenario: Four replies span the frame limit
- **WHEN** four 8,192-byte results are ready and the negotiated frame limit is 24 KiB
- **THEN** preserve valid subframes within the limit and flush the final partial group without waiting for absent jobs.

#### Scenario: Reordered, repeated or stale result
- **WHEN** jobs arrive in another order
- **THEN** place each valid result at its original logical slot and reject duplicate, stale, unknown, non-finite, malformed or misrouted results before completing the layer.

#### Scenario: Peer failure
- **WHEN** a peer disconnects or fails negotiation or its response deadline
- **THEN** invalidate affected work without silent local execution or partial successful output.

### Requirement: D4 Compatible activation reuse

An exact reuse path SHALL share only equivalent quantized inputs, preserve FP32 expert responses and keep the full precision input path available as a control.

#### Scenario: Compatible gate and up
- **WHEN** the input, row, layer, type and quantization policy are equal
- **THEN** verify identical packed bytes against separate conversions and report the number of conversions avoided and actual transmitted bytes.

#### Scenario: Incompatible packed activation
- **WHEN** a peer lacks the requested representation or the packing, length or identity differs
- **THEN** refuse the forced packed mode before consuming that activation and invalidate any corrupt frame.

### Requirement: D5 Independent expert branches

The overlap experiment SHALL preserve dependencies between routed outputs, the shared branch and the residual and SHALL measure overlap separately from cumulative CPU work.

#### Scenario: Opposite completion orders
- **WHEN** either branch finishes before the other
- **THEN** combine exactly once in baseline order only after both are valid and reject a late result from a cancelled step.
