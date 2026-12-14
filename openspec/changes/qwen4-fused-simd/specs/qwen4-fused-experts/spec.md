## ADDED Requirements

### Requirement: Fused quantized experts

The resident runtime SHALL unpack each eligible Q4_K block once per fused group, preserve the order of each independent dot product and write every routed slot exactly once.

#### Scenario: Overlapping nonadjacent routes

- **WHEN** inputs share an expert across different router positions
- **THEN** group up to the configured limit and scatter each result into its original slot.

#### Scenario: Tail and singleton

- **WHEN** fewer than the limit remain, including a single input or a mixed layout
- **THEN** evaluate only valid inputs and report actual SIMD and fallback counts.

### Requirement: Measured comparisons

The comparison SHALL keep identical prompts, weights and policies and report the amount of shared work independently from cache counters.

#### Scenario: Report validation

- **WHEN** a measured case differs in token IDs or omits work
- **THEN** reject the result before computing a speedup.

#### Scenario: Unsupported platform

- **WHEN** the requested instruction set or hardware counters are unavailable
- **THEN** reject forced SIMD on unsupported CPUs and label unavailable counters explicitly.
