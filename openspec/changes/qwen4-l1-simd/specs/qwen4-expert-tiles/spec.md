## ADDED Requirements

### Requirement: Tiled execution of resident expert matrices

The experimental runtime SHALL preserve the immutable bank and each routed slot when processing complete rows under a selected weight budget.

#### Scenario: Incomplete final tile

- **WHEN** a matrix has fewer rows left than the tile permits
- **THEN** compute all remaining rows exactly once without crossing the weight boundary.

#### Scenario: Shared route

- **WHEN** two requests use the same expert
- **THEN** reuse the weight interval across private activations and scatter to their original distinct slots without altering the router reduction.

### Requirement: Checked CPU dispatch

The experiment SHALL expose the actual requested kernel and preserve the GGML numerical contract for supported layouts.

#### Scenario: Unsupported instructions

- **WHEN** a forced instruction set is unavailable
- **THEN** reject that variant without issuing its instructions.

#### Scenario: Paired comparison

- **WHEN** rates are reported
- **THEN** compare matched cases with the same prompts, thread count, selector and weights, separate warm-up, and flag any changed output ID.
