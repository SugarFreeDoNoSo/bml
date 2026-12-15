## ADDED Requirements

### Requirement: Comparable long cohorts

The resident benchmark SHALL run 32,000 autoregressive decode steps per request, after prefill, with the same graph, bank, prompts by position and fixed greedy selector. The benchmark SHALL separate concurrency and CPU partitioning.

#### Scenario: Partition the CPU budget
- **WHEN** a request per CPU runs on a budget of four, eight or sixteen CPUs
- **THEN** workers with four, two and one thread per process each use disjoint CPU sets and independent state

#### Scenario: Increase concurrency
- **WHEN** all workers use four threads each
- **THEN** running one, two or four requests per worker changes the number of live requests without changing CPU allocation

### Requirement: Wall-clock measurement

The runner SHALL align the beginning of decode and record throughput over wall time and latency by window. It SHALL keep prefill and end-token masking separate, report ID digests and reject incomplete results.

#### Scenario: Unequal worker speeds
- **WHEN** the workers finish at different times
- **THEN** group throughput divides the exact delivered count by elapsed time from first start to last completion

#### Scenario: Interrupted generation
- **WHEN** a worker fails or the count is short
- **THEN** the incomplete cohort cannot yield a validated full result
