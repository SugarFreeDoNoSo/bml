## Context

The current dependency audit workflow invokes `cargo audit --deny warnings`. The workspace uses a pinned Rust toolchain and `scripts/check.sh` for its normal quality gate.

## Decisions

- Prefer targeted `cargo update -p ... --precise ...` resolution; check registry yanking status and inverse edges. Do not edit checksums manually or broadly upgrade dependencies.
- Verify the resulting lock with `cargo audit --deny warnings`, `cargo test --workspace --locked`, and the existing canonical gate. Compare the exact diff against master. Keep code and policy unchanged.
- Report any failing/unavailable checks explicitly; publish only a reviewed maintenance branch with no new verification failures. Integration and release are separate decisions.
