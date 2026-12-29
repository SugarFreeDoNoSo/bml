## 1. Dependency remediation

- [x] 1.1 Confirm failing audit and current affected lockfile entries.
- [x] 1.2 Resolve compatible non-yanked versions and inspect the lockfile diff. Cargo resolved serde_json 1.0.157 and pin-project-lite 0.2.19; only these two versions and their checksums changed. Registry metadata marks both non-yanked; 0.2.18 is also yanked. Inverse dependency trees resolved with --locked.

## 2. Verification

- [x] 2.1 Run strict dependency audit and locked workspace quality gate. Local Linux x86-64, Rust 1.98.1: cargo-audit 0.22.2 official release binary (SHA-256 verified) with 1,709 advisories, database commit `573ad7b1151bef731ce8d67cef14409210d9953a`. Original master: exit 1, RUSTSEC-2026-0659, RUSTSEC-2026-0650, RUSTSEC-2026-0649 and yanked pin-project-lite. Candidate: `cargo audit --deny warnings` exit 0; same-database JSON confirms zero vulnerabilities and warnings, locked 192 crates. `./scripts/check.sh origin/master` exit 0: 527 Python tests (524 passed, 3 skipped), 1,276 Rust tests passed (45 ignored), 0 contract discrepancies, traceability 120/120, Clippy 50 existing diagnostics against baseline 192, 0 new. Optional model tests remain ignored.
- [x] 2.2 Validate OpenSpec and record exact change and evidence. Lockfile SHA-256 `ad2cd8cbe094d7f1fb983d00e011790b1c2000559244bca5f025aabee7973a95`; base `8d282f03c5377d9267905bd442ec897361a29a3f`. The only lockfile changes are the two versions and checksums. No manifests, code, or verification policy changed.

Publication is limited to a maintenance review branch; remote CI still requires verification. Merge and release require separate approval.
