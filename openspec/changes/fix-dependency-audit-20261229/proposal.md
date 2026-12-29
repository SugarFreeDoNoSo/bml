## Why

The strict dependency audit of master at `8d282f03c5377d9267905bd442ec897361a29a3f` failed on December 28, 2026. Resolve the affected lockfile entries without weakening the audit or resuming unrelated BML development.

## What Changes

- Resolve the affected `serde_json` and yanked `pin-project-lite` versions using compatible, non-yanked registry releases.
- Retain the existing dependency audit and locked workspace verification. Review any unavoidable transitive changes.

## Capabilities

### Modified Capabilities

- `validation-gates`: dependency maintenance must retain strict audit and locked verification.

## Impact

Cargo lockfile and OpenSpec evidence only unless Cargo resolution proves a manifest adjustment is required. No feature, inference, numerical-contract, deployment, workflow-policy, release or merge changes.
