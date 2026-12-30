## ADDED Requirements

### Requirement: Dependency maintenance retains strict verification
Dependency security maintenance SHALL preserve the existing advisory policy and locked workspace verification. Changes SHALL target affected packages and document any required transitive changes without weakening validation.

#### Scenario: A locked dependency fails the strict audit
- **WHEN** an affected dependency is upgraded to a compatible non-yanked release
- **THEN** the strict advisory audit and existing locked tests are executed without relaxed policy
- **AND** the resolved lockfile diff and verification outcomes are recorded before proposing integration.
