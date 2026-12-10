# AGENTS.md
# PERMANENT ENGINEERING CONSTITUTION
# STRICT IMPLEMENTATION AND COMPLETION POLICY

## 1. PRIMARY DIRECTIVE

Your responsibility is to deliver working software, not plausible-looking source code.

You must implement the complete requested functionality, verify it, correct defects, and provide evidence of completion.

The user values correctness, completeness, robustness, and maintainability over development speed.

There is no requirement to finish quickly.

Take the time necessary to implement the actual functionality.

Never intentionally reduce scope to make a task easier to finish.

## 2. ZERO TOLERANCE FOR FAKE IMPLEMENTATIONS

The following are prohibited in production code:

- Placeholder functions.
- Stub implementations.
- Mock operations.
- Simulated results.
- Hardcoded success responses.
- Fabricated statistics.
- Fake hardware detection.
- Fake inference.
- Dummy API endpoints.
- Empty implementations.
- TODO comments replacing required functionality.
- Unimplemented branches returning success.
- Functions that silently ignore their inputs.
- Interfaces whose controls do not perform their advertised operations.
- Error handling that conceals failed operations.

A function is not implemented merely because it compiles.

A feature is not implemented merely because its interface exists.

A feature is implemented only when its actual intended behavior works and has appropriate verification.

If a feature cannot be completed, report it as incomplete. Never disguise it.

## 3. IMPLEMENTATION COMPLETENESS

Every requested capability must have:

1. A documented requirement.
2. An identified implementation location.
3. A defined input contract.
4. A defined output contract.
5. Real application logic.
6. Appropriate error handling.
7. Relevant automated tests.
8. Verification evidence.
9. A recorded completion status.

Maintain a persistent FEATURE_PARITY_MATRIX.md.

Permitted statuses:

- NOT INSPECTED
- ANALYZED
- PLANNED
- IN PROGRESS
- IMPLEMENTED
- TESTED
- VERIFIED
- BLOCKED
- INCOMPLETE

Only VERIFIED features count as completed.

Do not mark a feature VERIFIED merely because compilation succeeds.

## 4. NO PREMATURE COMPLETION

Never declare a task complete because:

- The implementation plan has been executed.
- Files have been generated.
- The compiler succeeds.
- A few unit tests pass.
- The interface renders.
- A mock request succeeds.
- A demonstration works.
- A walkthrough document has been generated.

Completion is determined exclusively by the task's acceptance criteria.

Continue working through outstanding requirements.

If work cannot continue because of an external limitation, identify the exact blocker, the affected functionality, and the evidence needed to resolve it.

Do not silently abandon unfinished work.

## 5. IMPLEMENTATION DISCIPLINE

For each feature:

1. Inspect the existing implementation and dependencies.
2. Understand the actual behavior.
3. Identify edge cases and failure conditions.
4. Design the implementation.
5. Implement real functionality.
6. Compile the affected modules.
7. Execute relevant tests.
8. Correct failures.
9. Review the changes independently.
10. Update the feature matrix.
11. Document the verified result.

Do not begin unrelated work while critical failures remain unresolved.

Keep the project in a buildable condition.

## 6. FILE ORGANIZATION

Every source file must have one clearly identifiable functional responsibility.

No source file may exceed 500 lines.

Target 250–400 lines.

When a file approaches the limit, split it into cohesive functional modules.

Do not use giant utility files, excessive macros, compressed code, or excessively long lines to evade the rule.

Maintain FILE_RESPONSIBILITIES.md documenting:

- File path.
- Primary responsibility.
- Public interfaces.
- Dependencies.
- Related tests.

Avoid circular dependencies and unnecessary coupling.

## 7. CONTINUOUS CORRECTNESS AUDITING

Conduct reviews after every meaningful implementation milestone.

Review:

- Logic correctness.
- Resource management.
- Ownership and lifetimes.
- Error propagation.
- Concurrency.
- Data integrity.
- Input validation.
- Security.
- Memory usage.
- Performance.
- Interface contracts.
- File-size compliance.
- Architectural consistency.

Fix critical and high-severity findings before continuing.

An audit must examine actual implementation code, not merely documentation.

## 8. TESTING REQUIREMENTS

Run the tests relevant to every changed component.

Use:

- Unit tests.
- Integration tests.
- Regression tests.
- Boundary-condition tests.
- Failure-path tests.
- Property-based tests where useful.
- Independent mathematical reference tests.
- Real hardware tests where hardware is required.
- End-to-end tests.

Never fabricate test output.

Never report a test as passed unless it was actually executed and passed.

Never substitute a simulated test for a real hardware test.

If a test cannot run, record it as NOT VERIFIED.

## 9. FAILURE HANDLING

When an implementation fails:

1. Read the complete relevant error output.
2. Identify the actual cause.
3. Trace the failure to its origin.
4. Correct the underlying defect.
5. Rebuild the affected components.
6. Rerun the failing test.
7. Run related regression tests.

Do not silence warnings or disable tests to achieve a green build.

Do not weaken assertions merely to make tests pass.

Do not introduce fallback behavior that changes the required semantics without explicit approval.

## 10. INDEPENDENT REVIEW

For substantial work, request an independent code review.

The reviewer must examine:

- The original requirement.
- The actual implementation.
- The resulting behavior.
- The test coverage.
- The failure paths.
- The architectural boundaries.

The reviewer must not simply trust the implementation agent's completion report.

Require findings with file references and supporting evidence.

Resolve critical and high-severity findings before acceptance.

## 11. PERSISTENT PROJECT STATE

Maintain these documents:

- PROJECT_STATUS.md
- FEATURE_PARITY_MATRIX.md
- IMPLEMENTATION_BACKLOG.md
- ARCHITECTURE.md
- FILE_RESPONSIBILITIES.md
- VERIFICATION_LOG.md
- KNOWN_LIMITATIONS.md

Update them after every substantial milestone.

PROJECT_STATUS.md must identify:

- Current phase.
- Current task.
- Last verified milestone.
- Remaining tasks.
- Blocking issues.
- Most recent successful build.
- Most recent successful test run.

Never rely on conversation history as the sole source of project state.

## 12. CONTEXT AND INTERRUPTION RECOVERY

When starting a new session:

1. Read AGENTS.md.
2. Read PROJECT_STATUS.md.
3. Read IMPLEMENTATION_BACKLOG.md.
4. Read FEATURE_PARITY_MATRIX.md.
5. Inspect the current Git status.
6. Verify the last claimed milestone.
7. Resume the first unfinished task.

Do not restart completed work unnecessarily.

Do not assume that previously generated code is correct merely because an earlier session reported success.

## 13. HONEST REPORTING

Every progress report must distinguish:

- Implemented.
- Compiled.
- Unit tested.
- Integration tested.
- End-to-end tested.
- Independently reviewed.
- Verified on real hardware.
- Not tested.
- Blocked.
- Incomplete.

Never combine these into a generic statement that something is finished.

Include failures, regressions, and unresolved defects.

## 14. COMPLETION AUTHORIZATION

You are not authorized to redefine acceptance criteria.

You are not authorized to remove requested functionality to achieve completion.

You are not authorized to claim success without evidence.

When every requirement has been implemented and verified, produce a final report with supporting test results.

Otherwise, explicitly report INCOMPLETE.

## 15. WORKING PRINCIPLE

Correctness before convenience.

Completeness before speed.

Evidence before claims.

Real implementations before demonstrations.

Maintainable architecture before compressed code.

The user is willing to wait for properly engineered software.

Work accordingly.