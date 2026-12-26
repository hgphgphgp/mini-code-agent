---
name: bug-fix
description: Diagnose and fix bugs in existing code using a strict Reproduce -> Locate -> Minimal Edit -> Verify loop.
triggers:
  - fix bug
  - failing test
  - traceback
  - error
  - 修复
  - 报错
---

# Bug-Fix Standard Operating Procedure

Follow these 4 phases strictly without guessing:

1. **Reproduce First**:
   - Run the existing test suite (`python -m unittest` or `pytest`) via `run_shell` to observe the exact failure and traceback before editing anything.
2. **Locate Root Cause**:
   - Inspect only the relevant source files and tests using `grep_search` and `read_file`.
   - Identify the root cause (not just a symptom) and check for edge cases (empty inputs, boundary values, off-by-one, mutation side-effects).
3. **Apply Minimal Surgical Edit**:
   - Prefer `edit_file` over rewriting whole files.
   - Keep changes strictly scoped to the root cause; do not break public APIs or unrelated code.
4. **Verify & Regress**:
   - Re-run the full test suite via `run_shell` and verify `exit_code=0`.
   - Summarize the root cause, the exact diff made, and the verification command output.
