---
name: add-tests
description: Write thorough unit tests covering happy paths, boundary conditions, and error handling for Python modules.
triggers:
  - add test
  - unit test
  - test coverage
  - 单元测试
  - 补测试
---

# Unit Test Authoring Procedure

1. **Inspect Target API**:
   - Read the target module with `read_file` to identify every public function, class, parameter, return type, and raised exception.
   - Check existing test files with `glob_files` to match the repository's test framework (`unittest` or `pytest`) and naming conventions.
2. **Design Test Matrix**:
   - Happy path: standard expected inputs and outputs.
   - Boundary cases: empty collections, zero/negative values, single-element inputs, large inputs.
   - Error cases: invalid types/values ensuring expected exceptions are raised cleanly.
3. **Implement Clean Tests**:
   - Write isolated, deterministic tests with clear test method names (`test_<behavior>_<condition>`).
   - Avoid flaky dependencies (real network calls, wall-clock sleeps, external filesystem paths).
4. **Run & Confirm**:
   - Execute tests with `run_shell` (`python -m unittest discover -v`) and ensure all tests pass with `exit_code=0`.
