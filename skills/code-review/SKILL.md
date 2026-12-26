---
name: code-review
description: Audit source files or git diffs for correctness bugs, edge cases, security risks, and maintainability issues.
triggers:
  - code review
  - audit
  - review diff
  - 代码审查
  - 排查隐患
---

# Structured Code Review Procedure

1. **Gather Scope**:
   - Use `glob_files` or MCP git tools (`mcp_git_git_status`, `mcp_git_git_diff`) to identify target files or recent changes.
2. **Audit Checklist**:
   - **Correctness**: off-by-one errors, mutable default args, unhandled `None`/empty states, race conditions.
   - **Security**: path traversal, command injection, hardcoded secrets, unsafe deserialization.
   - **Reliability**: missing timeouts, swallowed exceptions, resource leaks.
   - **Performance**: O(N^2) loops on unbounded inputs, repeated I/O inside tight loops.
3. **Report Format**:
   - Group findings by severity (`High`, `Medium`, `Low`), citing exact `file:line` locations and concrete fix recommendations.
   - Do not modify files unless the user explicitly requested fixes.
