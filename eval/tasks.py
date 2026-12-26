"""Benchmark Task Suite (10 realistic Python coding, testing, and code-review tasks).

Each task is self-contained and materialized into a fresh temporary workspace by `eval/runner.py`.
Hidden grading tests or deterministic rubrics evaluate each run objectively without LLM-judge bias.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class EvalTask:
    id: str
    category: str  # bug-fix | add-tests | code-review
    expected_skill: str
    prompt: str
    workspace_files: dict[str, str]
    # Hidden files copied ONLY during grading (prevents the agent from gaming tests)
    grading_files: dict[str, str] = field(default_factory=dict)
    grading_command: str = "python -m unittest discover -v"
    # For non-code-editing review tasks: every group must have at least one keyword present in final_answer
    required_answer_groups: list[list[str]] = field(default_factory=list)


EVAL_TASKS: list[EvalTask] = [
    EvalTask(
        id="bug_01_lru_cache",
        category="bug-fix",
        expected_skill="bug-fix",
        prompt=(
            "Fix the bugs in `lru.py` so all unit tests pass. "
            "Run `python -m unittest` to reproduce first, inspect the code, fix the root cause, and re-verify."
        ),
        workspace_files={
            "lru.py": """from collections import OrderedDict


class LRUCache:
    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._data: OrderedDict[str, object] = OrderedDict()

    def get(self, key: str, default=None):
        if key not in self._data:
            return default
        # BUG: does not mark key as recently used
        return self._data[key]

    def put(self, key: str, value: object) -> None:
        # BUG: fails to handle capacity <= 0 and evicts newest instead of oldest
        if key in self._data:
            self._data[key] = value
            return
        if len(self._data) >= self.capacity:
            self._data.popitem(last=True)
        self._data[key] = value
""",
            "test_lru.py": """import unittest
from lru import LRUCache


class TestLRUCache(unittest.TestCase):
    def test_evicts_least_recently_used(self):
        cache = LRUCache(2)
        cache.put("a", 1)
        cache.put("b", 2)
        self.assertEqual(cache.get("a"), 1)  # 'a' is now MRU, 'b' is LRU
        cache.put("c", 3)
        self.assertIsNone(cache.get("b"))
        self.assertEqual(cache.get("a"), 1)
        self.assertEqual(cache.get("c"), 3)

    def test_update_existing_refreshes_recency(self):
        cache = LRUCache(2)
        cache.put("a", 1)
        cache.put("b", 2)
        cache.put("a", 10)
        cache.put("c", 3)
        self.assertEqual(cache.get("a"), 10)
        self.assertIsNone(cache.get("b"))

    def test_zero_capacity(self):
        cache = LRUCache(0)
        cache.put("a", 1)
        self.assertIsNone(cache.get("a"))


if __name__ == "__main__":
    unittest.main()
""",
        },
    ),
    EvalTask(
        id="bug_02_interval_merge",
        category="bug-fix",
        expected_skill="bug-fix",
        prompt="The interval merging function in `intervals.py` is failing tests. Diagnose and fix all bugs.",
        workspace_files={
            "intervals.py": """def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    # BUG 1: assumes input is already sorted
    # BUG 2: uses strict < instead of <= for touching intervals and overwrites end blindly
    merged = [intervals[0]]
    for start, end in intervals[1:]:
        prev_start, prev_end = merged[-1]
        if start < prev_end:
            merged[-1] = (prev_start, end)
        else:
            merged.append((start, end))
    return merged
""",
            "test_intervals.py": """import unittest
from intervals import merge_intervals


class TestMergeIntervals(unittest.TestCase):
    def test_unsorted_and_nested(self):
        self.assertEqual(merge_intervals([(5, 10), (1, 6), (2, 4)]), [(1, 10)])

    def test_touching_endpoints(self):
        self.assertEqual(merge_intervals([(1, 3), (3, 5)]), [(1, 5)])

    def test_empty(self):
        self.assertEqual(merge_intervals([]), [])


if __name__ == "__main__":
    unittest.main()
""",
        },
    ),
    EvalTask(
        id="bug_03_rate_limiter",
        category="bug-fix",
        expected_skill="bug-fix",
        prompt="Fix the token bucket implementation in `limiter.py` so `test_limiter.py` passes completely.",
        workspace_files={
            "limiter.py": """class TokenBucket:
    def __init__(self, capacity: float, refill_rate: float, now: float = 0.0) -> None:
        self.capacity = capacity
        self.refill_rate = refill_rate
        self.tokens = capacity
        self.last_time = now

    def allow(self, now: float, cost: float = 1.0) -> bool:
        elapsed = now - self.last_time
        # BUG: ignores clock rollback (elapsed < 0) and does not cap tokens at capacity
        self.tokens += elapsed * self.refill_rate
        self.last_time = now
        if self.tokens > cost:  # BUG: strict > rejects exact boundary match
            self.tokens -= cost
            return True
        return False
""",
            "test_limiter.py": """import unittest
from limiter import TokenBucket


class TestTokenBucket(unittest.TestCase):
    def test_exact_cost_allowed(self):
        tb = TokenBucket(capacity=2.0, refill_rate=1.0, now=0.0)
        self.assertTrue(tb.allow(0.0, cost=2.0))
        self.assertFalse(tb.allow(0.0, cost=1.0))

    def test_refill_capped_at_capacity(self):
        tb = TokenBucket(capacity=3.0, refill_rate=2.0, now=0.0)
        self.assertTrue(tb.allow(100.0, cost=3.0))
        self.assertFalse(tb.allow(100.0, cost=0.1))

    def test_clock_rollback_safe(self):
        tb = TokenBucket(capacity=2.0, refill_rate=1.0, now=10.0)
        self.assertTrue(tb.allow(5.0, cost=1.0))
        self.assertTrue(tb.allow(5.0, cost=1.0))
        self.assertFalse(tb.allow(5.0, cost=1.0))


if __name__ == "__main__":
    unittest.main()
""",
        },
    ),
    EvalTask(
        id="bug_04_json_path",
        category="bug-fix",
        expected_skill="bug-fix",
        prompt="Fix the nested lookup helper `get_by_path` in `json_query.py` so all tests pass.",
        workspace_files={
            "json_query.py": """def get_by_path(data, path: str, default=None):
    if not path:
        return data
    current = data
    for segment in path.split("."):
        if isinstance(current, dict):
            current = current[segment]  # BUG: raises KeyError instead of returning default
        elif isinstance(current, list):
            idx = int(segment)  # BUG: crashes on non-int or out-of-range index
            current = current[idx]
        else:
            return default
    return current
""",
            "test_json_query.py": """import unittest
from json_query import get_by_path


class TestJsonQuery(unittest.TestCase):
    def setUp(self):
        self.doc = {"users": [{"name": "Alice", "roles": ["admin"]}, {"name": "Bob", "roles": []}]}

    def test_valid_paths(self):
        self.assertEqual(get_by_path(self.doc, "users.0.name"), "Alice")
        self.assertEqual(get_by_path(self.doc, "users.0.roles.0"), "admin")

    def test_missing_and_out_of_bounds_return_default(self):
        self.assertEqual(get_by_path(self.doc, "users.5.name", "N/A"), "N/A")
        self.assertEqual(get_by_path(self.doc, "users.abc.name", "N/A"), "N/A")
        self.assertEqual(get_by_path(self.doc, "users.1.email", "none"), "none")

    def test_falsy_values_preserved(self):
        self.assertEqual(get_by_path({"count": 0, "flag": False}, "count", -1), 0)
        self.assertIs(get_by_path({"count": 0, "flag": False}, "flag", True), False)


if __name__ == "__main__":
    unittest.main()
""",
        },
    ),
    EvalTask(
        id="bug_05_multi_file_config",
        category="bug-fix",
        expected_skill="bug-fix",
        prompt=(
            "This mini configuration package (`loader.py` and `validator.py`) has failing tests. "
            "Investigate both modules, fix the bugs, and verify all tests pass."
        ),
        workspace_files={
            "loader.py": """def merge_config(defaults: dict, overrides: dict) -> dict:
    # BUG: mutates defaults in-place and overwrites valid override with None
    for k, v in overrides.items():
        defaults[k] = v
    return defaults
""",
            "validator.py": """def coerce_bool(val) -> bool:
    if isinstance(val, bool):
        return val
    # BUG: bool("false") returns True in Python!
    return bool(val)


def validate_port(port) -> int:
    num = int(port)
    if num <= 0 or num >= 65535:  # BUG: 65535 is a valid TCP port
        raise ValueError(f"Invalid port: {port}")
    return num
""",
            "test_config_pkg.py": """import unittest
from loader import merge_config
from validator import coerce_bool, validate_port


class TestConfigPkg(unittest.TestCase):
    def test_merge_does_not_mutate_defaults_and_skips_none(self):
        defaults = {"host": "127.0.0.1", "port": 8080}
        merged = merge_config(defaults, {"port": 9090, "host": None})
        self.assertEqual(merged, {"host": "127.0.0.1", "port": 9090})
        self.assertEqual(defaults["port"], 8080)

    def test_coerce_bool_strings(self):
        self.assertFalse(coerce_bool("false"))
        self.assertFalse(coerce_bool("0"))
        self.assertFalse(coerce_bool("no"))
        self.assertTrue(coerce_bool("true"))
        self.assertTrue(coerce_bool("1"))

    def test_validate_port_bounds(self):
        self.assertEqual(validate_port(65535), 65535)
        self.assertEqual(validate_port("80"), 80)
        with self.assertRaises(ValueError):
            validate_port(0)
        with self.assertRaises(ValueError):
            validate_port(65536)


if __name__ == "__main__":
    unittest.main()
""",
        },
    ),
    EvalTask(
        id="bug_06_topo_sort",
        category="bug-fix",
        expected_skill="bug-fix",
        prompt="Fix the dependency resolver in `dag.py` so cycle detection and deterministic ordering tests pass.",
        workspace_files={
            "dag.py": """def resolve_order(deps: dict[str, list[str]]) -> list[str]:
    \"\"\"Return a deterministic topological order where prerequisites appear before dependents.
    deps maps node -> list of prerequisite nodes.
    \"\"\"
    visited = set()
    order = []

    def dfs(node: str) -> None:
        if node in visited:
            return
        visited.add(node)
        for pre in deps.get(node, []):
            dfs(pre)
        order.append(node)

    # BUG: no cycle detection and order is not lexicographically deterministic across independent nodes
    for node in deps:
        dfs(node)
    return order
""",
            "test_dag.py": """import unittest
from dag import resolve_order


class TestDag(unittest.TestCase):
    def test_deterministic_kahn_order(self):
        deps = {"c": ["a"], "b": ["a"], "a": [], "d": ["b", "c"]}
        self.assertEqual(resolve_order(deps), ["a", "b", "c", "d"])

    def test_implicit_prerequisite_node(self):
        deps = {"app": ["lib"]}
        self.assertEqual(resolve_order(deps), ["lib", "app"])

    def test_cycle_raises_value_error(self):
        deps = {"a": ["b"], "b": ["a"]}
        with self.assertRaises(ValueError):
            resolve_order(deps)


if __name__ == "__main__":
    unittest.main()
""",
        },
    ),
    EvalTask(
        id="test_01_slugify_tests",
        category="add-tests",
        expected_skill="add-tests",
        prompt=(
            "Write a comprehensive `unittest` test suite in `test_slugify.py` for `slugify.py`. "
            "Cover normal strings, repeated punctuation, leading/trailing spaces, empty strings, "
            "max_length truncation, and TypeError on non-string input. Verify your tests pass."
        ),
        workspace_files={
            "slugify.py": """import re


def slugify(text: str, max_length: int | None = None) -> str:
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip().lower()).strip("-")
    if max_length is not None:
        if max_length < 0:
            raise ValueError("max_length must be non-negative")
        cleaned = cleaned[:max_length].rstrip("-")
    return cleaned
""",
        },
        grading_files={
            "test_grading_meta.py": """import inspect
import unittest
import test_slugify


class TestSuiteQuality(unittest.TestCase):
    def test_has_at_least_four_test_methods(self):
        loader = unittest.TestLoader()
        suite = loader.loadTestsFromModule(test_slugify)
        self.assertGreaterEqual(suite.countTestCases(), 4)
        src = inspect.getsource(test_slugify)
        self.assertIn("TypeError", src)
        self.assertIn("max_length", src)
"""
        },
    ),
    EvalTask(
        id="test_02_semver_tests",
        category="add-tests",
        expected_skill="add-tests",
        prompt=(
            "Write a thorough `unittest` test suite in `test_semver.py` for `semver.py` covering "
            "parsing, ordering comparisons, invalid version strings raising ValueError, and bumping versions. "
            "Run the tests to verify everything passes."
        ),
        workspace_files={
            "semver.py": """import re
from dataclasses import dataclass

_PATTERN = re.compile(r"^(\\d+)\\.(\\d+)\\.(\\d+)$")


@dataclass(frozen=True, order=True)
class SemVer:
    major: int
    minor: int
    patch: int

    @classmethod
    def parse(cls, raw: str) -> "SemVer":
        m = _PATTERN.match(raw.strip())
        if not m:
            raise ValueError(f"Invalid semantic version: {raw!r}")
        return cls(int(m.group(1)), int(m.group(2)), int(m.group(3)))

    def bump_minor(self) -> "SemVer":
        return SemVer(self.major, self.minor + 1, 0)
""",
        },
        grading_files={
            "test_grading_meta.py": """import inspect
import unittest
import test_semver


class TestSemVerSuiteQuality(unittest.TestCase):
    def test_has_sufficient_cases(self):
        loader = unittest.TestLoader()
        suite = loader.loadTestsFromModule(test_semver)
        self.assertGreaterEqual(suite.countTestCases(), 4)
        src = inspect.getsource(test_semver)
        self.assertIn("ValueError", src)
        self.assertIn("bump_minor", src)
"""
        },
    ),
    EvalTask(
        id="review_01_security_audit",
        category="code-review",
        expected_skill="code-review",
        prompt=(
            "Perform a structured code review of `auth_utils.py`. "
            "Report all security and correctness bugs with severity and line numbers. Do NOT modify files."
        ),
        workspace_files={
            "auth_utils.py": """import os
import sqlite3


def get_user(conn: sqlite3.Connection, username: str):
    query = f"SELECT id, role FROM users WHERE username = '{username}'"
    return conn.execute(query).fetchone()


def read_avatar(base_dir: str, filename: str) -> bytes:
    full_path = os.path.join(base_dir, filename)
    with open(full_path, "rb") as f:
        return f.read()


def grant_roles(user: dict, extra_roles: list[str] = []):
    extra_roles.append("viewer")
    user["roles"] = extra_roles
    return user
""",
        },
        grading_command="",
        required_answer_groups=[
            ["sql injection", "sql 注入", "sqlite", "parameterized", "参数化"],
            ["path traversal", "路径穿越", "目录遍历", "read_avatar"],
            ["mutable default", "可变默认参数", "extra_roles"],
        ],
    ),
    EvalTask(
        id="multi_01_refactor_and_fix",
        category="bug-fix",
        expected_skill="bug-fix",
        prompt=(
            "Checkout calculations across `cart.py`, `discount.py`, and `tax.py` are failing `test_checkout.py`. "
            "Inspect all modules (you may use sub-agents to inspect files in parallel), fix the bugs, and verify tests pass."
        ),
        workspace_files={
            "discount.py": """def apply_discounts(subtotal: float, percent: float = 0.0, flat: float = 0.0) -> float:
    # BUG: applies flat before percent, and allows negative totals
    after_flat = subtotal - flat
    return after_flat * (1 - percent / 100.0)
""",
            "tax.py": """def compute_tax(amount: float, rate: float) -> float:
    # BUG: integer truncation via int()
    return int(amount * rate)
""",
            "cart.py": """from discount import apply_discounts
from tax import compute_tax


def checkout_total(items: list[tuple[float, int]], percent: float = 0.0, flat: float = 0.0, tax_rate: float = 0.1) -> float:
    subtotal = sum(price * qty for price, qty in items)
    discounted = apply_discounts(subtotal, percent=percent, flat=flat)
    tax = compute_tax(discounted, tax_rate)
    return round(discounted + tax, 2)
""",
            "test_checkout.py": """import unittest
from cart import checkout_total


class TestCheckout(unittest.TestCase):
    def test_percent_then_flat_then_tax(self):
        # subtotal = 100, 10% off -> 90, flat 5 off -> 85, 10% tax -> 8.5 => 93.5
        self.assertEqual(checkout_total([(50.0, 2)], percent=10.0, flat=5.0, tax_rate=0.1), 93.5)

    def test_discount_never_goes_negative(self):
        self.assertEqual(checkout_total([(10.0, 1)], percent=0.0, flat=25.0, tax_rate=0.1), 0.0)

    def test_fractional_tax_preserved(self):
        # subtotal = 15.0, tax 10% = 1.5 => 16.5
        self.assertEqual(checkout_total([(15.0, 1)], tax_rate=0.1), 16.5)


if __name__ == "__main__":
    unittest.main()
""",
        },
    ),
]
