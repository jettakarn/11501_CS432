"""
Zero-Dependency Test Runner for `tests/` (Compatible with `pytest` and stdlib Python).

If `pytest` is installed (e.g., on the RTX 3070 workstation), delegates directly to `pytest`.
Otherwise, provides a lightweight `pytest`-compatible runner supporting `tmp_path`,
`@pytest.mark.parametrize`, and `pytest.raises` so the entire test suite runs offline.
"""

from __future__ import annotations

from contextlib import contextmanager
import importlib.util
import inspect
from pathlib import Path
import re
import sys
import tempfile
import traceback
import types
from typing import Any, Callable, Iterator, List, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _install_pytest_shim() -> types.ModuleType:
    shim = types.ModuleType("pytest")

    @contextmanager
    def raises(expected_exc: type[BaseException], match: str | None = None) -> Iterator[None]:
        try:
            yield
        except expected_exc as exc:
            if match is not None and not re.search(match, str(exc)):
                raise AssertionError(
                    f"Exception '{exc}' did not match pattern '{match}'"
                ) from exc
            return
        raise AssertionError(f"Expected {expected_exc.__name__} was not raised.")

    class _Mark:
        @staticmethod
        def parametrize(argnames: str, argvalues: List[Any]) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
            names = [a.strip() for a in argnames.split(",") if a.strip()]

            def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
                setattr(fn, "_parametrize_spec", (names, list(argvalues)))
                return fn

            return decorator

    shim.raises = raises  # type: ignore[attr-defined]
    shim.mark = _Mark()  # type: ignore[attr-defined]
    sys.modules["pytest"] = shim
    return shim


def _run_with_shim() -> int:
    _install_pytest_shim()
    test_files = sorted(TESTS_DIR.glob("test_*.py"))
    passed = 0
    failed: List[Tuple[str, str]] = []

    for tf in test_files:
        spec = importlib.util.spec_from_file_location(tf.stem, tf)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        for name, obj in inspect.getmembers(mod, inspect.isfunction):
            if not name.startswith("test_"):
                continue
            sig = inspect.signature(obj)
            param_spec = getattr(obj, "_parametrize_spec", None)

            cases: List[Tuple[str, dict[str, Any]]] = []
            if param_spec is not None:
                p_names, p_vals = param_spec
                for val in p_vals:
                    if len(p_names) == 1:
                        kw = {p_names[0]: val}
                    else:
                        kw = dict(zip(p_names, val))
                    cases.append((f"{tf.name}::{name}[{val}]", kw))
            else:
                cases.append((f"{tf.name}::{name}", {}))

            for label, extra_kw in cases:
                try:
                    with tempfile.TemporaryDirectory() as td:
                        call_kw = dict(extra_kw)
                        if "tmp_path" in sig.parameters:
                            call_kw["tmp_path"] = Path(td)
                        obj(**call_kw)
                    print(f"  [PASS] {label}")
                    passed += 1
                except BaseException:
                    tb = traceback.format_exc()
                    print(f"  [FAIL] {label}\n{tb}")
                    failed.append((label, tb))

    print(f"\nSummary: {passed} passed, {len(failed)} failed.")
    return 0 if not failed else 1


def main() -> int:
    if importlib.util.find_spec("pytest") is None:
        return _run_with_shim()
    import pytest as real_pytest  # type: ignore
    return int(real_pytest.main(["-v", str(TESTS_DIR)]))


if __name__ == "__main__":
    raise SystemExit(main())
