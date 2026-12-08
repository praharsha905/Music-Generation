"""Minimal test runner for environments without pytest (supports the tmp_path fixture only).

Usage:  python tests/run_without_pytest.py
Prefer `pytest` whenever it is installed.
"""

from __future__ import annotations

import importlib
import inspect
import pathlib
import sys
import tempfile
import traceback

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    failures = 0
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        try:
            module = importlib.import_module(f"tests.{path.stem}")
        except ImportError as exc:  # e.g. torch not installed in this environment
            print(f"SKIP {path.name}: {exc}")
            continue
        for name, fn in inspect.getmembers(module, inspect.isfunction):
            if not name.startswith("test_") or fn.__module__ != module.__name__:
                continue
            try:
                if "tmp_path" in inspect.signature(fn).parameters:
                    with tempfile.TemporaryDirectory() as d:
                        fn(pathlib.Path(d))
                else:
                    fn()
                print(f"PASS {path.stem}::{name}")
            except Exception:
                failures += 1
                print(f"FAIL {path.stem}::{name}")
                traceback.print_exc()
    print(f"\n{'OK' if failures == 0 else f'{failures} FAILED'}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
