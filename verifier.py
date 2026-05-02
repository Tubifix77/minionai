"""Verifier — deterministic code
validation. No LLM involved."""

import py_compile
import subprocess
import sys
import tempfile
import os
from pathlib import Path


def check_syntax(code: str) -> dict:
    """py_compile on a code string."""
    with tempfile.NamedTemporaryFile(
        suffix=".py",
        mode="w",
        delete=False,
        encoding="utf-8",
    ) as f:
        f.write(code)
        tmp = f.name
    try:
        py_compile.compile(
            tmp, doraise=True
        )
        return {"ok": True,
                "error": None}
    except py_compile.PyCompileError as e:
        return {"ok": False,
                "error": str(e)}
    finally:
        os.unlink(tmp)


def check_imports(code: str) -> dict:
    """Try importing the code as a
    module via subprocess."""
    with tempfile.NamedTemporaryFile(
        suffix=".py",
        mode="w",
        delete=False,
        encoding="utf-8",
    ) as f:
        f.write(code)
        tmp = f.name
    # Use sys.argv to pass path
    # safely — avoids backslash
    # escaping issues on Windows
    script = (
        "import importlib.util, sys;"
        "p=sys.argv[1];"
        "s=importlib.util"
        ".spec_from_file_location('t',p);"
        "m=importlib.util"
        ".module_from_spec(s);"
        "s.loader.exec_module(m)"
    )
    try:
        r = subprocess.run(
            [sys.executable, "-c",
             script, tmp],
            capture_output=True,
            text=True, timeout=10,
        )
        if r.returncode == 0:
            return {"ok": True,
                    "error": None}
        return {
            "ok": False,
            "error": r.stderr.strip(),
        }
    finally:
        os.unlink(tmp)


def run_tests(test_code: str,
              target_code: str) -> dict:
    """Run pytest on test_code that
    imports target_code."""
    d = tempfile.mkdtemp()
    tgt = Path(d) / "target.py"
    tst = Path(d) / "test_target.py"
    tgt.write_text(target_code,
                   encoding="utf-8")
    tst.write_text(test_code,
                   encoding="utf-8")
    try:
        r = subprocess.run(
            [sys.executable, "-m",
             "pytest", str(tst), "-v",
             "--tb=short"],
            capture_output=True,
            text=True, timeout=30,
            cwd=d,
        )
        out = r.stdout + r.stderr
        ok = r.returncode == 0
        passed = out.count(" PASSED")
        failed = out.count(" FAILED")
        return {
            "ok": ok,
            "passed": passed,
            "failed": failed,
            "output": out,
        }
    finally:
        import shutil
        shutil.rmtree(d,
                       ignore_errors=True)


def verify(code: str,
           test_code: str = None
           ) -> dict:
    """Full verification pipeline."""
    result = {}
    syn = check_syntax(code)
    result["syntax"] = syn
    if not syn["ok"]:
        return result
    imp = check_imports(code)
    result["imports"] = imp
    if not imp["ok"]:
        return result
    if test_code:
        result["tests"] = run_tests(
            test_code, code
        )
    return result
