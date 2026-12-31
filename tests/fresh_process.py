"""Run a test body in a fresh Python process.

On this Windows machine, a pytest process that has built a package with torch loaded can hit an
access violation while a child `python -I` imports torch too. Running the build and the isolated
import check in a fresh interpreter avoids that, while keeping the check exactly the same.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FRESH_TIMEOUT_SEC = 1200.0
WIN_PYTEST_CLOSURE_REASON = (
    "Under pytest on this Windows machine the parent process dies with an access violation while a "
    "child imports torch; the same check passes standalone. Run python -m tests.fresh_process on "
    "Windows; the Colab supervisors also run it as a pre-flight before any session."
)

CLOSURE_BODIES = (
    ("tests.test_pt_c1_stage2_colab", "_colab_code_tars_build_body"),
    ("tests.fresh_process", "verify_closures_json"),
    ("tests.test_pt_c1_stage2_crops", "_crops_package_isolated_imports_all_closure_modules_body"),
    ("tests.test_pt_c1_stage2", "_stage2_package_isolated_imports_all_closure_modules_body"),
)


def run_body_in_fresh_process(module: str, func_name: str, tmp_path: Path) -> None:
    """Call `module.func_name(tmp_path)` in a new interpreter and fail with its output if it fails."""
    code = (
        "import sys; from pathlib import Path; import importlib; "
        f"getattr(importlib.import_module({module!r}), {func_name!r})(Path(sys.argv[1]))"
    )
    env = {
        **os.environ,
        "PYTHONPATH": str(REPO_ROOT),
        "CUDA_VISIBLE_DEVICES": "-1",
        "MKL_ENABLE_INSTRUCTIONS": "SSE4_2",
        "PYTHONUTF8": "1",
    }
    res = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=FRESH_TIMEOUT_SEC,
    )
    assert res.returncode == 0, f"{module}.{func_name} failed (rc={res.returncode}):\n{res.stdout}\n{res.stderr}"


def verify_closures_json(tmp_path: Path) -> None:
    """Import each unpacked package listed in `closures.json` in isolation.

    Only the verifier is imported here (not the test modules), the same way the Colab supervisors'
    pre-flight runs it; a parent that imported the heavy test modules can crash on Windows.
    """
    import json

    from scripts.package_kaggle_pt_c1_stage2_crops import (
        verify_isolated_package_imports,
    )

    closures = json.loads((tmp_path / "closures.json").read_text(encoding="utf-8"))
    for pkg_name, modules in closures.items():
        res = verify_isolated_package_imports(tmp_path / pkg_name, modules)
        assert res.returncode == 0, f"{pkg_name} closure failed:\n{res.stdout}\n{res.stderr}"


def main() -> int:
    """Run every stage-2 closure check outside pytest, each body in a fresh interpreter."""
    import tempfile

    with tempfile.TemporaryDirectory() as root:
        for module, func_name in CLOSURE_BODIES:
            # The colab build and verify bodies share one directory; the others get their own.
            sub = "colab" if module.endswith(("_colab", "fresh_process")) else func_name
            tmp = Path(root) / sub
            tmp.mkdir(exist_ok=True)
            run_body_in_fresh_process(module, func_name, tmp)
            print(f"OK {module}.{func_name}", flush=True)
    print("All stage-2 closure checks passed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
