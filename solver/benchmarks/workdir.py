"""Where benchmark inputs, raw results and reports live.

Case definitions and reports are in the repository. Raw results from both
solvers go to a scratch workdir outside it, which is never committed:
``%USERPROFILE%\\wavesim_cst_bench`` by default, or ``$WAVESIM_CST_BENCH``.
"""

import os
import pathlib

ENV_VAR = "WAVESIM_CST_BENCH"

PACKAGE_DIR = pathlib.Path(__file__).resolve().parent
CASES_DIR = PACKAGE_DIR / "cases"
REPO_ROOT = PACKAGE_DIR.parents[1]
REPORTS_DIR = REPO_ROOT / "docs" / "solver" / "cst_benchmark"


def root() -> pathlib.Path:
    path = os.environ.get(ENV_VAR) or os.path.join(
        os.path.expanduser("~"), "wavesim_cst_bench")
    return pathlib.Path(path)


def wavesim_result(case_id: str) -> pathlib.Path:
    return root() / "wavesim" / f"{case_id}.wavesim.json"


def reference_result(case_id: str) -> pathlib.Path:
    return root() / "refs" / f"{case_id}.cst.json"


def case_file(case_id: str) -> pathlib.Path:
    return CASES_DIR / f"{case_id}.json"


def all_case_ids(prefix: str = "") -> list:
    return sorted(p.stem for p in CASES_DIR.glob(f"{prefix}*.json"))
