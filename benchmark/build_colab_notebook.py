"""Rebuild E:\\LLM-Inference-Hackathon\\run-hackathon-t4.ipynb from current project files."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import textwrap
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT.parent / "run-hackathon-t4.ipynb"
TUNE_NOTEBOOK_PATH = PROJECT_ROOT.parent / "tune-t4.ipynb"
VERIFY_MATH_NOTEBOOK_PATH = PROJECT_ROOT.parent / "verify-sdpa-math-t4.ipynb"

BUNDLE_FILES = [
    "submission.py",
    "requirements.txt",
    "public-workloads.json",
    "adapter-canary.json",
    "engine/__init__.py",
    "engine/baseline.py",
    "engine/cache.py",
    "engine/scheduler.py",
    "engine/types.py",
    "benchmark/__init__.py",
    "benchmark/oracle.py",
    "benchmark/practice.py",
    "benchmark/prepare_inputs.py",
    "benchmark/replay.py",
    "benchmark/setup_t4.py",
    "benchmark/t4_check.py",
    "benchmark/requirements-t4.txt",
    "benchmark/requirements.txt",
    "tests/__init__.py",
    "tests/test_canary.py",
    "tests/test_engine.py",
    "tests/test_practice.py",
]

TUNE_BUNDLE_FILES = BUNDLE_FILES + [
    "benchmark/stress.py",
    "benchmark/optimize_t4.py",
    "tests/test_stress.py",
]

VERIFY_MATH_BUNDLE_FILES = BUNDLE_FILES + [
    "benchmark/stress.py",
    "benchmark/optimize_t4.py",
    "benchmark/verify_sdpa_math.py",
    "tests/test_stress.py",
]


def _encode_bundle(files: list[str]) -> tuple[str, list[str]]:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in files:
            zf.write(PROJECT_ROOT / rel, arcname=rel)
    payload = buf.getvalue()
    digest = hashlib.sha256(payload).hexdigest()
    b64 = base64.b64encode(payload).decode("ascii")
    lines = [f"    {chunk!r}\n" for chunk in textwrap.wrap(b64, 96)]
    return digest, lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tune", action="store_true", help="Build E:\\LLM-Inference-Hackathon\\tune-t4.ipynb")
    parser.add_argument(
        "--verify-math",
        action="store_true",
        help="Build E:\\LLM-Inference-Hackathon\\verify-sdpa-math-t4.ipynb",
    )
    args = parser.parse_args()

    if args.verify_math:
        out_path = VERIFY_MATH_NOTEBOOK_PATH
        files_list = VERIFY_MATH_BUNDLE_FILES
    elif args.tune:
        out_path = TUNE_NOTEBOOK_PATH
        files_list = TUNE_BUNDLE_FILES
    else:
        out_path = NOTEBOOK_PATH
        files_list = BUNDLE_FILES
    digest, lines = _encode_bundle(files_list)

    if args.verify_math:
        title = (
            "# Drafts on Two Clocks — Math-SDPA Full T4 Verification\n\n"
            "Select **Runtime -> Change runtime type -> T4 GPU** and choose **Run all**. "
            "Keeps current `submission.py` untouched while testing `sdpa_math_decode=True` (`near_tie_margin=0.0`) "
            "across all 6 stress traces and 3 public practice trials per variant, probes SDPA backend choices, "
            "and downloads the verification JSONs.\n"
        )
        run_cmd = 'subprocess.run([sys.executable, "-m", "benchmark.verify_sdpa_math"], check=True)\n'
        download_source = [
            "import json\n",
            "from google.colab import files\n",
            'summary_path = project / "results" / "sdpa_math_verification.json"\n',
            "summary = json.loads(summary_path.read_text())\n",
            'print("ready_to_promote:", summary["ready_to_promote"], "score:", summary["practice"]["practice_score_70"])\n',
            "for rel in (\n",
            '    "results/sdpa_math_verification.json",\n',
            '    "results/practice_sdpa_math.json",\n',
            '    "results/stress_sdpa_math.json",\n',
            "):\n",
            "    files.download(str(project / rel))\n",
        ]
    elif args.tune:
        title = (
            "# Drafts on Two Clocks — T4 Exactness & Pressure Stall Tuning\n\n"
            "Select **Runtime -> Change runtime type -> T4 GPU** and choose **Run all**. "
            "This ~60s check measures `burst_s2_r3` margins up to pos 8, sweeps precision/margin exactness on `burst_s2`, "
            "benchmarks exact winners on public Burst + Pressure, and downloads `results/t4_tune.json`.\n"
        )
        run_cmd = 'subprocess.run([sys.executable, "-m", "benchmark.optimize_t4", "--out", "results/t4_tune.json"], check=True)\n'
        download_source = [
            "import json\n",
            "from google.colab import files\n",
            'result = project / "results" / "t4_tune.json"\n',
            "raw = json.loads(result.read_text())\n",
            'print("Best candidate:", raw["best_candidate"])\n',
            "files.download(str(result))\n",
        ]
    else:
        title = (
            "# Drafts on Two Clocks — Final T4 Practice Benchmark\n\n"
            "Select **Runtime -> Change runtime type -> T4 GPU** before running all cells. "
            "This notebook unpacks the final `optimized` (`128/128` + batched decode + `sdpa_math_decode=True`) and "
            "`ablation` (`128/128` unbatched decode) engine, installs the pinned T4 packages, "
            "runs unit tests, runs all 18 practice trials (`python -m benchmark.practice`), "
            "verifies exactness and guards, and downloads `results/practice.json`.\n"
        )
        run_cmd = 'subprocess.run([sys.executable, "-m", "benchmark.practice"], check=True)\n'
        download_source = [
            "import json\n",
            "from google.colab import files\n",
            'result = project / "results" / "practice.json"\n',
            "raw = json.loads(result.read_text())\n",
            'print("ENV:", raw["environment"])\n',
            'for family in ("burst", "pressure"):\n',
            '    for variant in ("baseline", "ablation", "optimized"):\n',
            '        trials = raw["workloads"][family][variant]["trials"]\n',
            '        assert len(trials) == 3\n',
            "files.download(str(result))\n",
        ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "colab": {"name": out_path.name},
            "accelerator": "GPU",
        },
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": [title]},
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": [
                    "from pathlib import Path\n",
                    "import base64, hashlib, io, os, subprocess, sys, tempfile, zipfile\n",
                    "\n",
                    'gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip()\n',
                    'if len(gpu.splitlines()) != 1 or gpu.split()[-1] != "T4":\n',
                    '    raise RuntimeError(f"Select one hosted T4 before continuing. Detected {gpu}")\n',
                    "payload = base64.b64decode(\n",
                    *lines,
                    ")\n",
                    f"assert hashlib.sha256(payload).hexdigest() == {digest!r}\n",
                    'project = Path(tempfile.mkdtemp(prefix="two-clocks-", dir="/content"))\n',
                    "with zipfile.ZipFile(io.BytesIO(payload)) as bundle:\n",
                    "    bundle.extractall(project)\n",
                    "os.chdir(project)\n",
                    'print(f"Prepared {project} on {gpu}")\n',
                    'subprocess.run([sys.executable, "benchmark/setup_t4.py"], check=True)\n',
                ],
            },
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": [
                    "from pathlib import Path\n",
                    "import subprocess, sys\n",
                    "\n",
                    "assert Path('tests/test_canary.py').is_file(), 'Run this from the extracted project folder'\n",
                    "Path('tests/__init__.py').touch(exist_ok=True)\n",
                    "subprocess.run([sys.executable, 'tests/test_canary.py'], check=True)\n",
                    "test = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n",
                    "print(test.stdout, flush=True)\n",
                    "test.check_returncode()\n",
                ],
            },
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": [run_cmd],
            },
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": download_source,
            },
        ],
    }
    out_path.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} (sha256={digest})")


if __name__ == "__main__":
    main()
