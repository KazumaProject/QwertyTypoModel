#!/usr/bin/env python3
"""Generate the verified Colab notebook `notebooks/build_sumire_qwerty_corpus_colab.ipynb`.

Enforces all Sumire Colab notebook quality standards:
  - Fail-fast HF_TOKEN (`userdata.get` with SecretNotFoundError handling) & whoami check
  - Safe pip install without `--upgrade` breaking Colab preinstalled pyarrow/huggingface-hub
  - Real-time streaming `subprocess.Popen(..., stdout=PIPE, stderr=STDOUT)` (no silent subprocess.run)
  - Guaranteed `try / finally: runtime.unassign()` so zero CU is wasted on finish or error
  - Full `ast.parse()` syntax validation across every code cell
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_NB = REPO_ROOT / "notebooks" / "build_sumire_qwerty_corpus_colab.ipynb"


def _md(lines: list[str]) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [ln + "\n" for ln in lines[:-1]] + ([lines[-1]] if lines else []),
    }


def _code(src: str) -> dict:
    # Validate syntax strictly via ast.parse()
    ast.parse(src)
    lines = src.splitlines()
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [ln + "\n" for ln in lines[:-1]] + ([lines[-1]] if lines else []),
    }


def build_notebook() -> dict:
    cells = [
        _md(
            [
                "# Sumire QWERTY English & Romaji Corpus Builder (HF-Native, Zero Local SSD)",
                "",
                "- **Strict Permissive Licenses ONLY**: SCOWL-70 (US/GB/CA, no AU — HPND), FineWeb / FineWeb-2 `jpn_Jpan` (ODC-By 1.0), OpenAssistant `oasst2` / `llm-jp/oasst2-33k-ja` (Apache-2.0), SudachiDict core (Apache-2.0), Curated Guard (CC0-1.0).",
                "- **Workflow**: Run `MODE = 'pilot'` (1% = 300k EN + 150k RO) first -> inspect all 7 QA gates & human samples -> switch to `MODE = 'full'` (30M EN + 15M RO) only after all 7 QA gates pass.",
                "- **Recommended Runtime**: Colab **CPU High-RAM** (~0.3 CU/h, 8-12 vCPU). GPU is NOT needed for corpus building.",
                "- **Auto-shutdown**: Wrapped in `try / finally: google.colab.runtime.unassign()` to prevent CU waste.",
            ]
        ),
        _code(
            """# Cell 1: Configuration & Fail-Fast Auth / Environment Verification
import os
import sys

# === User Configuration ===
GITHUB_REPO_URL = "https://github.com/KazumaProject/QwertyTypoModel.git"
GITHUB_BRANCH = "main"
HF_DATASET_REPO = "KazumaNaka/sumire-qwerty-typo-corpus-v1"
MODE = "pilot"          # "pilot" (1% QA first) or "full" (45M production)
PATH_PREFIX = ""        # empty -> auto ("pilot" or "v1")
OVERWRITE = False       # set True to rebuild existing shards cleanly after pipeline updates
WORKERS = max(2, min(8, (os.cpu_count() or 4) - 1))
BATCH_COMMIT_SIZE = 8
AUTO_UNASSIGN = True    # ALWAYS release Colab runtime on completion or error

# Fail-fast HF_TOKEN check (supports Colab Secrets or env var)
hf_token = os.environ.get("HF_TOKEN", "").strip()
if not hf_token:
    try:
        from google.colab import userdata
        hf_token = (userdata.get("HF_TOKEN") or "").strip()
    except Exception as exc:
        raise RuntimeError(
            "HF_TOKEN not found! Add HF_TOKEN (write permission) to Colab Secrets "
            f"(key icon on left sidebar). Details: {exc}"
        ) from exc
if not hf_token:
    raise RuntimeError("HF_TOKEN is empty! Please set a valid write-scoped Hugging Face token.")
os.environ["HF_TOKEN"] = hf_token

# Optional GitHub token for private repo clone
gh_token = os.environ.get("GITHUB_TOKEN", "").strip()
if not gh_token:
    try:
        from google.colab import userdata
        gh_token = (userdata.get("GITHUB_TOKEN") or "").strip()
    except Exception:
        gh_token = ""
if gh_token:
    os.environ["GITHUB_TOKEN"] = gh_token

print(f"[CFG] MODE={MODE} OVERWRITE={OVERWRITE} HF_DATASET_REPO={HF_DATASET_REPO} WORKERS={WORKERS} CPUs={os.cpu_count()}")
print(f"[CFG] Python={sys.version.split()[0]} AUTO_UNASSIGN={AUTO_UNASSIGN}")
"""
        ),
        _code(
            """# Cell 2: Clone Repo, Install Missing Deps Safely, Run Build + 7-Gate QA, Auto-Unassign
import importlib.util
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def run_streamed(cmd: list[str], cwd: str | None = None, env: dict[str, str] | None = None) -> None:
    print(f"\\n$ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed with exit code {rc}: {' '.join(cmd)}")


t_start = time.time()
work_dir = Path("/content/QwertyTypoModel")

try:
    # 1. Install only missing lightweight packages (never `--upgrade` Colab preinstalled pyarrow/numpy!)
    needed = []
    for mod_name, pkg_spec in [
        ("datasets", "datasets>=2.20,<4.0"),
        ("huggingface_hub", "huggingface-hub>=0.24"),
        ("pyarrow", "pyarrow>=15.0"),
        ("sudachipy", "sudachipy>=0.6.8"),
        ("sudachidict_core", "sudachidict-core>=20240409"),
    ]:
        if importlib.util.find_spec(mod_name) is None:
            needed.append(pkg_spec)
    if needed:
        run_streamed([sys.executable, "-m", "pip", "install", "-q", *needed])
    else:
        print("[ENV] All required packages already installed.", flush=True)

    # 2. Verify HF auth immediately before doing any heavy work
    from huggingface_hub import HfApi
    who = HfApi(token=os.environ["HF_TOKEN"]).whoami()
    print(f"[AUTH] Logged into Hugging Face as: {who.get('name')}", flush=True)

    # 3. Clean fresh clone of QwertyTypoModel
    if work_dir.exists():
        shutil.rmtree(work_dir)
    clone_url = GITHUB_REPO_URL
    if os.environ.get("GITHUB_TOKEN") and clone_url.startswith("https://"):
        clone_url = clone_url.replace("https://", f"https://{os.environ['GITHUB_TOKEN']}@", 1)
    run_streamed(["git", "clone", "--depth", "1", "--branch", GITHUB_BRANCH, clone_url, str(work_dir)])
    run_streamed(["git", "rev-parse", "--short", "HEAD"], cwd=str(work_dir))

    # 4. Assert bundled clean lexicon resources exist
    for rel_req in ("resources/scowl_en_70.txt.gz", "resources/sumire_en_manual_words.json", "NOTICE"):
        rf = work_dir / rel_req
        assert rf.is_file(), f"Missing required repo resource: {rf}"

    # 5. Run unit & 20k noise self-test first
    run_streamed([sys.executable, "scripts/verify_local_unit.py"], cwd=str(work_dir))

    # 6. Run HF-native streaming build & automated 7-gate QA
    build_cmd = [
        sys.executable,
        "scripts/build_hf_corpus.py",
        "--mode", MODE,
        "--hf-repo", HF_DATASET_REPO,
        "--workers", str(WORKERS),
        "--batch-commit-size", str(BATCH_COMMIT_SIZE),
    ]
    if PATH_PREFIX:
        build_cmd.extend(["--path-prefix", PATH_PREFIX])
    if OVERWRITE:
        build_cmd.append("--overwrite")
    run_streamed(build_cmd, cwd=str(work_dir))

    # 7. Stream-audit back from HF to verify remote shards & print human-review samples
    eff_prefix = PATH_PREFIX or ("pilot" if MODE == "pilot" else "v1")
    run_streamed(
        [
            sys.executable,
            "scripts/audit_hf_corpus.py",
            "--hf-repo", HF_DATASET_REPO,
            "--path-prefix", eff_prefix,
            "--max-shards", "4",
            "--print-samples", "25",
        ],
        cwd=str(work_dir),
    )

    print(f"\\n[SUCCESS] Completed MODE={MODE} in {(time.time() - t_start)/60:.1f} min.", flush=True)
finally:
    print(f"\\n[CLEANUP] Total elapsed: {(time.time() - t_start)/60:.1f} min", flush=True)
    if AUTO_UNASSIGN:
        try:
            from google.colab import runtime
            print("[CLEANUP] Calling google.colab.runtime.unassign()...", flush=True)
            runtime.unassign()
        except Exception as exc:
            print(f"[CLEANUP] runtime.unassign() skipped (non-Colab or already detached): {exc}", flush=True)
"""
        ),
    ]
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.11"},
        },
        "cells": cells,
    }


def main() -> None:
    nb = build_notebook()
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # Re-read and verify every code cell with ast.parse()
    loaded = json.loads(OUT_NB.read_text(encoding="utf-8"))
    code_cells = [c for c in loaded["cells"] if c["cell_type"] == "code"]
    for idx, cell in enumerate(code_cells):
        ast.parse("".join(cell["source"]))
        print(f"  [AST OK] Code cell {idx + 1}")
    print(f"Wrote {OUT_NB} ({len(code_cells)} code cells verified)")


if __name__ == "__main__":
    main()
