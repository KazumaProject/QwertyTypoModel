#!/usr/bin/env python3
"""Generate the verified Colab GPU training & evaluation notebook
`notebooks/train_sumire_qwerty_model_colab.ipynb`.

Enforces all Sumire Colab notebook quality standards:
  - Fail-fast CUDA GPU + VRAM check (no silent CPU crawl!)
  - Fail-fast HF_TOKEN (`userdata.get` with SecretNotFoundError handling) & whoami check
  - Secret-safe GitHub clone via temporary 0700 GIT_ASKPASS helper + log redaction
  - Safe pip install without `--upgrade` breaking Colab preinstalled torch/pyarrow/huggingface-hub
  - Google Drive checkpoint backup & cross-session resume (`RUN_ID` + `RESUME=True`)
  - Real-time streaming `subprocess.Popen(..., stdout=PIPE, stderr=STDOUT)` with secret redaction
  - Val-only threshold calibration (`tau_en`, `tau_ro`), zero-shot Gold 600 + JFLEG real typo eval,
    `KTV4` INT8 binary export + NumPy-vs-PyTorch parity verification, and atomic HF Model Repo upload
  - Guaranteed `try / finally: google.colab.runtime.unassign()` so zero CU is wasted
  - Full `ast.parse()` validation across every code cell
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_NB = REPO_ROOT / "notebooks" / "train_sumire_qwerty_model_colab.ipynb"


def _md(lines: list[str]) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [ln + "\n" for ln in lines[:-1]] + ([lines[-1]] if lines else []),
    }


def _code(src: str) -> dict:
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
                "# Sumire QWERTY English & Romaji Typo Model Trainer (`KTV4` INT8 NEON)",
                "",
                "- **Architecture**: Unified 6-layer Pre-LN Transformer Encoder (`d=256, H=8, d_ff=1024`, ~4.8M params, ~4.8 MB `KTV4` INT8 binary — 100% compatible with Sumire's pure-C++ ARM NEON engine `kana_typo_neon.cpp`).",
                "- **Data**: Streams verified `MANIFEST.json` SHA-256 shards directly from `KazumaNaka/sumire-qwerty-typo-corpus-v1` (`pilot` or `v1`) with Round-12 dynamic noise + input-level `EvalLeakGuard`.",
                "- **Zero-Leak Evaluation**: Checkpoint selection & `tau_en`/`tau_ro` sweep run **strictly on internal `val_en`/`val_ro` ONLY**. Evaluates zero-shot on **Gold EN 300**, **Gold RO 300**, **JFLEG Real Human English Typos**, and Clean/Prefix safety suites, plus exports & verifies **KTV4 INT8 numerical parity**.",
                "- **Cross-Session Resume**: Saves `last_checkpoint.pt` / `best_model.pt` atomically to Google Drive (`MyDrive/sumire-qwerty-typo-runs/<RUN_ID>`) after every epoch and publishes final verified artifacts to HF Private Model Repo.",
                "- **Recommended Runtime**: Colab **L4 GPU** (Pilot ~10-15 min, ~0.5-1.0 CU) or **A100 GPU** (Pilot ~5-8 min, ~1-2 CU).",
                "- **Auto-shutdown**: Wrapped in `try / finally: google.colab.runtime.unassign()` so zero CU is wasted on completion or error.",
            ]
        ),
        _code(
            """# Cell 1: Configuration & Fail-Fast GPU / Auth / Drive Verification
import os
import sys

# === User Configuration ===
GITHUB_REPO_URL = "https://github.com/KazumaProject/QwertyTypoModel.git"
GITHUB_BRANCH = "main"

HF_DATASET_REPO = "KazumaNaka/sumire-qwerty-typo-corpus-v1"
CORPUS_PREFIX = "pilot"        # "pilot" (450k diagnostic) or "v1" (45M production)

HF_MODEL_REPO = "KazumaNaka/sumire-qwerty-typo-model-v1"
RUN_ID = "pilot_v1"            # Used for both HF model subfolder & Drive resume dir
RESUME = True                  # Resume automatically from Drive backup if disconnected mid-run
USE_DRIVE_BACKUP = True        # Mount Google Drive for cross-session checkpoint backup

# Model & Training Hyperparameters (KTV4 ~4.8MB INT8)
EPOCHS = 10                    # Pilot diagnostic: 10 epochs (6M dynamic samples); Full v1: 5 epochs
BATCH_SIZE = 512               # Fits easily on T4/L4/A100 (~1.5 GB VRAM)
RO_REPEAT = 2                  # 2 -> balanced 1:1 EN/RO per epoch on 300k EN + 150k RO
LR = 8e-4
NUM_LAYERS = 6
D_MODEL = 256
N_HEADS = 8
D_FF = 1024
NUM_WORKERS = max(2, min(6, (os.cpu_count() or 4) - 1))
AUTO_UNASSIGN = True           # ALWAYS release Colab GPU runtime on completion or error

# 1. Fail-fast CUDA GPU & VRAM check (do NOT crawl on CPU by mistake!)
import torch
if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA GPU is NOT available! Go to Runtime -> Change runtime type -> select L4 or A100 GPU."
    )
gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
bf16_ok = torch.cuda.is_bf16_supported()
if vram_gb < 8.0:
    raise RuntimeError(f"Insufficient GPU VRAM ({vram_gb:.1f} GB < 8.0 GB required).")

# 2. Fail-fast HF_TOKEN check (supports Colab Secrets or env var)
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

# 3. Optional GitHub token (passed via temporary 0700 GIT_ASKPASS, NEVER logged or embedded in URL!)
gh_token = os.environ.get("GITHUB_TOKEN", "").strip()
if not gh_token:
    try:
        from google.colab import userdata
        gh_token = (userdata.get("GITHUB_TOKEN") or "").strip()
    except Exception:
        gh_token = ""
if gh_token:
    os.environ["GITHUB_TOKEN"] = gh_token

# 4. Mount Google Drive for cross-session checkpoint backup (optional)
DRIVE_BACKUP_DIR = ""
if USE_DRIVE_BACKUP:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)
    DRIVE_BACKUP_DIR = f"/content/drive/MyDrive/sumire-qwerty-typo-runs/{RUN_ID}"
    os.makedirs(DRIVE_BACKUP_DIR, exist_ok=True)
    assert os.path.isdir(DRIVE_BACKUP_DIR), f"Drive backup dir unavailable: {DRIVE_BACKUP_DIR}"

print(f"[GPU] {gpu_name} | VRAM={vram_gb:.1f} GB | BF16={bf16_ok} | CPUs={os.cpu_count()}")
print(f"[CFG] CORPUS={HF_DATASET_REPO}/{CORPUS_PREFIX} -> MODEL={HF_MODEL_REPO}/{RUN_ID}")
print(f"[CFG] EPOCHS={EPOCHS} BATCH={BATCH_SIZE} RO_REPEAT={RO_REPEAT} RESUME={RESUME} DRIVE={DRIVE_BACKUP_DIR or 'OFF'}")
print(f"[CFG] Python={sys.version.split()[0]} Torch={torch.__version__} AUTO_UNASSIGN={AUTO_UNASSIGN}")
"""
        ),
        _code(
            """# Cell 2: Secret-Safe Clone, Verify Deps, Train + Calibrate + Export KTV4 INT8 + Upload, Auto-Unassign
import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def _redact_secrets(text: str) -> str:
    for key in ("HF_TOKEN", "GITHUB_TOKEN"):
        val = os.environ.get(key, "").strip()
        if val and val in text:
            text = text.replace(val, f"***{key}_REDACTED***")
    return text


def run_streamed(cmd: list[str], cwd: str | None = None, env: dict[str, str] | None = None) -> None:
    print(f"\\n$ {_redact_secrets(' '.join(cmd))}", flush=True)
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
        print(_redact_secrets(line), end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed with exit code {rc}: {_redact_secrets(' '.join(cmd))}")


def clone_repo_secret_safe(repo_url: str, branch: str, dest: Path) -> None:
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    askpass_path: Path | None = None
    try:
        if env.get("GITHUB_TOKEN"):
            fd, raw_path = tempfile.mkstemp(prefix="git_askpass_", suffix=".sh")
            askpass_path = Path(raw_path)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write("#!/bin/sh\\n")
                f.write('case "$1" in\\n')
                f.write('  *Username*) printf "%s\\\\n" "x-access-token" ;;\\n')
                f.write('  *) printf "%s\\\\n" "$GITHUB_TOKEN" ;;\\n')
                f.write("esac\\n")
            os.chmod(askpass_path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
            env["GIT_ASKPASS"] = str(askpass_path)
        run_streamed(["git", "clone", "--depth", "1", "--branch", branch, repo_url, str(dest)], env=env)
    finally:
        if askpass_path is not None and askpass_path.exists():
            askpass_path.unlink(missing_ok=True)


t_start = time.time()
work_dir = Path("/content/QwertyTypoModel")
out_dir = Path(f"/content/out_{RUN_ID}")

try:
    # 1. Install ONLY missing lightweight packages (never `--upgrade` Colab preinstalled torch/pyarrow!)
    needed = []
    for mod_name, pkg_spec in [
        ("huggingface_hub", "huggingface-hub>=0.24"),
        ("pyarrow", "pyarrow>=15.0"),
        ("numpy", "numpy>=1.26"),
    ]:
        if importlib.util.find_spec(mod_name) is None:
            needed.append(pkg_spec)
    if needed:
        run_streamed([sys.executable, "-m", "pip", "install", "-q", *needed])
    else:
        print("[ENV] All required training packages already installed.", flush=True)

    # 2. Verify HF auth & corpus MANIFEST existence immediately before cloning/training
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ["HF_TOKEN"])
    who = api.whoami()
    print(f"[AUTH] Logged into Hugging Face as: {who.get('name')}", flush=True)
    corpus_files = set(api.list_repo_files(repo_id=HF_DATASET_REPO, repo_type="dataset"))
    req_manifest = f"{CORPUS_PREFIX.strip('/')}/MANIFEST.json"
    assert req_manifest in corpus_files, f"Missing verified corpus manifest on HF: {HF_DATASET_REPO}/{req_manifest}"
    print(f"[DATA] Confirmed HF corpus manifest exists: {HF_DATASET_REPO}/{req_manifest}", flush=True)

    # 3. Clean fresh secret-safe clone of QwertyTypoModel
    if work_dir.exists():
        shutil.rmtree(work_dir)
    clone_repo_secret_safe(GITHUB_REPO_URL, GITHUB_BRANCH, work_dir)
    run_streamed(["git", "rev-parse", "--short", "HEAD"], cwd=str(work_dir))

    # 4. Assert required repo resources & training script exist
    for rel_req in (
        "resources/scowl_en_70.txt.gz",
        "resources/ja_common_words.txt.gz",
        "resources/sumire_en_manual_words.json",
        "scripts/train_qwerty_typo.py",
        "scripts/eval_qwerty_typo.py",
        "scripts/verify_local_unit.py",
        "scripts/verify_train_unit.py",
    ):
        rf = work_dir / rel_req
        assert rf.is_file(), f"Missing required repo file: {rf}"

    # 5. Run unit, leak-guard, BF16-grad-flow & KTV4 INT8 parity checks first
    run_streamed([sys.executable, "scripts/verify_local_unit.py"], cwd=str(work_dir))
    run_streamed([sys.executable, "scripts/verify_train_unit.py"], cwd=str(work_dir))

    # 6. Train + Val-only calibrate + Evaluate (Gold 600 + JFLEG + Clean Safety) + Export KTV4 INT8 + HF Upload
    train_cmd = [
        sys.executable,
        "scripts/train_qwerty_typo.py",
        "--hf-dataset-repo", HF_DATASET_REPO,
        "--corpus-prefix", CORPUS_PREFIX,
        "--out-dir", str(out_dir),
        "--hf-model-repo", HF_MODEL_REPO,
        "--hf-model-prefix", RUN_ID,
        "--epochs", str(EPOCHS),
        "--batch-size", str(BATCH_SIZE),
        "--ro-repeat", str(RO_REPEAT),
        "--lr", str(LR),
        "--num-layers", str(NUM_LAYERS),
        "--d-model", str(D_MODEL),
        "--n-heads", str(N_HEADS),
        "--d-ff", str(D_FF),
        "--num-workers", str(NUM_WORKERS),
        "--device", "cuda",
        "--verify-grad-flow",
    ]
    if RESUME:
        train_cmd.append("--resume")
    if DRIVE_BACKUP_DIR:
        train_cmd.extend(["--drive-backup-dir", DRIVE_BACKUP_DIR])
    run_streamed(train_cmd, cwd=str(work_dir))

    # 7. Print final structured summary from eval_report.json
    rep_path = out_dir / "eval_report.json"
    assert rep_path.is_file(), f"Missing expected eval report: {rep_path}"
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    print("\\n=== COMPACT SUMMARY ===", flush=True)
    for key in ("best_epoch", "tau_en", "tau_ro", "ktv4_export", "ktv4_int8_parity"):
        print(f"  {key}: {rep.get(key)}", flush=True)
    print(f"\\n[SUCCESS] Completed training & eval for RUN_ID={RUN_ID} in {(time.time() - t_start)/60:.1f} min.", flush=True)
finally:
    print(f"\\n[CLEANUP] Total elapsed: {(time.time() - t_start)/60:.1f} min", flush=True)
    if AUTO_UNASSIGN:
        try:
            from google.colab import runtime
            print("[CLEANUP] Calling google.colab.runtime.unassign()...", flush=True)
            runtime.unassign()
        except Exception as exc:
            print(f"[CLEANUP] runtime.unassign() skipped/unavailable: {exc}", flush=True)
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
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
            "accelerator": "GPU",
        },
        "cells": cells,
    }


def main() -> None:
    nb = build_notebook()
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
            print(f"[OK] Cell {idx} AST validated.")
    print(f"[DONE] Wrote verified training notebook -> {OUT_NB} ({OUT_NB.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
