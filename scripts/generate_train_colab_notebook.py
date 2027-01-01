#!/usr/bin/env python3
"""Generate verified Colab GPU training & evaluation notebooks for Sumire QWERTY:
  1. `notebooks/train_sumire_qwerty_en_colab.ipynb`    (English-only, ~2.28 MB INT8 KTV4)
  2. `notebooks/train_sumire_qwerty_en_v5_colab.ipynb` (English v5, ~4.85 MB INT8 KTV5 with left_ctx + 2D spatial)
  3. `notebooks/train_sumire_qwerty_ro_colab.ipynb`    (Romaji-only, ~2.30 MB INT8 KTV4)
  4. `notebooks/train_sumire_qwerty_ro_v5_colab.ipynb` (Romaji v5, ~4.85 MB INT8 KTV5 with left_ctx + 2D spatial)
  5. `notebooks/train_sumire_qwerty_model_colab.ipynb` (Switchable TASK="en"|"ro"|"unified")

Enforces all Sumire Colab notebook quality standards:
  - Fail-fast CUDA GPU + VRAM check (no silent CPU crawl!)
  - Fail-fast HF_TOKEN (`userdata.get` with SecretNotFoundError handling) & whoami check
  - Secret-safe GitHub clone via temporary 0700 GIT_ASKPASS helper + log redaction
  - Safe pip install without `--upgrade` breaking Colab preinstalled torch/pyarrow/huggingface-hub
  - Immediate `assert rf.is_file()` checks for required repo files and optional Drive benchmark paths
  - Google Drive checkpoint backup & cross-session resume (`RUN_ID` + `RESUME=True`)
  - Real-time streaming `subprocess.Popen(..., stdout=PIPE, stderr=STDOUT)` with secret redaction
  - Val-only threshold calibration (`tau_en` / `tau_ro`), zero-shot held-out benchmarks
    (EN: Gold EN 300 + JFLEG + sealed real phone EN; RO: Gold RO 300 + optional AJIMEE v1/v2 & Anthy),
    `KTV4` INT8 binary export + NumPy-vs-PyTorch parity verification, atomic HF Model Repo upload
  - Guaranteed `try / finally: google.colab.runtime.unassign()` so zero CU is wasted
  - Full `ast.parse()` validation across every code cell
"""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
NB_DIR = REPO_ROOT / "notebooks"


@dataclass(frozen=True)
class NotebookSpec:
    filename: str
    title: str
    summary_lines: tuple[str, ...]
    task: str
    preset: str
    hf_model_repo: str
    corpus_prefix: str
    run_id: str
    epochs: int
    batch_size: int
    lr: str
    save_every_steps: int
    drive_subdir: str
    include_ja_bench_cfg: bool


SPECS: tuple[NotebookSpec, ...] = (
    NotebookSpec(
        filename="train_sumire_qwerty_en_colab.ipynb",
        title="# Sumire QWERTY English-Only Typo Model Trainer (`KTV4` INT8, approx. 2.28 MB)",
        summary_lines=(
            "- **Architecture**: English-only 5-layer Pre-LN Transformer Encoder (`en_v4_2mb`: `d=192, H=6, d_ff=768, max_len=56, bos_id=3`, approx. 2.26M params, **approx. 2.28 MB `KTV4` INT8** — 100% compatible with Sumire's `kana_typo_neon.cpp` SDOT NEON kernel).",
            "- **Production `v2_15m` Upgrades**: Empirical TSI UIST2024 touch-prior confusion matrix, everyday-word amnesia fix (`leak_policy=external` isolating Val + JFLEG + sealed real phone EN), participant-disjoint real human keystroke mix (`real_keystrokes/train.parquet`), expanded cognitive spelling rules, 6 epochs, lexicon-gated production decoder metrics, and mid-epoch step resume.",
            "- **Input Format**: `[<BOS_EN>, *left_ctx(<=16), <SEP>, *active_word(<=32)]`.",
            "- **Data**: Loads verified `en_train/` + `eval/` shards only (`MANIFEST.json` SHA-256 checked) from `KazumaNaka/sumire-qwerty-typo-corpus-v1` (`v2_15m`, `v1_15m`, or `pilot`).",
            "- **Zero-Leak Evaluation**: Checkpoint selection & joint decoder calibration run **strictly on internal `val_en` ONLY**. Evaluates zero-shot on **Gold EN 300**, **Clean/Prefix Safety**, **JFLEG Real Human English Typos**, and **sealed real smartphone EN keystrokes (`KazumaNaka/sumire-qwerty-typo-clean-v2`)**.",
            "- **Cross-Session Resume**: Saves `last_checkpoint.pt` (every `SAVE_EVERY_STEPS` + end of epoch) / `best_model.pt` / `model_qwerty_en_v4_int8.bin` atomically to Google Drive (`MyDrive/sumire-qwerty-typo-runs/en/<RUN_ID>`) and publishes verified artifacts to HF Private Model Repo.",
            "- **Recommended Runtime**: Colab **L4 GPU** (approx. 45-55 min for `v1_15m`) or **A100 GPU** (approx. 20-25 min). Wrapped in `try / finally: google.colab.runtime.unassign()`.",
        ),
        task="en",
        preset="en_v4_2mb",
        hf_model_repo="KazumaNaka/sumire-qwerty-en-typo-v1",
        corpus_prefix="v2_15m",
        run_id="en_v2_15m",
        epochs=6,
        batch_size=512,
        lr="1e-3",
        save_every_steps=10000,
        drive_subdir="en",
        include_ja_bench_cfg=False,
    ),
    NotebookSpec(
        filename="train_sumire_qwerty_en_v5_colab.ipynb",
        title="# Sumire QWERTY English v5 Spatial+Context Model Trainer (`KTV5` INT8, approx. 4.85 MB)",
        summary_lines=(
            "- **Architecture**: English v5 6-layer Pre-LN Transformer Encoder (`en_v5_5mb`: `d=256, H=8, d_ff=1024, max_len=56, spatial_feat_dim=4, max_left_ctx_chars=16, bos_id=3`, approx. 4.85 MB **`KTV5` INT8** — 100% compatible with Sumire's `kana_typo_neon.cpp` KTV5 SDOT NEON kernel).",
            "- **Key Upgrades over `en_v4_2mb`**: Direct 2D touchscreen spatial features (`has_spatial, 1-committed_prob, alt1_prob, alt2_prob` + `alt_emb`), expanded CC0 common misspelling rules + `KNOWN_EN_MISSPELLINGS_DENY` prefix unblocking, short-word (3-5 char) fat-finger multi-edit noise, non-empty `val_en` left_ctx isolation (no empty-ctx everyday-word bans!), boosted conversational 12M EN mix (`oasst2` + `ultrachat_200k` MIT + FineWeb), and dual Val monitoring (no-spatial + touchscreen spatial).",
            "- **Input Format**: `[<BOS_EN>, *left_ctx(<=16), <SEP>, *active_word(<=32)]`.",
            "- **Data**: Loads verified `en_train/` + `eval/` shards (`MANIFEST.json` SHA-256 checked) from `KazumaNaka/sumire-qwerty-typo-corpus-v1` (`v3_24m`).",
            "- **Zero-Leak Evaluation**: Checkpoint selection & joint decoder calibration run **strictly on internal `val_en` ONLY** (no-spatial + spatial Val). Evaluates zero-shot on **Gold EN 300 (no-spatial + spatial)**, **Clean/Prefix Safety**, **JFLEG Real Human English Typos**, and **sealed real smartphone EN keystrokes (`KazumaNaka/sumire-qwerty-typo-clean-v2`)**.",
            "- **Cross-Session Resume**: Saves `last_checkpoint.pt` (every `SAVE_EVERY_STEPS` + end of epoch) / `best_model.pt` / `model_qwerty_en_v5_int8.bin` atomically to Google Drive (`MyDrive/sumire-qwerty-typo-runs/en/<RUN_ID>`) and publishes verified artifacts to HF Private Model Repo.",
            "- **Recommended Runtime**: Colab **A100 GPU** (approx. 35-55 min for 8 epochs on 12M EN rows) or **L4 GPU** (approx. 1.5-2.0 h). Wrapped in `try / finally: google.colab.runtime.unassign()`.",
        ),
        task="en",
        preset="en_v5_5mb",
        hf_model_repo="KazumaNaka/sumire-qwerty-en-typo-v1",
        corpus_prefix="v3_24m",
        run_id="en_v5_12m",
        epochs=8,
        batch_size=512,
        lr="8e-4",
        save_every_steps=10000,
        drive_subdir="en",
        include_ja_bench_cfg=False,
    ),
    NotebookSpec(
        filename="train_sumire_qwerty_ro_colab.ipynb",
        title="# Sumire QWERTY Romaji-Only Typo Model Trainer (`KTV4` INT8, approx. 2.30 MB)",
        summary_lines=(
            "- **Architecture**: Romaji-only 5-layer Pre-LN Transformer Encoder (`ro_v4_2mb`: `d=192, H=6, d_ff=768, max_len=84, bos_id=2`, approx. 2.26M params, **approx. 2.30 MB `KTV4` INT8** — 100% compatible with Sumire's `kana_typo_neon.cpp` SDOT NEON kernel).",
            "- **Production `v2_15m` Upgrades**: Empirical TSI UIST2024 touch-prior confusion matrix, everyday-word amnesia fix (`leak_policy=external` isolating Val + JWTDv2 test + clean-v2 sealed), colloquial/loanword/particle-start RO guards, tightened leading-omission `<BOS_RO>` protection, 12 epochs, 2-tier runtime decoder metrics, and mid-epoch step resume.",
            "- **Input Format**: `[<BOS_RO>, *raw_romaji(<=80)]` with decoder-level ban on apostrophe tags (`$REPLACE_'`, `$APPEND_'`).",
            "- **Data**: Loads verified `ro_train/` + `eval/` shards only (`MANIFEST.json` SHA-256 checked) from `KazumaNaka/sumire-qwerty-typo-corpus-v1` (`v2_15m`, `v1_15m`, or `pilot`).",
            "- **Zero-Leak Evaluation**: Checkpoint selection & joint decoder calibration run **strictly on internal `val_ro` ONLY**. Evaluates zero-shot on **JWTDv2 test**, **clean-v2 test_sealed RO phone**, **Clean/Prefix/3-style Safety**, **Gold RO 300**, and optional **AJIMEE v1 / AJIMEE v2 / Anthy** benchmarks.",
            "- **Cross-Session Resume**: Saves `last_checkpoint.pt` (every `SAVE_EVERY_STEPS` + end of epoch) / `best_model.pt` / `model_qwerty_ro_v4_int8.bin` atomically to Google Drive (`MyDrive/sumire-qwerty-typo-runs/ro/<RUN_ID>`) and publishes verified artifacts to HF Private Model Repo.",
            "- **Recommended Runtime**: Colab **L4 GPU** (approx. 160 min for 12 epochs) or **A100 GPU** (approx. 75 min). Wrapped in `try / finally: google.colab.runtime.unassign()`.",
        ),
        task="ro",
        preset="ro_v4_2mb",
        hf_model_repo="KazumaNaka/sumire-qwerty-ro-typo-v1",
        corpus_prefix="v2_15m",
        run_id="ro_v2_15m",
        epochs=12,
        batch_size=512,
        lr="1e-3",
        save_every_steps=10000,
        drive_subdir="ro",
        include_ja_bench_cfg=True,
    ),
    NotebookSpec(
        filename="train_sumire_qwerty_ro_v5_colab.ipynb",
        title="# Sumire QWERTY Romaji v5 Spatial+Context Model Trainer (`KTV5` INT8, approx. 5.0 MB)",
        summary_lines=(
            "- **Architecture**: Romaji v5 6-layer Pre-LN Transformer Encoder (`ro_v5_5mb`: `d=256, H=8, d_ff=1024, max_len=108, spatial_feat_dim=4, max_left_ctx_chars=24, bos_id=2`, approx. 5.0 MB **`KTV5` INT8** — 100% compatible with Sumire's `kana_typo_neon.cpp` KTV5 SDOT NEON kernel).",
            "- **Key Upgrades over `ro_v4_2mb`**: Direct 2D touchscreen spatial features (`has_spatial, 1-committed_prob, alt1_prob, alt2_prob` + `alt_emb`) + left-context Romaji (`<=24` chars) + conversational 12M `v3_24m` corpus (RO split) + dual Val monitoring (both hardware-keyboard no-spatial AND touchscreen spatial).",
            "- **Input Format**: `[<BOS_RO>, *left_ctx_ro(<=24), <SEP>, *active_ro(<=80)]` with decoder-level ban on apostrophe tags.",
            "- **Data**: Loads verified `ro_train/` (`left_ctx_kana` schema) + `eval/` shards (`MANIFEST.json` SHA-256 checked) from `KazumaNaka/sumire-qwerty-typo-corpus-v1` (`v3_24m` or `ro_v3_12m`).",
            "- **Zero-Leak Evaluation**: Checkpoint selection & joint decoder calibration run **strictly on internal `val_ro` ONLY** (combining no-spatial + spatial Val). Evaluates zero-shot on **JWTDv2 test**, **clean-v2 test_sealed RO phone**, **Clean/Prefix/3-style Safety**, **Gold RO 300**, and optional **AJIMEE v1 / AJIMEE v2 / Anthy**.",
            "- **Cross-Session Resume**: Saves `last_checkpoint.pt` (every `SAVE_EVERY_STEPS` + end of epoch) / `best_model.pt` / `model_qwerty_ro_v5_int8.bin` atomically to Google Drive (`MyDrive/sumire-qwerty-typo-runs/ro/<RUN_ID>`) and publishes verified artifacts to HF Private Model Repo.",
            "- **Recommended Runtime**: Colab **L4 GPU** (approx. 3.0-4.0 h for 10 epochs on 12M rows) or **A100 GPU** (approx. 1.2-1.8 h). Wrapped in `try / finally: google.colab.runtime.unassign()`.",
        ),
        task="ro",
        preset="ro_v5_5mb",
        hf_model_repo="KazumaNaka/sumire-qwerty-ro-typo-v1",
        corpus_prefix="v3_24m",
        run_id="ro_v5_12m",
        epochs=10,
        batch_size=512,
        lr="8e-4",
        save_every_steps=10000,
        drive_subdir="ro",
        include_ja_bench_cfg=True,
    ),
    NotebookSpec(
        filename="train_sumire_qwerty_model_colab.ipynb",
        title="# Sumire QWERTY Typo Model Trainer — Switchable (`en` / `ro` / `unified`, `KTV4` INT8)",
        summary_lines=(
            "- **Note**: For dedicated runs, prefer [`train_sumire_qwerty_en_colab.ipynb`](./train_sumire_qwerty_en_colab.ipynb) (approx. 2.28 MB English-only) or [`train_sumire_qwerty_ro_colab.ipynb`](./train_sumire_qwerty_ro_colab.ipynb) (approx. 2.30 MB Romaji-only). This notebook supports switching `TASK` between `\"en\"`, `\"ro\"`, and `\"unified\"` (legacy 4.79 MB baseline).",
            "- **Data**: Streams verified `MANIFEST.json` SHA-256 shards directly from `KazumaNaka/sumire-qwerty-typo-corpus-v1` (`v2_15m`, `v1_15m`, or `pilot`).",
            "- **Zero-Leak Evaluation**: Checkpoint selection & joint decoder calibration run **strictly on internal `val_en` / `val_ro` ONLY**. Evaluates zero-shot on Gold 300/600, Clean/Prefix safety, JFLEG, sealed real phone EN, JWTDv2 test, and optional official AJIMEE/Anthy.",
            "- **Auto-shutdown**: Wrapped in `try / finally: google.colab.runtime.unassign()` so zero CU is wasted on completion or error.",
        ),
        task="unified",
        preset="auto",
        hf_model_repo="KazumaNaka/sumire-qwerty-typo-model-v1",
        corpus_prefix="v2_15m",
        run_id="unified_v2_15m",
        epochs=4,
        batch_size=512,
        lr="0.0",
        save_every_steps=10000,
        drive_subdir="unified",
        include_ja_bench_cfg=True,
    ),
)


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


def _cell1_source(spec: NotebookSpec) -> str:
    ja_cfg_block = ""
    ja_assert_block = ""
    if spec.include_ja_bench_cfg:
        ja_cfg_block = (
            '\n# Optional official Japanese IME eval-only paths on Drive (leave "" to skip)\n'
            'AJIMEE_V2_DIR = ""             # e.g. "/content/drive/MyDrive/benchmarks/official_ajimee_v2"\n'
            'ANTHY_JSONL = ""               # e.g. "/content/drive/MyDrive/benchmarks/anthy.jsonl"\n'
        )
        ja_assert_block = (
            '    if AJIMEE_V2_DIR:\n'
            '        for req_name in ("legacy_v1.json", "evaluation_items.json", "dev.json", "test.json"):\n'
            '            rf = os.path.join(AJIMEE_V2_DIR, req_name)\n'
            '            assert os.path.isfile(rf), f"Missing AJIMEE file: {rf}"\n'
            '    if ANTHY_JSONL:\n'
            '        assert os.path.isfile(ANTHY_JSONL), f"Missing Anthy JSONL: {ANTHY_JSONL}"\n'
        )
    else:
        ja_cfg_block = '\nAJIMEE_V2_DIR = ""\nANTHY_JSONL = ""\n'

    return f'''# Cell 1: Configuration & Fail-Fast GPU / Auth / Drive Verification
import os
import sys

# === User Configuration ===
GITHUB_REPO_URL = "https://github.com/KazumaProject/QwertyTypoModel.git"
GITHUB_BRANCH = "main"

TASK = "{spec.task}"                 # "en", "ro", or "unified"
PRESET = "{spec.preset}"             # "en_v4_2mb" (~2.28MB), "ro_v4_2mb" (~2.30MB), "auto", etc.

HF_DATASET_REPO = "KazumaNaka/sumire-qwerty-typo-corpus-v1"
CORPUS_PREFIX = "{spec.corpus_prefix}"       # "v1_15m" (15M medium), "v1" (45M full), or "pilot" (450k)

HF_MODEL_REPO = "{spec.hf_model_repo}"
RUN_ID = "{spec.run_id}"       # Used for both HF model subfolder & Drive resume dir
RESUME = True                  # Resume automatically from Drive backup if disconnected mid-run
USE_DRIVE_BACKUP = True        # Mount Google Drive for cross-session checkpoint backup

# Training Hyperparameters (model dimensions come from PRESET!)
EPOCHS = {spec.epochs}
BATCH_SIZE = {spec.batch_size}
LR = {spec.lr}                       # 0.0 -> task default (1e-3 for en/ro, 8e-4 for unified)
SAVE_EVERY_STEPS = {spec.save_every_steps}       # Mid-epoch checkpoint backup interval (0 disables)
NUM_WORKERS = max(2, min(6, (os.cpu_count() or 4) - 1))
AUTO_UNASSIGN = True           # ALWAYS release Colab GPU runtime on completion or error
{ja_cfg_block}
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
    raise RuntimeError(f"Insufficient GPU VRAM ({{vram_gb:.1f}} GB < 8.0 GB required).")

# 2. Fail-fast HF_TOKEN check (supports Colab Secrets or env var; catches SecretNotFoundError!)
hf_token = os.environ.get("HF_TOKEN", "").strip()
if not hf_token:
    try:
        from google.colab import userdata
        hf_token = (userdata.get("HF_TOKEN") or "").strip()
    except Exception as exc:
        raise RuntimeError(
            "HF_TOKEN not found! Add HF_TOKEN (write permission) to Colab Secrets "
            f"(key icon on left sidebar). Details: {{exc}}"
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

# 4. Mount Google Drive for cross-session checkpoint backup (and optional eval-only benchmarks)
DRIVE_BACKUP_DIR = ""
if USE_DRIVE_BACKUP or AJIMEE_V2_DIR or ANTHY_JSONL:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)
if USE_DRIVE_BACKUP:
    DRIVE_BACKUP_DIR = f"/content/drive/MyDrive/sumire-qwerty-typo-runs/{{TASK}}/{{RUN_ID}}"
    os.makedirs(DRIVE_BACKUP_DIR, exist_ok=True)
    assert os.path.isdir(DRIVE_BACKUP_DIR), f"Drive backup dir unavailable: {{DRIVE_BACKUP_DIR}}"
{ja_assert_block}
print(f"[GPU] {{gpu_name}} | VRAM={{vram_gb:.1f}} GB | BF16={{bf16_ok}} | CPUs={{os.cpu_count()}}")
print(f"[CFG] TASK={{TASK}} PRESET={{PRESET}} CORPUS={{HF_DATASET_REPO}}/{{CORPUS_PREFIX}} -> MODEL={{HF_MODEL_REPO}}/{{RUN_ID}}")
print(f"[CFG] EPOCHS={{EPOCHS}} BATCH={{BATCH_SIZE}} LR={{LR}} SAVE_EVERY={{SAVE_EVERY_STEPS}} RESUME={{RESUME}} DRIVE={{DRIVE_BACKUP_DIR or 'OFF'}}")
print(f"[CFG] Python={{sys.version.split()[0]}} Torch={{torch.__version__}} AUTO_UNASSIGN={{AUTO_UNASSIGN}}")
'''


def _cell2_source() -> str:
    return '''# Cell 2: Secret-Safe Clone, Verify Deps, Train + Calibrate + Export KTV4 INT8 + Upload, Auto-Unassign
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
out_dir = Path(f"/content/out_{TASK}_{RUN_ID}")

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

    # 4. Assert required repo resources & training scripts exist before GPU training
    for rel_req in (
        "resources/scowl_en_70.txt.gz",
        "resources/ja_common_words.txt.gz",
        "resources/sumire_en_manual_words.json",
        "resources/golden_parity_cases.json",
        "resources/empirical_qwerty_priors.json",
        "qwerty_typo/runtime_decoder.py",
        "scripts/train_qwerty_typo.py",
        "scripts/eval_qwerty_typo.py",
        "scripts/verify_local_unit.py",
        "scripts/verify_train_unit.py",
    ):
        rf = work_dir / rel_req
        assert rf.is_file(), f"Missing required repo file: {rf}"

    # 5. Run unit, leak-guard, BF16-grad-flow, RO apostrophe ban & KTV4 INT8 parity checks first
    run_streamed([sys.executable, "scripts/verify_local_unit.py"], cwd=str(work_dir))
    run_streamed([sys.executable, "scripts/verify_train_unit.py"], cwd=str(work_dir))

    # 6. Train + Val-only calibrate + Held-out eval + Export KTV4 INT8 + Atomic HF Upload
    train_cmd = [
        sys.executable,
        "scripts/train_qwerty_typo.py",
        "--task", TASK,
        "--preset", PRESET,
        "--hf-dataset-repo", HF_DATASET_REPO,
        "--corpus-prefix", CORPUS_PREFIX,
        "--out-dir", str(out_dir),
        "--hf-model-repo", HF_MODEL_REPO,
        "--hf-model-prefix", RUN_ID,
        "--epochs", str(EPOCHS),
        "--batch-size", str(BATCH_SIZE),
        "--lr", str(LR),
        "--num-workers", str(NUM_WORKERS),
        "--device", "cuda",
        "--verify-grad-flow",
    ]
    if RESUME:
        train_cmd.append("--resume")
    if SAVE_EVERY_STEPS > 0:
        train_cmd.extend(["--save-every-steps", str(SAVE_EVERY_STEPS)])
    if DRIVE_BACKUP_DIR:
        train_cmd.extend(["--drive-backup-dir", DRIVE_BACKUP_DIR])
    if AJIMEE_V2_DIR:
        train_cmd.extend(["--ajimee-v2-dir", AJIMEE_V2_DIR])
    if ANTHY_JSONL:
        train_cmd.extend(["--anthy-jsonl", ANTHY_JSONL])
    run_streamed(train_cmd, cwd=str(work_dir))

    # 7. Print final structured summary from eval_report.json
    rep_path = out_dir / "eval_report.json"
    assert rep_path.is_file(), f"Missing expected eval report: {rep_path}"
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    print("\\n=== COMPACT SUMMARY ===", flush=True)
    for key in (
        "task",
        "preset",
        "ktv4_bin_filename",
        "best_epoch",
        "ema_decay",
        "tau_en",
        "tau_ro",
        "decoder_params_en",
        "decoder_params_ro",
        "ktv4_export",
        "ktv4_int8_parity",
        "ktv5_int8_spatial_parity",
        "gold_en_300_spatial",
        "safety_clean_en_spatial",
        "real_phone_en_sealed_spatial",
        "real_phone_en_sealed_prod",
        "gold_ro_300_spatial",
        "safety_clean_ro_spatial",
    ):
        print(f"  {key}: {rep.get(key)}", flush=True)
    for k60 in ("ktv4_int8_gold_en_60", "ktv4_int8_gold_ro_60"):
        s60 = rep.get(k60) or {}
        if s60:
            print(
                f"  {k60}: n={s60.get('n')} noisy={s60.get('noisy_total')} clean={s60.get('clean_total')} "
                f"F0.5={s60.get('f05', 0)*100:.2f}% P={s60.get('precision', 0)*100:.2f}% "
                f"R={s60.get('recall', 0)*100:.2f}% Clean={s60.get('clean_acc', 0)*100:.2f}%",
                flush=True,
            )
    print(f"\\n[SUCCESS] Completed TASK={TASK} RUN_ID={RUN_ID} in {(time.time() - t_start)/60:.1f} min.", flush=True)
finally:
    print(f"\\n[CLEANUP] Total elapsed: {(time.time() - t_start)/60:.1f} min", flush=True)
    if AUTO_UNASSIGN:
        try:
            from google.colab import runtime
            print("[CLEANUP] Calling google.colab.runtime.unassign()...", flush=True)
            runtime.unassign()
        except Exception as exc:
            print(f"[CLEANUP] runtime.unassign() skipped/unavailable: {exc}", flush=True)
'''


def build_notebook(spec: NotebookSpec) -> dict:
    cells = [
        _md([spec.title, "", *spec.summary_lines]),
        _code(_cell1_source(spec)),
        _code(_cell2_source()),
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
    NB_DIR.mkdir(parents=True, exist_ok=True)
    for spec in SPECS:
        nb = build_notebook(spec)
        out_path = NB_DIR / spec.filename
        out_path.write_text(json.dumps(nb, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]))
                print(f"[OK] {spec.filename} Cell {idx} AST validated.")
        print(f"[DONE] Wrote verified notebook -> {out_path} ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
