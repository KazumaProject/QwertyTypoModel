#!/usr/bin/env python3
"""Generate the verified Colab notebook `notebooks/build_sumire_qwerty_corpus_colab.ipynb`.

Enforces all Sumire Colab notebook quality standards:
  - Fail-fast HF_TOKEN (`userdata.get` with SecretNotFoundError handling) & whoami check
  - Secret-safe GitHub clone via temporary 0700 GIT_ASKPASS helper + log redaction (NEVER prints tokens!)
  - Safe pip install without `--upgrade` breaking Colab preinstalled pyarrow/huggingface-hub
  - Real-time streaming `subprocess.Popen(..., stdout=PIPE, stderr=STDOUT)` with secret redaction
  - Full-corpus 8-Gate QA BEFORE atomic publish to HF (zero failed/partial/mixed shards!)
  - 100% full-shard remote re-audit (`--max-shards 0`)
  - Guaranteed `try / finally: runtime.unassign()` so zero CU is wasted on finish or error
  - Full `ast.parse()` syntax validation across every code cell
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
NB_DIR = REPO_ROOT / "notebooks"
OUT_NB = NB_DIR / "build_sumire_qwerty_corpus_colab.ipynb"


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


def build_notebook(
    *,
    mode: str = "medium",
    path_prefix: str = "v2_15m",
    title: str = "# Sumire QWERTY English & Romaji Corpus Builder (HF-Native, Zero Local SSD)",
    extra_bullet: str = "- **Workflow**: Default `MODE = 'medium'` (`v1_15m`: 10M EN + 5M RO = 33x Pilot, recommended for 2.3 MB models & single-session Colab builds). Switch to `MODE = 'full'` (`v1`: 30M EN + 15M RO = 100x Pilot) or `MODE = 'pilot'` (1% diagnostic) as needed.",
    runtime_note: str = "- **Recommended Runtime**: Colab **CPU High-RAM** (approx. 0.3 CU/h, 8-12 vCPU, approx. 45-75 min for `medium`). GPU is NOT needed for corpus building.",
) -> dict:
    cells = [
        _md(
            [
                title,
                "",
                "- **Strict Permissive Licenses ONLY**: SCOWL-70 (US/GB/CA, no AU — HPND), FineWeb / FineWeb-2 `jpn_Jpan` (ODC-By 1.0), OpenAssistant `oasst2` / `llm-jp/oasst2-33k-ja` (Apache-2.0), SudachiDict core (Apache-2.0), Curated Guard (CC0-1.0).",
                "- **Atomic QA-Before-Publish**: Builds into local `/tmp` (or isolated `_staging/` for `full`), runs **100% full-corpus 8-Gate QA** (including Gate 0 completeness, strict **input-level eval isolation** for ALL 300 Gold EN + ALL 300 Gold RO + Val, and **100% full-corpus dynamic noise/conflict auditing** on smoke & pilot), and publishes atomically to HF with `MANIFEST.json` SHA-256 checksums **ONLY if all 8 gates PASS**.",
                "- **No Mixed Shards**: Refuses to mix into an existing prefix unless `OVERWRITE = True` (which atomically replaces obsolete files in one commit after QA passes).",
                extra_bullet,
                runtime_note,
                "- **Auto-shutdown**: Wrapped in `try / finally: google.colab.runtime.unassign()` to prevent CU waste.",
            ]
        ),
        _code(
            f"""# Cell 1: Configuration & Fail-Fast Auth / Environment Verification
import os
import sys

# === User Configuration ===
GITHUB_REPO_URL = "https://github.com/KazumaProject/QwertyTypoModel.git"
GITHUB_BRANCH = "main"
HF_DATASET_REPO = "KazumaNaka/sumire-qwerty-typo-corpus-v1"
MODE = "{mode}"         # "medium", "full", "pilot", "ro_v3", "ro_v3_smoke", "v3", or "v3_smoke"
PATH_PREFIX = "{path_prefix}"  # explicit prefix (keeps prior versions untouched)
LEAK_POLICY = "external" # "external" keeps everyday core words learnable while isolating Val + external/sealed tests
OVERWRITE = False       # set True to atomically replace existing prefix ONLY AFTER 8-Gate QA passes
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
            f"(key icon on left sidebar). Details: {{exc}}"
        ) from exc
if not hf_token:
    raise RuntimeError("HF_TOKEN is empty! Please set a valid write-scoped Hugging Face token.")
os.environ["HF_TOKEN"] = hf_token

# Optional GitHub token for private repo clone (passed via temporary GIT_ASKPASS, NEVER logged or embedded in URL!)
gh_token = os.environ.get("GITHUB_TOKEN", "").strip()
if not gh_token:
    try:
        from google.colab import userdata
        gh_token = (userdata.get("GITHUB_TOKEN") or "").strip()
    except Exception:
        gh_token = ""
if gh_token:
    os.environ["GITHUB_TOKEN"] = gh_token

print(f"[CFG] MODE={{MODE}} OVERWRITE={{OVERWRITE}} HF_DATASET_REPO={{HF_DATASET_REPO}} WORKERS={{WORKERS}} CPUs={{os.cpu_count()}}")
print(f"[CFG] Python={{sys.version.split()[0]}} AUTO_UNASSIGN={{AUTO_UNASSIGN}} GITHUB_TOKEN_SET={{bool(gh_token)}}")
"""
        ),
        _code(
            """# Cell 2: Secret-Safe Clone, Install Missing Deps Safely, Run Build + Full-Corpus 8-Gate QA, Auto-Unassign
import importlib.util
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
    \"\"\"Clone repo using temporary 0700 GIT_ASKPASS helper if GITHUB_TOKEN is set.
    Never embeds token in URL, CLI args, logs, or .git/config.
    \"\"\"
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

    # 3. Clean fresh secret-safe clone of QwertyTypoModel
    if work_dir.exists():
        shutil.rmtree(work_dir)
    clone_repo_secret_safe(GITHUB_REPO_URL, GITHUB_BRANCH, work_dir)
    run_streamed(["git", "rev-parse", "--short", "HEAD"], cwd=str(work_dir))

    # 4. Assert bundled clean lexicon resources & build/audit scripts exist
    for rel_req in (
        "resources/scowl_en_70.txt.gz",
        "resources/ja_common_words.txt.gz",
        "resources/sumire_en_manual_words.json",
        "resources/golden_parity_cases.json",
        "resources/empirical_qwerty_priors.json",
        "qwerty_typo/runtime_decoder.py",
        "scripts/build_hf_corpus.py",
        "scripts/audit_hf_corpus.py",
        "NOTICE",
    ):
        rf = work_dir / rel_req
        assert rf.is_file(), f"Missing required repo resource: {rf}"

    # 5. Run unit & 20k noise + leak-guard self-test first
    run_streamed([sys.executable, "scripts/verify_local_unit.py"], cwd=str(work_dir))

    # 6. Run HF-native streaming build + Full-Corpus 8-Gate QA (publishes atomically ONLY if QA PASSES!)
    build_cmd = [
        sys.executable,
        "scripts/build_hf_corpus.py",
        "--mode", MODE,
        "--leak-policy", LEAK_POLICY,
        "--hf-repo", HF_DATASET_REPO,
        "--workers", str(WORKERS),
        "--batch-commit-size", str(BATCH_COMMIT_SIZE),
    ]
    if PATH_PREFIX:
        build_cmd.extend(["--path-prefix", PATH_PREFIX])
    if OVERWRITE:
        build_cmd.append("--overwrite")
    run_streamed(build_cmd, cwd=str(work_dir))

    # 7. Full-shard (100%) remote stream-audit back from HF + MANIFEST SHA-256 verification
    eff_prefix = PATH_PREFIX or {"smoke": "smoke", "pilot": "pilot", "medium": "v2_15m", "full": "v1", "ro_v3_smoke": "ro_v3_smoke", "ro_v3": "ro_v3_12m", "v3_smoke": "v3_smoke", "v3": "v3_24m"}.get(MODE, "v2_15m")
    run_streamed(
        [
            sys.executable,
            "scripts/audit_hf_corpus.py",
            "--hf-repo", HF_DATASET_REPO,
            "--path-prefix", eff_prefix,
            "--max-shards", "0",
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


def _write_and_check(out_path: Path, nb: dict) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    code_cells = [c for c in loaded["cells"] if c["cell_type"] == "code"]
    for idx, cell in enumerate(code_cells):
        ast.parse("".join(cell["source"]))
        print(f"  [AST OK] {out_path.name} Code cell {idx + 1}")
    print(f"Wrote {out_path} ({len(code_cells)} code cells verified)")


def main() -> None:
    _write_and_check(OUT_NB, build_notebook())
    _write_and_check(
        NB_DIR / "build_sumire_qwerty_ro_v3_corpus_colab.ipynb",
        build_notebook(
            mode="ro_v3",
            path_prefix="ro_v3_12m",
            title="# Sumire QWERTY Romaji v3 Corpus Builder (12M RO + `left_ctx_kana`, HF-Native)",
            extra_bullet="- **Workflow**: `MODE = 'ro_v3'` (`ro_v3_12m`: **12M RO rows** with `left_ctx_kana`, boosted conversational Ja mix: 15% `oasst2-33k-ja` + 35% `magpie-sft-v1.0` + 50% FineWeb-2 `jpn_Jpan`, EN skipped).",
            runtime_note="- **Recommended Runtime**: Colab **CPU High-RAM** (approx. 0.3 CU/h, 8-12 vCPU, approx. 50-80 min for `ro_v3`). GPU is NOT needed.",
        ),
    )
    _write_and_check(
        NB_DIR / "build_sumire_qwerty_v3_corpus_colab.ipynb",
        build_notebook(
            mode="v3",
            path_prefix="v3_24m",
            title="# Sumire QWERTY EN+RO v3 Corpus Builder (12M EN + 12M RO, HF-Native)",
            extra_bullet="- **Workflow**: `MODE = 'v3'` (`v3_24m`: **12M EN** w/ non-empty `val_en` left_ctx & 15% `oasst2` + 30% `ultrachat_200k` MIT + 55% FineWeb + **12M RO** w/ `left_ctx_kana` & context-pair `val_ro`, 15% `oasst2-33k-ja` + 35% `magpie-sft-v1.0` + 50% FineWeb-2 `jpn_Jpan`).",
            runtime_note="- **Recommended Runtime**: Colab **CPU High-RAM** (approx. 0.3 CU/h, 8-12 vCPU, approx. 70-95 min / ~0.4-0.6 CU for `v3_24m`). GPU is NOT needed.",
        ),
    )


if __name__ == "__main__":
    main()
