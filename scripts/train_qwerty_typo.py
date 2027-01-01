#!/usr/bin/env python3
"""Train, calibrate (Val-only), export (`KTV4` INT8), verify INT8 parity, and evaluate
Sumire QWERTY English-only (`--task en`), Romaji-only (`--task ro`), or unified typo correction models.

Key engineering guarantees:
  - HF-native data loading with strict `MANIFEST.json` SHA-256 & `qa_all_passed` gate.
  - Round-12 dynamic noise + input-level `EvalLeakGuard` (zero overlap with Gold & Val).
  - Independent compact presets (`en_v4_2mb` ~2.28 MB, `ro_v4_2mb` ~2.30 MB) 100% compatible
    with Sumire's pure-C++ ARM NEON engine (`kana_typo_neon.cpp`).
  - Supports `cuda` (BF16/FP16), `mps` (BF16 autocast verified!), and `cpu` cleanly.
  - Model selection & `tau_en`/`tau_ro` sweeps run STRICTLY on internal `val_en`/`val_ro` ONLY.
  - Held-out evaluation on Gold 300/600, Clean/Prefix safety suite, JFLEG real human typos,
    sealed real phone EN keystrokes (`KazumaNaka/sumire-qwerty-typo-clean-v2`),
    and optional local official AJIMEE v1/v2 & Anthy benchmarks.
  - Atomic upload of artifacts (`best_model.pt`, task-specific `model_qwerty_*_v4_int8.bin`,
    `eval_report.json`, `error_analysis_fp_fn.json`, vocabs, config, README) to Hugging Face
    Model Repo + optional Google Drive checkpoint backup for cross-session resume.
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Sampler

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qwerty_typo.dataset import (
    DynamicQwertyTrainDataset,
    LengthBucketBatchSampler,
    build_deterministic_en_v5_val_cases,
    build_deterministic_ro_v5_val_cases,
    collate_qwerty_batch,
    load_corpus_split,
    load_real_en_keystroke_train_samples,
)
from qwerty_typo.evaluator import (
    attach_deterministic_qwerty_spatial,
    build_clean_safety_suite,
    evaluate_cases_ktv4_int8,
    evaluate_cases_production_pytorch,
    evaluate_cases_pytorch,
    fetch_clean_v2_ro_phone_test_cases,
    fetch_jfleg_test_cases,
    fetch_jwtdv2_ro_test_cases,
    fetch_real_phone_en_test_cases,
    load_custom_eval_jsonl,
    load_official_ajimee_splits,
    load_official_anthy_cases,
    strip_error_examples,
    sweep_decoder_params_on_val,
)
from qwerty_typo.model import (
    MODEL_PRESETS,
    KTV4Int8NumpyRunner,
    QwertyTypoV4Model,
    bin_filename_for_model,
    default_preset_for_task,
    export_pt_to_ktv4_bin,
    resolve_decoder_params,
    verify_ktv4_int8_parity,
)
from qwerty_typo.noise import simulate_qwerty_spatial_features
from qwerty_typo.vocab import (
    CHAR_VOCAB,
    DELETE_TAG,
    KEEP_TAG,
    SWAP_NEXT_TAG,
    TAG_TO_ID,
    TAG_VOCAB,
    VALID_TASKS,
)


class _SkipBatchSampler(Sampler[list[int]]):
    """Skip `skip_batches` leading batches from an underlying batch sampler for fast mid-epoch resume."""

    def __init__(self, base: Sampler[list[int]], skip_batches: int):
        self.base = base
        self.skip_batches = max(0, int(skip_batches))

    def __iter__(self):
        return itertools.islice(iter(self.base), self.skip_batches, None)

    def __len__(self) -> int:
        return max(0, len(self.base) - self.skip_batches)


class ModelEMA:
    """Minimal leak-free EMA shadow parameter tracker (detached FP32 clones only, zero model refs)."""

    def __init__(self, model: nn.Module, decay: float = 0.998):
        self.decay = float(decay)
        self.updates = 0
        self.shadow: dict[str, torch.Tensor] = {
            name: p.detach().float().clone()
            for name, p in model.named_parameters()
            if p.requires_grad
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        eff_decay = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        one_minus = 1.0 - eff_decay
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            self.shadow[name].mul_(eff_decay).add_(p.detach().float(), alpha=one_minus)

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "updates": self.updates,
            "shadow": {k: v.detach().cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: dict[str, Any], device: torch.device) -> None:
        self.decay = float(state.get("decay", self.decay))
        self.updates = int(state.get("updates", 0))
        sh = state.get("shadow", {})
        for k in list(self.shadow.keys()):
            if k in sh:
                self.shadow[k] = sh[k].detach().float().to(device).clone()

    @torch.no_grad()
    def swap_into(self, model: nn.Module) -> dict[str, torch.Tensor]:
        backup: dict[str, torch.Tensor] = {}
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            backup[name] = p.detach().clone()
            p.copy_(self.shadow[name].to(dtype=p.dtype, device=p.device))
        return backup

    @staticmethod
    @torch.no_grad()
    def restore_from(model: nn.Module, backup: dict[str, torch.Tensor]) -> None:
        for name, p in model.named_parameters():
            if name in backup:
                p.copy_(backup[name])


def _stratified_gold_slice(cases: list[dict[str, Any]], n: int = 60) -> list[dict[str, Any]]:
    """Round-robin stratified slice across ALL categories so INT8 parity tests clean AND every typo type."""
    if len(cases) <= n:
        return list(cases)
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for rec in cases:
        cat = str(rec.get("category") or "unknown")
        by_cat.setdefault(cat, []).append(rec)
    keys = sorted(by_cat.keys())
    out: list[dict[str, Any]] = []
    round_idx = 0
    while len(out) < n:
        added = False
        for k in keys:
            bucket = by_cat[k]
            if round_idx < len(bucket):
                out.append(bucket[round_idx])
                added = True
                if len(out) >= n:
                    break
        if not added:
            break
        round_idx += 1
    return out


def _select_device(requested: str) -> tuple[torch.device, bool, bool]:
    """Return `(device, use_bf16, use_fp16)`.

    IMPORTANT: enables `bfloat16` autocast on BOTH CUDA (when supported) AND Apple MPS
    so Mac MPS verification tests the real BF16 autocast code path!
    """
    req = requested.lower()
    if req == "auto":
        if torch.cuda.is_available():
            dev = torch.device("cuda")
        elif torch.backends.mps.is_available():
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")
    else:
        dev = torch.device(req)

    if dev.type == "cuda":
        use_bf16 = bool(torch.cuda.is_bf16_supported())
        use_fp16 = not use_bf16
    elif dev.type == "mps":
        use_bf16 = True
        use_fp16 = False
    else:
        use_bf16 = False
        use_fp16 = False
    return dev, use_bf16, use_fp16


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def _clear_device_cache(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()


def _verify_all_trainable_grads(model: nn.Module) -> dict[str, Any]:
    """Assert every trainable parameter received finite, non-zero gradients (catches detached heads!)."""
    zero_params: list[str] = []
    nonfinite_params: list[str] = []
    grad_norms: list[float] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            zero_params.append(f"{name}:None")
            continue
        if not torch.isfinite(p.grad).all():
            nonfinite_params.append(name)
            continue
        gn = float(p.grad.detach().float().norm().item())
        grad_norms.append(gn)
        if gn == 0.0:
            zero_params.append(f"{name}:0.0")
    if nonfinite_params:
        raise RuntimeError(f"Non-finite gradients detected: {nonfinite_params[:10]}")
    if zero_params:
        raise RuntimeError(f"Zero/missing gradients detected on trainable params: {zero_params[:10]}")
    return {
        "checked_params": len(grad_norms),
        "min_grad_norm": round(min(grad_norms), 8),
        "max_grad_norm": round(max(grad_norms), 6),
    }


def _backup_checkpoint_to_drive(
    src_dir: Path,
    drive_backup_dir: Optional[Path],
    ktv4_bin_name: str,
) -> None:
    if drive_backup_dir is None:
        return
    drive_backup_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("last_checkpoint.pt", "best_model.pt", "config.json", "eval_report.json", ktv4_bin_name):
        sp = src_dir / fname
        if sp.is_file():
            tmp = drive_backup_dir / f".{fname}.tmp"
            shutil.copy2(sp, tmp)
            tmp.replace(drive_backup_dir / fname)


def _upload_model_artifacts_to_hf(
    out_dir: Path,
    hf_model_repo: str,
    hf_model_prefix: str,
    token: Optional[str],
    ktv4_bin_name: str,
) -> None:
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=hf_model_repo, repo_type="model", private=True, exist_ok=True)
    pfx = hf_model_prefix.strip("/")
    prefix_slash = f"{pfx}/" if pfx else ""

    publish_files = [
        "best_model.pt",
        ktv4_bin_name,
        "config.json",
        "char_vocab.json",
        "tag_vocab.json",
        "eval_report.json",
        "error_analysis_fp_fn.json",
        "README.md",
    ]
    ops: list[CommitOperationAdd] = []
    total_bytes = 0
    for fn in publish_files:
        fp = out_dir / fn
        if fp.is_file():
            ops.append(CommitOperationAdd(path_in_repo=f"{prefix_slash}{fn}", path_or_fileobj=str(fp)))
            total_bytes += fp.stat().st_size

    api.create_commit(
        repo_id=hf_model_repo,
        repo_type="model",
        operations=ops,
        commit_message=f"Publish verified Sumire QWERTY KTV4 model ({pfx or 'root'})",
    )
    print(
        f"[HF-MODEL] Atomically uploaded {len(ops)} files ({total_bytes / (1024 * 1024):.2f} MB) "
        f"-> {hf_model_repo}/{pfx}",
        flush=True,
    )


def _write_model_card(out_dir: Path, config: dict[str, Any], report: dict[str, Any]) -> None:
    task = str(report.get("task", config.get("task", "unified")))
    en_gold = report.get("gold_en_300", {})
    ro_gold = report.get("gold_ro_300", {})
    ro_kana = ro_gold.get("kana_metrics", {})
    jfleg = report.get("jfleg_real_en", {})
    real_phone = report.get("real_phone_en_sealed", {})
    ktv4 = report.get("ktv4_export", {})
    parity = report.get("ktv4_int8_parity", {})

    title_map = {
        "en": "English-Only",
        "ro": "Romaji-Only",
        "unified": "Unified English & Romaji",
    }
    if task == "en":
        lang_block = "- en"
    elif task == "ro":
        lang_block = "- ja"
    else:
        lang_block = "- en\n- ja"

    rows: list[str] = []
    if task in ("en", "unified") and en_gold:
        rows.append(
            f"| **Gold EN 300** | {en_gold.get('f05', 0)*100:.2f}% | {en_gold.get('precision', 0)*100:.2f}% | {en_gold.get('recall', 0)*100:.2f}% | {en_gold.get('top3_recall', 0)*100:.2f}% | {en_gold.get('clean_acc', 0)*100:.2f}% | {en_gold.get('fpr', 0)*100:.2f}% |"
        )
    en_gold_sp = report.get("gold_en_300_spatial", {})
    if task in ("en", "unified") and en_gold_sp:
        rows.append(
            f"| **Gold EN 300 (Spatial)** | {en_gold_sp.get('f05', 0)*100:.2f}% | {en_gold_sp.get('precision', 0)*100:.2f}% | {en_gold_sp.get('recall', 0)*100:.2f}% | {en_gold_sp.get('top3_recall', 0)*100:.2f}% | {en_gold_sp.get('clean_acc', 0)*100:.2f}% | {en_gold_sp.get('fpr', 0)*100:.2f}% |"
        )
    if task in ("en", "unified") and jfleg and "f05" in jfleg:
        rows.append(
            f"| **JFLEG Real EN** | {jfleg.get('f05', 0)*100:.2f}% | {jfleg.get('precision', 0)*100:.2f}% | {jfleg.get('recall', 0)*100:.2f}% | {jfleg.get('top3_recall', 0)*100:.2f}% | {jfleg.get('clean_acc', 0)*100:.2f}% | {jfleg.get('fpr', 0)*100:.2f}% |"
        )
    if task in ("en", "unified") and real_phone and "f05" in real_phone:
        rows.append(
            f"| **Real Phone EN (sealed)** | {real_phone.get('f05', 0)*100:.2f}% | {real_phone.get('precision', 0)*100:.2f}% | {real_phone.get('recall', 0)*100:.2f}% | {real_phone.get('top3_recall', 0)*100:.2f}% | {real_phone.get('clean_acc', 0)*100:.2f}% | {real_phone.get('fpr', 0)*100:.2f}% |"
        )
    real_phone_sp = report.get("real_phone_en_sealed_spatial", {})
    if task in ("en", "unified") and real_phone_sp and "f05" in real_phone_sp:
        rows.append(
            f"| **Real Phone EN (sealed, Spatial)** | {real_phone_sp.get('f05', 0)*100:.2f}% | {real_phone_sp.get('precision', 0)*100:.2f}% | {real_phone_sp.get('recall', 0)*100:.2f}% | {real_phone_sp.get('top3_recall', 0)*100:.2f}% | {real_phone_sp.get('clean_acc', 0)*100:.2f}% | {real_phone_sp.get('fpr', 0)*100:.2f}% |"
        )
    if task in ("ro", "unified") and ro_gold:
        rows.append(
            f"| **Gold RO 300 (Romaji)** | {ro_gold.get('f05', 0)*100:.2f}% | {ro_gold.get('precision', 0)*100:.2f}% | {ro_gold.get('recall', 0)*100:.2f}% | {ro_gold.get('top3_recall', 0)*100:.2f}% | {ro_gold.get('clean_acc', 0)*100:.2f}% | {ro_gold.get('fpr', 0)*100:.2f}% |"
        )
        rows.append(
            f"| **Gold RO 300 (Kana)** | {ro_kana.get('kana_f05', 0)*100:.2f}% | {ro_kana.get('kana_precision', 0)*100:.2f}% | {ro_kana.get('kana_recall', 0)*100:.2f}% | — | {ro_kana.get('kana_clean_acc', 0)*100:.2f}% | {ro_kana.get('kana_fpr', 0)*100:.2f}% |"
        )
    table_rows = "\n".join(rows)
    tau_parts = []
    if task in ("en", "unified"):
        tau_parts.append(f"`tau_en={report.get('tau_en')}` (`{report.get('decoder_params_en')}`)")
    if task in ("ro", "unified"):
        tau_parts.append(f"`tau_ro={report.get('tau_ro')}` (`{report.get('decoder_params_ro')}`)")
    tau_line = ", ".join(tau_parts)

    fmt_label = str(config.get("format", "ktv4")).upper()
    readme = f"""---
license: apache-2.0
language:
{lang_block}
tags:
- ime
- qwerty
- typo-correction
- {fmt_label.lower()}
- int8
- {task}
---

# Sumire QWERTY {title_map.get(task, task)} Typo Correction Model (`{fmt_label}`)

- **Task / Preset**: `{task}` / `{report.get('preset', 'custom')}` (`bos_id={config.get('bos_id')}`, binary=`{report.get('ktv4_bin_filename', '')}`)
- **Architecture**: {config['num_layers']}-layer Pre-LN Transformer Encoder (`d_model={config['d_model']}`, `n_heads={config['n_heads']}`, `d_ff={config['d_ff']}`, `max_len={config['max_len']}`, `spatial_feat_dim={config.get('spatial_feat_dim', 0)}`, `max_left_ctx_chars={config.get('max_left_ctx_chars', 0)}`, **{config['num_params']:,} params**, **{ktv4.get('ktv4_bin_mb', '?')} MB INT8 `{fmt_label}`**)
- **Vocab**: `char_vocab={config['vocab_size']}`, `tag_vocab={config['num_tags']}`
- **Corpus**: `{report.get('corpus_repo')}/{report.get('corpus_prefix')}` (`git_sha={report.get('git_sha', '')[:8]}`)
- **Calibrated Thresholds (Val-only sweep)**: {tau_line}

## Held-Out Evaluation Summary (Zero Tuning on Held-Out Splits)

| Benchmark | F0.5 | Precision | Recall | Top-3 Recall | Clean Acc | FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
{table_rows}

- **{fmt_label} INT8 Parity**: top-1 tag agreement `{parity.get('int8_top1_tag_parity', 0)*100:.2f}%`, decoded string agreement `{parity.get('int8_decoded_str_parity', 0)*100:.2f}%`.
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="Train & evaluate Sumire QWERTY English-only, Romaji-only, or unified KTV4 model.")
    p.add_argument("--task", type=str, default="unified", choices=list(VALID_TASKS))
    p.add_argument("--preset", type=str, default="auto", choices=["auto", *sorted(MODEL_PRESETS.keys())])
    p.add_argument("--hf-dataset-repo", type=str, default="KazumaNaka/sumire-qwerty-typo-corpus-v1")
    p.add_argument("--corpus-prefix", type=str, default="pilot")
    p.add_argument("--local-corpus-dir", type=Path, default=None, help="Optional local verified corpus dir (dry-run)")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--drive-backup-dir", type=Path, default=None, help="Optional Google Drive dir for resume/backup")
    p.add_argument("--hf-model-repo", type=str, default="", help="Optional HF Private model repo to publish artifacts")
    p.add_argument("--hf-model-prefix", type=str, default="pilot_v1")

    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=384)
    p.add_argument("--ro-repeat", type=int, default=0, help="0 -> task default (1 for ro/en, 2 for unified)")
    p.add_argument("--lr", type=float, default=0.0, help="0 -> task default (1e-3 for en/ro, 8e-4 for unified)")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--d-model", type=int, default=0, help="0 -> preset value")
    p.add_argument("--n-heads", type=int, default=0, help="0 -> preset value")
    p.add_argument("--num-layers", type=int, default=0, help="0 -> preset value")
    p.add_argument("--d-ff", type=int, default=0, help="0 -> preset value")
    p.add_argument("--max-len", type=int, default=0, help="0 -> preset value")
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--edit-loss-weight", type=float, default=0.0, help="0 -> task default")
    p.add_argument("--delete-swap-loss-weight", type=float, default=0.0, help="Legacy alias for delete+swap weight")
    p.add_argument("--delete-loss-weight", type=float, default=0.0, help="0 -> task default")
    p.add_argument("--swap-loss-weight", type=float, default=0.0, help="0 -> task default")
    p.add_argument("--append-loss-weight", type=float, default=0.0, help="0 -> task default")
    p.add_argument("--ema-decay", type=float, default=0.998, help="EMA shadow weight decay (0.0 disables)")
    p.add_argument("--ro-long-concat-prob", type=float, default=0.10, help="Dynamic long RO concat slot fraction")
    p.add_argument("--en-contraction-repeat", type=int, default=3, help="Upsampling factor for EN contractions")
    p.add_argument("--real-keystrokes-repo", type=str, default="AUTO", help="HF repo with real_keystrokes/train.parquet (AUTO -> clean-v2 when online EN; '' disables)")
    p.add_argument("--real-en-repeat", type=int, default=12, help="Upsampling factor for disjoint real human EN keystroke samples")
    p.add_argument("--label-smoothing", type=float, default=0.005)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--save-every-steps", type=int, default=0, help=">0 saves mid-epoch backup every N steps")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--max-en-rows", type=int, default=0, help=">0 for fast E2E verification")
    p.add_argument("--max-ro-rows", type=int, default=0, help=">0 for fast E2E verification")
    p.add_argument("--max-val-rows", type=int, default=0, help=">0 for fast E2E verification")
    p.add_argument("--max-steps-per-epoch", type=int, default=0, help=">0 for fast E2E smoke test")
    p.add_argument("--verify-grad-flow", action="store_true", help="Assert non-zero finite gradients on all trainable params")
    p.add_argument("--skip-jfleg", action="store_true", help="Skip downloading public JFLEG test benchmark")
    p.add_argument("--skip-real-phone-en", action="store_true", help="Skip downloading sealed real phone EN benchmark")
    p.add_argument("--skip-jwtdv2", action="store_true", help="Skip downloading public JWTDv2 test RO benchmark")
    p.add_argument("--skip-clean-v2-ro", action="store_true", help="Skip downloading sealed clean-v2 RO phone benchmark")
    p.add_argument("--ajimee-v2-dir", type=Path, default=None, help="Optional local official AJIMEE v1/v2 dir (eval only)")
    p.add_argument("--anthy-jsonl", type=Path, default=None, help="Optional local official Anthy jsonl (eval only)")
    p.add_argument("--ro-real-keylog-jsonl", type=Path, default=None, help="Optional real smartphone RO keylog jsonl")
    p.add_argument("--en-real-keylog-jsonl", type=Path, default=None, help="Optional real smartphone EN keylog jsonl")
    args = p.parse_args()

    task = args.task
    need_en = task in ("en", "unified")
    need_ro = task in ("ro", "unified")
    preset_name = default_preset_for_task(task) if args.preset == "auto" else args.preset
    preset_cfg = MODEL_PRESETS[preset_name]
    if preset_cfg["task"] != task:
        raise ValueError(f"Preset {preset_name!r} is for task={preset_cfg['task']!r}, cannot use with --task {task!r}")

    d_model = args.d_model if args.d_model > 0 else int(preset_cfg["d_model"])
    n_heads = args.n_heads if args.n_heads > 0 else int(preset_cfg["n_heads"])
    num_layers = args.num_layers if args.num_layers > 0 else int(preset_cfg["num_layers"])
    d_ff = args.d_ff if args.d_ff > 0 else int(preset_cfg["d_ff"])
    max_len = args.max_len if args.max_len > 0 else int(preset_cfg["max_len"])
    spatial_feat_dim = int(preset_cfg.get("spatial_feat_dim", 0))
    max_left_ctx_chars = int(preset_cfg.get("max_left_ctx_chars", 0))
    is_en_v5 = task == "en" and spatial_feat_dim > 0
    is_ro_v5 = task == "ro" and spatial_feat_dim > 0
    ktv4_bin_name = bin_filename_for_model(task, spatial_feat_dim)

    if task == "en":
        lr = args.lr if args.lr > 0 else (8e-4 if is_en_v5 else 1e-3)
        edit_w = args.edit_loss_weight if args.edit_loss_weight > 0 else 1.6
        del_w = args.delete_loss_weight if args.delete_loss_weight > 0 else (
            args.delete_swap_loss_weight if args.delete_swap_loss_weight > 0 else 1.8
        )
        swap_w = args.swap_loss_weight if args.swap_loss_weight > 0 else (
            args.delete_swap_loss_weight if args.delete_swap_loss_weight > 0 else 2.0
        )
        append_w = args.append_loss_weight if args.append_loss_weight > 0 else 2.6
        ro_repeat = args.ro_repeat if args.ro_repeat > 0 else 1
    elif task == "ro":
        lr = args.lr if args.lr > 0 else (8e-4 if is_ro_v5 else 1e-3)
        edit_w = args.edit_loss_weight if args.edit_loss_weight > 0 else 1.5
        del_w = args.delete_loss_weight if args.delete_loss_weight > 0 else (
            args.delete_swap_loss_weight if args.delete_swap_loss_weight > 0 else 1.5
        )
        swap_w = args.swap_loss_weight if args.swap_loss_weight > 0 else (
            args.delete_swap_loss_weight if args.delete_swap_loss_weight > 0 else 1.8
        )
        append_w = args.append_loss_weight if args.append_loss_weight > 0 else 2.4
        ro_repeat = args.ro_repeat if args.ro_repeat > 0 else 1
    else:
        lr = args.lr if args.lr > 0 else 8e-4
        edit_w = args.edit_loss_weight if args.edit_loss_weight > 0 else 1.6
        del_w = args.delete_loss_weight if args.delete_loss_weight > 0 else (
            args.delete_swap_loss_weight if args.delete_swap_loss_weight > 0 else 1.8
        )
        swap_w = args.swap_loss_weight if args.swap_loss_weight > 0 else (
            args.delete_swap_loss_weight if args.delete_swap_loss_weight > 0 else 2.0
        )
        append_w = args.append_loss_weight if args.append_loss_weight > 0 else 2.8
        ro_repeat = args.ro_repeat if args.ro_repeat > 0 else 2

    t0_all = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device, use_bf16, use_fp16 = _select_device(args.device)
    if args.no_bf16:
        use_bf16 = False
    print(
        f"[CFG] task={task} preset={preset_name} bin={ktv4_bin_name} lr={lr} "
        f"spatial_feat_dim={spatial_feat_dim} max_left_ctx_chars={max_left_ctx_chars} "
        f"weights=(edit={edit_w}, del={del_w}, swap={swap_w}, append={append_w}) "
        f"ema_decay={args.ema_decay} ro_repeat={ro_repeat} ro_long_concat={args.ro_long_concat_prob} "
        f"en_contr_rep={args.en_contraction_repeat}",
        flush=True,
    )
    print(f"[DEVICE] {device} | bf16={use_bf16} | fp16={use_fp16}", flush=True)

    hf_token = os.environ.get("HF_TOKEN", "").strip() or None
    tmp_staging = Path(tempfile.mkdtemp(prefix=f"sumire_qwerty_{task}_train_data_"))

    try:
        # 1. Load strictly verified corpus split + build Round-12 guards & internal Val
        data = load_corpus_split(
            task=task,
            hf_repo=args.hf_dataset_repo,
            path_prefix=args.corpus_prefix,
            staging_dir=tmp_staging,
            local_corpus_dir=args.local_corpus_dir,
            max_en_rows=args.max_en_rows,
            max_ro_rows=args.max_ro_rows,
            max_val_rows=args.max_val_rows,
            token=hf_token,
        )
        print(
            f"[DATA] Loaded EN={len(data.en_rows):,}, RO={len(data.ro_rows):,} (ro_repeat={ro_repeat}), "
            f"ValEN={len(data.val_en_rows):,}, ValRO={len(data.val_ro_rows):,}, "
            f"GoldEN={len(data.gold_en)}, GoldRO={len(data.gold_ro)}, "
            f"ambig_set={len(data.ambig_ctx_free_typos):,}",
            flush=True,
        )

        val_en_spatial_cases: list[dict[str, Any]] = []
        val_ro_spatial_cases: list[dict[str, Any]] = []
        if is_en_v5:
            val_ro_cases = []
            val_en_cases, val_en_spatial_cases = build_deterministic_en_v5_val_cases(data, val_seed=202604)
            print(
                f"[VAL] Materialized EN v5 internal deterministic Val: "
                f"EN_no_spatial={len(val_en_cases):,}, EN_spatial={len(val_en_spatial_cases):,}",
                flush=True,
            )
        elif is_ro_v5:
            val_en_cases = []
            val_ro_cases, val_ro_spatial_cases = build_deterministic_ro_v5_val_cases(data, val_seed=202604)
            print(
                f"[VAL] Materialized RO v5 internal deterministic Val: "
                f"RO_no_spatial={len(val_ro_cases):,}, RO_spatial={len(val_ro_spatial_cases):,}",
                flush=True,
            )
        else:
            from qwerty_typo.dataset import build_deterministic_val_cases
            val_en_cases, val_ro_cases = build_deterministic_val_cases(data, task=task, val_seed=202604)
            print(
                f"[VAL] Materialized internal deterministic Val: EN={len(val_en_cases):,}, RO={len(val_ro_cases):,}",
                flush=True,
            )

        real_en_samples = []
        rk_repo = (
            ("KazumaNaka/sumire-qwerty-typo-clean-v2" if args.local_corpus_dir is None else "")
            if args.real_keystrokes_repo == "AUTO"
            else args.real_keystrokes_repo.strip()
        )
        if need_en and rk_repo:
            real_en_samples = load_real_en_keystroke_train_samples(
                hf_repo=rk_repo,
                clean_en_vocab=data.clean_en_vocab,
                leak_guard=data.train_leak_guard,
                staging_dir=tmp_staging,
                token=hf_token,
            )
            print(
                f"[DATA] Loaded {len(real_en_samples):,} participant-disjoint real human EN keystroke samples "
                f"(repeat={args.real_en_repeat}, eff={len(real_en_samples) * args.real_en_repeat:,})",
                flush=True,
            )

        train_ds = DynamicQwertyTrainDataset(
            data,
            task=task,
            max_len=max_len,
            ro_repeat=ro_repeat,
            ro_long_concat_prob=args.ro_long_concat_prob,
            en_contraction_repeat=args.en_contraction_repeat,
            enable_en_v5_spatial=is_en_v5,
            enable_ro_v5_spatial=is_ro_v5,
            real_en_samples=real_en_samples,
            real_en_repeat=args.real_en_repeat,
            seed=args.seed,
        )
        est_lens = train_ds.estimated_lengths()
        sampler = LengthBucketBatchSampler(est_lens, batch_size=args.batch_size, seed=args.seed)

        # 2. Build KTV4/KTV5-compatible model
        model = QwertyTypoV4Model(
            d_model=d_model,
            n_heads=n_heads,
            num_layers=num_layers,
            d_ff=d_ff,
            max_len=max_len,
            dropout=args.dropout,
            task=task,
            spatial_feat_dim=spatial_feat_dim,
            max_left_ctx_chars=max_left_ctx_chars,
        ).to(device)
        config = model.export_config()
        print(
            f"[MODEL] QwertyTypoV4Model[{task}/{config['format']}] params={config['num_params']:,} "
            f"(L={num_layers}, d={d_model}, H={n_heads}, d_ff={d_ff}, max_len={max_len}, "
            f"bos_id={config['bos_id']}, spatial_feat_dim={spatial_feat_dim}, max_left_ctx_chars={max_left_ctx_chars})",
            flush=True,
        )

        (args.out_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
        (args.out_dir / "char_vocab.json").write_text(json.dumps(list(CHAR_VOCAB), ensure_ascii=False, indent=2), encoding="utf-8")
        (args.out_dir / "tag_vocab.json").write_text(json.dumps(list(TAG_VOCAB), ensure_ascii=False, indent=2), encoding="utf-8")

        # 3. Balanced edit-tag loss weights (computed in FP32 for stability!)
        keep_id = TAG_TO_ID[KEEP_TAG]
        class_weights = torch.full((len(TAG_VOCAB),), edit_w, dtype=torch.float32, device=device)
        class_weights[keep_id] = 1.0
        for tid, tname in enumerate(TAG_VOCAB):
            if tname == DELETE_TAG:
                class_weights[tid] = del_w
            elif tname == SWAP_NEXT_TAG:
                class_weights[tid] = swap_w
            elif tname.startswith("$APPEND_"):
                class_weights[tid] = append_w
        criterion = nn.CrossEntropyLoss(
            weight=class_weights,
            ignore_index=-100,
            label_smoothing=args.label_smoothing,
        )

        # Standard Transformer AdamW param groups: no weight decay on LayerNorm, biases, or embeddings
        decay_params: list[nn.Parameter] = []
        no_decay_params: list[nn.Parameter] = []
        for pname, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim >= 2 and "emb" not in pname:
                decay_params.append(param)
            else:
                no_decay_params.append(param)
        optimizer = torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": args.weight_decay},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=lr,
        )
        ema = ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0.0 else None

        steps_per_ep = min(len(sampler), args.max_steps_per_epoch) if args.max_steps_per_epoch > 0 else len(sampler)
        total_steps = max(1, args.epochs * steps_per_ep)
        warmup_steps = max(1, int(total_steps * 0.05))

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and use_fp16))

        ckpt_last = args.out_dir / "last_checkpoint.pt"
        ckpt_best = args.out_dir / "best_model.pt"

        # Restore from Drive backup if `--resume` is requested and local out_dir is fresh (new Colab session!)
        if args.resume and not ckpt_last.is_file() and args.drive_backup_dir is not None:
            for fn in ("last_checkpoint.pt", "best_model.pt"):
                src = args.drive_backup_dir / fn
                if src.is_file():
                    shutil.copy2(src, args.out_dir / fn)
                    print(f"[RESUME] Restored {fn} from {args.drive_backup_dir}", flush=True)

        start_epoch = 0
        resume_step_in_epoch = 0
        best_val_score = -1.0
        if args.resume and ckpt_last.is_file():
            ckpt = torch.load(ckpt_last, map_location=device, weights_only=False)
            ckpt_cfg = ckpt.get("config", {})
            for k in (
                "task", "bos_id", "vocab_size", "num_tags", "d_model", "n_heads",
                "num_layers", "d_ff", "max_len", "spatial_feat_dim", "max_left_ctx_chars",
            ):
                expected = config[k]
                default_val: Any = "unified" if k == "task" else (0 if k in ("spatial_feat_dim", "max_left_ctx_chars") else -1)
                actual = ckpt_cfg.get(k, default_val)
                if actual != expected:
                    raise RuntimeError(
                        f"Checkpoint config mismatch on {k}: ckpt={actual!r} vs current={expected!r}. "
                        "Use a new RUN_ID or disable --resume."
                    )
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            if ema is not None and ckpt.get("ema") is not None:
                ema.load_state_dict(ckpt["ema"], device)
            saved_step = int(ckpt.get("step_in_epoch", 0))
            if saved_step > 0:
                start_epoch = int(ckpt["epoch"])
                resume_step_in_epoch = saved_step
                best_val_score = float(ckpt.get("best_val_score", -1.0))
                print(
                    f"[RESUME] Resuming MID-EPOCH at epoch {start_epoch + 1} step {resume_step_in_epoch} "
                    f"(best_val_score={best_val_score:.4f})",
                    flush=True,
                )
            else:
                start_epoch = int(ckpt["epoch"]) + 1
                best_val_score = float(ckpt.get("best_val_score", -1.0))
                print(f"[RESUME] Resuming from epoch {start_epoch} (best_val_score={best_val_score:.4f})", flush=True)

        grad_flow_info: Optional[dict[str, Any]] = None
        epoch_history: list[dict[str, Any]] = []
        if is_en_v5:
            val_en_mon = val_en_cases[: min(1_000, len(val_en_cases))]
            val_en_sp_mon = val_en_spatial_cases[: min(1_000, len(val_en_spatial_cases))]
        else:
            val_en_mon = val_en_cases[: min(2_000, len(val_en_cases))]
            val_en_sp_mon = []
        if is_ro_v5:
            val_ro_mon = val_ro_cases[: min(1_000, len(val_ro_cases))]
            val_ro_sp_mon = val_ro_spatial_cases[: min(1_000, len(val_ro_spatial_cases))]
        else:
            val_ro_sp_mon = []
            if len(val_ro_cases) > 2_000:
                long_ro = [c for c in val_ro_cases if str(c.get("category", "")).startswith("long_")]
                std_ro = [c for c in val_ro_cases if not str(c.get("category", "")).startswith("long_")]
                val_ro_mon = std_ro[: max(0, 2_000 - len(long_ro))] + long_ro
            else:
                val_ro_mon = list(val_ro_cases)
        mon_dp_en = resolve_decoder_params(mode="en", tau=0.80)
        mon_dp_ro = resolve_decoder_params(mode="ro", tau=0.80)
        non_blk = device.type == "cuda"

        # 4. Training loop
        for epoch in range(start_epoch, args.epochs):
            t_ep = time.time()
            train_ds.set_epoch(epoch)
            sampler.set_epoch(epoch)
            eff_workers = args.num_workers if device.type == "cuda" else 0
            eff_sampler: Sampler[list[int]] = (
                _SkipBatchSampler(sampler, resume_step_in_epoch) if resume_step_in_epoch > 0 else sampler
            )
            loader = DataLoader(
                train_ds,
                batch_sampler=eff_sampler,
                num_workers=eff_workers,
                pin_memory=(device.type == "cuda"),
                collate_fn=collate_qwerty_batch,
                persistent_workers=False,
            )

            model.train()
            total_loss = 0.0
            steps = resume_step_in_epoch
            steps_run = 0
            for batch in loader:
                if len(batch) == 6:
                    input_ids, attention_mask, labels, alt1_ids, alt2_ids, spatial_feats = batch
                    alt1_ids = alt1_ids.to(device, non_blocking=non_blk)
                    alt2_ids = alt2_ids.to(device, non_blocking=non_blk)
                    spatial_feats = spatial_feats.to(device, non_blocking=non_blk)
                else:
                    input_ids, attention_mask, labels = batch
                    alt1_ids = alt2_ids = spatial_feats = None
                input_ids = input_ids.to(device, non_blocking=non_blk)
                attention_mask = attention_mask.to(device, non_blocking=non_blk)
                labels = labels.to(device, non_blocking=non_blk)

                optimizer.zero_grad(set_to_none=True)
                if use_bf16 and device.type in ("cuda", "mps"):
                    with torch.amp.autocast(device.type, dtype=torch.bfloat16):
                        logits = model(
                            input_ids, attention_mask,
                            alt1_ids=alt1_ids, alt2_ids=alt2_ids, spatial_feats=spatial_feats,
                        )
                    loss = criterion(logits.float().reshape(-1, len(TAG_VOCAB)), labels.reshape(-1))
                    loss.backward()
                    if args.verify_grad_flow and grad_flow_info is None:
                        grad_flow_info = _verify_all_trainable_grads(model)
                        print(f"[GRAD-CHECK] PASS (bf16 on {device.type}): {grad_flow_info}", flush=True)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                elif use_fp16 and device.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        logits = model(
                            input_ids, attention_mask,
                            alt1_ids=alt1_ids, alt2_ids=alt2_ids, spatial_feats=spatial_feats,
                        )
                    loss = criterion(logits.float().reshape(-1, len(TAG_VOCAB)), labels.reshape(-1))
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    if args.verify_grad_flow and grad_flow_info is None:
                        grad_flow_info = _verify_all_trainable_grads(model)
                        print(f"[GRAD-CHECK] PASS (fp16 on cuda): {grad_flow_info}", flush=True)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    logits = model(
                        input_ids, attention_mask,
                        alt1_ids=alt1_ids, alt2_ids=alt2_ids, spatial_feats=spatial_feats,
                    )
                    loss = criterion(logits.float().reshape(-1, len(TAG_VOCAB)), labels.reshape(-1))
                    loss.backward()
                    if args.verify_grad_flow and grad_flow_info is None:
                        grad_flow_info = _verify_all_trainable_grads(model)
                        print(f"[GRAD-CHECK] PASS (fp32 on {device.type}): {grad_flow_info}", flush=True)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

                if ema is not None:
                    ema.update(model)
                scheduler.step()
                total_loss += float(loss.item())
                steps += 1
                steps_run += 1
                if args.save_every_steps > 0 and (steps % args.save_every_steps) == 0 and steps < steps_per_ep:
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "scheduler": scheduler.state_dict(),
                            "ema": ema.state_dict() if ema is not None else None,
                            "config": config,
                            "epoch": epoch,
                            "step_in_epoch": steps,
                            "best_val_score": best_val_score,
                            "git_sha": _git_sha(),
                        },
                        ckpt_last,
                    )
                    _backup_checkpoint_to_drive(args.out_dir, args.drive_backup_dir, ktv4_bin_name)
                    print(
                        f"[CKPT] Mid-epoch backup at epoch {epoch + 1} step {steps}/{steps_per_ep}",
                        flush=True,
                    )
                if args.max_steps_per_epoch > 0 and steps >= args.max_steps_per_epoch:
                    break

            del loader
            resume_step_in_epoch = 0
            avg_loss = total_loss / max(1, steps_run)

            # Monitor & checkpoint best strictly using EMA weights (when enabled) on internal Val ONLY
            m_en: dict[str, Any] = {}
            m_en_sp: dict[str, Any] = {}
            m_ro: dict[str, Any] = {}
            m_ro_sp: dict[str, Any] = {}
            ro_k: dict[str, Any] = {}
            ro_sp_k: dict[str, Any] = {}
            ema_backup = ema.swap_into(model) if ema is not None else None
            try:
                if need_en:
                    m_en = evaluate_cases_pytorch(
                        model,
                        val_en_mon,
                        mode="en",
                        device=device,
                        tau=mon_dp_en["tau"],
                        max_keep_prob=mon_dp_en["max_keep_prob"],
                        del_tau=mon_dp_en["del_tau"],
                        two_axis_max_keep=mon_dp_en["two_axis_max_keep"],
                        two_axis_min_top1=mon_dp_en["two_axis_min_top1"],
                        batch_size=args.batch_size,
                        use_bf16=use_bf16,
                        compute_top3=False,
                    )
                    if is_en_v5 and val_en_sp_mon:
                        m_en_sp = evaluate_cases_pytorch(
                            model,
                            val_en_sp_mon,
                            mode="en",
                            device=device,
                            tau=mon_dp_en["tau"],
                            max_keep_prob=mon_dp_en["max_keep_prob"],
                            del_tau=mon_dp_en["del_tau"],
                            two_axis_max_keep=mon_dp_en["two_axis_max_keep"],
                            two_axis_min_top1=mon_dp_en["two_axis_min_top1"],
                            batch_size=args.batch_size,
                            use_bf16=use_bf16,
                            compute_top3=False,
                        )
                if need_ro:
                    m_ro = evaluate_cases_pytorch(
                        model,
                        val_ro_mon,
                        mode="ro",
                        device=device,
                        tau=mon_dp_ro["tau"],
                        max_keep_prob=mon_dp_ro["max_keep_prob"],
                        del_tau=mon_dp_ro["del_tau"],
                        two_axis_max_keep=mon_dp_ro["two_axis_max_keep"],
                        two_axis_min_top1=mon_dp_ro["two_axis_min_top1"],
                        batch_size=args.batch_size,
                        use_bf16=use_bf16,
                        compute_top3=False,
                    )
                    ro_k = m_ro["kana_metrics"]
                    if is_ro_v5 and val_ro_sp_mon:
                        m_ro_sp = evaluate_cases_pytorch(
                            model,
                            val_ro_sp_mon,
                            mode="ro",
                            device=device,
                            tau=mon_dp_ro["tau"],
                            max_keep_prob=mon_dp_ro["max_keep_prob"],
                            del_tau=mon_dp_ro["del_tau"],
                            two_axis_max_keep=mon_dp_ro["two_axis_max_keep"],
                            two_axis_min_top1=mon_dp_ro["two_axis_min_top1"],
                            batch_size=args.batch_size,
                            use_bf16=use_bf16,
                            compute_top3=False,
                        )
                        ro_sp_k = m_ro_sp["kana_metrics"]

                if task == "en":
                    nosp_score = 0.70 * m_en["f05"] + 0.30 * m_en["clean_acc"]
                    if is_en_v5 and m_en_sp:
                        sp_score = 0.70 * m_en_sp["f05"] + 0.30 * m_en_sp["clean_acc"]
                        val_score = 0.50 * nosp_score + 0.50 * sp_score
                        val_msg = (
                            f"ValEN_NoSp F0.5={m_en['f05']*100:.2f}% Clean={m_en['clean_acc']*100:.2f}% | "
                            f"ValEN_Spatial F0.5={m_en_sp['f05']*100:.2f}% Clean={m_en_sp['clean_acc']*100:.2f}%"
                        )
                    else:
                        val_score = nosp_score
                        val_msg = f"ValEN F0.5={m_en['f05']*100:.2f}% Clean={m_en['clean_acc']*100:.2f}%"
                elif task == "ro":
                    nosp_score = 0.70 * ro_k["kana_f05"] + 0.30 * ro_k["kana_clean_acc"]
                    if is_ro_v5 and ro_sp_k:
                        sp_score = 0.70 * ro_sp_k["kana_f05"] + 0.30 * ro_sp_k["kana_clean_acc"]
                        val_score = 0.50 * nosp_score + 0.50 * sp_score
                        val_msg = (
                            f"ValRO_NoSp(kana) F0.5={ro_k['kana_f05']*100:.2f}% Clean={ro_k['kana_clean_acc']*100:.2f}% | "
                            f"ValRO_Spatial(kana) F0.5={ro_sp_k['kana_f05']*100:.2f}% Clean={ro_sp_k['kana_clean_acc']*100:.2f}%"
                        )
                    else:
                        val_score = nosp_score
                        val_msg = f"ValRO(kana) F0.5={ro_k['kana_f05']*100:.2f}% Clean={ro_k['kana_clean_acc']*100:.2f}%"
                else:
                    val_score = (
                        0.35 * m_en["f05"]
                        + 0.15 * m_en["clean_acc"]
                        + 0.35 * ro_k["kana_f05"]
                        + 0.15 * ro_k["kana_clean_acc"]
                    )
                    val_msg = (
                        f"ValEN F0.5={m_en['f05']*100:.2f}% Clean={m_en['clean_acc']*100:.2f}% | "
                        f"ValRO(kana) F0.5={ro_k['kana_f05']*100:.2f}% Clean={ro_k['kana_clean_acc']*100:.2f}%"
                    )

                if val_score > best_val_score or not ckpt_best.is_file():
                    best_val_score = val_score
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "config": config,
                            "epoch": epoch,
                            "best_val_score": best_val_score,
                            "ema_used": ema is not None,
                            "git_sha": _git_sha(),
                        },
                        ckpt_best,
                    )
                    saved_best_msg = f"  -> Saved best checkpoint (val_score={best_val_score:.4f}, ema={ema is not None})"
                else:
                    saved_best_msg = ""
            finally:
                if ema_backup is not None:
                    ModelEMA.restore_from(model, ema_backup)

            dt = time.time() - t_ep
            ep_rec: dict[str, Any] = {
                "epoch": epoch + 1,
                "steps": steps,
                "elapsed_sec": round(dt, 1),
                "train_loss": round(avg_loss, 4),
                "val_score": round(val_score, 4),
            }
            if need_en:
                ep_rec["val_en_f05"] = m_en["f05"]
                ep_rec["val_en_clean"] = m_en["clean_acc"]
                if m_en_sp:
                    ep_rec["val_en_spatial_f05"] = m_en_sp["f05"]
                    ep_rec["val_en_spatial_clean"] = m_en_sp["clean_acc"]
            if need_ro:
                ep_rec["val_ro_kana_f05"] = ro_k["kana_f05"]
                ep_rec["val_ro_kana_clean"] = ro_k["kana_clean_acc"]
                if ro_sp_k:
                    ep_rec["val_ro_spatial_kana_f05"] = ro_sp_k["kana_f05"]
                    ep_rec["val_ro_spatial_kana_clean"] = ro_sp_k["kana_clean_acc"]
            epoch_history.append(ep_rec)
            print(
                f"Epoch {epoch+1:02d}/{args.epochs} ({dt:.1f}s, {steps} steps) | loss={avg_loss:.4f} | "
                f"{val_msg} | score={val_score:.4f}",
                flush=True,
            )
            if saved_best_msg:
                print(saved_best_msg, flush=True)

            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "ema": ema.state_dict() if ema is not None else None,
                    "config": config,
                    "epoch": epoch,
                    "step_in_epoch": 0,
                    "best_val_score": best_val_score,
                    "git_sha": _git_sha(),
                },
                ckpt_last,
            )
            _backup_checkpoint_to_drive(args.out_dir, args.drive_backup_dir, ktv4_bin_name)
            _clear_device_cache(device)

        del ema

        # 5. Load best checkpoint, jointly calibrate decoder params STRICTLY on internal Val ONLY
        if not ckpt_best.is_file():
            raise RuntimeError(f"Missing best checkpoint at {ckpt_best}; cannot calibrate/export.")
        best_ckpt = torch.load(ckpt_best, map_location=device, weights_only=False)
        model.load_state_dict(best_ckpt["model"])
        model.eval()

        dp_en: Optional[dict[str, float]] = None
        dp_ro: Optional[dict[str, float]] = None
        tau_en: Optional[float] = None
        tau_ro: Optional[float] = None
        val_en_sweep: dict[str, Any] = {}
        val_ro_sweep: dict[str, Any] = {}
        if need_en:
            en_calib_cases = (val_en_cases + val_en_spatial_cases) if is_en_v5 else val_en_cases
            dp_en, val_en_sweep = sweep_decoder_params_on_val(
                model, en_calib_cases, mode="en", device=device, batch_size=args.batch_size, use_bf16=use_bf16
            )
            tau_en = dp_en["tau"]
            config["decoder_params_en"] = dp_en
        if need_ro:
            ro_calib_cases = (val_ro_cases + val_ro_spatial_cases) if is_ro_v5 else val_ro_cases
            dp_ro, val_ro_sweep = sweep_decoder_params_on_val(
                model, ro_calib_cases, mode="ro", device=device, batch_size=args.batch_size, use_bf16=use_bf16
            )
            tau_ro = dp_ro["tau"]
            config["decoder_params_ro"] = dp_ro

        # Persist calibrated decoder params into both config.json and best_model.pt config metadata
        best_ckpt["config"] = config
        torch.save(best_ckpt, ckpt_best)
        (args.out_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[CALIBRATION] Val-only optimal decoder params: en={dp_en}, ro={dp_ro}", flush=True)

        # 6. Full Held-Out Evaluation Suite (zero tuning on held-out sets!)
        clean_en_suite, clean_ro_suite = build_clean_safety_suite(
            data.clean_en_vocab, data.val_en_rows, data.val_ro_rows, task=task
        )
        val_en_full: dict[str, Any] = {}
        val_en_spatial_full: dict[str, Any] = {}
        val_ro_full: dict[str, Any] = {}
        val_ro_spatial_full: dict[str, Any] = {}
        gold_en_res: dict[str, Any] = {}
        gold_en_sp_res: dict[str, Any] = {}
        gold_ro_res: dict[str, Any] = {}
        gold_ro_sp_res: dict[str, Any] = {}
        gold_en_prod_res: dict[str, Any] = {}
        gold_en_sp_prod_res: dict[str, Any] = {}
        gold_ro_prod_res: dict[str, Any] = {}
        safety_en_res: dict[str, Any] = {}
        safety_en_sp_res: dict[str, Any] = {}
        safety_ro_res: dict[str, Any] = {}
        safety_ro_sp_res: dict[str, Any] = {}
        safety_en_prod_res: dict[str, Any] = {}
        safety_ro_prod_res: dict[str, Any] = {}
        jfleg_res: dict[str, Any] = {}
        jfleg_prod_res: dict[str, Any] = {}
        real_phone_en_res: dict[str, Any] = {}
        real_phone_en_prod_res: dict[str, Any] = {}
        real_phone_en_sp_res: dict[str, Any] = {}
        real_phone_en_sp_prod_res: dict[str, Any] = {}
        jwtdv2_res: dict[str, Any] = {}
        jwtdv2_prod_res: dict[str, Any] = {}
        clean_v2_ro_res: dict[str, Any] = {}
        clean_v2_ro_sp_res: dict[str, Any] = {}
        clean_v2_ro_prod_res: dict[str, Any] = {}
        official_en_res: dict[str, Any] = {}
        official_ja_res: dict[str, Any] = {}
        official_ja_prod_res: dict[str, Any] = {}

        if need_en:
            assert dp_en is not None and tau_en is not None
            en_prod_prefix_set = data.en_prefix_set if data.en_prefix_set else frozenset(
                w[:k] for w in data.clean_en_vocab for k in range(3, len(w))
            )
            en_kw = dict(
                mode="en",
                device=device,
                tau=dp_en["tau"],
                max_keep_prob=dp_en["max_keep_prob"],
                del_tau=dp_en["del_tau"],
                two_axis_max_keep=dp_en["two_axis_max_keep"],
                two_axis_min_top1=dp_en["two_axis_min_top1"],
                batch_size=args.batch_size,
                use_bf16=use_bf16,
            )
            val_en_full = evaluate_cases_pytorch(model, val_en_cases, **en_kw)
            if is_en_v5 and val_en_spatial_cases:
                val_en_spatial_full = evaluate_cases_pytorch(model, val_en_spatial_cases, **en_kw)
            gold_en_res = evaluate_cases_pytorch(model, data.gold_en, **en_kw)
            gold_en_prod_res = evaluate_cases_production_pytorch(
                model, data.gold_en, mode="en", device=device, decoder_params=dp_en,
                clean_en_vocab=data.clean_en_vocab, en_prefix_set=en_prod_prefix_set, batch_size=args.batch_size, use_bf16=use_bf16,
            )
            safety_en_res = evaluate_cases_pytorch(model, clean_en_suite, compute_top3=False, **en_kw)
            safety_en_prod_res = evaluate_cases_production_pytorch(
                model, clean_en_suite, mode="en", device=device, decoder_params=dp_en,
                clean_en_vocab=data.clean_en_vocab, en_prefix_set=en_prod_prefix_set, batch_size=args.batch_size, use_bf16=use_bf16,
            )
            if is_en_v5:
                gold_en_sp_cases = attach_deterministic_qwerty_spatial(data.gold_en, seed=202605)
                gold_en_sp_res = evaluate_cases_pytorch(model, gold_en_sp_cases, **en_kw)
                gold_en_sp_prod_res = evaluate_cases_production_pytorch(
                    model, gold_en_sp_cases, mode="en", device=device, decoder_params=dp_en,
                    clean_en_vocab=data.clean_en_vocab, en_prefix_set=en_prod_prefix_set, batch_size=args.batch_size, use_bf16=use_bf16,
                )
                safety_en_sp_cases = attach_deterministic_qwerty_spatial(clean_en_suite, seed=202606)
                safety_en_sp_res = evaluate_cases_pytorch(model, safety_en_sp_cases, compute_top3=False, **en_kw)

            if not args.skip_jfleg:
                try:
                    jfleg_cases = fetch_jfleg_test_cases(data.clean_en_vocab)
                    jfleg_res = evaluate_cases_pytorch(model, jfleg_cases, **en_kw)
                    jfleg_prod_res = evaluate_cases_production_pytorch(
                        model, jfleg_cases, mode="en", device=device, decoder_params=dp_en,
                        clean_en_vocab=data.clean_en_vocab, en_prefix_set=en_prod_prefix_set, batch_size=args.batch_size, use_bf16=use_bf16,
                    )
                    print(
                        f"[JFLEG REAL EN] RAW F0.5={jfleg_res['f05']*100:.2f}% Clean={jfleg_res['clean_acc']*100:.2f}% | "
                        f"PROD(+LEX) F0.5={jfleg_prod_res['f05']*100:.2f}% P={jfleg_prod_res['precision']*100:.2f}% "
                        f"R={jfleg_prod_res['recall']*100:.2f}% Clean={jfleg_prod_res['clean_acc']*100:.2f}%",
                        flush=True,
                    )
                except Exception as exc:
                    jfleg_res = {"error": str(exc)}
                    print(f"[WARN] Skipped JFLEG download: {exc}", flush=True)

            if not args.skip_real_phone_en:
                try:
                    phone_cases = fetch_real_phone_en_test_cases(data.clean_en_vocab, token=hf_token)
                    real_phone_en_res = evaluate_cases_pytorch(model, phone_cases, **en_kw)
                    real_phone_en_prod_res = evaluate_cases_production_pytorch(
                        model, phone_cases, mode="en", device=device, decoder_params=dp_en,
                        clean_en_vocab=data.clean_en_vocab, en_prefix_set=en_prod_prefix_set, batch_size=args.batch_size, use_bf16=use_bf16,
                    )
                    if is_en_v5:
                        phone_sp_cases = attach_deterministic_qwerty_spatial(phone_cases, seed=202607)
                        real_phone_en_sp_res = evaluate_cases_pytorch(model, phone_sp_cases, **en_kw)
                        real_phone_en_sp_prod_res = evaluate_cases_production_pytorch(
                            model, phone_sp_cases, mode="en", device=device, decoder_params=dp_en,
                            clean_en_vocab=data.clean_en_vocab, en_prefix_set=en_prod_prefix_set, batch_size=args.batch_size, use_bf16=use_bf16,
                        )
                    print(
                        f"[REAL PHONE EN SEALED] RAW F0.5={real_phone_en_res['f05']*100:.2f}% Clean={real_phone_en_res['clean_acc']*100:.2f}% | "
                        f"PROD(+LEX) F0.5={real_phone_en_prod_res['f05']*100:.2f}% P={real_phone_en_prod_res['precision']*100:.2f}% "
                        f"R={real_phone_en_prod_res['recall']*100:.2f}% Top3={real_phone_en_prod_res.get('top3_recall', 0)*100:.2f}% "
                        f"Clean={real_phone_en_prod_res['clean_acc']*100:.2f}%",
                        flush=True,
                    )
                except Exception as exc:
                    real_phone_en_res = {"error": str(exc)}
                    print(f"[WARN] Skipped sealed real phone EN benchmark: {exc}", flush=True)

            if args.en_real_keylog_jsonl is not None and args.en_real_keylog_jsonl.is_file():
                en_keylog_cases = load_custom_eval_jsonl(args.en_real_keylog_jsonl, mode="en")
                if en_keylog_cases:
                    r = evaluate_cases_pytorch(model, en_keylog_cases, **en_kw)
                    official_en_res["real_mobile_keylog_en"] = strip_error_examples(r)

        if need_ro:
            assert dp_ro is not None and tau_ro is not None
            ro_kw = dict(
                mode="ro",
                device=device,
                tau=dp_ro["tau"],
                max_keep_prob=dp_ro["max_keep_prob"],
                del_tau=dp_ro["del_tau"],
                two_axis_max_keep=dp_ro["two_axis_max_keep"],
                two_axis_min_top1=dp_ro["two_axis_min_top1"],
                batch_size=args.batch_size,
                use_bf16=use_bf16,
            )
            val_ro_full = evaluate_cases_pytorch(model, val_ro_cases, **ro_kw)
            if is_ro_v5 and val_ro_spatial_cases:
                val_ro_spatial_full = evaluate_cases_pytorch(model, val_ro_spatial_cases, **ro_kw)
            gold_ro_res = evaluate_cases_pytorch(model, data.gold_ro, **ro_kw)
            gold_ro_prod_res = evaluate_cases_production_pytorch(
                model, data.gold_ro, mode="ro", device=device, decoder_params=dp_ro, batch_size=args.batch_size, use_bf16=use_bf16,
            )
            safety_ro_res = evaluate_cases_pytorch(model, clean_ro_suite, compute_top3=False, **ro_kw)
            safety_ro_prod_res = evaluate_cases_production_pytorch(
                model, clean_ro_suite, mode="ro", device=device, decoder_params=dp_ro, batch_size=args.batch_size, use_bf16=use_bf16,
            )
            if is_ro_v5:
                gold_ro_sp_cases = attach_deterministic_qwerty_spatial(data.gold_ro, seed=202605)
                gold_ro_sp_res = evaluate_cases_pytorch(model, gold_ro_sp_cases, **ro_kw)
                safety_ro_sp_cases = attach_deterministic_qwerty_spatial(clean_ro_suite, seed=202606)
                safety_ro_sp_res = evaluate_cases_pytorch(model, safety_ro_sp_cases, compute_top3=False, **ro_kw)

            if not args.skip_jwtdv2:
                try:
                    jw_cases = fetch_jwtdv2_ro_test_cases()
                    jwtdv2_res = evaluate_cases_pytorch(model, jw_cases, **ro_kw)
                    jwtdv2_prod_res = evaluate_cases_production_pytorch(
                        model, jw_cases, mode="ro", device=device, decoder_params=dp_ro, batch_size=args.batch_size, use_bf16=use_bf16,
                    )
                    jkm = jwtdv2_prod_res["kana_metrics"]
                    print(
                        f"[JWTDv2 RO TEST] n={jwtdv2_res['n']} | RAW KanaF0.5={jwtdv2_res['kana_metrics']['kana_f05']*100:.2f}% | "
                        f"PROD T1 KanaF0.5={jkm['kana_f05']*100:.2f}% T2 Top3={jwtdv2_prod_res.get('top3_recall', 0)*100:.2f}% "
                        f"Clean={jkm['kana_clean_acc']*100:.2f}%",
                        flush=True,
                    )
                except Exception as exc:
                    jwtdv2_res = {"error": str(exc)}
                    print(f"[WARN] Skipped JWTDv2 RO benchmark: {exc}", flush=True)

            if not args.skip_clean_v2_ro:
                try:
                    c2_cases = fetch_clean_v2_ro_phone_test_cases(token=hf_token)
                    clean_v2_ro_res = evaluate_cases_pytorch(model, c2_cases, **ro_kw)
                    if is_ro_v5:
                        clean_v2_ro_sp_res = evaluate_cases_pytorch(
                            model, attach_deterministic_qwerty_spatial(c2_cases, seed=202607), **ro_kw
                        )
                    clean_v2_ro_prod_res = evaluate_cases_production_pytorch(
                        model, c2_cases, mode="ro", device=device, decoder_params=dp_ro, batch_size=args.batch_size, use_bf16=use_bf16,
                    )
                    ckm = clean_v2_ro_prod_res["kana_metrics"]
                    print(
                        f"[CLEAN-V2 RO PHONE SEALED] n={clean_v2_ro_res['n']} | RAW KanaF0.5={clean_v2_ro_res['kana_metrics']['kana_f05']*100:.2f}% | "
                        f"PROD T1 KanaF0.5={ckm['kana_f05']*100:.2f}% T2 Top3={clean_v2_ro_prod_res.get('top3_recall', 0)*100:.2f}% "
                        f"Clean={ckm['kana_clean_acc']*100:.2f}%",
                        flush=True,
                    )
                except Exception as exc:
                    clean_v2_ro_res = {"error": str(exc)}
                    print(f"[WARN] Skipped clean-v2 RO phone benchmark: {exc}", flush=True)

            if args.ajimee_v2_dir is not None:
                for split_name, split_cases in load_official_ajimee_splits(args.ajimee_v2_dir).items():
                    if split_cases:
                        r = evaluate_cases_pytorch(model, split_cases, compute_top3=False, **ro_kw)
                        rp = evaluate_cases_production_pytorch(
                            model, split_cases, mode="ro", device=device, decoder_params=dp_ro, batch_size=args.batch_size, use_bf16=use_bf16,
                        )
                        official_ja_res[split_name] = strip_error_examples(r)
                        official_ja_prod_res[split_name] = strip_error_examples(rp)
            if args.anthy_jsonl is not None:
                anthy_cases = load_official_anthy_cases(args.anthy_jsonl)
                if anthy_cases:
                    r = evaluate_cases_pytorch(model, anthy_cases, compute_top3=False, **ro_kw)
                    rp = evaluate_cases_production_pytorch(
                        model, anthy_cases, mode="ro", device=device, decoder_params=dp_ro, batch_size=args.batch_size, use_bf16=use_bf16,
                    )
                    official_ja_res["anthy"] = strip_error_examples(r)
                    official_ja_prod_res["anthy"] = strip_error_examples(rp)
            if args.ro_real_keylog_jsonl is not None and args.ro_real_keylog_jsonl.is_file():
                keylog_cases = load_custom_eval_jsonl(args.ro_real_keylog_jsonl, mode="ro")
                if keylog_cases:
                    r = evaluate_cases_pytorch(model, keylog_cases, **ro_kw)
                    official_ja_res["real_mobile_keylog_ro"] = strip_error_examples(r)

        # 7. Export KTV4 INT8 binary & verify numerical parity on STRATIFIED clean + noisy slices
        ktv4_path = args.out_dir / ktv4_bin_name
        ktv4_info = export_pt_to_ktv4_bin(ckpt_best, ktv4_path)
        en_strat = _stratified_gold_slice(data.gold_en, 60) if need_en else []
        ro_strat = _stratified_gold_slice(data.gold_ro, 60) if need_ro else []
        parity_samples: list[tuple[str, str, str]] = []
        if need_en:
            parity_samples.extend(("en", str(c.get("left_ctx") or ""), str(c["src"])) for c in en_strat[: (60 if task == "en" else 30)])
        if need_ro:
            parity_samples.extend(("ro", "", str(c["src"])) for c in ro_strat[: (60 if task == "ro" else 30)])
        primary_dp = dp_en if (task == "en" and dp_en is not None) else (dp_ro if dp_ro is not None else dp_en)
        assert primary_dp is not None
        parity_info = verify_ktv4_int8_parity(
            model,
            ktv4_path,
            parity_samples,
            tau=primary_dp["tau"],
            max_keep_prob=primary_dp["max_keep_prob"],
            del_tau=primary_dp["del_tau"],
            two_axis_max_keep=primary_dp["two_axis_max_keep"],
            two_axis_min_top1=primary_dp["two_axis_min_top1"],
        )
        parity_spatial_info: dict[str, Any] = {}
        if is_en_v5 or is_ro_v5:
            import random as _py_random
            sp_rng = _py_random.Random(202605)
            sp_parity_samples: list[tuple[str, str, str]] = []
            sp_parity_inputs: list[Any] = []
            sp_src_slice = en_strat[:30] if is_en_v5 else ro_strat[:30]
            for c in sp_src_slice:
                s_src = str(c["src"])
                sp_tags = ["$KEEP"] * (len(s_src) + 1)
                a1, a2, sf = simulate_qwerty_spatial_features(s_src, sp_tags, sp_rng, spatial_dropout_prob=0.0)
                if is_en_v5:
                    sp_parity_samples.append(("en", str(c.get("left_ctx") or ""), s_src))
                else:
                    sp_parity_samples.append(("ro", "kyouha", s_src))
                sp_parity_inputs.append((a1, a2, sf))
            parity_spatial_info = verify_ktv4_int8_parity(
                model,
                ktv4_path,
                sp_parity_samples,
                tau=primary_dp["tau"],
                max_keep_prob=primary_dp["max_keep_prob"],
                del_tau=primary_dp["del_tau"],
                two_axis_max_keep=primary_dp["two_axis_max_keep"],
                two_axis_min_top1=primary_dp["two_axis_min_top1"],
                spatial_inputs=sp_parity_inputs,
            )
        # Also evaluate the actual INT8 binary directly on stratified 60-sample Gold slices (clean + all typo types!)
        int8_runner = KTV4Int8NumpyRunner(ktv4_path)
        int8_gold_en_60 = (
            strip_error_examples(
                evaluate_cases_ktv4_int8(
                    int8_runner,
                    en_strat,
                    mode="en",
                    tau=dp_en["tau"],
                    max_keep_prob=dp_en["max_keep_prob"],
                    del_tau=dp_en["del_tau"],
                    two_axis_max_keep=dp_en["two_axis_max_keep"],
                    two_axis_min_top1=dp_en["two_axis_min_top1"],
                )
            )
            if (need_en and dp_en is not None)
            else {}
        )
        int8_gold_ro_60 = (
            strip_error_examples(
                evaluate_cases_ktv4_int8(
                    int8_runner,
                    ro_strat,
                    mode="ro",
                    tau=dp_ro["tau"],
                    max_keep_prob=dp_ro["max_keep_prob"],
                    del_tau=dp_ro["del_tau"],
                    two_axis_max_keep=dp_ro["two_axis_max_keep"],
                    two_axis_min_top1=dp_ro["two_axis_min_top1"],
                )
            )
            if (need_ro and dp_ro is not None)
            else {}
        )
        del int8_runner
        _clear_device_cache(device)

        report: dict[str, Any] = {
            "task": task,
            "preset": preset_name,
            "ktv4_bin_filename": ktv4_bin_name,
            "git_sha": _git_sha(),
            "corpus_repo": args.hf_dataset_repo,
            "corpus_prefix": args.corpus_prefix,
            "corpus_git_sha": data.manifest.get("git_sha", ""),
            "leak_policy": str(data.manifest.get("leak_policy", "strict_gold")),
            "real_en_samples_used": len(real_en_samples),
            "best_epoch": int(best_ckpt["epoch"]) + 1,
            "best_val_score": round(float(best_ckpt.get("best_val_score", 0.0)), 4),
            "ema_decay": args.ema_decay,
            "tau_en": tau_en,
            "tau_ro": tau_ro,
            "decoder_params_en": dp_en,
            "decoder_params_ro": dp_ro,
            "elapsed_sec": round(time.time() - t0_all, 1),
            "grad_flow_check": grad_flow_info,
            "epoch_history": epoch_history,
            "val_en_sweep": val_en_sweep,
            "val_ro_sweep": val_ro_sweep,
            "val_en_full": strip_error_examples(val_en_full) if val_en_full else {},
            "val_en_spatial_full": strip_error_examples(val_en_spatial_full) if val_en_spatial_full else {},
            "val_ro_full": strip_error_examples(val_ro_full) if val_ro_full else {},
            "val_ro_spatial_full": strip_error_examples(val_ro_spatial_full) if val_ro_spatial_full else {},
            "gold_en_300": strip_error_examples(gold_en_res) if gold_en_res else {},
            "gold_en_300_spatial": strip_error_examples(gold_en_sp_res) if gold_en_sp_res else {},
            "gold_en_300_prod": strip_error_examples(gold_en_prod_res) if gold_en_prod_res else {},
            "gold_en_300_spatial_prod": strip_error_examples(gold_en_sp_prod_res) if gold_en_sp_prod_res else {},
            "gold_ro_300": strip_error_examples(gold_ro_res) if gold_ro_res else {},
            "gold_ro_300_spatial": strip_error_examples(gold_ro_sp_res) if gold_ro_sp_res else {},
            "gold_ro_300_prod": strip_error_examples(gold_ro_prod_res) if gold_ro_prod_res else {},
            "safety_clean_en": strip_error_examples(safety_en_res) if safety_en_res else {},
            "safety_clean_en_spatial": strip_error_examples(safety_en_sp_res) if safety_en_sp_res else {},
            "safety_clean_en_prod": strip_error_examples(safety_en_prod_res) if safety_en_prod_res else {},
            "safety_clean_ro": strip_error_examples(safety_ro_res) if safety_ro_res else {},
            "safety_clean_ro_spatial": strip_error_examples(safety_ro_sp_res) if safety_ro_sp_res else {},
            "safety_clean_ro_prod": strip_error_examples(safety_ro_prod_res) if safety_ro_prod_res else {},
            "jfleg_real_en": strip_error_examples(jfleg_res) if jfleg_res else {},
            "jfleg_real_en_prod": strip_error_examples(jfleg_prod_res) if jfleg_prod_res else {},
            "real_phone_en_sealed": strip_error_examples(real_phone_en_res) if real_phone_en_res else {},
            "real_phone_en_sealed_prod": strip_error_examples(real_phone_en_prod_res) if real_phone_en_prod_res else {},
            "real_phone_en_sealed_spatial": strip_error_examples(real_phone_en_sp_res) if real_phone_en_sp_res else {},
            "real_phone_en_sealed_spatial_prod": strip_error_examples(real_phone_en_sp_prod_res) if real_phone_en_sp_prod_res else {},
            "jwtdv2_ro_test": strip_error_examples(jwtdv2_res) if jwtdv2_res else {},
            "jwtdv2_ro_test_prod": strip_error_examples(jwtdv2_prod_res) if jwtdv2_prod_res else {},
            "clean_v2_ro_phone_sealed": strip_error_examples(clean_v2_ro_res) if clean_v2_ro_res else {},
            "clean_v2_ro_phone_sealed_spatial": strip_error_examples(clean_v2_ro_sp_res) if clean_v2_ro_sp_res else {},
            "clean_v2_ro_phone_sealed_prod": strip_error_examples(clean_v2_ro_prod_res) if clean_v2_ro_prod_res else {},
            "official_en_benchmarks": official_en_res,
            "official_ja_benchmarks": official_ja_res,
            "official_ja_benchmarks_prod": official_ja_prod_res,
            "ktv4_export": ktv4_info,
            "ktv4_int8_parity": parity_info,
            "ktv5_int8_spatial_parity": parity_spatial_info,
            "ktv4_int8_gold_en_60": int8_gold_en_60,
            "ktv4_int8_gold_ro_60": int8_gold_ro_60,
        }

        error_analysis = {
            "gold_en_top_fp": gold_en_res.get("top_fp_examples", []) if gold_en_res else [],
            "gold_en_top_fn": gold_en_res.get("top_fn_examples", []) if gold_en_res else [],
            "gold_ro_top_fp": gold_ro_res.get("top_fp_examples", []) if gold_ro_res else [],
            "gold_ro_top_fn": gold_ro_res.get("top_fn_examples", []) if gold_ro_res else [],
            "jfleg_top_fp": jfleg_res.get("top_fp_examples", []) if isinstance(jfleg_res, dict) else [],
            "jfleg_top_fn": jfleg_res.get("top_fn_examples", []) if isinstance(jfleg_res, dict) else [],
            "real_phone_en_top_fp": real_phone_en_res.get("top_fp_examples", []) if isinstance(real_phone_en_res, dict) else [],
            "real_phone_en_top_fn": real_phone_en_res.get("top_fn_examples", []) if isinstance(real_phone_en_res, dict) else [],
            "safety_en_top_fp": safety_en_res.get("top_fp_examples", []) if safety_en_res else [],
            "safety_ro_top_fp": safety_ro_res.get("top_fp_examples", []) if safety_ro_res else [],
        }

        (args.out_dir / "eval_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        (args.out_dir / "error_analysis_fp_fn.json").write_text(
            json.dumps(error_analysis, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        _write_model_card(args.out_dir, config, report)
        _backup_checkpoint_to_drive(args.out_dir, args.drive_backup_dir, ktv4_bin_name)

        print(f"\n=== FINAL EVALUATION SUMMARY (task={task}, preset={preset_name}) ===", flush=True)
        if need_en and gold_en_res and tau_en is not None:
            print(
                f"GOLD EN 300 (tau={tau_en:.2f}): F0.5={gold_en_res['f05']*100:.2f}% "
                f"P={gold_en_res['precision']*100:.2f}% R={gold_en_res['recall']*100:.2f}% "
                f"Top3={gold_en_res.get('top3_recall', 0)*100:.2f}% Clean={gold_en_res['clean_acc']*100:.2f}% "
                f"FPR={gold_en_res['fpr']*100:.2f}%",
                flush=True,
            )
            print(
                f"SAFETY CLEAN EN: Clean={safety_en_res['clean_acc']*100:.2f}% (n={safety_en_res['n']})",
                flush=True,
            )
            if gold_en_sp_res:
                print(
                    f"GOLD EN 300 SPATIAL: F0.5={gold_en_sp_res['f05']*100:.2f}% "
                    f"P={gold_en_sp_res['precision']*100:.2f}% R={gold_en_sp_res['recall']*100:.2f}% "
                    f"Top3={gold_en_sp_res.get('top3_recall', 0)*100:.2f}% Clean={gold_en_sp_res['clean_acc']*100:.2f}%",
                    flush=True,
                )
            if safety_en_sp_res:
                print(
                    f"SAFETY CLEAN EN SPATIAL: Clean={safety_en_sp_res['clean_acc']*100:.2f}% (n={safety_en_sp_res['n']})",
                    flush=True,
                )
            if real_phone_en_sp_res and "f05" in real_phone_en_sp_res:
                print(
                    f"REAL PHONE EN SPATIAL: F0.5={real_phone_en_sp_res['f05']*100:.2f}% "
                    f"P={real_phone_en_sp_res['precision']*100:.2f}% R={real_phone_en_sp_res['recall']*100:.2f}% "
                    f"Clean={real_phone_en_sp_res['clean_acc']*100:.2f}%",
                    flush=True,
                )
        if need_ro and gold_ro_res and tau_ro is not None:
            ro_km = gold_ro_res["kana_metrics"]
            print(
                f"GOLD RO 300 (tau={tau_ro:.2f}): Romaji F0.5={gold_ro_res['f05']*100:.2f}% Top3={gold_ro_res.get('top3_recall', 0)*100:.2f}% | "
                f"Kana F0.5={ro_km['kana_f05']*100:.2f}% P={ro_km['kana_precision']*100:.2f}% R={ro_km['kana_recall']*100:.2f}% "
                f"KanaClean={ro_km['kana_clean_acc']*100:.2f}% KanaFPR={ro_km['kana_fpr']*100:.2f}%",
                flush=True,
            )
            print(
                f"SAFETY CLEAN RO: KanaClean={safety_ro_res['kana_metrics']['kana_clean_acc']*100:.2f}% (n={safety_ro_res['n']})",
                flush=True,
            )
            if gold_ro_sp_res:
                gsp_km = gold_ro_sp_res["kana_metrics"]
                print(
                    f"GOLD RO 300 SPATIAL: Kana F0.5={gsp_km['kana_f05']*100:.2f}% "
                    f"P={gsp_km['kana_precision']*100:.2f}% R={gsp_km['kana_recall']*100:.2f}% "
                    f"Top3={gold_ro_sp_res.get('top3_recall', 0)*100:.2f}% KanaClean={gsp_km['kana_clean_acc']*100:.2f}%",
                    flush=True,
                )
            if safety_ro_sp_res:
                print(
                    f"SAFETY CLEAN RO SPATIAL: KanaClean={safety_ro_sp_res['kana_metrics']['kana_clean_acc']*100:.2f}% (n={safety_ro_sp_res['n']})",
                    flush=True,
                )
        if official_ja_res:
            for sname, sres in official_ja_res.items():
                km = sres.get("kana_metrics", {})
                print(
                    f"OFFICIAL JA [{sname}] (n={sres['n']}): KanaClean={km.get('kana_clean_acc', 0)*100:.2f}% "
                    f"KanaFPR={km.get('kana_fpr', 0)*100:.2f}%",
                    flush=True,
                )
        fmt_label = str(config.get("format", "ktv4")).upper()
        print(
            f"{fmt_label} INT8 ({ktv4_bin_name}, {ktv4_info['ktv4_bin_mb']} MB, bos_id={ktv4_info['bos_id']}, max_len={ktv4_info['max_len']}): "
            f"tag_parity={parity_info['int8_top1_tag_parity']*100:.2f}% "
            f"str_parity={parity_info['int8_decoded_str_parity']*100:.2f}%",
            flush=True,
        )
        if parity_spatial_info:
            print(
                f"{fmt_label} INT8 SPATIAL+CTX PARITY: "
                f"tag_parity={parity_spatial_info['int8_top1_tag_parity']*100:.2f}% "
                f"str_parity={parity_spatial_info['int8_decoded_str_parity']*100:.2f}%",
                flush=True,
            )

        if args.hf_model_repo:
            _upload_model_artifacts_to_hf(args.out_dir, args.hf_model_repo, args.hf_model_prefix, hf_token, ktv4_bin_name)

    finally:
        shutil.rmtree(tmp_staging, ignore_errors=True)
        _clear_device_cache(device)


if __name__ == "__main__":
    main()
