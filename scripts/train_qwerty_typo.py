#!/usr/bin/env python3
"""Train, calibrate (Val-only), export (`KTV4` INT8), verify INT8 parity, and evaluate
Sumire QWERTY English & Romaji Typo Correction Model.

Key engineering guarantees:
  - HF-native data loading with strict `MANIFEST.json` SHA-256 & `qa_all_passed` gate.
  - Round-12 dynamic noise + input-level `EvalLeakGuard` (zero overlap with Gold 600 & Val).
  - Supports `cuda` (BF16/FP16), `mps` (BF16 autocast verified!), and `cpu` cleanly.
  - Model selection & `tau_en`/`tau_ro` sweeps run STRICTLY on internal `val_en`/`val_ro` ONLY.
  - Held-out evaluation on Gold 600, Clean/Prefix safety suite, JFLEG real human typos,
    and optional local official AJIMEE v1/v2 & Anthy benchmarks.
  - Atomic upload of artifacts (`best_model.pt`, `model_qwerty_v4_int8.bin`, `eval_report.json`,
    `error_analysis_fp_fn.json`, vocabs, config, README) to Hugging Face Model Repo +
    optional Google Drive checkpoint backup for cross-session resume.
"""

from __future__ import annotations

import argparse
import gc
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
from torch.utils.data import DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qwerty_typo.dataset import (
    DynamicQwertyTrainDataset,
    LengthBucketBatchSampler,
    build_deterministic_val_cases,
    collate_qwerty_batch,
    load_corpus_split,
)
from qwerty_typo.evaluator import (
    build_clean_safety_suite,
    evaluate_cases_ktv4_int8,
    evaluate_cases_pytorch,
    fetch_jfleg_test_cases,
    load_custom_eval_jsonl,
    load_official_ajimee_splits,
    load_official_anthy_cases,
    strip_error_examples,
    sweep_tau_on_val,
)
from qwerty_typo.model import (
    KTV4Int8NumpyRunner,
    QwertyTypoV4Model,
    export_pt_to_ktv4_bin,
    verify_ktv4_int8_parity,
)
from qwerty_typo.vocab import (
    CHAR_VOCAB,
    DELETE_TAG,
    KEEP_TAG,
    SWAP_NEXT_TAG,
    TAG_TO_ID,
    TAG_VOCAB,
)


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


def _backup_checkpoint_to_drive(src_dir: Path, drive_backup_dir: Optional[Path]) -> None:
    if drive_backup_dir is None:
        return
    drive_backup_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("last_checkpoint.pt", "best_model.pt", "config.json", "eval_report.json", "model_qwerty_v4_int8.bin"):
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
) -> None:
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=hf_model_repo, repo_type="model", private=True, exist_ok=True)
    pfx = hf_model_prefix.strip("/")
    prefix_slash = f"{pfx}/" if pfx else ""

    publish_files = [
        "best_model.pt",
        "model_qwerty_v4_int8.bin",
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
    en_gold = report.get("gold_en_300", {})
    ro_gold = report.get("gold_ro_300", {})
    ro_kana = ro_gold.get("kana_metrics", {})
    jfleg = report.get("jfleg_real_en", {})
    ktv4 = report.get("ktv4_export", {})
    parity = report.get("ktv4_int8_parity", {})

    readme = f"""---
license: apache-2.0
language:
- en
- ja
tags:
- ime
- qwerty
- typo-correction
- ktv4
- int8
---

# Sumire QWERTY English & Romaji Typo Correction Model (`KTV4`)

- **Architecture**: {config['num_layers']}-layer Pre-LN Transformer Encoder (`d_model={config['d_model']}`, `n_heads={config['n_heads']}`, `d_ff={config['d_ff']}`, **{config['num_params']:,} params**, **{ktv4.get('ktv4_bin_mb', '?')} MB INT8 `KTV4`**)
- **Vocab**: `char_vocab={config['vocab_size']}`, `tag_vocab={config['num_tags']}`, `max_len={config['max_len']}`
- **Corpus**: `{report.get('corpus_repo')}/{report.get('corpus_prefix')}` (`git_sha={report.get('git_sha', '')[:8]}`)
- **Calibrated Thresholds (Val-only sweep)**: `tau_en={report.get('tau_en')}`, `tau_ro={report.get('tau_ro')}`

## Held-Out Evaluation Summary (Zero Tuning on Held-Out Splits)

| Benchmark | F0.5 | Precision | Recall | Top-3 Recall | Clean Acc | FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gold EN 300** | {en_gold.get('f05', 0)*100:.2f}% | {en_gold.get('precision', 0)*100:.2f}% | {en_gold.get('recall', 0)*100:.2f}% | {en_gold.get('top3_recall', 0)*100:.2f}% | {en_gold.get('clean_acc', 0)*100:.2f}% | {en_gold.get('fpr', 0)*100:.2f}% |
| **JFLEG Real EN** | {jfleg.get('f05', 0)*100:.2f}% | {jfleg.get('precision', 0)*100:.2f}% | {jfleg.get('recall', 0)*100:.2f}% | {jfleg.get('top3_recall', 0)*100:.2f}% | {jfleg.get('clean_acc', 0)*100:.2f}% | {jfleg.get('fpr', 0)*100:.2f}% |
| **Gold RO 300 (Romaji)** | {ro_gold.get('f05', 0)*100:.2f}% | {ro_gold.get('precision', 0)*100:.2f}% | {ro_gold.get('recall', 0)*100:.2f}% | {ro_gold.get('top3_recall', 0)*100:.2f}% | {ro_gold.get('clean_acc', 0)*100:.2f}% | {ro_gold.get('fpr', 0)*100:.2f}% |
| **Gold RO 300 (Kana)** | {ro_kana.get('kana_f05', 0)*100:.2f}% | {ro_kana.get('kana_precision', 0)*100:.2f}% | {ro_kana.get('kana_recall', 0)*100:.2f}% | — | {ro_kana.get('kana_clean_acc', 0)*100:.2f}% | {ro_kana.get('kana_fpr', 0)*100:.2f}% |

- **KTV4 INT8 Parity**: top-1 tag agreement `{parity.get('int8_top1_tag_parity', 0)*100:.2f}%`, decoded string agreement `{parity.get('int8_decoded_str_parity', 0)*100:.2f}%`.
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="Train & evaluate Sumire QWERTY English + Romaji KTV4 model.")
    p.add_argument("--hf-dataset-repo", type=str, default="KazumaNaka/sumire-qwerty-typo-corpus-v1")
    p.add_argument("--corpus-prefix", type=str, default="pilot")
    p.add_argument("--local-corpus-dir", type=Path, default=None, help="Optional local verified corpus dir (dry-run)")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--drive-backup-dir", type=Path, default=None, help="Optional Google Drive dir for resume/backup")
    p.add_argument("--hf-model-repo", type=str, default="", help="Optional HF Private model repo to publish artifacts")
    p.add_argument("--hf-model-prefix", type=str, default="pilot_v1")

    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=384)
    p.add_argument("--ro-repeat", type=int, default=2, help="Repeat factor for RO rows per epoch (2 -> balanced 1:1 on Pilot)")
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--num-layers", type=int, default=6)
    p.add_argument("--d-ff", type=int, default=1024)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--edit-loss-weight", type=float, default=1.6)
    p.add_argument("--delete-swap-loss-weight", type=float, default=2.0)
    p.add_argument("--append-loss-weight", type=float, default=2.2)
    p.add_argument("--label-smoothing", type=float, default=0.005)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--max-en-rows", type=int, default=0, help=">0 for fast E2E verification")
    p.add_argument("--max-ro-rows", type=int, default=0, help=">0 for fast E2E verification")
    p.add_argument("--max-val-rows", type=int, default=0, help=">0 for fast E2E verification")
    p.add_argument("--max-steps-per-epoch", type=int, default=0, help=">0 for fast E2E smoke test")
    p.add_argument("--verify-grad-flow", action="store_true", help="Assert non-zero finite gradients on all trainable params")
    p.add_argument("--skip-jfleg", action="store_true", help="Skip downloading public JFLEG test benchmark")
    p.add_argument("--ajimee-v2-dir", type=Path, default=None, help="Optional local official AJIMEE v1/v2 dir (eval only)")
    p.add_argument("--anthy-jsonl", type=Path, default=None, help="Optional local official Anthy jsonl (eval only)")
    p.add_argument("--ro-real-keylog-jsonl", type=Path, default=None, help="Optional real smartphone RO keylog jsonl")
    args = p.parse_args()

    t0_all = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device, use_bf16, use_fp16 = _select_device(args.device)
    if args.no_bf16:
        use_bf16 = False
    print(f"[DEVICE] {device} | bf16={use_bf16} | fp16={use_fp16}", flush=True)

    hf_token = os.environ.get("HF_TOKEN", "").strip() or None
    tmp_staging = Path(tempfile.mkdtemp(prefix="sumire_qwerty_train_data_"))

    try:
        # 1. Load strictly verified corpus split + build Round-12 guards & internal Val
        data = load_corpus_split(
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
            f"[DATA] Loaded EN={len(data.en_rows):,}, RO={len(data.ro_rows):,} (ro_repeat={args.ro_repeat}), "
            f"ValEN={len(data.val_en_rows):,}, ValRO={len(data.val_ro_rows):,}, "
            f"GoldEN={len(data.gold_en)}, GoldRO={len(data.gold_ro)}, "
            f"ambig_set={len(data.ambig_ctx_free_typos):,}",
            flush=True,
        )

        val_en_cases, val_ro_cases = build_deterministic_val_cases(data, val_seed=202604)
        print(
            f"[VAL] Materialized internal deterministic Val: EN={len(val_en_cases):,}, RO={len(val_ro_cases):,}",
            flush=True,
        )

        train_ds = DynamicQwertyTrainDataset(data, ro_repeat=args.ro_repeat, seed=args.seed)
        est_lens = train_ds.estimated_lengths()
        sampler = LengthBucketBatchSampler(est_lens, batch_size=args.batch_size, seed=args.seed)

        # 2. Build KTV4-compatible model
        model = QwertyTypoV4Model(
            d_model=args.d_model,
            n_heads=args.n_heads,
            num_layers=args.num_layers,
            d_ff=args.d_ff,
            dropout=args.dropout,
        ).to(device)
        config = model.export_config()
        print(
            f"[MODEL] QwertyTypoV4Model params={config['num_params']:,} "
            f"(L={args.num_layers}, d={args.d_model}, H={args.n_heads}, d_ff={args.d_ff})",
            flush=True,
        )

        (args.out_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
        (args.out_dir / "char_vocab.json").write_text(json.dumps(list(CHAR_VOCAB), ensure_ascii=False, indent=2), encoding="utf-8")
        (args.out_dir / "tag_vocab.json").write_text(json.dumps(list(TAG_VOCAB), ensure_ascii=False, indent=2), encoding="utf-8")

        # 3. Balanced edit-tag loss weights (computed in FP32 for stability!)
        keep_id = TAG_TO_ID[KEEP_TAG]
        class_weights = torch.full((len(TAG_VOCAB),), args.edit_loss_weight, dtype=torch.float32, device=device)
        class_weights[keep_id] = 1.0
        for tid, tname in enumerate(TAG_VOCAB):
            if tname == DELETE_TAG or tname == SWAP_NEXT_TAG:
                class_weights[tid] = args.delete_swap_loss_weight
            elif tname.startswith("$APPEND_"):
                class_weights[tid] = args.append_loss_weight
        criterion = nn.CrossEntropyLoss(
            weight=class_weights,
            ignore_index=-100,
            label_smoothing=args.label_smoothing,
        )

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        steps_per_ep = min(len(sampler), args.max_steps_per_epoch) if args.max_steps_per_epoch > 0 else len(sampler)
        total_steps = max(1, args.epochs * steps_per_ep)
        warmup_steps = max(1, int(total_steps * 0.05))

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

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
        best_val_score = -1.0
        if args.resume and ckpt_last.is_file():
            ckpt = torch.load(ckpt_last, map_location=device, weights_only=False)
            ckpt_cfg = ckpt.get("config", {})
            for k in ("vocab_size", "num_tags", "d_model", "n_heads", "num_layers", "d_ff", "max_len"):
                if int(ckpt_cfg.get(k, -1)) != int(config[k]):
                    raise RuntimeError(
                        f"Checkpoint config mismatch on {k}: ckpt={ckpt_cfg.get(k)} vs current={config[k]}. "
                        "Use a new RUN_ID or disable --resume."
                    )
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            start_epoch = int(ckpt["epoch"]) + 1
            best_val_score = float(ckpt.get("best_val_score", -1.0))
            print(f"[RESUME] Resuming from epoch {start_epoch} (best_val_score={best_val_score:.4f})", flush=True)

        grad_flow_info: Optional[dict[str, Any]] = None
        epoch_history: list[dict[str, Any]] = []
        val_en_mon = val_en_cases[: min(2_000, len(val_en_cases))]
        val_ro_mon = val_ro_cases[: min(2_000, len(val_ro_cases))]

        # 4. Training loop
        for epoch in range(start_epoch, args.epochs):
            t_ep = time.time()
            train_ds.set_epoch(epoch)
            sampler.set_epoch(epoch)
            eff_workers = args.num_workers if device.type == "cuda" else 0
            loader = DataLoader(
                train_ds,
                batch_sampler=sampler,
                num_workers=eff_workers,
                pin_memory=(device.type == "cuda"),
                collate_fn=collate_qwerty_batch,
                persistent_workers=False,
            )

            model.train()
            total_loss = 0.0
            steps = 0
            for input_ids, attention_mask, labels in loader:
                input_ids = input_ids.to(device, non_blocking=True)
                attention_mask = attention_mask.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                if use_bf16 and device.type in ("cuda", "mps"):
                    with torch.amp.autocast(device.type, dtype=torch.bfloat16):
                        logits = model(input_ids, attention_mask)
                    loss = criterion(logits.float().reshape(-1, len(TAG_VOCAB)), labels.reshape(-1))
                    loss.backward()
                    if args.verify_grad_flow and grad_flow_info is None:
                        grad_flow_info = _verify_all_trainable_grads(model)
                        print(f"[GRAD-CHECK] PASS (bf16 on {device.type}): {grad_flow_info}", flush=True)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                elif use_fp16 and device.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        logits = model(input_ids, attention_mask)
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
                    logits = model(input_ids, attention_mask)
                    loss = criterion(logits.float().reshape(-1, len(TAG_VOCAB)), labels.reshape(-1))
                    loss.backward()
                    if args.verify_grad_flow and grad_flow_info is None:
                        grad_flow_info = _verify_all_trainable_grads(model)
                        print(f"[GRAD-CHECK] PASS (fp32 on {device.type}): {grad_flow_info}", flush=True)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

                scheduler.step()
                total_loss += float(loss.item())
                steps += 1
                if args.max_steps_per_epoch > 0 and steps >= args.max_steps_per_epoch:
                    break

            del loader
            avg_loss = total_loss / max(1, steps)

            # Monitor strictly on internal Val ONLY (NEVER peek at Gold 600 or official benchmarks!)
            m_en = evaluate_cases_pytorch(
                model, val_en_mon, mode="en", device=device, tau=0.80, batch_size=args.batch_size, use_bf16=use_bf16, compute_top3=False
            )
            m_ro = evaluate_cases_pytorch(
                model, val_ro_mon, mode="ro", device=device, tau=0.80, batch_size=args.batch_size, use_bf16=use_bf16, compute_top3=False
            )
            ro_k = m_ro["kana_metrics"]
            val_score = (
                0.35 * m_en["f05"]
                + 0.15 * m_en["clean_acc"]
                + 0.35 * ro_k["kana_f05"]
                + 0.15 * ro_k["kana_clean_acc"]
            )
            dt = time.time() - t_ep
            ep_rec = {
                "epoch": epoch + 1,
                "steps": steps,
                "elapsed_sec": round(dt, 1),
                "train_loss": round(avg_loss, 4),
                "val_en_f05": m_en["f05"],
                "val_en_clean": m_en["clean_acc"],
                "val_ro_kana_f05": ro_k["kana_f05"],
                "val_ro_kana_clean": ro_k["kana_clean_acc"],
                "val_score": round(val_score, 4),
            }
            epoch_history.append(ep_rec)
            print(
                f"Epoch {epoch+1:02d}/{args.epochs} ({dt:.1f}s, {steps} steps) | loss={avg_loss:.4f} | "
                f"ValEN F0.5={m_en['f05']*100:.2f}% Clean={m_en['clean_acc']*100:.2f}% | "
                f"ValRO(kana) F0.5={ro_k['kana_f05']*100:.2f}% Clean={ro_k['kana_clean_acc']*100:.2f}% | "
                f"score={val_score:.4f}",
                flush=True,
            )

            if val_score > best_val_score or not ckpt_best.is_file():
                best_val_score = val_score
                torch.save(
                    {
                        "model": model.state_dict(),
                        "config": config,
                        "epoch": epoch,
                        "best_val_score": best_val_score,
                        "git_sha": _git_sha(),
                    },
                    ckpt_best,
                )
                print(f"  -> Saved best checkpoint (val_score={best_val_score:.4f})", flush=True)

            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "config": config,
                    "epoch": epoch,
                    "best_val_score": best_val_score,
                    "git_sha": _git_sha(),
                },
                ckpt_last,
            )
            _backup_checkpoint_to_drive(args.out_dir, args.drive_backup_dir)
            _clear_device_cache(device)

        # 5. Load best checkpoint, calibrate `tau_en` and `tau_ro` STRICTLY on internal Val ONLY
        best_ckpt = torch.load(ckpt_best, map_location=device, weights_only=False)
        model.load_state_dict(best_ckpt["model"])
        model.eval()

        tau_en, val_en_sweep = sweep_tau_on_val(
            model, val_en_cases, mode="en", device=device, batch_size=args.batch_size, use_bf16=use_bf16
        )
        tau_ro, val_ro_sweep = sweep_tau_on_val(
            model, val_ro_cases, mode="ro", device=device, batch_size=args.batch_size, use_bf16=use_bf16
        )
        print(f"[CALIBRATION] Val-only optimal thresholds: tau_en={tau_en:.2f}, tau_ro={tau_ro:.2f}", flush=True)

        # 6. Full Held-Out Evaluation Suite (zero tuning on held-out sets!)
        val_en_full = evaluate_cases_pytorch(model, val_en_cases, mode="en", device=device, tau=tau_en, batch_size=args.batch_size, use_bf16=use_bf16)
        val_ro_full = evaluate_cases_pytorch(model, val_ro_cases, mode="ro", device=device, tau=tau_ro, batch_size=args.batch_size, use_bf16=use_bf16)
        gold_en_res = evaluate_cases_pytorch(model, data.gold_en, mode="en", device=device, tau=tau_en, batch_size=args.batch_size, use_bf16=use_bf16)
        gold_ro_res = evaluate_cases_pytorch(model, data.gold_ro, mode="ro", device=device, tau=tau_ro, batch_size=args.batch_size, use_bf16=use_bf16)

        clean_en_suite, clean_ro_suite = build_clean_safety_suite(data.clean_en_vocab, data.val_en_rows, data.val_ro_rows)
        safety_en_res = evaluate_cases_pytorch(model, clean_en_suite, mode="en", device=device, tau=tau_en, batch_size=args.batch_size, use_bf16=use_bf16, compute_top3=False)
        safety_ro_res = evaluate_cases_pytorch(model, clean_ro_suite, mode="ro", device=device, tau=tau_ro, batch_size=args.batch_size, use_bf16=use_bf16, compute_top3=False)

        jfleg_res: dict[str, Any] = {}
        if not args.skip_jfleg:
            try:
                jfleg_cases = fetch_jfleg_test_cases(data.clean_en_vocab)
                jfleg_res = evaluate_cases_pytorch(model, jfleg_cases, mode="en", device=device, tau=tau_en, batch_size=args.batch_size, use_bf16=use_bf16)
                print(
                    f"[JFLEG REAL EN] n={jfleg_res['n']} (typos={jfleg_res['noisy_total']}, clean={jfleg_res['clean_total']}) | "
                    f"F0.5={jfleg_res['f05']*100:.2f}% P={jfleg_res['precision']*100:.2f}% R={jfleg_res['recall']*100:.2f}% "
                    f"Top3={jfleg_res.get('top3_recall', 0)*100:.2f}% Clean={jfleg_res['clean_acc']*100:.2f}%",
                    flush=True,
                )
            except Exception as exc:
                jfleg_res = {"error": str(exc)}
                print(f"[WARN] Skipped JFLEG download: {exc}", flush=True)

        official_ja_res: dict[str, Any] = {}
        if args.ajimee_v2_dir is not None:
            for split_name, split_cases in load_official_ajimee_splits(args.ajimee_v2_dir).items():
                if split_cases:
                    r = evaluate_cases_pytorch(model, split_cases, mode="ro", device=device, tau=tau_ro, batch_size=args.batch_size, use_bf16=use_bf16, compute_top3=False)
                    official_ja_res[split_name] = strip_error_examples(r)
        if args.anthy_jsonl is not None:
            anthy_cases = load_official_anthy_cases(args.anthy_jsonl)
            if anthy_cases:
                r = evaluate_cases_pytorch(model, anthy_cases, mode="ro", device=device, tau=tau_ro, batch_size=args.batch_size, use_bf16=use_bf16, compute_top3=False)
                official_ja_res["anthy"] = strip_error_examples(r)
        if args.ro_real_keylog_jsonl is not None and args.ro_real_keylog_jsonl.is_file():
            keylog_cases = load_custom_eval_jsonl(args.ro_real_keylog_jsonl, mode="ro")
            if keylog_cases:
                r = evaluate_cases_pytorch(model, keylog_cases, mode="ro", device=device, tau=tau_ro, batch_size=args.batch_size, use_bf16=use_bf16)
                official_ja_res["real_mobile_keylog_ro"] = strip_error_examples(r)

        # 7. Export KTV4 INT8 binary & verify numerical parity against PyTorch FP32
        ktv4_path = args.out_dir / "model_qwerty_v4_int8.bin"
        ktv4_info = export_pt_to_ktv4_bin(ckpt_best, ktv4_path)
        parity_samples = [
            ("en", str(c.get("left_ctx") or ""), str(c["src"])) for c in data.gold_en[:24]
        ] + [
            ("ro", "", str(c["src"])) for c in data.gold_ro[:24]
        ]
        parity_info = verify_ktv4_int8_parity(model, ktv4_path, parity_samples)
        # Also evaluate the actual INT8 binary on a 60-sample Gold slice (30 EN + 30 RO)
        int8_runner = KTV4Int8NumpyRunner(ktv4_path)
        int8_gold_en_30 = strip_error_examples(evaluate_cases_ktv4_int8(int8_runner, data.gold_en[:30], mode="en", tau=tau_en))
        int8_gold_ro_30 = strip_error_examples(evaluate_cases_ktv4_int8(int8_runner, data.gold_ro[:30], mode="ro", tau=tau_ro))
        del int8_runner
        _clear_device_cache(device)

        report: dict[str, Any] = {
            "git_sha": _git_sha(),
            "corpus_repo": args.hf_dataset_repo,
            "corpus_prefix": args.corpus_prefix,
            "corpus_git_sha": data.manifest.get("git_sha", ""),
            "best_epoch": int(best_ckpt["epoch"]) + 1,
            "best_val_score": round(float(best_ckpt.get("best_val_score", 0.0)), 4),
            "tau_en": tau_en,
            "tau_ro": tau_ro,
            "elapsed_sec": round(time.time() - t0_all, 1),
            "grad_flow_check": grad_flow_info,
            "epoch_history": epoch_history,
            "val_en_sweep": val_en_sweep,
            "val_ro_sweep": val_ro_sweep,
            "val_en_full": strip_error_examples(val_en_full),
            "val_ro_full": strip_error_examples(val_ro_full),
            "gold_en_300": strip_error_examples(gold_en_res),
            "gold_ro_300": strip_error_examples(gold_ro_res),
            "safety_clean_en": strip_error_examples(safety_en_res),
            "safety_clean_ro": strip_error_examples(safety_ro_res),
            "jfleg_real_en": strip_error_examples(jfleg_res) if isinstance(jfleg_res, dict) else {},
            "official_ja_benchmarks": official_ja_res,
            "ktv4_export": ktv4_info,
            "ktv4_int8_parity": parity_info,
            "ktv4_int8_gold_en_30": int8_gold_en_30,
            "ktv4_int8_gold_ro_30": int8_gold_ro_30,
        }

        error_analysis = {
            "gold_en_top_fp": gold_en_res.get("top_fp_examples", []),
            "gold_en_top_fn": gold_en_res.get("top_fn_examples", []),
            "gold_ro_top_fp": gold_ro_res.get("top_fp_examples", []),
            "gold_ro_top_fn": gold_ro_res.get("top_fn_examples", []),
            "jfleg_top_fp": jfleg_res.get("top_fp_examples", []) if isinstance(jfleg_res, dict) else [],
            "jfleg_top_fn": jfleg_res.get("top_fn_examples", []) if isinstance(jfleg_res, dict) else [],
            "safety_en_top_fp": safety_en_res.get("top_fp_examples", []),
            "safety_ro_top_fp": safety_ro_res.get("top_fp_examples", []),
        }

        (args.out_dir / "eval_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        (args.out_dir / "error_analysis_fp_fn.json").write_text(
            json.dumps(error_analysis, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        _write_model_card(args.out_dir, config, report)
        _backup_checkpoint_to_drive(args.out_dir, args.drive_backup_dir)

        print("\n=== FINAL PILOT/PRODUCTION EVALUATION SUMMARY ===", flush=True)
        print(
            f"GOLD EN 300 (tau={tau_en:.2f}): F0.5={gold_en_res['f05']*100:.2f}% "
            f"P={gold_en_res['precision']*100:.2f}% R={gold_en_res['recall']*100:.2f}% "
            f"Top3={gold_en_res.get('top3_recall', 0)*100:.2f}% Clean={gold_en_res['clean_acc']*100:.2f}% "
            f"FPR={gold_en_res['fpr']*100:.2f}%",
            flush=True,
        )
        ro_km = gold_ro_res["kana_metrics"]
        print(
            f"GOLD RO 300 (tau={tau_ro:.2f}): Romaji F0.5={gold_ro_res['f05']*100:.2f}% Top3={gold_ro_res.get('top3_recall', 0)*100:.2f}% | "
            f"Kana F0.5={ro_km['kana_f05']*100:.2f}% P={ro_km['kana_precision']*100:.2f}% R={ro_km['kana_recall']*100:.2f}% "
            f"KanaClean={ro_km['kana_clean_acc']*100:.2f}% KanaFPR={ro_km['kana_fpr']*100:.2f}%",
            flush=True,
        )
        print(
            f"SAFETY CLEAN: EN Clean={safety_en_res['clean_acc']*100:.2f}% (n={safety_en_res['n']}) | "
            f"RO KanaClean={safety_ro_res['kana_metrics']['kana_clean_acc']*100:.2f}% (n={safety_ro_res['n']})",
            flush=True,
        )
        print(
            f"KTV4 INT8 ({ktv4_info['ktv4_bin_mb']} MB): tag_parity={parity_info['int8_top1_tag_parity']*100:.2f}% "
            f"str_parity={parity_info['int8_decoded_str_parity']*100:.2f}%",
            flush=True,
        )

        if args.hf_model_repo:
            _upload_model_artifacts_to_hf(args.out_dir, args.hf_model_repo, args.hf_model_prefix, hf_token)

    finally:
        shutil.rmtree(tmp_staging, ignore_errors=True)
        _clear_device_cache(device)


if __name__ == "__main__":
    main()
