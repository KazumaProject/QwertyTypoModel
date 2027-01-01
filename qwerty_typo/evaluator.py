"""Strict Zero-Leak Multi-Pillar Evaluation Engine for Sumire QWERTY Typo Model.

Design guarantees (enforcing zero eval leak & no synthetic-only inflation):
  1. Model selection & `tau` calibration run STRICTLY on internal `val_en` / `val_ro` ONLY.
  2. Held-out Gold 600 (`gold_en_300`, `gold_ro_300`), external real human typo benchmarks
     (JFLEG test), Clean/Prefix preservation suites, and official Japanese benchmarks
     (AJIMEE v1 / AJIMEE v2 overall/dev/test / Anthy) are evaluated strictly zero-shot
     at the `val`-selected thresholds (`tau_en`, `tau_ro`).
  3. Reports both exact-string metrics AND (for Romaji) kana-equivalence metrics
     (`kana_em`, `kana_clean_acc`, `kana_fpr`), plus Top-3 branch recall and Top-30 FP/FN
     error diagnostics.
"""

from __future__ import annotations

import difflib
import json
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pyarrow.parquet as pq
import torch

from .model import (
    KTV4Int8NumpyRunner,
    QwertyTypoV4Model,
    _build_spatial_batch_tensors,
    decode_qwerty_from_logits,
    predict_qwerty_batch,
    predict_qwerty_topk_batch,
    resolve_decoder_params,
    safe_encode_input,
)
from .noise import (
    _inject_single_insertion,
    _inject_single_omission,
    _inject_single_substitution,
    _inject_single_transposition,
    simulate_qwerty_spatial_features,
)
from .romaji import kana_to_romaji, romaji_to_kana
from .runtime_decoder import decode_en_production, decode_ro_production
from .vocab import (
    CHAR_TO_ID,
    KEEP_TAG,
    MAX_RO_INPUT_LEN,
    PAD_TOKEN,
    VALID_TASKS,
    decompose_to_passes,
    is_valid_en_word,
    normalize_en_left_context,
)

_RE_EN_TOK = re.compile(r"[A-Za-z]+(?:['-][A-Za-z]+)*")
_RE_HIRAGANA_RUN = re.compile(r"[ぁ-ゖー]+")


def katakana_to_hiragana(text: str) -> str:
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if 0x30A1 <= code <= 0x30F6:
            out.append(chr(code - 0x60))
        else:
            out.append(ch)
    return "".join(out)


def compute_typo_metrics(
    cases: Sequence[dict[str, Any]],
    preds: Sequence[str],
    *,
    topk_preds: Optional[Sequence[Sequence[str]]] = None,
    is_romaji: bool = False,
    max_error_examples: int = 30,
) -> dict[str, Any]:
    """Compute F0.5, Precision, Recall, EM, Clean Preservation, FPR, Top-K Rescue, and FP/FN samples."""
    tp = fp = fn = em = 0
    clean_total = clean_ok = 0
    noisy_total = noisy_top1_ok = noisy_topk_ok = 0

    kana_em = 0
    kana_clean_ok = 0
    kana_tp = kana_fp = kana_fn = 0

    cat_total: Counter[str] = Counter()
    cat_ok: Counter[str] = Counter()
    cat_topk_ok: Counter[str] = Counter()

    fp_examples: list[dict[str, Any]] = []
    fn_examples: list[dict[str, Any]] = []

    for idx, (rec, pred) in enumerate(zip(cases, preds)):
        src = str(rec["src"])
        tgt = str(rec["tgt"])
        ctx = str(rec.get("left_ctx") or "")
        cat = str(rec.get("category") or "unknown")
        cat_total[cat] += 1

        if pred == tgt:
            em += 1
            cat_ok[cat] += 1

        is_clean = src == tgt
        if is_clean:
            clean_total += 1
            if pred == src:
                clean_ok += 1
            else:
                fp += 1
                if len(fp_examples) < max_error_examples:
                    fp_examples.append(
                        {"type": "clean_overcorrection", "category": cat, "left_ctx": ctx, "src": src, "pred": pred, "tgt": tgt}
                    )
        else:
            noisy_total += 1
            if pred == tgt:
                tp += 1
                noisy_top1_ok += 1
            elif pred == src:
                fn += 1
                if len(fn_examples) < max_error_examples:
                    fn_examples.append(
                        {"type": "missed_typo", "category": cat, "left_ctx": ctx, "src": src, "pred": pred, "tgt": tgt}
                    )
            else:
                fp += 1
                fn += 1
                if len(fp_examples) < max_error_examples:
                    fp_examples.append(
                        {"type": "wrong_correction", "category": cat, "left_ctx": ctx, "src": src, "pred": pred, "tgt": tgt}
                    )

            if topk_preds is not None:
                cands = topk_preds[idx]
                hit = (tgt in cands)
                if is_romaji and not hit:
                    tgt_k = romaji_to_kana(tgt)
                    hit = any(romaji_to_kana(c) == tgt_k for c in cands)
                if hit:
                    noisy_topk_ok += 1
                    cat_topk_ok[cat] += 1

        if is_romaji:
            src_k = romaji_to_kana(src)
            tgt_k = romaji_to_kana(tgt)
            pred_k = romaji_to_kana(pred)
            if pred_k == tgt_k:
                kana_em += 1
            if src_k == tgt_k:
                if pred_k == src_k:
                    kana_clean_ok += 1
                else:
                    kana_fp += 1
            else:
                if pred_k == tgt_k:
                    kana_tp += 1
                elif pred_k == src_k:
                    kana_fn += 1
                else:
                    kana_fp += 1
                    kana_fn += 1

    prec = tp / max(1, tp + fp)
    rec_s = tp / max(1, tp + fn)
    f05 = (1.25 * prec * rec_s) / max(1e-9, 0.25 * prec + rec_s)
    clean_acc = clean_ok / max(1, clean_total) if clean_total else 1.0
    fpr = (1.0 - clean_acc) if clean_total else 0.0

    per_cat = {
        k: {
            "ok": cat_ok[k],
            "total": cat_total[k],
            "acc": round(cat_ok[k] / max(1, cat_total[k]), 4),
            **(
                {"topk_ok": cat_topk_ok[k], "topk_acc": round(cat_topk_ok[k] / max(1, cat_total[k]), 4)}
                if topk_preds is not None and cat_topk_ok[k] > 0
                else {}
            ),
        }
        for k in sorted(cat_total.keys())
    }

    res: dict[str, Any] = {
        "n": len(cases),
        "noisy_total": noisy_total,
        "clean_total": clean_total,
        "em": round(em / max(1, len(cases)), 4),
        "precision": round(prec, 4),
        "recall": round(rec_s, 4),
        "f05": round(f05, 4),
        "clean_acc": round(clean_acc, 4),
        "fpr": round(fpr, 4),
        "clean_ok": clean_ok,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "per_category": per_cat,
        "top_fp_examples": fp_examples,
        "top_fn_examples": fn_examples,
    }
    if topk_preds is not None:
        res["top3_recall"] = round(noisy_topk_ok / max(1, noisy_total), 4) if noisy_total else 1.0
        res["top3_hit"] = noisy_topk_ok
    if is_romaji:
        k_prec = kana_tp / max(1, kana_tp + kana_fp)
        k_rec = kana_tp / max(1, kana_tp + kana_fn)
        k_f05 = (1.25 * k_prec * k_rec) / max(1e-9, 0.25 * k_prec + k_rec)
        k_clean = kana_clean_ok / max(1, clean_total) if clean_total else 1.0
        res["kana_metrics"] = {
            "kana_em": round(kana_em / max(1, len(cases)), 4),
            "kana_precision": round(k_prec, 4),
            "kana_recall": round(k_rec, 4),
            "kana_f05": round(k_f05, 4),
            "kana_clean_acc": round(k_clean, 4),
            "kana_fpr": round(1.0 - k_clean, 4) if clean_total else 0.0,
        }
    return res


def strip_error_examples(metrics: dict[str, Any]) -> dict[str, Any]:
    """Return a compact metrics summary without verbose FP/FN example lists."""
    return {k: v for k, v in metrics.items() if k not in ("top_fp_examples", "top_fn_examples")}


def _extract_spatial_inputs(cases: Sequence[dict[str, Any]]) -> Optional[list[Any]]:
    raw = [c.get("spatial_input") for c in cases]
    return raw if any(x is not None for x in raw) else None


def attach_deterministic_qwerty_spatial(
    cases: Sequence[dict[str, Any]],
    *,
    seed: int = 202605,
) -> list[dict[str, Any]]:
    """Attach deterministic realistic 2D QWERTY touch features to EN or RO eval cases."""
    import random

    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    for rec in cases:
        src = str(rec["src"])
        tgt = str(rec["tgt"])
        if src == tgt:
            tags = [KEEP_TAG] * (len(src) + 1)
        else:
            passes = decompose_to_passes(src, tgt, max_passes=2)
            tags = passes[0][2] if passes else [KEEP_TAG] * (len(src) + 1)
        a1, a2, sf = simulate_qwerty_spatial_features(src, tags, rng, spatial_dropout_prob=0.0)
        copied = dict(rec)
        copied["spatial_input"] = (a1, a2, sf)
        out.append(copied)
    return out


attach_deterministic_ro_spatial = attach_deterministic_qwerty_spatial


@torch.no_grad()
def _collect_pass1_edit_logits(
    model: QwertyTypoV4Model,
    cases: Sequence[dict[str, Any]],
    *,
    mode: str,
    device: torch.device,
    batch_size: int = 256,
    use_bf16: bool = False,
    spatial_inputs: Optional[Sequence[Any]] = None,
) -> list[tuple[str, Any]]:
    """Run one batched Pass-1 forward pass to cache `(clipped_src, edit_logits_fp32)` for fast Val sweeps."""
    model.eval()
    pad_id = CHAR_TO_ID[PAD_TOKEN]
    feat_dim = int(getattr(model, "spatial_feat_dim", 0))
    use_ro_v5 = mode == "ro" and feat_dim > 0
    if spatial_inputs is None:
        spatial_inputs = _extract_spatial_inputs(cases)
    cached: list[tuple[str, Any]] = []
    for start in range(0, len(cases), batch_size):
        end = min(len(cases), start + batch_size)
        batch_idxs = list(range(start, end))
        chunk = cases[start:end]
        encoded = [
            safe_encode_input(mode, str(c.get("left_ctx") or ""), str(c["src"]), max_len=model.max_len, use_ro_v5=use_ro_v5)
            for c in chunk
        ]
        max_t = max(len(ids) for ids, _, _ in encoded)
        inp = torch.full((len(chunk), max_t), pad_id, dtype=torch.long)
        mask = torch.zeros((len(chunk), max_t), dtype=torch.long)
        for row_i, (ids, _, _) in enumerate(encoded):
            inp[row_i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            mask[row_i, : len(ids)] = 1
        inp = inp.to(device)
        mask = mask.to(device)
        alt1_t, alt2_t, sf_t = _build_spatial_batch_tensors(encoded, spatial_inputs, batch_idxs, max_t, feat_dim, device)
        if use_bf16 and device.type in ("cuda", "mps"):
            with torch.amp.autocast(device.type, dtype=torch.bfloat16):
                logits = model(inp, mask, alt1_ids=alt1_t, alt2_ids=alt2_t, spatial_feats=sf_t)
        else:
            logits = model(inp, mask, alt1_ids=alt1_t, alt2_ids=alt2_t, spatial_feats=sf_t)
        logits_np = logits.float().cpu().numpy()
        for row_i, rec in enumerate(chunk):
            _, edit_off, clipped_src = encoded[row_i]
            orig_src = str(rec["src"])
            tail = orig_src[len(clipped_src) :]
            el = logits_np[row_i, edit_off : edit_off + len(clipped_src) + 1].copy()
            cached.append((clipped_src, (el, tail)))
    return cached


def sweep_decoder_params_on_val(
    model: QwertyTypoV4Model,
    val_cases: Sequence[dict[str, Any]],
    *,
    mode: str,
    device: torch.device,
    taus: Sequence[float] = (0.65, 0.70, 0.75, 0.78, 0.80, 0.85, 0.90),
    min_clean_acc: Optional[float] = None,
    batch_size: int = 256,
    use_bf16: bool = False,
) -> tuple[dict[str, float], dict[str, dict[str, Any]]]:
    """Jointly calibrate `(tau, max_keep_prob, del_tau, two_axis_max_keep, two_axis_min_top1)`
    STRICTLY on internal `val` cases ONLY (NEVER on Gold or official benchmarks!).

    Runs one fast Pass-1 logit cache across the full grid, then re-evaluates the top 4 distinct
    candidates plus the baseline `tau=0.80` coupled config with full 2-pass decoding.
    """
    is_ro = mode == "ro"
    eff_min_clean = (0.992 if is_ro else 0.994) if min_clean_acc is None else float(min_clean_acc)
    spatial_inputs = _extract_spatial_inputs(val_cases)
    cached = _collect_pass1_edit_logits(
        model, val_cases, mode=mode, device=device, batch_size=batch_size, use_bf16=use_bf16, spatial_inputs=spatial_inputs
    )

    grid: list[dict[str, float]] = []
    for tau in taus:
        coupled_mkp = min(0.32, max(0.16, round(1.0 - tau + 0.02, 2)))
        tight_mkp = min(0.20, max(0.12, round(1.0 - tau - 0.06, 2)))
        del_tau = max(0.82, min(0.86, round(tau + 0.04, 2))) if is_ro else max(0.78, min(0.84, round(tau + 0.02, 2)))
        for mkp in dict.fromkeys((coupled_mkp, tight_mkp)):
            for ta_keep, ta_top1 in ((0.02, 0.30), (0.03, 0.36), (0.04, 0.42)):
                grid.append(
                    resolve_decoder_params(
                        mode=mode,
                        tau=tau,
                        max_keep_prob=mkp,
                        del_tau=del_tau,
                        two_axis_max_keep=ta_keep,
                        two_axis_min_top1=ta_top1,
                    )
                )

    ranked_safe: list[tuple[float, float, dict[str, float]]] = []
    ranked_fallback: list[tuple[float, float, dict[str, float]]] = []
    pass1_tau_curve: dict[str, dict[str, Any]] = {}
    for dp in grid:
        preds = [
            decode_qwerty_from_logits(
                clipped,
                el,
                mode=mode,
                tau=dp["tau"],
                max_keep_prob=dp["max_keep_prob"],
                del_tau=dp["del_tau"],
                two_axis_max_keep=dp["two_axis_max_keep"],
                two_axis_min_top1=dp["two_axis_min_top1"],
            )
            + tail
            for clipped, (el, tail) in cached
        ]
        m = compute_typo_metrics(val_cases, preds, is_romaji=is_ro, max_error_examples=0)
        clean_metric = m["kana_metrics"]["kana_clean_acc"] if is_ro else m["clean_acc"]
        f05_metric = m["kana_metrics"]["kana_f05"] if is_ro else m["f05"]
        if clean_metric >= eff_min_clean:
            ranked_safe.append((f05_metric, clean_metric, dp))
        ranked_fallback.append((0.65 * f05_metric + 0.35 * clean_metric, clean_metric, dp))
        coupled_ref = min(0.32, max(0.16, round(1.0 - dp["tau"] + 0.02, 2)))
        if dp["max_keep_prob"] == coupled_ref and dp["two_axis_max_keep"] == 0.03:
            pass1_tau_curve[f"{dp['tau']:.2f}"] = strip_error_examples(m)

    del cached

    ranked_safe.sort(key=lambda x: (x[0], x[1]), reverse=True)
    ranked_fallback.sort(key=lambda x: (x[0], x[1]), reverse=True)
    pool = ranked_safe if ranked_safe else ranked_fallback

    finalists: list[dict[str, float]] = []
    seen_keys: set[tuple[float, ...]] = set()
    for _s, _c, dp in pool:
        key = (dp["tau"], dp["max_keep_prob"], dp["del_tau"], dp["two_axis_max_keep"], dp["two_axis_min_top1"])
        if key not in seen_keys:
            seen_keys.add(key)
            finalists.append(dp)
        if len(finalists) >= 4:
            break

    baseline_dp = resolve_decoder_params(
        mode=mode,
        tau=0.80,
        max_keep_prob=min(0.32, max(0.16, round(1.0 - 0.80 + 0.02, 2))),
        two_axis_max_keep=0.03,
        two_axis_min_top1=0.36,
    )
    bkey = (baseline_dp["tau"], baseline_dp["max_keep_prob"], baseline_dp["del_tau"], baseline_dp["two_axis_max_keep"], baseline_dp["two_axis_min_top1"])
    if bkey not in seen_keys:
        finalists.append(baseline_dp)

    items = [(str(c.get("left_ctx") or ""), str(c["src"])) for c in val_cases]
    best_dp = baseline_dp
    best_safe_f05 = -1.0
    fallback_dp = baseline_dp
    fallback_score = -1.0
    sweep_summary: dict[str, dict[str, Any]] = {}

    for idx, dp in enumerate(finalists):
        preds = predict_qwerty_batch(
            model,
            items,
            mode=mode,
            device=device,
            tau=dp["tau"],
            max_keep_prob=dp["max_keep_prob"],
            del_tau=dp["del_tau"],
            two_axis_max_keep=dp["two_axis_max_keep"],
            two_axis_min_top1=dp["two_axis_min_top1"],
            max_passes=2,
            batch_size=batch_size,
            use_bf16=use_bf16,
            spatial_inputs=spatial_inputs,
        )
        m = compute_typo_metrics(val_cases, preds, is_romaji=is_ro, max_error_examples=0)
        label = (
            f"2pass_{idx}_tau{dp['tau']:.2f}_mkp{dp['max_keep_prob']:.2f}_del{dp['del_tau']:.2f}"
            f"_ta{dp['two_axis_max_keep']:.2f}_{dp['two_axis_min_top1']:.2f}"
        )
        rec = strip_error_examples(m)
        rec["decoder_params"] = dp
        sweep_summary[label] = rec

        clean_metric = m["kana_metrics"]["kana_clean_acc"] if is_ro else m["clean_acc"]
        f05_metric = m["kana_metrics"]["kana_f05"] if is_ro else m["f05"]
        if clean_metric >= eff_min_clean and f05_metric > best_safe_f05:
            best_safe_f05 = f05_metric
            best_dp = dp
        combined = 0.65 * f05_metric + 0.35 * clean_metric
        if combined > fallback_score:
            fallback_score = combined
            fallback_dp = dp

    if best_safe_f05 < 0.0:
        best_dp = fallback_dp

    for k, v in pass1_tau_curve.items():
        sweep_summary[f"pass1_tau_{k}"] = v
    return best_dp, sweep_summary


def sweep_tau_on_val(
    model: QwertyTypoV4Model,
    val_cases: Sequence[dict[str, Any]],
    *,
    mode: str,
    device: torch.device,
    taus: Sequence[float] = (0.65, 0.70, 0.75, 0.78, 0.80, 0.85, 0.90),
    min_clean_acc: Optional[float] = None,
    batch_size: int = 256,
    use_bf16: bool = False,
) -> tuple[float, dict[str, dict[str, Any]]]:
    """Calibrate `tau` (with coupled `max_keep_prob` and safe `del_tau`) STRICTLY on internal `val` cases."""
    items = [(str(c.get("left_ctx") or ""), str(c["src"])) for c in val_cases]
    spatial_inputs = _extract_spatial_inputs(val_cases)
    is_ro = mode == "ro"
    eff_min_clean = (0.992 if is_ro else 0.994) if min_clean_acc is None else float(min_clean_acc)
    sweep: dict[str, dict[str, Any]] = {}

    best_tau = 0.80
    best_safe_f05 = -1.0
    fallback_tau = 0.80
    fallback_score = -1.0

    for tau in taus:
        dp = resolve_decoder_params(mode=mode, tau=tau)
        preds = predict_qwerty_batch(
            model,
            items,
            mode=mode,
            device=device,
            tau=dp["tau"],
            max_keep_prob=dp["max_keep_prob"],
            del_tau=dp["del_tau"],
            two_axis_max_keep=dp["two_axis_max_keep"],
            two_axis_min_top1=dp["two_axis_min_top1"],
            max_passes=2,
            batch_size=batch_size,
            use_bf16=use_bf16,
            spatial_inputs=spatial_inputs,
        )
        m = compute_typo_metrics(val_cases, preds, is_romaji=is_ro, max_error_examples=0)
        sweep[f"{tau:.2f}"] = strip_error_examples(m)
        clean_metric = m["kana_metrics"]["kana_clean_acc"] if is_ro else m["clean_acc"]
        f05_metric = m["kana_metrics"]["kana_f05"] if is_ro else m["f05"]
        if clean_metric >= eff_min_clean and f05_metric > best_safe_f05:
            best_safe_f05 = f05_metric
            best_tau = tau
        combined = 0.65 * f05_metric + 0.35 * clean_metric
        if combined > fallback_score:
            fallback_score = combined
            fallback_tau = tau

    if best_safe_f05 < 0.0:
        best_tau = fallback_tau
    return best_tau, sweep


def evaluate_cases_pytorch(
    model: QwertyTypoV4Model,
    cases: Sequence[dict[str, Any]],
    *,
    mode: str,
    device: torch.device,
    tau: float,
    max_keep_prob: Optional[float] = None,
    del_tau: Optional[float] = None,
    two_axis_max_keep: float = 0.04,
    two_axis_min_top1: float = 0.38,
    batch_size: int = 256,
    use_bf16: bool = False,
    compute_top3: bool = True,
) -> dict[str, Any]:
    items = [(str(c.get("left_ctx") or ""), str(c["src"])) for c in cases]
    spatial_inputs = _extract_spatial_inputs(cases)
    preds = predict_qwerty_batch(
        model,
        items,
        mode=mode,
        device=device,
        tau=tau,
        max_keep_prob=max_keep_prob,
        del_tau=del_tau,
        two_axis_max_keep=two_axis_max_keep,
        two_axis_min_top1=two_axis_min_top1,
        max_passes=2,
        batch_size=batch_size,
        use_bf16=use_bf16,
        spatial_inputs=spatial_inputs,
    )
    topk = (
        predict_qwerty_topk_batch(
            model,
            items,
            mode=mode,
            device=device,
            tau=tau,
            max_keep_prob=max_keep_prob,
            del_tau=del_tau,
            two_axis_max_keep=two_axis_max_keep,
            two_axis_min_top1=two_axis_min_top1,
            max_k=3,
            batch_size=batch_size,
            use_bf16=use_bf16,
            spatial_inputs=spatial_inputs,
        )
        if compute_top3
        else None
    )
    return compute_typo_metrics(cases, preds, topk_preds=topk, is_romaji=(mode == "ro"))


def evaluate_cases_ktv4_int8(
    runner: KTV4Int8NumpyRunner,
    cases: Sequence[dict[str, Any]],
    *,
    mode: str,
    tau: float,
    max_keep_prob: Optional[float] = None,
    del_tau: Optional[float] = None,
    two_axis_max_keep: float = 0.04,
    two_axis_min_top1: float = 0.38,
    max_passes: int = 2,
) -> dict[str, Any]:
    """Evaluate exported `KTV4`/`KTV5` INT8 binary directly using the NumPy NEON-reference runner."""
    feat_dim = int(getattr(runner, "spatial_feat_dim", 0))
    use_ro_v5 = mode == "ro" and feat_dim > 0
    preds: list[str] = []
    for rec in cases:
        ctx = str(rec.get("left_ctx") or "")
        cur = str(rec["src"])
        sp_entry = rec.get("spatial_input")
        for pass_idx in range(max_passes):
            ids, edit_off, clipped = safe_encode_input(mode, ctx, cur, max_len=runner.max_len, use_ro_v5=use_ro_v5)
            if feat_dim > 0 and pass_idx == 0 and sp_entry is not None:
                a1_raw, a2_raw, f_raw = sp_entry
                seq_len = len(ids)
                act_start = edit_off + 1
                use_len = min(len(clipped), len(a1_raw), len(a2_raw), len(f_raw))
                a1_full = [0] * seq_len
                a2_full = [0] * seq_len
                sf_full = np.zeros((seq_len, feat_dim), dtype=np.float32)
                for k in range(use_len):
                    a1_full[act_start + k] = int(a1_raw[k])
                    a2_full[act_start + k] = int(a2_raw[k])
                    sf_full[act_start + k] = f_raw[k]
                logits = runner.infer(ids, alt1_ids=a1_full, alt2_ids=a2_full, spatial_feats=sf_full)
            else:
                logits = runner.infer(ids)
            edit_logits = logits[edit_off : edit_off + len(clipped) + 1]
            nxt = decode_qwerty_from_logits(
                clipped,
                edit_logits,
                mode=mode,
                tau=tau,
                max_keep_prob=max_keep_prob,
                del_tau=del_tau,
                two_axis_max_keep=two_axis_max_keep,
                two_axis_min_top1=two_axis_min_top1,
            )
            if nxt == clipped:
                break
            cur = nxt + cur[len(clipped) :]
        preds.append(cur)
    return compute_typo_metrics(cases, preds, is_romaji=(mode == "ro"))


@torch.no_grad()
def evaluate_cases_production_pytorch(
    model: QwertyTypoV4Model,
    cases: Sequence[dict[str, Any]],
    *,
    mode: str,
    device: torch.device,
    decoder_params: Optional[dict[str, float]] = None,
    clean_en_vocab: Optional[frozenset[str]] = None,
    en_prefix_set: Optional[frozenset[str]] = None,
    max_passes: int = 2,
    max_k: int = 3,
    batch_size: int = 256,
    use_bf16: bool = False,
) -> dict[str, Any]:
    """Evaluate using the exact Production Runtime Decoder (EN Lexicon-Gated / RO 2-Tier + Top-K Candidates)."""
    if mode == "en" and clean_en_vocab is None:
        raise ValueError("clean_en_vocab is required for EN production decoder evaluation")
    model.eval()
    pad_id = CHAR_TO_ID[PAD_TOKEN]
    feat_dim = int(getattr(model, "spatial_feat_dim", 0))
    use_ro_v5 = mode == "ro" and feat_dim > 0
    spatial_inputs = _extract_spatial_inputs(cases)
    n = len(cases)
    auto_preds = [str(c["src"]) for c in cases]
    ctxs = [str(c.get("left_ctx") or "") for c in cases]
    cand_lists: list[list[str]] = [[] for _ in range(n)]
    tier_counts: Counter[str] = Counter()

    active_indices = list(range(n))
    for pass_idx in range(max_passes):
        if not active_indices:
            break
        next_active: list[int] = []
        for start in range(0, len(active_indices), batch_size):
            batch_idxs = active_indices[start : start + batch_size]
            encoded = [
                safe_encode_input(mode, ctxs[i], auto_preds[i], max_len=model.max_len, use_ro_v5=use_ro_v5)
                for i in batch_idxs
            ]
            max_t = max(len(ids) for ids, _, _ in encoded)
            inp = torch.full((len(batch_idxs), max_t), pad_id, dtype=torch.long)
            mask = torch.zeros((len(batch_idxs), max_t), dtype=torch.long)
            for row_i, (ids, _, _) in enumerate(encoded):
                inp[row_i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
                mask[row_i, : len(ids)] = 1
            inp = inp.to(device)
            mask = mask.to(device)
            eff_sp_list = spatial_inputs if (pass_idx == 0) else None
            alt1_t, alt2_t, sf_t = _build_spatial_batch_tensors(encoded, eff_sp_list, batch_idxs, max_t, feat_dim, device)
            if use_bf16 and device.type in ("cuda", "mps"):
                with torch.amp.autocast(device.type, dtype=torch.bfloat16):
                    logits = model(inp, mask, alt1_ids=alt1_t, alt2_ids=alt2_t, spatial_feats=sf_t)
            else:
                logits = model(inp, mask, alt1_ids=alt1_t, alt2_ids=alt2_t, spatial_feats=sf_t)
            logits_np = logits.float().cpu().numpy()

            for row_i, orig_idx in enumerate(batch_idxs):
                _, edit_off, clipped = encoded[row_i]
                tail = auto_preds[orig_idx][len(clipped) :]
                edit_logits = logits_np[row_i, edit_off : edit_off + len(clipped) + 1]
                if mode == "en":
                    assert clean_en_vocab is not None
                    res = decode_en_production(
                        clipped,
                        edit_logits,
                        clean_en_vocab=clean_en_vocab,
                        en_prefix_set=en_prefix_set,
                        decoder_params=decoder_params,
                        max_k=max_k,
                    )
                else:
                    res = decode_ro_production(
                        clipped,
                        edit_logits,
                        decoder_params=decoder_params,
                        max_k=max_k,
                    )
                if pass_idx == 0:
                    tier_counts[res.tier] += 1
                    cand_lists[orig_idx] = [c + tail for c in res.candidates]
                elif res.changed:
                    # Merge 2nd-pass refined primary into candidates list
                    refined = res.auto_correct + tail
                    cur_cands = cand_lists[orig_idx]
                    if refined not in cur_cands:
                        cur_cands.insert(0, refined)
                        del cur_cands[max_k:]
                if res.changed:
                    auto_preds[orig_idx] = res.auto_correct + tail
                    next_active.append(orig_idx)
        active_indices = next_active

    metrics = compute_typo_metrics(cases, auto_preds, topk_preds=cand_lists, is_romaji=(mode == "ro"))
    metrics["tier_counts"] = dict(tier_counts)
    return metrics


def fetch_jwtdv2_ro_test_cases(
    *,
    max_noisy: int = 800,
    max_clean: int = 500,
) -> list[dict[str, Any]]:
    """Extract genuine in-word real-human pure-kana typo cases + clean controls from `hpprc/JWTDv2` test.

    Strictly filters out pure boundary prefix/suffix edits (`korerano -> hakorerano`, missing particles)
    so only genuine internal typing slips (sub / ins / del / swap) are evaluated across Hepburn/Kunrei/Mixed.
    EVAL-ONLY (CC-BY-SA 3.0; never used in training!).
    """
    from huggingface_hub import hf_hub_download

    re_kana_only = re.compile(r"^[ぁ-ゖァ-ヶー]+$")
    re_kana_runs = re.compile(r"[ぁ-ゖァ-ヶー]{4,28}")
    allowed_cats = {"substitution", "insertion_a", "deletion", "transposition"}

    with tempfile.TemporaryDirectory(prefix="sumire_jwtdv2_") as td:
        p = hf_hub_download("hpprc/JWTDv2", repo_type="dataset", filename="data/test-00000-of-00001.parquet", local_dir=td)
        tbl = pq.read_table(p, columns=["pre_text", "post_text", "diffs"])
        rows = tbl.to_pylist()

    noisy: list[dict[str, Any]] = []
    clean: list[dict[str, Any]] = []
    seen_noisy: set[str] = set()
    seen_clean: set[str] = set()
    profiles = ("hepburn", "kunrei", "mixed")

    for row_idx, r in enumerate(rows):
        pre = str(r.get("pre_text") or "")
        post = str(r.get("post_text") or "")
        diffs = r.get("diffs") or []
        if len(diffs) == 1 and len(noisy) < max_noisy:
            d = diffs[0]
            cat = str(d.get("category") or "")
            if cat in allowed_cats:
                lcp = 0
                lim = min(len(pre), len(post))
                while lcp < lim and pre[lcp] == post[lcp]:
                    lcp += 1
                lcs = 0
                while lcs < lim - lcp and pre[len(pre) - 1 - lcs] == post[len(post) - 1 - lcs]:
                    lcs += 1
                s = lcp
                while s > 0 and re_kana_only.match(pre[s - 1]):
                    s -= 1
                e_pre = len(pre) - lcs
                e_post = len(post) - lcs
                while e_pre < len(pre) and e_post < len(post) and pre[e_pre] == post[e_post] and re_kana_only.match(pre[e_pre]):
                    e_pre += 1
                    e_post += 1
                w_pre = katakana_to_hiragana(pre[s:e_pre])
                w_post = katakana_to_hiragana(post[s:e_post])
                # Keep genuine IN-WORD slips only (exclude pure leading/trailing additions/drops like missing particle!)
                is_boundary_affix = w_post.startswith(w_pre) or w_post.endswith(w_pre) or w_pre.startswith(w_post) or w_pre.endswith(w_post)
                if (
                    4 <= len(w_pre) <= 32
                    and 4 <= len(w_post) <= 32
                    and re_kana_only.match(w_pre)
                    and re_kana_only.match(w_post)
                    and w_pre != w_post
                    and not is_boundary_affix
                ):
                    prof = profiles[row_idx % len(profiles)]
                    rp = kana_to_romaji(w_pre, profile=prof)
                    rq = kana_to_romaji(w_post, profile=prof)
                    if (
                        rp and rq and rp != rq
                        and len(rp) <= MAX_RO_INPUT_LEN - 2
                        and len(rq) <= MAX_RO_INPUT_LEN - 2
                        and romaji_to_kana(rp) == w_pre
                        and romaji_to_kana(rq) == w_post
                        and decompose_to_passes(rp, rq, max_passes=2) is not None
                        and rp not in seen_noisy
                    ):
                        seen_noisy.add(rp)
                        noisy.append(
                            {
                                "mode": "ro",
                                "category": f"jwtdv2_{cat}_{prof}",
                                "left_ctx": "",
                                "src": rp,
                                "tgt": rq,
                            }
                        )
        if len(clean) < max_clean:
            for run in re_kana_runs.findall(post):
                hr = katakana_to_hiragana(run)
                if not re_kana_only.match(hr):
                    continue
                prof = profiles[len(clean) % len(profiles)]
                rc = kana_to_romaji(hr, profile=prof)
                if rc and 4 <= len(rc) <= MAX_RO_INPUT_LEN - 2 and romaji_to_kana(rc) == hr and rc not in seen_clean and rc not in seen_noisy:
                    seen_clean.add(rc)
                    clean.append(
                        {
                            "mode": "ro",
                            "category": f"jwtdv2_clean_{prof}",
                            "left_ctx": "",
                            "src": rc,
                            "tgt": rc,
                        }
                    )
                    break

    return noisy + clean


def fetch_clean_v2_ro_phone_test_cases(
    *,
    hf_repo: str = "KazumaNaka/sumire-qwerty-typo-clean-v2",
    token: Optional[str] = None,
    max_samples: int = 500,
    seed: int = 20261230,
) -> list[dict[str, Any]]:
    """Build deterministic empirical-touch-slip RO stress benchmark from strictly held-out
    `clean-v2/data/test_sealed/part-00000.parquet` (Japanese rows, zero training overlap!).
    """
    import random
    from huggingface_hub import hf_hub_download

    re_kana_ok = re.compile(r"^[ぁ-ゖー]{5,32}$")
    with tempfile.TemporaryDirectory(prefix="sumire_c2_ro_") as td:
        p = hf_hub_download(hf_repo, repo_type="dataset", filename="data/test_sealed/part-00000.parquet", local_dir=td, token=token)
        tbl = pq.read_table(p, columns=["text", "lang"])
        rows = tbl.to_pylist()

    rng = random.Random(seed)
    kana_pool: list[str] = []
    seen_k: set[str] = set()
    for r in rows:
        if r.get("lang") != "ja":
            continue
        ts = str(r.get("text") or "").strip()
        if not ts:
            continue
        h = katakana_to_hiragana(ts)
        if re_kana_ok.match(h) and h not in seen_k:
            seen_k.add(h)
            kana_pool.append(h)
        elif ts.isascii() and ts.isalpha() and 6 <= len(ts) <= 50:
            rk = romaji_to_kana(ts.lower())
            if re_kana_ok.match(rk) and rk not in seen_k:
                seen_k.add(rk)
                kana_pool.append(rk)

    rng.shuffle(kana_pool)
    profiles = ("hepburn", "kunrei", "mixed")
    out: list[dict[str, Any]] = []
    n_noisy_tgt = max_samples // 2
    n_clean_tgt = max_samples - n_noisy_tgt
    noisy_n = clean_n = 0
    for idx, kana in enumerate(kana_pool):
        if noisy_n >= n_noisy_tgt and clean_n >= n_clean_tgt:
            break
        prof = profiles[idx % len(profiles)]
        clean_ro = kana_to_romaji(kana, profile=prof)
        if not clean_ro or len(clean_ro) < 6 or len(clean_ro) > MAX_RO_INPUT_LEN - 2 or romaji_to_kana(clean_ro) != kana:
            continue
        if noisy_n < n_noisy_tgt:
            op = noisy_n % 4
            if op == 0:
                cand = _inject_single_substitution(clean_ro, rng)
                cat = "phone_sub_2d"
            elif op == 1:
                cand = _inject_single_transposition(clean_ro, rng)
                cat = "phone_swap"
            elif op == 2:
                cand = _inject_single_omission(clean_ro, rng, is_romaji=True, allow_trailing=False)
                cat = "phone_omit"
            else:
                cand = _inject_single_insertion(clean_ro, rng, is_romaji=True)
                cat = "phone_ins"
            if cand and cand != clean_ro and romaji_to_kana(cand) != kana and decompose_to_passes(cand, clean_ro, max_passes=2) is not None:
                out.append({"mode": "ro", "category": cat, "left_ctx": "", "src": cand, "tgt": clean_ro})
                noisy_n += 1
                continue
        if clean_n < n_clean_tgt:
            out.append({"mode": "ro", "category": f"clean_{prof}", "left_ctx": "", "src": clean_ro, "tgt": clean_ro})
            clean_n += 1
    return out


def fetch_jfleg_test_cases(
    clean_en_vocab: frozenset[str],
    *,
    max_clean: int = 1_000,
) -> list[dict[str, Any]]:
    """Download public ungated `jhu-clsp/jfleg` `test` parquet (141 KB) into a temporary dir
    and extract zero-shot real human single-word spelling typos + real clean prose words.
    """
    from huggingface_hub import hf_hub_download

    with tempfile.TemporaryDirectory(prefix="sumire_jfleg_") as td:
        p = hf_hub_download(
            repo_id="jhu-clsp/jfleg",
            repo_type="dataset",
            filename="data/test-00000-of-00001.parquet",
            local_dir=td,
        )
        rows = pq.read_table(p).to_pylist()

    noisy_pairs: list[dict[str, Any]] = []
    clean_pairs: list[dict[str, Any]] = []
    seen_noisy: set[tuple[str, str]] = set()
    seen_clean: set[tuple[str, str]] = set()

    for r in rows:
        src_toks = [m.group(0).lower() for m in _RE_EN_TOK.finditer(r["sentence"])]
        corrs = r["corrections"]
        for corr in corrs:
            tgt_toks = [m.group(0).lower() for m in _RE_EN_TOK.finditer(corr)]
            sm = difflib.SequenceMatcher(a=src_toks, b=tgt_toks)
            for tag, i1, i2, j1, j2 in sm.get_opcodes():
                if tag == "replace" and (i2 - i1) == (j2 - j1):
                    for off in range(i2 - i1):
                        sw = src_toks[i1 + off]
                        tw = tgt_toks[j1 + off]
                        if sw == tw or sw in clean_en_vocab or tw not in clean_en_vocab:
                            continue
                        # Exclude 2-word run-ons mis-aligned to 1 word (`alot -> lot`)
                        if sw == "a" + tw:
                            continue
                        if not (is_valid_en_word(sw) and is_valid_en_word(tw)):
                            continue
                        if len(sw) < 3 or not decompose_to_passes(sw, tw, max_passes=2):
                            continue
                        ctx = normalize_en_left_context(" ".join(src_toks[: i1 + off]))
                        key = (ctx, sw)
                        if key not in seen_noisy:
                            seen_noisy.add(key)
                            noisy_pairs.append(
                                {
                                    "mode": "en",
                                    "category": "jfleg_real_typo",
                                    "left_ctx": ctx,
                                    "src": sw,
                                    "tgt": tw,
                                }
                            )

        if len(clean_pairs) < max_clean and corrs:
            first_corr = [m.group(0).lower() for m in _RE_EN_TOK.finditer(corrs[0])]
            sm0 = difflib.SequenceMatcher(a=src_toks, b=first_corr)
            for tag, i1, i2, _j1, _j2 in sm0.get_opcodes():
                if tag == "equal":
                    for k in range(i1, i2):
                        w = src_toks[k]
                        if w in clean_en_vocab and len(w) >= 3:
                            ctx = normalize_en_left_context(" ".join(src_toks[:k]))
                            key = (ctx, w)
                            if key not in seen_clean:
                                seen_clean.add(key)
                                clean_pairs.append(
                                    {
                                        "mode": "en",
                                        "category": "jfleg_real_clean",
                                        "left_ctx": ctx,
                                        "src": w,
                                        "tgt": w,
                                    }
                                )
                                if len(clean_pairs) >= max_clean:
                                    break
                if len(clean_pairs) >= max_clean:
                    break

    return noisy_pairs + clean_pairs


def fetch_real_phone_en_test_cases(
    clean_en_vocab: frozenset[str],
    *,
    hf_repo: str = "KazumaNaka/sumire-qwerty-typo-clean-v2",
    token: Optional[str] = None,
    max_clean: int = 1_000,
) -> list[dict[str, Any]]:
    """Download private sealed human QWERTY keystroke test split (`real_keystrokes/test_sealed.parquet`)
    into a temporary directory and extract strictly eval-only single-word typo & clean cases.
    """
    from huggingface_hub import hf_hub_download

    with tempfile.TemporaryDirectory(prefix="sumire_real_en_") as td:
        p = hf_hub_download(
            repo_id=hf_repo,
            repo_type="dataset",
            filename="real_keystrokes/test_sealed.parquet",
            local_dir=td,
            token=token,
        )
        rows = pq.read_table(p).to_pylist()

    noisy_pairs: list[dict[str, Any]] = []
    clean_pairs: list[dict[str, Any]] = []
    seen_noisy: set[tuple[str, str]] = set()
    seen_clean: set[tuple[str, str]] = set()

    for r in rows:
        dev = str(r.get("device") or "phone").lower()
        cat_prefix = "real_phone" if dev == "phone" else f"real_{dev}"
        src_toks = [m.group(0).lower() for m in _RE_EN_TOK.finditer(str(r.get("src") or ""))]
        tgt_toks = [m.group(0).lower() for m in _RE_EN_TOK.finditer(str(r.get("tgt") or ""))]
        sm = difflib.SequenceMatcher(a=src_toks, b=tgt_toks)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "replace" and (i2 - i1) == (j2 - j1):
                for off in range(i2 - i1):
                    sw = src_toks[i1 + off]
                    tw = tgt_toks[j1 + off]
                    if sw == tw or sw in clean_en_vocab or tw not in clean_en_vocab:
                        continue
                    if not (is_valid_en_word(sw) and is_valid_en_word(tw)):
                        continue
                    if len(sw) < 3 or not decompose_to_passes(sw, tw, max_passes=2):
                        continue
                    ctx = normalize_en_left_context(" ".join(src_toks[: i1 + off]))
                    key = (ctx, sw)
                    if key not in seen_noisy:
                        seen_noisy.add(key)
                        noisy_pairs.append(
                            {
                                "mode": "en",
                                "category": f"{cat_prefix}_typo",
                                "left_ctx": ctx,
                                "src": sw,
                                "tgt": tw,
                            }
                        )
            elif tag == "equal" and len(clean_pairs) < max_clean:
                for k in range(i1, i2):
                    w = src_toks[k]
                    if w in clean_en_vocab and len(w) >= 3:
                        ctx = normalize_en_left_context(" ".join(src_toks[:k]))
                        key = (ctx, w)
                        if key not in seen_clean:
                            seen_clean.add(key)
                            clean_pairs.append(
                                {
                                    "mode": "en",
                                    "category": f"{cat_prefix}_clean",
                                    "left_ctx": ctx,
                                    "src": w,
                                    "tgt": w,
                                }
                            )
                            if len(clean_pairs) >= max_clean:
                                break

    return noisy_pairs + clean_pairs


def build_clean_safety_suite(
    clean_en_vocab: frozenset[str],
    val_en_rows: Sequence[dict[str, Any]],
    val_ro_rows: Sequence[dict[str, Any]],
    *,
    task: str = "unified",
    max_words: int = 1_500,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build dedicated Clean / Mid-Typing Prefix / Minimal-Pair over-correction safety tests."""
    if task not in VALID_TASKS:
        raise ValueError(f"Invalid task {task!r}; expected one of {VALID_TASKS}")

    en_cases: list[dict[str, Any]] = []
    if task in ("en", "unified"):
        en_cases = [
            {"mode": "en", "category": "minimal_pair_clean", "left_ctx": "it_is", "src": "quiet", "tgt": "quiet"},
            {"mode": "en", "category": "minimal_pair_clean", "left_ctx": "it_is", "src": "quite", "tgt": "quite"},
            {"mode": "en", "category": "minimal_pair_clean", "left_ctx": "i_like", "src": "cars", "tgt": "cars"},
            {"mode": "en", "category": "minimal_pair_clean", "left_ctx": "i_like", "src": "cats", "tgt": "cats"},
            {"mode": "en", "category": "minimal_pair_clean", "left_ctx": "check_the", "src": "form", "tgt": "form"},
            {"mode": "en", "category": "minimal_pair_clean", "left_ctx": "come", "src": "from", "tgt": "from"},
        ]
        seen_en: set[tuple[str, str]] = {(c["left_ctx"], c["src"]) for c in en_cases}

        for row in val_en_rows[:max_words]:
            ctx = str(row.get("left_ctx") or "")
            w = str(row["word"])
            if w in clean_en_vocab and (ctx, w) not in seen_en:
                seen_en.add((ctx, w))
                en_cases.append({"mode": "en", "category": "clean_word", "left_ctx": ctx, "src": w, "tgt": w})
            if len(w) >= 6:
                pref = w[: max(3, len(w) - 2)]
                if (ctx, pref) not in seen_en:
                    seen_en.add((ctx, pref))
                    en_cases.append({"mode": "en", "category": "clean_prefix", "left_ctx": ctx, "src": pref, "tgt": pref})

    ro_cases: list[dict[str, Any]] = []
    if task in ("ro", "unified"):
        ro_cases = [
            {"mode": "ro", "category": "minimal_pair_clean", "left_ctx": "", "src": "watasihakau", "tgt": "watasihakau"},
            {"mode": "ro", "category": "minimal_pair_clean", "left_ctx": "", "src": "watasihakaku", "tgt": "watasihakaku"},
            {"mode": "ro", "category": "minimal_pair_clean", "left_ctx": "", "src": "honwonomu", "tgt": "honwonomu"},
            {"mode": "ro", "category": "minimal_pair_clean", "left_ctx": "", "src": "honwoyomu", "tgt": "honwoyomu"},
        ]
        seen_ro: set[str] = {c["src"] for c in ro_cases}
        for row in val_ro_rows[: max_words // 2]:
            kana = str(row["kana"])
            for profile in ("hepburn", "kunrei", "mixed"):
                rm = kana_to_romaji(kana, profile=profile)
                if rm and rm not in seen_ro:
                    seen_ro.add(rm)
                    ro_cases.append({"mode": "ro", "category": f"clean_{profile}", "left_ctx": "", "src": rm, "tgt": rm})

    return en_cases, ro_cases


def _kana_chunks_to_clean_romaji_cases(
    readings: Sequence[str],
    *,
    tag_prefix: str,
) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for raw in readings:
        hira = katakana_to_hiragana(raw)
        for run in _RE_HIRAGANA_RUN.findall(hira):
            if len(run) < 2:
                continue
            for profile in ("hepburn", "kunrei", "mixed"):
                rm = kana_to_romaji(run, profile=profile)
                if not rm or len(rm) < 2 or len(rm) > 78:
                    continue
                if romaji_to_kana(rm) != run:
                    continue
                key = (profile, rm)
                if key not in seen:
                    seen.add(key)
                    cases.append(
                        {
                            "mode": "ro",
                            "category": f"{tag_prefix}_{profile}",
                            "left_ctx": "",
                            "src": rm,
                            "tgt": rm,
                            "kana": run,
                        }
                    )
    return cases


def load_official_ajimee_splits(ajimee_v2_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """Load official AJIMEE v1 (`legacy_v1.json`) and AJIMEE v2 (`evaluation_items.json`, `dev.json`, `test.json`)
    as clean 3-style Romaji non-degradation benchmarks (strictly eval-only!).
    """
    ajimee_v2_dir = Path(ajimee_v2_dir)
    splits: dict[str, list[dict[str, Any]]] = {}
    mapping = [
        ("ajimee_v1", "legacy_v1.json"),
        ("ajimee_v2_all", "evaluation_items.json"),
        ("ajimee_v2_dev", "dev.json"),
        ("ajimee_v2_test", "test.json"),
    ]
    for name, fname in mapping:
        fp = ajimee_v2_dir / fname
        if not fp.is_file():
            continue
        items = json.loads(fp.read_text(encoding="utf-8"))
        readings = [str(it.get("input") or it.get("reading") or "") for it in items if isinstance(it, dict)]
        splits[name] = _kana_chunks_to_clean_romaji_cases(readings, tag_prefix=name)
    return splits


def load_official_anthy_cases(anthy_jsonl: Path) -> list[dict[str, Any]]:
    """Load official Anthy corpus readings (`anthy.jsonl`) as clean 3-style Romaji non-degradation cases."""
    anthy_jsonl = Path(anthy_jsonl)
    if not anthy_jsonl.is_file():
        return []
    readings: list[str] = []
    for ln in anthy_jsonl.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        r = str(rec.get("reading") or rec.get("yomi") or rec.get("hiragana") or "")
        if r:
            readings.append(r)
    return _kana_chunks_to_clean_romaji_cases(readings, tag_prefix="anthy")


def load_custom_eval_jsonl(path: Path, mode: str) -> list[dict[str, Any]]:
    """Load user-supplied real typo / smartphone keylog JSONL (`src`, `tgt`, optional `left_ctx`, `category`)."""
    out: list[dict[str, Any]] = []
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        out.append(
            {
                "mode": mode,
                "category": str(rec.get("category") or "real_custom"),
                "left_ctx": str(rec.get("left_ctx") or ""),
                "src": str(rec["src"]),
                "tgt": str(rec["tgt"]),
            }
        )
    return out
