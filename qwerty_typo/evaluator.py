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

import pyarrow.parquet as pq
import torch

from .model import (
    KTV4Int8NumpyRunner,
    QwertyTypoV4Model,
    decode_qwerty_from_logits,
    predict_qwerty_batch,
    predict_qwerty_topk_batch,
    safe_encode_input,
)
from .romaji import kana_to_romaji, romaji_to_kana
from .vocab import (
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


def sweep_tau_on_val(
    model: QwertyTypoV4Model,
    val_cases: Sequence[dict[str, Any]],
    *,
    mode: str,
    device: torch.device,
    taus: Sequence[float] = (0.65, 0.70, 0.75, 0.78, 0.80, 0.85, 0.90),
    min_clean_acc: float = 0.985,
    batch_size: int = 256,
    use_bf16: bool = False,
) -> tuple[float, dict[str, dict[str, Any]]]:
    """Calibrate `tau` STRICTLY on internal `val` cases (NEVER on Gold or official benchmarks!)."""
    items = [(str(c.get("left_ctx") or ""), str(c["src"])) for c in val_cases]
    is_ro = mode == "ro"
    sweep: dict[str, dict[str, Any]] = {}

    best_tau = 0.80
    best_safe_f05 = -1.0
    fallback_tau = 0.80
    fallback_score = -1.0

    for tau in taus:
        preds = predict_qwerty_batch(
            model,
            items,
            mode=mode,
            device=device,
            tau=tau,
            max_passes=2,
            batch_size=batch_size,
            use_bf16=use_bf16,
        )
        m = compute_typo_metrics(val_cases, preds, is_romaji=is_ro, max_error_examples=0)
        sweep[f"{tau:.2f}"] = strip_error_examples(m)
        clean_metric = m["kana_metrics"]["kana_clean_acc"] if is_ro else m["clean_acc"]
        f05_metric = m["kana_metrics"]["kana_f05"] if is_ro else m["f05"]
        if clean_metric >= min_clean_acc and f05_metric > best_safe_f05:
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
    batch_size: int = 256,
    use_bf16: bool = False,
    compute_top3: bool = True,
) -> dict[str, Any]:
    items = [(str(c.get("left_ctx") or ""), str(c["src"])) for c in cases]
    preds = predict_qwerty_batch(
        model,
        items,
        mode=mode,
        device=device,
        tau=tau,
        max_passes=2,
        batch_size=batch_size,
        use_bf16=use_bf16,
    )
    topk = (
        predict_qwerty_topk_batch(
            model,
            items,
            mode=mode,
            device=device,
            tau=tau,
            max_k=3,
            batch_size=batch_size,
            use_bf16=use_bf16,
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
    max_passes: int = 2,
) -> dict[str, Any]:
    """Evaluate exported `KTV4` INT8 binary directly using the NumPy NEON-reference runner."""
    preds: list[str] = []
    for rec in cases:
        ctx = str(rec.get("left_ctx") or "")
        cur = str(rec["src"])
        for _ in range(max_passes):
            ids, edit_off, clipped = safe_encode_input(mode, ctx, cur, max_len=runner.max_len)
            logits = runner.infer(ids)
            edit_logits = logits[edit_off : edit_off + len(clipped) + 1]
            nxt = decode_qwerty_from_logits(clipped, edit_logits, mode=mode, tau=tau)
            if nxt == clipped:
                break
            cur = nxt + cur[len(clipped) :]
        preds.append(cur)
    return compute_typo_metrics(cases, preds, is_romaji=(mode == "ro"))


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
