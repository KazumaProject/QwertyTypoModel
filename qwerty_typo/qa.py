"""Automated 7-Gate Data Quality Assurance (QA) suite for Sumire QWERTY corpus.

Checks:
  Gate 1: Human-inspection sample export (EN clean, RO clean, EN noisy, RO noisy)
  Gate 2: Character-set & Lexicon integrity (0 disallowed chars, 0 OOV EN, 0 deny-list misspellings)
  Gate 3: Vocabulary coverage & Zipf balance (Top-100 share <= 15%, strong Rank 1..30k coverage)
  Gate 4: Dynamic noise & Edit-Tag Round-Trip (100.000% round-trip, 0.000% equiv-romaji collision,
          0.000% context-free high-freq real-word collision)
  Gate 5: Python <-> Kotlin Golden parity check (50 normalization / romaji / tag cases)
  Gate 6: Zero-leak & Zero-duplicate check against Gold 600 + Fixed Val (incl. empty left_ctx!)
  Gate 7: Quantitative conflict & Clean-vs-Noisy ambiguity audit on multi-draw EN/RO trajectories
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .gold_benchmark import build_gold_en_300, build_gold_ro_300
from .leak_guard import EvalLeakGuard
from .noise import generate_en_sample, generate_ro_sample
from .resources import KNOWN_EN_MISSPELLINGS_DENY, load_en_clean_lexicon
from .romaji import kana_to_romaji, romaji_to_kana
from .vocab import (
    CHAR_TO_ID,
    EDIT_TARGET_SET,
    apply_qwerty_tags,
    is_valid_en_word,
    normalize_en_left_context,
)

HIRAGANA_AND_LONG = frozenset(
    [chr(c) for c in range(0x3041, 0x3097)] + ["ー"]
)


def run_qa_audit_on_records(
    en_rows: list[dict[str, Any]],
    ro_rows: list[dict[str, Any]],
    val_en_rows: list[dict[str, Any]] | None = None,
    val_ro_rows: list[dict[str, Any]] | None = None,
    noise_sample_n: int = 20_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run all 7 automated QA gates on in-memory sample/shard records and return structured report."""
    rng = random.Random(seed)
    clean_en_vocab, _, _ = load_en_clean_lexicon()

    report: dict[str, Any] = {
        "counts": {"en_rows": len(en_rows), "ro_rows": len(ro_rows)},
        "gates": {},
        "all_passed": True,
    }

    # --- Gate 2: Character & Lexicon Integrity ---
    en_bad_chars = 0
    en_oov = 0
    en_deny_hits = 0
    en_ctx_bad = 0
    en_word_counts: Counter[str] = Counter()
    en_tier_counts: Counter[int] = Counter()
    for row in en_rows:
        w = row["word"]
        ctx = row.get("left_ctx", "")
        if not is_valid_en_word(w):
            en_bad_chars += 1
        if w not in clean_en_vocab:
            en_oov += 1
        if w in KNOWN_EN_MISSPELLINGS_DENY:
            en_deny_hits += 1
        if ctx and any(ch not in CHAR_TO_ID for ch in ctx):
            en_ctx_bad += 1
        en_word_counts[w] += 1
        en_tier_counts[int(row.get("freq_tier", -1))] += 1

    ro_bad_chars = 0
    ro_roundtrip_fail = 0
    ro_len_buckets: Counter[int] = Counter()
    ro_archaic_hits = Counter()
    archaic_patterns = ("わたくし", "こんにち", "にっぽん")
    for row in ro_rows:
        k = row["kana"]
        if not k or any(ch not in HIRAGANA_AND_LONG for ch in k):
            ro_bad_chars += 1
        else:
            ro = kana_to_romaji(k, profile="hepburn", rng=rng)
            if romaji_to_kana(ro) != k:
                ro_roundtrip_fail += 1
            for pat in archaic_patterns:
                if pat == "こんにち" and "こんにちは" in k:
                    continue
                if pat in k:
                    ro_archaic_hits[pat] += 1
        ro_len_buckets[int(row.get("len_bucket", -1))] += 1

    gate2_pass = (
        en_bad_chars == 0
        and en_oov == 0
        and en_deny_hits == 0
        and en_ctx_bad == 0
        and ro_bad_chars == 0
        and ro_roundtrip_fail == 0
    )
    report["gates"]["gate2_integrity"] = {
        "passed": gate2_pass,
        "en_bad_chars": en_bad_chars,
        "en_oov": en_oov,
        "en_deny_hits": en_deny_hits,
        "en_ctx_bad": en_ctx_bad,
        "ro_bad_chars": ro_bad_chars,
        "ro_kana_romaji_roundtrip_fail": ro_roundtrip_fail,
        "ro_archaic_hits": dict(ro_archaic_hits),
    }

    # --- Gate 3: Vocabulary Coverage & Zipf Balance ---
    top100_total = sum(c for _, c in en_word_counts.most_common(100))
    top100_share = top100_total / max(1, len(en_rows))
    unique_en_words = len(en_word_counts)
    en_ctx_nonempty_ratio = sum(1 for r in en_rows if r.get("left_ctx")) / max(1, len(en_rows))
    gate3_pass = (
        (len(en_rows) == 0 or top100_share <= 0.15)
        and (len(en_rows) < 50_000 or unique_en_words >= 15_000)
    )
    report["gates"]["gate3_distribution"] = {
        "passed": gate3_pass,
        "unique_en_words": unique_en_words,
        "en_top100_share": round(top100_share, 4),
        "en_ctx_nonempty_ratio": round(en_ctx_nonempty_ratio, 4),
        "en_tier_counts": dict(sorted(en_tier_counts.items())),
        "ro_len_buckets": dict(sorted(ro_len_buckets.items())),
    }

    # --- Gate 4: Dynamic Noise & Round-Trip / Collision Audit ---
    high_freq_en = clean_en_vocab
    en_prefix_set = frozenset(
        w[:k] for w, _ in en_word_counts.most_common(30_000) for k in range(3, min(len(w), 8))
    )
    high_freq_kana = frozenset(r["kana"] for r in ro_rows[:20_000] if len(r["kana"]) <= 4)

    n_en_test = min(noise_sample_n // 2, len(en_rows))
    n_ro_test = min(noise_sample_n // 2, len(ro_rows))
    roundtrip_fail = 0
    equiv_ro_collision = 0
    ctx_free_en_collision = 0
    en_cat_counts: Counter[str] = Counter()
    ro_cat_counts: Counter[str] = Counter()
    sample_noisy_en: list[dict[str, str]] = []
    sample_noisy_ro: list[dict[str, str]] = []

    for row in rng.sample(en_rows, n_en_test) if n_en_test else []:
        samples = generate_en_sample(
            word=row["word"],
            left_ctx=row.get("left_ctx", ""),
            rng=rng,
            high_freq_en_words=high_freq_en,
            en_prefix_set=en_prefix_set,
            is_guard=bool(row.get("is_guard", False)),
        )
        for sp in samples:
            en_cat_counts[sp.category] += 1
            if apply_qwerty_tags(sp.src, sp.tags) != sp.tgt:
                roundtrip_fail += 1
            if sp.src != sp.tgt and not sp.left_ctx and sp.src in high_freq_en:
                if not ("'" in sp.tgt and sp.tgt.replace("'", "") == sp.src):
                    ctx_free_en_collision += 1
            if len(sample_noisy_en) < 60 and sp.src != sp.tgt:
                sample_noisy_en.append({"ctx": sp.left_ctx, "src": sp.src, "tgt": sp.tgt, "cat": sp.category})

    for row in rng.sample(ro_rows, n_ro_test) if n_ro_test else []:
        samples = generate_ro_sample(
            kana=row["kana"],
            rng=rng,
            high_freq_kana_words=high_freq_kana,
            is_guard=bool(row.get("is_guard", False)),
        )
        for sp in samples:
            ro_cat_counts[sp.category] += 1
            if apply_qwerty_tags(sp.src, sp.tags) != sp.tgt:
                roundtrip_fail += 1
            if sp.src != sp.tgt and romaji_to_kana(sp.src) == romaji_to_kana(sp.tgt):
                equiv_ro_collision += 1
            if len(sample_noisy_ro) < 60 and sp.src != sp.tgt:
                sample_noisy_ro.append({"kana": row["kana"], "src": sp.src, "tgt": sp.tgt, "cat": sp.category})

    gate4_pass = (roundtrip_fail == 0 and equiv_ro_collision == 0 and ctx_free_en_collision == 0)
    report["gates"]["gate4_noise_roundtrip"] = {
        "passed": gate4_pass,
        "tested_en": n_en_test,
        "tested_ro": n_ro_test,
        "roundtrip_fail": roundtrip_fail,
        "equiv_romaji_collision": equiv_ro_collision,
        "ctx_free_en_real_word_collision": ctx_free_en_collision,
        "en_category_counts": dict(en_cat_counts),
        "ro_category_counts": dict(ro_cat_counts),
    }

    # --- Gate 5: Python <-> Kotlin Golden Parity 50 Cases ---
    parity_path = Path(__file__).resolve().parent.parent / "resources" / "golden_parity_cases.json"
    parity_fail = 0
    parity_total = 0
    if parity_path.is_file():
        parity = json.loads(parity_path.read_text(encoding="utf-8"))
        for c in parity.get("left_context_cases", []):
            parity_total += 1
            if normalize_en_left_context(c["raw"]) != c["expected"]:
                parity_fail += 1
        for c in parity.get("romaji_to_kana_cases", []):
            parity_total += 1
            if romaji_to_kana(c["romaji"]) != c["kana"]:
                parity_fail += 1
        for c in parity.get("apply_tag_cases", []):
            parity_total += 1
            if apply_qwerty_tags(c["src"], c["tags"]) != c["expected"]:
                parity_fail += 1
    else:
        parity_fail = 1
    report["gates"]["gate5_golden_parity"] = {
        "passed": parity_fail == 0 and parity_total >= 50,
        "total": parity_total,
        "failed": parity_fail,
    }

    # --- Gate 6: Zero-Leak & Zero-Duplicate Check (including empty left_ctx!) ---
    guard = EvalLeakGuard()
    gold_en = build_gold_en_300()
    gold_ro = build_gold_ro_300()
    guard.register_en_eval_pairs((g["left_ctx"], g["tgt"]) for g in gold_en if g["left_ctx"])
    guard.register_ro_eval_kana(romaji_to_kana(g["tgt"]) for g in gold_ro if g["category"] not in ("clean_prefix",))
    if val_en_rows:
        guard.register_en_eval_pairs(
            (r.get("left_ctx", ""), r.get("word") or r["tgt"])
            for r in val_en_rows
        )
    if val_ro_rows:
        guard.register_ro_eval_kana(r["kana"] for r in val_ro_rows if "kana" in r)

    en_pair_set = {(r.get("left_ctx", ""), r["word"]) for r in en_rows}
    ro_kana_set = {r["kana"] for r in ro_rows}
    en_dups = len(en_rows) - len(en_pair_set)
    ro_dups = len(ro_rows) - len(ro_kana_set)
    val_en_dups = (
        len(val_en_rows) - len({(r.get("left_ctx", ""), r.get("word") or r["tgt"]) for r in val_en_rows})
        if val_en_rows
        else 0
    )
    val_ro_dups = len(val_ro_rows) - len({r["kana"] for r in val_ro_rows}) if val_ro_rows else 0

    en_leaks = sum(1 for r in en_rows if guard.is_en_leaked(r.get("left_ctx", ""), r["word"]))
    ro_leaks = sum(1 for r in ro_rows if guard.is_ro_leaked(r["kana"]))
    gate6_pass = (
        en_leaks == 0
        and ro_leaks == 0
        and en_dups == 0
        and ro_dups == 0
        and val_en_dups == 0
        and val_ro_dups == 0
    )
    report["gates"]["gate6_zero_leak_and_dedup"] = {
        "passed": gate6_pass,
        "en_leaks": en_leaks,
        "ro_leaks": ro_leaks,
        "en_duplicates": en_dups,
        "ro_duplicates": ro_dups,
        "val_en_duplicates": val_en_dups,
        "val_ro_duplicates": val_ro_dups,
        "guard_summary": guard.summary.to_dict(),
    }

    # --- Gate 7: Quantitative Conflict & Clean-vs-Noisy Ambiguity Audit ---
    # Expand multi-draw trajectories to expose real input conflicts and identity ambiguity.
    en_groups: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    en_pool = en_rows[: min(10_000, len(en_rows))]
    en_draws = max(1, min(8, 60_000 // max(1, len(en_pool))))
    for _ in range(en_draws):
        for r in en_pool:
            for sp in generate_en_sample(
                word=r["word"],
                left_ctx=r.get("left_ctx", ""),
                rng=rng,
                high_freq_en_words=clean_en_vocab,
                en_prefix_set=en_prefix_set,
                is_guard=bool(r.get("is_guard", False)),
            ):
                en_groups[(sp.left_ctx, sp.src)][sp.tgt] += 1

    en_total_grp = len(en_groups)
    en_conflict_grp = sum(1 for cnt in en_groups.values() if len(cnt) > 1)
    en_ambig_grp = sum(
        1 for (_, src), cnt in en_groups.items()
        if len(cnt) > 1 and src in cnt and any(t != src for t in cnt)
    )
    en_max_tgts = max((len(cnt) for cnt in en_groups.values()), default=0)
    en_conflict_rate = en_conflict_grp / max(1, en_total_grp)
    en_ambig_rate = en_ambig_grp / max(1, en_total_grp)

    ro_groups: dict[str, Counter[str]] = defaultdict(Counter)
    ro_pool = ro_rows[: min(10_000, len(ro_rows))]
    ro_draws = max(1, min(8, 60_000 // max(1, len(ro_pool))))
    for _ in range(ro_draws):
        for r in ro_pool:
            for sp in generate_ro_sample(
                kana=r["kana"],
                rng=rng,
                high_freq_kana_words=high_freq_kana,
                is_guard=bool(r.get("is_guard", False)),
            ):
                ro_groups[sp.src][sp.tgt] += 1

    ro_total_grp = len(ro_groups)
    ro_ambig_grp = sum(
        1 for src, cnt in ro_groups.items()
        if len(cnt) > 1 and src in cnt and any(t != src for t in cnt)
    )
    # Count true semantic kana conflicts (distinct target kana, excluding Hepburn/Kunrei spelling equivalents)
    ro_true_conflict_grp = sum(
        1 for cnt in ro_groups.values()
        if len({romaji_to_kana(t) for t in cnt}) > 1
    )
    ro_ambig_rate = ro_ambig_grp / max(1, ro_total_grp)
    ro_true_conflict_rate = ro_true_conflict_grp / max(1, ro_total_grp)

    short_en_count = sum(1 for w in clean_en_vocab if len(w) <= 2)
    gate7_pass = (
        short_en_count <= 55
        and en_ambig_rate <= 0.0002
        and en_conflict_rate <= 0.0020
        and en_max_tgts <= 5
        and ro_ambig_rate <= 0.0002
        and ro_true_conflict_rate <= 0.0005
    )
    report["gates"]["gate7_conflict_ambiguity"] = {
        "passed": gate7_pass,
        "scowl_short_words_le2": short_en_count,
        "en_unique_inputs": en_total_grp,
        "en_conflict_groups": en_conflict_grp,
        "en_conflict_rate": round(en_conflict_rate, 6),
        "en_clean_vs_noisy_ambiguous": en_ambig_grp,
        "en_ambig_rate": round(en_ambig_rate, 6),
        "en_max_targets_per_input": en_max_tgts,
        "ro_unique_inputs": ro_total_grp,
        "ro_true_kana_conflict_groups": ro_true_conflict_grp,
        "ro_true_kana_conflict_rate": round(ro_true_conflict_rate, 6),
        "ro_clean_vs_noisy_ambiguous": ro_ambig_grp,
        "ro_ambig_rate": round(ro_ambig_rate, 6),
    }

    # --- Gate 1: Inspection Samples ---
    report["inspection_samples"] = {
        "en_clean": rng.sample(en_rows, min(40, len(en_rows))) if en_rows else [],
        "ro_clean": rng.sample(ro_rows, min(40, len(ro_rows))) if ro_rows else [],
        "en_noisy": sample_noisy_en[:40],
        "ro_noisy": sample_noisy_ro[:40],
    }

    report["all_passed"] = all(g["passed"] for g in report["gates"].values())
    return report
