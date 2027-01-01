"""Automated Full-Corpus 8-Gate Data Quality Assurance (QA) suite for Sumire QWERTY corpus.

Checks (streaming 100% of ALL rows across ALL shards for completeness, integrity, distribution,
global cross-shard deduplication, and zero-leak verification):
  Gate 0: Completeness & Non-Empty Count Gate (rejects 0-row or underfilled corpora!)
  Gate 1: Human-inspection sample export (EN clean, RO clean, EN noisy, RO noisy)
  Gate 2: Character-set & Lexicon integrity on 100% of rows (0 disallowed chars, 0 OOV EN, 0 deny-list)
  Gate 3: Vocabulary coverage & Zipf balance on 100% of rows (Top-100 share <= 15%, strong coverage)
  Gate 4: Dynamic noise & Edit-Tag Round-Trip (100.000% round-trip, 0.000% equiv-romaji collision,
          0.000% context-free high-freq real-word collision)
  Gate 5: Python <-> Kotlin Golden parity check (50 normalization / romaji / tag cases)
  Gate 6: Zero-leak, Global Cross-Shard Zero-Duplicate & Post-Dropout Generated Eval Zero-Overlap
          (guards ALL 300 Gold EN incl. 224 empty-ctx, ALL 300 Gold RO incl. 25 clean_prefix,
           ALL Val EN/RO, and optional external real-typo benchmarks!)
  Gate 7: Quantitative conflict & Clean-vs-Noisy ambiguity audit on multi-draw EN/RO trajectories

Zero external dependencies (stdlib only).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from .gold_benchmark import build_gold_en_300, build_gold_ro_300
from .leak_guard import EvalLeakGuard, build_eval_leak_guard
from .noise import (
    build_en_prefix_and_ambiguity_sets,
    generate_en_sample,
    generate_ro_sample,
    is_en_real_word_overcorrection,
    is_ro_real_word_overcorrection,
)
from .resources import (
    KNOWN_EN_MISSPELLINGS_DENY,
    UNAMBIGUOUS_CONTRACTION_DROPS,
    load_en_clean_lexicon,
    load_ja_common_words,
)
from .romaji import kana_to_romaji, romaji_to_kana
from .vocab import (
    CHAR_TO_ID,
    EDIT_TARGET_SET,
    apply_qwerty_tags,
    is_valid_en_word,
    normalize_en_left_context,
)

# Standard hiragana (U+3041..U+3094, excluding untranslatable small ka/ke U+3095 ゕ / U+3096 ゖ) + prolonged mark
HIRAGANA_AND_LONG = frozenset(
    [chr(c) for c in range(0x3041, 0x3095)] + ["ー"]
)


def _pair_hash(a: str, b: str = "") -> bytes:
    return hashlib.blake2b(f"{a}\t{b}".encode("utf-8"), digest_size=12).digest()


def is_valid_sha256_hex(val: Any) -> bool:
    """Return True iff `val` is a non-empty 64-char hex SHA-256 string."""
    return (
        isinstance(val, str)
        and len(val) == 64
        and all(ch in "0123456789abcdef" for ch in val.lower())
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest_entry(
    rel: str,
    local_path: Path,
    manifest_files: dict[str, Any],
    checksum_failures: list[str],
    verified_files: set[str],
) -> None:
    """Strictly verify a file against MANIFEST.json: requires valid 64-hex sha256 AND matching byte size.

    Missing, null, empty, or malformed sha256 ALWAYS fails (NEVER silently marks a file verified!).
    """
    entry = manifest_files.get(rel)
    if not isinstance(entry, dict):
        checksum_failures.append(f"{rel}:missing_manifest_entry")
        return
    expected_sha = entry.get("sha256")
    if not is_valid_sha256_hex(expected_sha):
        checksum_failures.append(f"{rel}:missing_or_invalid_sha256")
        return
    expected_bytes = entry.get("bytes")
    actual_bytes = local_path.stat().st_size
    if not isinstance(expected_bytes, int) or expected_bytes <= 0 or actual_bytes != expected_bytes:
        checksum_failures.append(f"{rel}:size_mismatch({actual_bytes}!={expected_bytes})")
        return
    actual_sha = sha256_file(local_path)
    if actual_sha != expected_sha.lower():
        checksum_failures.append(f"{rel}:sha256_mismatch")
        return
    verified_files.add(rel)


def _reservoir_push(buf: list[Any], item: Any, seen_n: int, cap: int, rng: random.Random) -> None:
    if len(buf) < cap:
        buf.append(item)
    else:
        j = rng.randint(0, seen_n - 1)
        if j < cap:
            buf[j] = item


def run_qa_audit_on_iterables(
    en_rows_iter: Iterable[dict[str, Any]],
    ro_rows_iter: Iterable[dict[str, Any]],
    val_en_rows: list[dict[str, Any]] | None = None,
    val_ro_rows: list[dict[str, Any]] | None = None,
    expected_en_min: int = 1,
    expected_ro_min: int = 1,
    expected_val_en_min: int = 0,
    expected_val_ro_min: int = 0,
    noise_sample_n: int = 20_000,
    trajectory_pool_cap: int = 500_000,
    seed: int = 42,
    external_en_files: Iterable[str | Path] = (),
    external_ro_files: Iterable[str | Path] = (),
    external_en_texts: Iterable[str] = (),
    external_ro_kana: Iterable[str] = (),
    leak_policy: str = "strict_gold",
    ro_context_dedup: bool = False,
    en_val_nonempty_ctx: bool = False,
) -> dict[str, Any]:
    """Run all 8 automated QA gates streaming across 100% of ALL rows.

    - `leak_policy="strict_gold"` (legacy `v1`): blocks ALL 300 Gold EN + ALL 300 Gold RO + Val + External evals.
    - `leak_policy="external"` (`v2`): keeps everyday core vocabulary learnable while strictly enforcing 0%
      overlap against ALL Val splits and ALL external/sealed test splits (JFLEG, `real_keystrokes/test_sealed`,
      `clean-v2 test_sealed`, `JWTDv2 test`).
    """
    if leak_policy not in ("strict_gold", "external"):
        raise ValueError(f"Unknown leak_policy {leak_policy!r}; expected 'strict_gold' or 'external'")
    exclude_gold = leak_policy == "strict_gold"
    rng = random.Random(seed)
    clean_en_vocab, _, _ = load_en_clean_lexicon()

    gold_en = build_gold_en_300()
    gold_ro = build_gold_ro_300()

    ext_en_list = list(external_en_texts)
    ext_ro_list = list(external_ro_kana)

    leak_guard = build_eval_leak_guard(
        gold_en=gold_en,
        gold_ro=gold_ro,
        val_en_rows=val_en_rows,
        val_ro_rows=val_ro_rows,
        external_en_files=external_en_files,
        external_ro_files=external_ro_files,
        external_en_texts=ext_en_list,
        external_ro_kana=ext_ro_list,
        exclude_gold=exclude_gold,
        ro_val_context_pairs=ro_context_dedup,
    )
    # Independent read-only audit guard to verify generated dynamic outputs independently
    audit_guard = build_eval_leak_guard(
        gold_en=gold_en,
        gold_ro=gold_ro,
        val_en_rows=val_en_rows,
        val_ro_rows=val_ro_rows,
        external_en_files=external_en_files,
        external_ro_files=external_ro_files,
        external_en_texts=ext_en_list,
        external_ro_kana=ext_ro_list,
        exclude_gold=exclude_gold,
        ro_val_context_pairs=ro_context_dedup,
    )

    # --- Streaming pass over 100% of EN rows ---
    en_total = 0
    en_bad_chars = 0
    en_oov = 0
    en_deny_hits = 0
    en_ctx_bad = 0
    en_ctx_nonempty = 0
    en_leaks = 0
    en_dups = 0
    en_seen_hashes: set[bytes] = set()
    en_word_counts: Counter[str] = Counter()
    en_tier_counts: Counter[int] = Counter()
    en_reservoir: list[dict[str, Any]] = []
    res_cap = max(trajectory_pool_cap, noise_sample_n // 2, 10_000)

    for row in en_rows_iter:
        en_total += 1
        w = row["word"]
        ctx = row.get("left_ctx", "")
        if not is_valid_en_word(w):
            en_bad_chars += 1
        if w not in clean_en_vocab:
            en_oov += 1
        if w in KNOWN_EN_MISSPELLINGS_DENY:
            en_deny_hits += 1
        if ctx:
            en_ctx_nonempty += 1
            if any(ch not in CHAR_TO_ID for ch in ctx):
                en_ctx_bad += 1
        en_word_counts[w] += 1
        en_tier_counts[int(row.get("freq_tier", -1))] += 1

        h = _pair_hash(ctx, w)
        if h in en_seen_hashes:
            en_dups += 1
        else:
            en_seen_hashes.add(h)
        if leak_guard.is_en_leaked(ctx, w):
            en_leaks += 1
        _reservoir_push(en_reservoir, row, en_total, res_cap, rng)

    # Free EN hash set immediately before streaming RO to keep peak memory minimal
    en_seen_hashes.clear()

    # --- Streaming pass over 100% of RO rows ---
    ro_total = 0
    ro_bad_chars = 0
    ro_ctx_bad_chars = 0
    ro_ctx_nonempty = 0
    ro_roundtrip_fail = 0
    ro_leaks = 0
    ro_dups = 0
    ro_seen_hashes: set[bytes] = set()
    ro_kana_counts: Counter[str] = Counter()
    ro_len_buckets: Counter[int] = Counter()
    ro_archaic_hits: Counter[str] = Counter()
    archaic_patterns = ("わたくし", "こんにち", "にっぽん")
    ro_reservoir: list[dict[str, Any]] = []
    high_freq_kana_list: set[str] = set()

    for row in ro_rows_iter:
        ro_total += 1
        k = row["kana"]
        lck = str(row.get("left_ctx_kana") or "")
        if lck:
            ro_ctx_nonempty += 1
            if any(ch not in HIRAGANA_AND_LONG for ch in lck):
                ro_ctx_bad_chars += 1
        if not k or any(ch not in HIRAGANA_AND_LONG for ch in k):
            ro_bad_chars += 1
        else:
            ro = kana_to_romaji(k, profile="hepburn", rng=rng)
            if any(ch not in EDIT_TARGET_SET for ch in ro) or romaji_to_kana(ro) != k:
                ro_roundtrip_fail += 1
            for pat in archaic_patterns:
                if pat == "こんにち" and "こんにちは" in k:
                    continue
                if pat in k:
                    ro_archaic_hits[pat] += 1
            if len(k) <= 4 and len(high_freq_kana_list) < 50_000:
                high_freq_kana_list.add(k)
        ro_len_buckets[int(row.get("len_bucket", -1))] += 1
        ro_kana_counts[k] += 1

        h = _pair_hash(lck, k) if ro_context_dedup else _pair_hash(k)
        if h in ro_seen_hashes:
            ro_dups += 1
        else:
            ro_seen_hashes.add(h)
        if (leak_guard.is_ro_ctx_leaked(lck, k) if ro_context_dedup else leak_guard.is_ro_leaked(k)):
            ro_leaks += 1
        _reservoir_push(ro_reservoir, row, ro_total, res_cap, rng)

    ro_seen_hashes.clear()

    val_en_n = len(val_en_rows) if val_en_rows else 0
    val_ro_n = len(val_ro_rows) if val_ro_rows else 0
    val_en_dups = (
        val_en_n - len({(r.get("left_ctx", ""), r.get("word") or r["tgt"]) for r in val_en_rows})
        if val_en_rows
        else 0
    )
    val_ro_dups = (
        (val_ro_n - len({(str(r.get("left_ctx_kana") or ""), r["kana"]) for r in val_ro_rows}) if ro_context_dedup else val_ro_n - len({r["kana"] for r in val_ro_rows}))
        if val_ro_rows
        else 0
    )
    gold_only_guard = build_eval_leak_guard(gold_en=gold_en, gold_ro=gold_ro)
    val_en_vs_gold_leaks = (
        sum(1 for r in val_en_rows if gold_only_guard.is_en_leaked(r.get("left_ctx", ""), r.get("word") or r["tgt"]))
        if val_en_rows
        else 0
    )
    val_ro_vs_gold_leaks = (
        sum(1 for r in val_ro_rows if gold_only_guard.is_ro_leaked(r["kana"]))
        if val_ro_rows
        else 0
    )

    report: dict[str, Any] = {
        "counts": {
            "en_rows": en_total,
            "ro_rows": ro_total,
            "val_en_rows": val_en_n,
            "val_ro_rows": val_ro_n,
        },
        "gates": {},
        "all_passed": True,
    }

    en_enabled = expected_en_min > 0 or en_total > 0

    # --- Gate 0: Completeness & Non-Empty Count Gate ---
    gate0_pass = (
        ((not en_enabled) or en_total >= max(1, expected_en_min))
        and ro_total >= max(1, expected_ro_min)
        and ((not en_enabled) or val_en_n >= expected_val_en_min)
        and val_ro_n >= expected_val_ro_min
    )
    report["gates"]["gate0_completeness"] = {
        "passed": gate0_pass,
        "audited_full_corpus_integrity": True,
        "en_enabled": en_enabled,
        "en_rows": en_total,
        "expected_en_min": expected_en_min if not en_enabled else max(1, expected_en_min),
        "ro_rows": ro_total,
        "expected_ro_min": max(1, expected_ro_min),
        "val_en_rows": val_en_n,
        "expected_val_en_min": expected_val_en_min,
        "val_ro_rows": val_ro_n,
        "expected_val_ro_min": expected_val_ro_min,
    }

    # --- Gate 2: Character & Lexicon Integrity (100% of rows) ---
    gate2_pass = (
        ((not en_enabled) or (en_total > 0 and en_bad_chars == 0 and en_oov == 0 and en_deny_hits == 0 and en_ctx_bad == 0))
        and ro_total > 0
        and ro_bad_chars == 0
        and ro_ctx_bad_chars == 0
        and ro_roundtrip_fail == 0
    )
    report["gates"]["gate2_integrity"] = {
        "passed": gate2_pass,
        "en_enabled": en_enabled,
        "en_bad_chars": en_bad_chars,
        "en_oov": en_oov,
        "en_deny_hits": en_deny_hits,
        "en_ctx_bad": en_ctx_bad,
        "ro_bad_chars": ro_bad_chars,
        "ro_ctx_bad_chars": ro_ctx_bad_chars,
        "ro_ctx_nonempty": ro_ctx_nonempty,
        "ro_kana_romaji_roundtrip_fail": ro_roundtrip_fail,
        "ro_archaic_hits": dict(ro_archaic_hits),
    }

    # --- Gate 3: Vocabulary Coverage & Zipf Balance (100% of rows) ---
    top100_total = sum(c for _, c in en_word_counts.most_common(100))
    top100_share = top100_total / max(1, en_total)
    unique_en_words = len(en_word_counts)
    en_ctx_nonempty_ratio = en_ctx_nonempty / max(1, en_total)
    unique_ro_kana = len(ro_kana_counts)
    ro_top100_share = sum(c for _, c in ro_kana_counts.most_common(100)) / max(1, ro_total)
    ro_kana_counts.clear()
    ro_dist_ok = (not ro_context_dedup) or (
        ro_top100_share <= 0.15 and (ro_total < 500_000 or unique_ro_kana >= 30_000)
    )
    gate3_pass = (
        (
            (not en_enabled)
            or (
                en_total > 0
                and top100_share <= 0.15
                and (en_total < 50_000 or unique_en_words >= 15_000)
            )
        )
        and ro_dist_ok
    )
    report["gates"]["gate3_distribution"] = {
        "passed": gate3_pass,
        "en_enabled": en_enabled,
        "unique_en_words": unique_en_words,
        "en_top100_share": round(top100_share, 4),
        "en_ctx_nonempty_ratio": round(en_ctx_nonempty_ratio, 4),
        "en_tier_counts": dict(sorted(en_tier_counts.items())),
        "ro_context_dedup": ro_context_dedup,
        "unique_ro_kana": unique_ro_kana,
        "ro_top100_share": round(ro_top100_share, 4),
        "ro_ctx_nonempty_ratio": round(ro_ctx_nonempty / max(1, ro_total), 4),
        "ro_len_buckets": dict(sorted(ro_len_buckets.items())),
    }

    # --- Gate 4: Dynamic Noise, Round-Trip & Strict Real-Word Over-Correction Audit ---
    high_freq_en = clean_en_vocab
    en_prefix_set, ambig_ctx_free_typos = build_en_prefix_and_ambiguity_sets(en_word_counts, top_k=30_000)
    high_freq_kana = frozenset(high_freq_kana_list)
    ja_valid_words = load_ja_common_words() | high_freq_kana

    n_en_test = min(noise_sample_n // 2, len(en_reservoir))
    n_ro_test = min(noise_sample_n // 2, len(ro_reservoir))
    roundtrip_fail = 0
    equiv_ro_collision = 0
    ctx_free_en_collision = 0
    en_real_word_overcorrection = 0
    ro_real_word_overcorrection = 0
    gen_en_eval_overlap = 0
    gen_ro_eval_overlap = 0
    en_cat_counts: Counter[str] = Counter()
    ro_cat_counts: Counter[str] = Counter()
    sample_noisy_en: list[dict[str, str]] = []
    sample_noisy_ro: list[dict[str, str]] = []

    for row in rng.sample(en_reservoir, n_en_test) if n_en_test else []:
        samples = generate_en_sample(
            word=row["word"],
            left_ctx=row.get("left_ctx", ""),
            rng=rng,
            high_freq_en_words=high_freq_en,
            en_prefix_set=en_prefix_set,
            is_guard=bool(row.get("is_guard", False)),
            leak_guard=leak_guard,
            ambig_ctx_free_typos=ambig_ctx_free_typos,
        )
        for sp in samples:
            en_cat_counts[sp.category] += 1
            if apply_qwerty_tags(sp.src, sp.tags) != sp.tgt:
                roundtrip_fail += 1
            if sp.src != sp.tgt and not sp.left_ctx and sp.src in high_freq_en:
                if not ("'" in sp.tgt and sp.tgt.replace("'", "") == sp.src):
                    ctx_free_en_collision += 1
            if sp.src != sp.tgt and is_en_real_word_overcorrection(sp.left_ctx, sp.src, sp.tgt, high_freq_en):
                en_real_word_overcorrection += 1
            if audit_guard.is_en_sample_leaked(sp.left_ctx, sp.src, sp.tgt):
                gen_en_eval_overlap += 1
            if len(sample_noisy_en) < 60 and sp.src != sp.tgt:
                sample_noisy_en.append({"ctx": sp.left_ctx, "src": sp.src, "tgt": sp.tgt, "cat": sp.category})

    for row in rng.sample(ro_reservoir, n_ro_test) if n_ro_test else []:
        samples = generate_ro_sample(
            kana=row["kana"],
            rng=rng,
            high_freq_kana_words=high_freq_kana,
            is_guard=bool(row.get("is_guard", False)),
            leak_guard=leak_guard,
            ja_valid_words=ja_valid_words,
        )
        for sp in samples:
            ro_cat_counts[sp.category] += 1
            if apply_qwerty_tags(sp.src, sp.tags) != sp.tgt:
                roundtrip_fail += 1
            if sp.src != sp.tgt:
                nk = romaji_to_kana(sp.src)
                tk = romaji_to_kana(sp.tgt)
                if nk == tk:
                    equiv_ro_collision += 1
                if is_ro_real_word_overcorrection(tk, nk, ja_valid_words):
                    ro_real_word_overcorrection += 1
            if audit_guard.is_ro_sample_leaked(sp.src, sp.tgt):
                gen_ro_eval_overlap += 1
            if len(sample_noisy_ro) < 60 and sp.src != sp.tgt:
                sample_noisy_ro.append({"kana": row["kana"], "src": sp.src, "tgt": sp.tgt, "cat": sp.category})

    # Additional KTV5 EN spatial audit when `en_val_nonempty_ctx` (or `ro_context_dedup`) is enabled
    v5_en_roundtrip_fail = 0
    v5_en_spatial_bad = 0
    v5_en_checked = 0
    if (en_val_nonempty_ctx or ro_context_dedup) and en_reservoir:
        n_v5_en_test = min(2_000, len(en_reservoir))
        for row in rng.sample(en_reservoir, n_v5_en_test):
            samples_v5_en = generate_en_sample(
                word=row["word"],
                left_ctx=row.get("left_ctx", ""),
                rng=rng,
                high_freq_en_words=high_freq_en,
                en_prefix_set=en_prefix_set,
                is_guard=bool(row.get("is_guard", False)),
                leak_guard=leak_guard,
                ambig_ctx_free_typos=ambig_ctx_free_typos,
                enable_v5_spatial=True,
            )
            for sp in samples_v5_en:
                v5_en_checked += 1
                if apply_qwerty_tags(sp.src, sp.tags) != sp.tgt:
                    v5_en_roundtrip_fail += 1
                if sp.src != sp.tgt and is_en_real_word_overcorrection(sp.left_ctx, sp.src, sp.tgt, high_freq_en):
                    en_real_word_overcorrection += 1
                if sp.spatial_feats is None or len(sp.spatial_feats) != len(sp.src):
                    v5_en_spatial_bad += 1
                else:
                    for tup in sp.spatial_feats:
                        if len(tup) != 4 or any((not math.isfinite(x)) or x < 0.0 or x > 1.0 for x in tup):
                            v5_en_spatial_bad += 1
                            break
                if audit_guard.is_en_sample_leaked(sp.left_ctx, sp.src, sp.tgt):
                    gen_en_eval_overlap += 1

    # Additional KTV5 spatial + left-context QA check when `ro_context_dedup` is enabled
    v5_roundtrip_fail = 0
    v5_spatial_bad = 0
    v5_checked = 0
    if ro_context_dedup and ro_reservoir:
        n_v5_test = min(2_000, len(ro_reservoir))
        for row in rng.sample(ro_reservoir, n_v5_test):
            samples_v5 = generate_ro_sample(
                kana=row["kana"],
                rng=rng,
                high_freq_kana_words=high_freq_kana,
                is_guard=bool(row.get("is_guard", False)),
                leak_guard=leak_guard,
                ja_valid_words=ja_valid_words,
                left_ctx_kana=str(row.get("left_ctx_kana") or ""),
                enable_v5_spatial=True,
            )
            for sp in samples_v5:
                v5_checked += 1
                if apply_qwerty_tags(sp.src, sp.tags) != sp.tgt:
                    v5_roundtrip_fail += 1
                if sp.spatial_feats is None or len(sp.spatial_feats) != len(sp.src):
                    v5_spatial_bad += 1
                else:
                    for tup in sp.spatial_feats:
                        if len(tup) != 4 or any((not math.isfinite(x)) or x < 0.0 or x > 1.0 for x in tup):
                            v5_spatial_bad += 1
                            break
                if audit_guard.is_ro_sample_leaked(sp.src, sp.tgt, left_ctx_ro=sp.left_ctx):
                    gen_ro_eval_overlap += 1

    # Check Gold EN benchmark itself contains 0 real-word auto-rewrite targets
    # AND contraction drops are 100% disjoint from `clean_en_vocab` (no `cant`/`wont`/`ive` clash!)
    gold_en_real_word_rewrites = sum(
        1 for g in gold_en if g["src"] != g["tgt"] and g["src"] in clean_en_vocab
    )
    contraction_vocab_overlap = len(UNAMBIGUOUS_CONTRACTION_DROPS & clean_en_vocab)
    gate4_pass = (
        ((not en_enabled) or n_en_test > 0)
        and n_ro_test > 0
        and roundtrip_fail == 0
        and v5_roundtrip_fail == 0
        and v5_spatial_bad == 0
        and v5_en_roundtrip_fail == 0
        and v5_en_spatial_bad == 0
        and equiv_ro_collision == 0
        and ctx_free_en_collision == 0
        and en_real_word_overcorrection == 0
        and ro_real_word_overcorrection == 0
        and gold_en_real_word_rewrites == 0
        and contraction_vocab_overlap == 0
    )
    report["gates"]["gate4_noise_roundtrip"] = {
        "passed": gate4_pass,
        "tested_en": n_en_test,
        "tested_ro": n_ro_test,
        "v5_en_checked": v5_en_checked,
        "v5_en_roundtrip_fail": v5_en_roundtrip_fail,
        "v5_en_spatial_bad": v5_en_spatial_bad,
        "v5_checked": v5_checked,
        "v5_roundtrip_fail": v5_roundtrip_fail,
        "v5_spatial_bad": v5_spatial_bad,
        "roundtrip_fail": roundtrip_fail,
        "equiv_romaji_collision": equiv_ro_collision,
        "ctx_free_en_real_word_collision": ctx_free_en_collision,
        "en_real_word_overcorrection": en_real_word_overcorrection,
        "ro_real_word_overcorrection": ro_real_word_overcorrection,
        "gold_en_real_word_rewrites": gold_en_real_word_rewrites,
        "contraction_vocab_overlap": contraction_vocab_overlap,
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

    # --- Gate 7: Multi-Draw Full-Corpus Conflict, Ambiguity & Input-Level Generated-Eval Overlap Audit ---
    # For smoke (<=9k): 8x draws across 100% of rows; for pilot (450k): 4x multi-draw across 100% of ALL
    # 300k EN (1.2M trajectories) + 150k RO (600k trajectories) to expose multi-pattern collisions!
    en_groups: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    en_pool = en_reservoir[: min(trajectory_pool_cap, len(en_reservoir))]
    en_draws = 4 if len(en_pool) >= 50_000 else max(4, min(8, 60_000 // max(1, len(en_pool))))
    en_gen_checked = 0
    for _ in range(en_draws):
        for r in en_pool:
            for sp in generate_en_sample(
                word=r["word"],
                left_ctx=r.get("left_ctx", ""),
                rng=rng,
                high_freq_en_words=clean_en_vocab,
                en_prefix_set=en_prefix_set,
                is_guard=bool(r.get("is_guard", False)),
                leak_guard=leak_guard,
                ambig_ctx_free_typos=ambig_ctx_free_typos,
            ):
                en_gen_checked += 1
                if apply_qwerty_tags(sp.src, sp.tags) != sp.tgt:
                    roundtrip_fail += 1
                if sp.src != sp.tgt and is_en_real_word_overcorrection(sp.left_ctx, sp.src, sp.tgt, clean_en_vocab):
                    en_real_word_overcorrection += 1
                en_groups[(sp.left_ctx, sp.src)][sp.tgt] += 1
                if audit_guard.is_en_sample_leaked(sp.left_ctx, sp.src, sp.tgt):
                    gen_en_eval_overlap += 1

    en_total_grp = len(en_groups)
    en_conflict_items = [(k, cnt) for k, cnt in en_groups.items() if len(cnt) > 1]
    en_conflict_grp = len(en_conflict_items)
    en_ambig_items = [
        (k, cnt) for k, cnt in en_conflict_items
        if k[1] in cnt and any(t != k[1] for t in cnt)
    ]
    en_ambig_grp = len(en_ambig_items)
    en_max_tgts = max((len(cnt) for _, cnt in en_conflict_items), default=(1 if en_total_grp else 0))
    en_conflict_rate = en_conflict_grp / max(1, en_total_grp)
    en_ambig_rate = en_ambig_grp / max(1, en_total_grp)

    # Save structured conflict diagnostics directly in report so every run is 100% inspectable!
    en_conf_by_ctx: Counter[str] = Counter()
    en_conf_by_ntgt: Counter[int] = Counter()
    for (ctx, _), cnt in en_conflict_items:
        en_conf_by_ctx["empty" if not ctx else ("1_word" if "_" not in ctx else "2+_words")] += 1
        en_conf_by_ntgt[len(cnt)] += 1
    en_top_conflicts = [
        {"ctx": ctx, "src": src, "targets": dict(cnt)}
        for (ctx, src), cnt in sorted(en_conflict_items, key=lambda x: (-len(x[1]), -sum(x[1].values())))[:15]
    ]
    en_top_ambigs = [
        {"ctx": ctx, "src": src, "targets": dict(cnt)}
        for (ctx, src), cnt in en_ambig_items[:15]
    ]
    en_groups.clear()

    ro_groups: dict[str, Counter[str]] = defaultdict(Counter)
    ro_pool = ro_reservoir[: min(trajectory_pool_cap, len(ro_reservoir))]
    ro_draws = 4 if len(ro_pool) >= 50_000 else max(4, min(8, 60_000 // max(1, len(ro_pool))))
    ro_gen_checked = 0
    for _ in range(ro_draws):
        for r in ro_pool:
            for sp in generate_ro_sample(
                kana=r["kana"],
                rng=rng,
                high_freq_kana_words=high_freq_kana,
                is_guard=bool(r.get("is_guard", False)),
                leak_guard=leak_guard,
                ja_valid_words=ja_valid_words,
            ):
                ro_gen_checked += 1
                if apply_qwerty_tags(sp.src, sp.tags) != sp.tgt:
                    roundtrip_fail += 1
                if sp.src != sp.tgt and is_ro_real_word_overcorrection(
                    romaji_to_kana(sp.tgt), romaji_to_kana(sp.src), ja_valid_words
                ):
                    ro_real_word_overcorrection += 1
                ro_groups[sp.src][sp.tgt] += 1
                if audit_guard.is_ro_sample_leaked(sp.src, sp.tgt):
                    gen_ro_eval_overlap += 1

    ro_total_grp = len(ro_groups)
    ro_ambig_grp = sum(
        1 for src, cnt in ro_groups.items()
        if len(cnt) > 1 and src in cnt and any(t != src for t in cnt)
    )
    ro_true_conflict_grp = sum(
        1 for cnt in ro_groups.values()
        if len({romaji_to_kana(t) for t in cnt}) > 1
    )
    ro_ambig_rate = ro_ambig_grp / max(1, ro_total_grp)
    ro_true_conflict_rate = ro_true_conflict_grp / max(1, ro_total_grp)
    ro_groups.clear()

    # Sync Gate 4 counters in case any Gate 7 full-corpus dynamic pass failed round-trip or over-correction check
    if roundtrip_fail > 0 or en_real_word_overcorrection > 0 or ro_real_word_overcorrection > 0:
        report["gates"]["gate4_noise_roundtrip"]["roundtrip_fail"] = roundtrip_fail
        report["gates"]["gate4_noise_roundtrip"]["en_real_word_overcorrection"] = en_real_word_overcorrection
        report["gates"]["gate4_noise_roundtrip"]["ro_real_word_overcorrection"] = ro_real_word_overcorrection
        report["gates"]["gate4_noise_roundtrip"]["passed"] = False

    # --- Gate 6: Zero-Leak, Global Zero-Duplicate & Generated-Eval Zero-Overlap ---
    val_en_empty_ctx = (
        sum(1 for r in val_en_rows if not (r.get("left_ctx") or ""))
        if val_en_rows
        else 0
    )
    val_en_ctx_ok = (not en_val_nonempty_ctx) or (val_en_empty_ctx == 0)
    val_gold_ok = (not exclude_gold) or (val_en_vs_gold_leaks == 0 and val_ro_vs_gold_leaks == 0)
    gate6_pass = (
        en_leaks == 0
        and ro_leaks == 0
        and en_dups == 0
        and ro_dups == 0
        and val_en_dups == 0
        and val_ro_dups == 0
        and val_en_ctx_ok
        and val_gold_ok
        and gen_en_eval_overlap == 0
        and gen_ro_eval_overlap == 0
    )
    report["gates"]["gate6_zero_leak_and_dedup"] = {
        "passed": gate6_pass,
        "leak_policy": leak_policy,
        "exclude_gold": exclude_gold,
        "en_val_nonempty_ctx": en_val_nonempty_ctx,
        "val_en_empty_ctx": val_en_empty_ctx,
        "gold_en_registered": len(gold_en) if exclude_gold else 0,
        "gold_ro_registered": len(gold_ro) if exclude_gold else 0,
        "external_en_texts_registered": len(ext_en_list),
        "external_ro_kana_registered": len(ext_ro_list),
        "input_level_isolation": True,
        "en_leaks": en_leaks,
        "ro_leaks": ro_leaks,
        "val_en_vs_gold_leaks": val_en_vs_gold_leaks,
        "val_ro_vs_gold_leaks": val_ro_vs_gold_leaks,
        "en_duplicates": en_dups,
        "ro_duplicates": ro_dups,
        "val_en_duplicates": val_en_dups,
        "val_ro_duplicates": val_ro_dups,
        "generated_en_checked": en_gen_checked + n_en_test,
        "generated_en_eval_overlap": gen_en_eval_overlap,
        "generated_ro_checked": ro_gen_checked + n_ro_test,
        "generated_ro_eval_overlap": gen_ro_eval_overlap,
        "guard_summary": leak_guard.summary.to_dict(),
    }

    short_en_count = sum(1 for w in clean_en_vocab if len(w) <= 2)
    en_dyn_cov = round(len(en_pool) / max(1, en_total), 4)
    ro_dyn_cov = round(len(ro_pool) / max(1, ro_total), 4)
    gate7_pass = (
        ((not en_enabled) or (en_total_grp > 0 and short_en_count <= 55 and en_ambig_rate <= 0.0002 and en_conflict_rate <= 0.0020 and en_max_tgts <= 5))
        and ro_total_grp > 0
        and ro_ambig_rate <= 0.0002
        and ro_true_conflict_rate <= 0.0005
    )
    report["gates"]["gate7_conflict_ambiguity"] = {
        "passed": gate7_pass,
        "full_dynamic_audit": (len(en_pool) == en_total and len(ro_pool) == ro_total),
        "en_rows_audited_dynamic": len(en_pool),
        "en_dynamic_coverage": en_dyn_cov,
        "en_dynamic_draws": en_draws,
        "ro_rows_audited_dynamic": len(ro_pool),
        "ro_dynamic_coverage": ro_dyn_cov,
        "ro_dynamic_draws": ro_draws,
        "scowl_short_words_le2": short_en_count,
        "en_unique_inputs": en_total_grp,
        "en_conflict_groups": en_conflict_grp,
        "en_conflict_rate": round(en_conflict_rate, 6),
        "en_clean_vs_noisy_ambiguous": en_ambig_grp,
        "en_ambig_rate": round(en_ambig_rate, 6),
        "en_max_targets_per_input": en_max_tgts,
        "en_conflict_diagnostics": {
            "ambig_ctx_free_set_size": len(ambig_ctx_free_typos),
            "by_context": dict(en_conf_by_ctx),
            "by_num_targets": dict(sorted(en_conf_by_ntgt.items())),
            "top_conflicts": en_top_conflicts,
            "top_ambiguous": en_top_ambigs,
        },
        "ro_unique_inputs": ro_total_grp,
        "ro_true_kana_conflict_groups": ro_true_conflict_grp,
        "ro_true_kana_conflict_rate": round(ro_true_conflict_rate, 6),
        "ro_clean_vs_noisy_ambiguous": ro_ambig_grp,
        "ro_ambig_rate": round(ro_ambig_rate, 6),
    }

    report["real_human_eval_notice"] = (
        "Synthetic 8-Gate QA PASS verifies corpus hygiene & zero eval leak, NOT real-world smartphone IME accuracy. "
        "Before shipping any trained checkpoint, evaluate on real human typo benchmarks "
        "(GitHub Typo / Aalto 37k / JFLEG / JWTD v2 test + official AJIMEE v1/v2 & Anthy + real Sumire mobile QWERTY keylog)."
    )

    # --- Gate 1: Inspection Samples ---
    report["inspection_samples"] = {
        "en_clean": rng.sample(en_reservoir, min(40, len(en_reservoir))) if en_reservoir else [],
        "ro_clean": rng.sample(ro_reservoir, min(40, len(ro_reservoir))) if ro_reservoir else [],
        "en_noisy": sample_noisy_en[:40],
        "ro_noisy": sample_noisy_ro[:40],
    }

    report["all_passed"] = all(g["passed"] for g in report["gates"].values())
    return report


def run_qa_audit_on_records(
    en_rows: list[dict[str, Any]],
    ro_rows: list[dict[str, Any]],
    val_en_rows: list[dict[str, Any]] | None = None,
    val_ro_rows: list[dict[str, Any]] | None = None,
    expected_en_min: int = 1,
    expected_ro_min: int = 1,
    expected_val_en_min: int = 0,
    expected_val_ro_min: int = 0,
    noise_sample_n: int = 20_000,
    seed: int = 42,
    external_en_files: Iterable[str | Path] = (),
    external_ro_files: Iterable[str | Path] = (),
    external_en_texts: Iterable[str] = (),
    external_ro_kana: Iterable[str] = (),
    leak_policy: str = "strict_gold",
    ro_context_dedup: bool = False,
    en_val_nonempty_ctx: bool = False,
) -> dict[str, Any]:
    """Run all 8 automated QA gates on in-memory records."""
    return run_qa_audit_on_iterables(
        en_rows_iter=en_rows,
        ro_rows_iter=ro_rows,
        val_en_rows=val_en_rows,
        val_ro_rows=val_ro_rows,
        expected_en_min=expected_en_min,
        expected_ro_min=expected_ro_min,
        expected_val_en_min=expected_val_en_min,
        expected_val_ro_min=expected_val_ro_min,
        noise_sample_n=noise_sample_n,
        seed=seed,
        external_en_files=external_en_files,
        external_ro_files=external_ro_files,
        external_en_texts=external_en_texts,
        external_ro_kana=external_ro_kana,
        leak_policy=leak_policy,
        ro_context_dedup=ro_context_dedup,
        en_val_nonempty_ctx=en_val_nonempty_ctx,
    )
