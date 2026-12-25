#!/usr/bin/env python3
"""Comprehensive local unit & integration verification for `qwerty_typo` core modules.

Verifies:
  1. Vocab & tag sizes, encoding offsets (`<BOS_RO>` vs `<BOS_EN>..<SEP>`)
  2. OSA Edit-Tag & 2-pass decomposition 100% round-trip
  3. Sumire RomajiMap `romaji_to_kana()` & multi-profile `kana_to_romaji()` round-trip
  4. SCOWL-70 lexicon zero-misspelling check
  5. Gold 600 benchmark validity & 2-pass tag representability
  6. Dynamic noise generator (20,000 samples): 0 round-trip failures, 0 equiv-romaji collisions,
     0 context-free high-freq English real-word collisions
  7. EvalLeakGuard exact & N-gram blocking
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qwerty_typo.gold_benchmark import build_gold_en_300, build_gold_ro_300
from qwerty_typo.leak_guard import EvalLeakGuard
from qwerty_typo.noise import generate_en_sample, generate_ro_sample
from qwerty_typo.resources import KNOWN_EN_MISSPELLINGS_DENY, load_en_clean_lexicon
from qwerty_typo.romaji import kana_to_romaji, romaji_to_kana
from qwerty_typo.vocab import (
    CHAR_VOCAB,
    TAG_VOCAB,
    apply_qwerty_tags,
    compute_qwerty_edit_tags,
    decompose_to_passes,
    encode_en_input,
    encode_ro_input,
    normalize_en_left_context,
)


def main() -> None:
    print(f"[1] Vocab check: char_vocab={len(CHAR_VOCAB)}, tag_vocab={len(TAG_VOCAB)}")
    assert len(CHAR_VOCAB) == 48
    assert len(TAG_VOCAB) == 59

    # Golden parity 50 cases (Python <-> Kotlin Single Source of Truth)
    parity_path = REPO_ROOT / "resources" / "golden_parity_cases.json"
    parity = json.loads(parity_path.read_text(encoding="utf-8"))
    for case in parity["left_context_cases"]:
        got = normalize_en_left_context(case["raw"])
        assert got == case["expected"], f"Parity left_context mismatch: {case} -> {got!r}"
    for case in parity["romaji_to_kana_cases"]:
        got = romaji_to_kana(case["romaji"])
        assert got == case["kana"], f"Parity romaji_to_kana mismatch: {case} -> {got!r}"
    for case in parity["apply_tag_cases"]:
        got = apply_qwerty_tags(case["src"], case["tags"])
        assert got == case["expected"], f"Parity apply_tags mismatch: {case} -> {got!r}"
    total_parity = (
        len(parity["left_context_cases"])
        + len(parity["romaji_to_kana_cases"])
        + len(parity["apply_tag_cases"])
    )
    print(f"[2] Golden parity cases ({total_parity}/50): PASSED")

    ids_en, off_en = encode_en_input("i_went_to", "teh")
    assert off_en == 1 + len("i_went_to")
    assert len(ids_en) == 1 + len("i_went_to") + 1 + len("teh")
    ids_ro, off_ro = encode_ro_input("arigatpu")
    assert off_ro == 0 and len(ids_ro) == 1 + len("arigatpu")

    # Romaji round-trip across all 4 profiles
    rng = random.Random(42)
    test_kanas = [
        "ありがとう", "こんにちは", "しゅっちょう", "がっこう", "らーめん", "こーひー",
        "すけじゅーる", "ぷろじぇくと", "きゃんせる", "ほんとうに", "しんかんせん",
        "てぃっしゅ", "でぃなー", "ふぁいる", "ゔぁいおりん", "おつかれさまです",
        "なんにん", "かんたん", "あんない", "やっぱり", "ちょっと", "じゅうがつ",
    ]
    for profile in ("hepburn", "mixed", "kunrei", "small_explicit"):
        for k in test_kanas:
            ro = kana_to_romaji(k, profile=profile, rng=rng)
            back = romaji_to_kana(ro)
            assert back == k, f"Romaji roundtrip mismatch ({profile}): {k} -> {ro} -> {back}"
    print(f"[3] Romaji multi-profile round-trip ({len(test_kanas)*4} cases): PASSED")

    # SCOWL lexicon check
    clean_vocab, contractions, guard_words = load_en_clean_lexicon()
    assert len(clean_vocab) > 100_000, f"Unexpectedly small SCOWL lexicon: {len(clean_vocab)}"
    overlap_deny = clean_vocab & KNOWN_EN_MISSPELLINGS_DENY
    assert not overlap_deny, f"Misspellings leaked into clean_vocab: {overlap_deny}"
    short_words = [w for w in clean_vocab if len(w) <= 2]
    assert len(short_words) <= 55, f"Too many junk <=2-char words in clean_vocab: {len(short_words)}"
    for must_have in ("the", "definitely", "tomorrow", "don't", "can't", "schedule", "sumire", "kotlin"):
        assert must_have in clean_vocab, f"Missing expected clean word: {must_have}"
    print(f"[4] Clean EN lexicon: {len(clean_vocab):,} words (<=2ch={len(short_words)}), 0 deny-list hits: PASSED")

    # Gold 600 check
    gold_en = build_gold_en_300()
    gold_ro = build_gold_ro_300()
    assert len(gold_en) == 300 and len(gold_ro) == 300
    for g in gold_en:
        passes = decompose_to_passes(g["src"], g["tgt"], max_passes=2)
        assert passes is not None, f"EN Gold not representable in <=2 passes: {g}"
    for g in gold_ro:
        passes = decompose_to_passes(g["src"], g["tgt"], max_passes=2)
        assert passes is not None, f"RO Gold not representable in <=2 passes: {g}"
        if g["src"] != g["tgt"]:
            assert romaji_to_kana(g["src"]) != romaji_to_kana(g["tgt"]), f"RO Gold equiv kana typo: {g}"
    print("[5] Gold 600 (EN 300 + RO 300) validity & <=2-pass representability: PASSED")

    # 20,000 dynamic noise stress test
    high_freq_en = frozenset(list(sorted(clean_vocab))[:30_000])
    en_prefix = frozenset(w[:k] for w in high_freq_en for k in range(2, min(len(w), 8)))
    high_freq_kana = frozenset(["かわ", "かま", "なかの", "ながの", "たけだ", "たけた"])

    sample_words = [w for w in sorted(clean_vocab) if 3 <= len(w) <= 14][:5_000]
    for i in range(10_000):
        w = sample_words[i % len(sample_words)]
        ctx = "i_went_to" if i % 2 == 0 else ""
        res = generate_en_sample(w, ctx, rng, high_freq_en, en_prefix)
        assert res, "Empty EN noise sample"
        for sp in res:
            assert apply_qwerty_tags(sp.src, sp.tags) == sp.tgt
            if sp.src != sp.tgt and not sp.left_ctx and sp.src in high_freq_en:
                assert "'" in sp.tgt and sp.tgt.replace("'", "") == sp.src
            if sp.src != sp.tgt and not ("'" in sp.tgt and sp.tgt.replace("'", "") == sp.src):
                assert not (len(sp.src) < len(sp.tgt) and sp.tgt.startswith(sp.src)), f"Trailing EN omit: {sp}"

    for i in range(10_000):
        k = test_kanas[i % len(test_kanas)]
        res = generate_ro_sample(k, rng, high_freq_kana)
        assert res, "Empty RO noise sample"
        for sp in res:
            assert apply_qwerty_tags(sp.src, sp.tags) == sp.tgt
            if sp.src != sp.tgt:
                rk = romaji_to_kana(sp.src)
                assert rk != romaji_to_kana(sp.tgt)
                assert not (sp.src.startswith(sp.tgt) and sp.src[-1] not in "aiueo"), f"Trailing RO cons ins: {sp}"
                if len(sp.src) < len(sp.tgt) and len(rk) <= 2:
                    assert not all(("\u3041" <= ch <= "\u3096") or ch == "ー" for ch in rk), f"Short RO omit: {sp}"
    print("[6] Dynamic noise stress test (20,000 samples, 0 collisions, 100% round-trip): PASSED")

    # Leak guard check (including empty left_ctx exact match!)
    lg = EvalLeakGuard()
    lg.register_en_eval_pairs([("i_went_to", "school"), ("", "tomorrow")])
    lg.register_ro_eval_kana(["あしたのよていをかくにんする"])
    assert lg.is_en_leaked("i_went_to", "school")
    assert lg.is_en_leaked("", "tomorrow")
    assert not lg.is_en_leaked("see_you", "tomorrow")
    assert not lg.is_en_leaked("she_went_to", "work")
    assert lg.is_ro_leaked("あしたのよていをかくにんする")
    assert not lg.is_ro_leaked("きょうはいいおてんきですね")
    print("[7] EvalLeakGuard exact (incl. empty ctx) & N-gram check: PASSED")
    print("\nALL LOCAL UNIT & INTEGRATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
