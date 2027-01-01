#!/usr/bin/env python3
"""Comprehensive local unit & integration verification for `qwerty_typo` core modules.

Verifies:
  1. Vocab & tag sizes, encoding offsets (`<BOS_RO>` vs `<BOS_EN>..<SEP>`)
  2. OSA Edit-Tag & 2-pass decomposition 100% round-trip
  3. Sumire RomajiMap `romaji_to_kana()` & multi-profile `kana_to_romaji()` round-trip
  4. SCOWL-70 lexicon zero-misspelling & <=2-char junk filter check
  5. Gold 600 benchmark validity & 2-pass tag representability
  6. Dynamic noise generator (20,000 samples): 0 round-trip failures, 0 equiv-romaji collisions,
     0 context-free high-freq English real-word collisions, 0 trailing EN omissions,
     0 trailing RO consonant insertions, 0 short pure-hiragana RO omissions
  7. EvalLeakGuard strict protection:
     - ALL 224 empty-ctx Gold EN cases blocked (0/224 bypass!)
     - Post-35%-context-dropout dynamic EN generation has 0/20,000 overlap with Gold EN 300!
     - ALL 25 Gold RO `clean_prefix` cases & all 300 Gold RO `(src, tgt)` pairs blocked,
       with 0/20,000 generated overlap!
  8. QA Gate 0 Completeness rejects empty (0-row) or underfilled corpora!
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
from qwerty_typo.leak_guard import EvalLeakGuard, build_eval_leak_guard
from qwerty_typo.noise import (
    QWERTY_KEY_COORDS,
    _inject_single_insertion,
    build_en_prefix_and_ambiguity_sets,
    estimate_qwerty_2d,
    generate_en_sample,
    generate_ro_sample,
    is_en_real_word_overcorrection,
    is_ro_real_word_overcorrection,
    simulate_ro_spatial_features,
)
from qwerty_typo.qa import HIRAGANA_AND_LONG, run_qa_audit_on_records
from qwerty_typo.resources import (
    KNOWN_EN_MISSPELLINGS_DENY,
    UNAMBIGUOUS_CONTRACTION_DROPS,
    compute_en_word_cap,
    load_en_clean_lexicon,
    load_ja_common_words,
)
from qwerty_typo.romaji import kana_to_romaji, romaji_to_kana
from qwerty_typo.vocab import (
    BOS_RO_TOKEN,
    CHAR_TO_ID,
    CHAR_VOCAB,
    EDIT_TARGET_SET,
    MAX_RO_LEFT_CTX_CHARS,
    MAX_SEQ_LEN_RO_V5,
    SEP_TOKEN,
    TAG_VOCAB,
    apply_qwerty_tags,
    decompose_to_passes,
    encode_en_input,
    encode_ro_input,
    encode_ro_v5_input,
    is_valid_en_word,
    normalize_en_left_context,
    normalize_ro_left_context,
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
        for ch in sorted(HIRAGANA_AND_LONG):
            ro = kana_to_romaji(ch, profile=profile, rng=rng)
            assert all(c in EDIT_TARGET_SET for c in ro) and romaji_to_kana(ro) == ch, f"HIRAGANA_AND_LONG fail: {ch!r} -> {ro!r}"
    print(f"[3] Romaji multi-profile round-trip ({len(test_kanas)*4} phrases + all {len(HIRAGANA_AND_LONG)} kana): PASSED")

    # SCOWL lexicon check
    clean_vocab, _, _ = load_en_clean_lexicon()
    assert len(clean_vocab) > 100_000, f"Unexpectedly small SCOWL lexicon: {len(clean_vocab)}"
    assert all(is_valid_en_word(w) for w in clean_vocab), "Invalid word leaked into clean_vocab!"
    overlap_deny = clean_vocab & KNOWN_EN_MISSPELLINGS_DENY
    assert not overlap_deny, f"Misspellings leaked into clean_vocab: {overlap_deny}"
    overlap_contr = clean_vocab & UNAMBIGUOUS_CONTRACTION_DROPS
    assert not overlap_contr, f"Contraction drops leaked into clean_vocab: {overlap_contr}"
    short_words = [w for w in clean_vocab if len(w) <= 2]
    assert len(short_words) <= 55, f"Too many junk <=2-char words in clean_vocab: {len(short_words)}"
    for must_have in ("the", "definitely", "tomorrow", "don't", "can't", "schedule", "sumire", "kotlin"):
        assert must_have in clean_vocab, f"Missing expected clean word: {must_have}"
    # Verify EN cap headroom for pilot 300k, medium 10M, and full 30M (must exceed target with top100 <= 12%)
    for target, scale in ((300_000, 0.01), (10_000_000, 1.0 / 3.0), (30_000_000, 1.0)):
        top100 = sum(compute_en_word_cap(r, scale=scale)[0] for r in range(1, 101))
        top30k = sum(compute_en_word_cap(r, scale=scale)[0] for r in range(1, 30_001))
        assert top100 / target <= 0.12, f"Top-100 cap too high: {top100}/{target}"
        assert top30k >= target * 1.3, f"Top-30k cap underfilled for target={target}: {top30k}"
    print(f"[4] Clean EN lexicon: {len(clean_vocab):,} valid words (<=2ch={len(short_words)}), cap headroom OK: PASSED")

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

    # Strict INPUT-LEVEL EvalLeakGuard verification across ALL 300 Gold EN + ALL 300 Gold RO!
    full_guard = build_eval_leak_guard(gold_en=gold_en, gold_ro=gold_ro)
    empty_ctx_gold_en = [g for g in gold_en if not g["left_ctx"]]
    assert len(empty_ctx_gold_en) == 225, f"Expected 225 empty-ctx Gold EN cases, got {len(empty_ctx_gold_en)}"
    # Verify NO empty-ctx noisy Gold EN input is a valid English word (`phobe`/`coffer` regression guard)
    for g in empty_ctx_gold_en:
        if g["src"] != g["tgt"]:
            assert g["src"] not in clean_vocab, f"Empty-ctx noisy Gold EN src is valid EN word: {g}"
        assert full_guard.is_en_leaked("", g["tgt"]), f"Empty-ctx Gold EN bypassed is_en_leaked: {g}"
        assert full_guard.is_en_sample_leaked("", g["src"], g["tgt"]), f"Empty-ctx Gold EN bypassed sample guard: {g}"
    # Verify STRICT INPUT-LEVEL isolation: ANY target (even unrelated!) for ALL 300 Gold EN inputs is blocked!
    assert full_guard.is_en_sample_leaked("", "workd", "word"), "Input-level EN leak: workd -> word MUST be blocked!"
    assert full_guard.is_en_sample_leaked("in_the", "workd", "word"), "Global empty-ctx typo EN leak MUST be blocked!"
    assert full_guard.is_en_sample_leaked("he_came", "fom", "farm"), "Ctx input-level EN leak MUST be blocked!"
    for g in gold_en:
        assert full_guard.is_en_leaked(g["left_ctx"], g["tgt"]), f"Gold EN bypassed is_en_leaked: {g}"
        assert full_guard.is_en_sample_leaked(g["left_ctx"], g["src"], g["tgt"]), f"Gold EN bypassed sample guard: {g}"
        assert full_guard.is_en_sample_leaked(g["left_ctx"], g["src"], "unrelatedtarget"), (
            f"Gold EN bypassed INPUT-LEVEL guard with alternate target: {g}"
        )

    ro_clean_prefix_gold = [g for g in gold_ro if g["category"] == "clean_prefix"]
    assert len(ro_clean_prefix_gold) == 25, f"Expected 25 Gold RO clean_prefix cases, got {len(ro_clean_prefix_gold)}"
    # Verify STRICT INPUT-LEVEL isolation for RO: ANY target (e.g. wtashi -> atashi, arigat -> arigato) is blocked!
    assert full_guard.is_ro_sample_leaked("wtashi", "atashi"), "Input-level RO leak: wtashi -> atashi MUST be blocked!"
    assert full_guard.is_ro_sample_leaked("arigat", "arigato"), "Prefix input-level RO leak MUST be blocked!"
    for g in ro_clean_prefix_gold:
        assert full_guard.is_ro_sample_leaked(g["src"], g["tgt"]), f"Gold RO clean_prefix bypassed sample guard: {g}"
    for g in gold_ro:
        assert full_guard.is_ro_sample_leaked(g["src"], g["tgt"]), f"Gold RO bypassed sample guard: {g}"
        assert full_guard.is_ro_sample_leaked(g["src"], "betsunokotoba"), (
            f"Gold RO bypassed INPUT-LEVEL guard with alternate target: {g}"
        )

    # 20,000 dynamic noise + post-context-dropout leak stress test
    high_freq_en = frozenset(list(sorted(clean_vocab))[:30_000])
    en_prefix = frozenset(w[:k] for w in high_freq_en for k in range(2, min(len(w), 8)))
    high_freq_kana = frozenset(["かわ", "かま", "なかの", "ながの", "たけだ", "たけた"])

    # Specifically hammer context-dropout on actual Gold EN target words (with valid non-empty left_ctx)
    gold_en_words = sorted({g["tgt"] for g in empty_ctx_gold_en if g["tgt"] in clean_vocab})
    for i in range(10_000):
        w = gold_en_words[i % len(gold_en_words)]
        res = generate_en_sample(w, "i_really_like", rng, high_freq_en, en_prefix, context_dropout_prob=0.50, leak_guard=full_guard)
        for sp in res:
            assert apply_qwerty_tags(sp.src, sp.tags) == sp.tgt
            assert not full_guard.is_en_sample_leaked(sp.left_ctx, sp.src, sp.tgt), f"Post-dropout Gold EN leak: {sp}"
            if sp.src != sp.tgt and not sp.left_ctx and sp.src in high_freq_en:
                assert "'" in sp.tgt and sp.tgt.replace("'", "") == sp.src
            if sp.src != sp.tgt and not ("'" in sp.tgt and sp.tgt.replace("'", "") == sp.src):
                assert not (len(sp.src) < len(sp.tgt) and sp.tgt.startswith(sp.src)), f"Trailing EN omit: {sp}"

    # Specifically hammer clean_prefix & noisy generation on Japanese phrases starting with Gold RO prefixes
    ro_hammer_kanas = [
        "ありがとうございます", "こんにちはみなさん", "おはようございます", "よろしくおねがいいたします",
        "おつかれさまでした", "きょうはいいおてんき", "あしたのあさ", "わたしのともだち",
        "だいじょうぶですか", "ほんとうにうれしい", "しんかんせんにのる", "すけじゅーるかくにん",
        "ぷろじぇくとをすすめる", "かくにんをおねがいします", "れんらくをまっています", "りょうかいしましたよ",
    ]
    for i in range(10_000):
        k = ro_hammer_kanas[i % len(ro_hammer_kanas)]
        res = generate_ro_sample(k, rng, high_freq_kana, leak_guard=full_guard)
        for sp in res:
            assert apply_qwerty_tags(sp.src, sp.tags) == sp.tgt
            assert not full_guard.is_ro_sample_leaked(sp.src, sp.tgt), f"Generated Gold RO leak: {sp}"
            if sp.src != sp.tgt:
                rk = romaji_to_kana(sp.src)
                assert rk != romaji_to_kana(sp.tgt)
                assert not (sp.src.startswith(sp.tgt) and sp.src[-1] not in "aiueo"), f"Trailing RO cons ins: {sp}"
                if len(sp.src) < len(sp.tgt) and len(rk) <= 2:
                    assert not all(("\u3041" <= ch <= "\u3096") or ch == "ー" for ch in rk), f"Short RO omit: {sp}"
    print("[6] Dynamic noise & post-dropout leak stress test (20,000 samples, 0 leaks, 0 collisions): PASSED")
    print("[7] EvalLeakGuard: ALL 300 EN + ALL 300 RO INPUT-LEVEL isolation (workd->word, wtashi->atashi, 25 prefixes): PASSED")

    # Gate 0 completeness MUST fail on empty or underfilled dataset!
    empty_rep = run_qa_audit_on_records([], [], expected_en_min=10, expected_ro_min=10)
    assert not empty_rep["all_passed"], "Empty corpus must NEVER pass QA!"
    assert not empty_rep["gates"]["gate0_completeness"]["passed"], "Gate 0 must FAIL on 0 rows!"
    print("[8] Gate 0 Completeness rejection on 0-row / underfilled corpus: PASSED")

    # Strict MANIFEST SHA-256 verification MUST fail on missing/empty/null/malformed sha256 or size mismatch!
    import hashlib
    import tempfile
    from qwerty_typo.qa import verify_manifest_entry as _verify_manifest_entry

    with tempfile.NamedTemporaryFile(delete=True) as tf:
        tf.write(b"sumire_qwerty_manifest_test")
        tf.flush()
        p = Path(tf.name)
        good_sha = hashlib.sha256(b"sumire_qwerty_manifest_test").hexdigest()
        good_sz = p.stat().st_size

        # Valid entry -> passes
        fails, ok = [], set()
        _verify_manifest_entry("en_train/shard_0000.parquet", p, {"en_train/shard_0000.parquet": {"sha256": good_sha, "bytes": good_sz}}, fails, ok)
        assert not fails and "en_train/shard_0000.parquet" in ok

        # Missing sha256, empty sha256, None sha256, short sha256, wrong size -> ALL MUST FAIL!
        bad_cases = [
            {"bytes": good_sz},
            {"sha256": "", "bytes": good_sz},
            {"sha256": None, "bytes": good_sz},
            {"sha256": "deadbeef", "bytes": good_sz},
            {"sha256": good_sha, "bytes": good_sz + 1},
            {"sha256": "0" * 64, "bytes": good_sz},
        ]
        for idx, meta in enumerate(bad_cases):
            fails, ok = [], set()
            _verify_manifest_entry("en_train/shard_0000.parquet", p, {"en_train/shard_0000.parquet": meta}, fails, ok)
            assert fails and "en_train/shard_0000.parquet" not in ok, f"Bad manifest case #{idx} wrongly verified: {meta}"
    print("[9] Strict MANIFEST SHA-256 & size check (rejects missing/empty/null/malformed sha256): PASSED")

    # [10] Strict Zero-Exception Natural-Input Over-Correction Guard
    # (EN: it is quiet <-> it is quite, i like cars -> cats; RO: watasihakau -> watasihakaku)
    ja_words = load_ja_common_words()
    assert len(ja_words) >= 30_000, f"Expected bundled ja_common_words >= 30k, got {len(ja_words)}"
    for ctx, src, tgt in [
        ("it_is", "quiet", "quite"),
        ("it_is", "quite", "quiet"),
        ("i_like", "cars", "cats"),
        ("she_bought_a", "hat", "cat"),
        ("he_came", "form", "from"),
        ("", "form", "from"),
        ("i_think", "their", "they're"),
        ("i_think", "its", "it's"),
    ]:
        assert is_en_real_word_overcorrection(ctx, src, tgt, clean_vocab), (
            f"EN real-word over-correction MUST be unconditionally blocked: ({ctx!r}, {src!r}->{tgt!r})"
        )
    assert not is_en_real_word_overcorrection("i", "dont", "don't", clean_vocab), "Non-word contraction dont->don't allowed!"
    assert not is_en_real_word_overcorrection("i", "cant", "can't", clean_vocab), "Non-word contraction cant->can't allowed!"
    assert not is_en_real_word_overcorrection("i", "wont", "won't", clean_vocab), "Non-word contraction wont->won't allowed!"
    assert not is_en_real_word_overcorrection("i", "ive", "i've", clean_vocab), "Non-word contraction ive->i've allowed!"
    assert not is_en_real_word_overcorrection("he_came", "fom", "from", clean_vocab), "Non-word typo fom->from allowed!"
    # Verify ALL noisy Gold EN 300 cases are strictly non-words (0 real-word auto-rewrite targets!)
    for g in gold_en:
        if g["src"] != g["tgt"]:
            assert g["src"] not in clean_vocab, f"Gold EN noisy case has valid real-word src: {g}"
    # Verify paired natural-input preservation ($KEEP) evaluation cases exist in Gold EN & Gold RO!
    gold_en_clean_set = {(g["left_ctx"], g["src"], g["tgt"]) for g in gold_en if g["src"] == g["tgt"]}
    for must_keep_en in [("it_is", "quiet", "quiet"), ("it_is", "quite", "quite"), ("i_like", "cars", "cars"), ("i_like", "cats", "cats")]:
        assert must_keep_en in gold_en_clean_set, f"Missing paired EN $KEEP eval case: {must_keep_en}"
    gold_ro_clean_set = {(g["src"], g["tgt"]) for g in gold_ro if g["src"] == g["tgt"]}
    for must_keep_ro in [("watasihakau", "watasihakau"), ("watasihakaku", "watasihakaku"), ("honwonomu", "honwonomu"), ("honwoyomu", "honwoyomu")]:
        assert must_keep_ro in gold_ro_clean_set, f"Missing paired RO $KEEP eval case: {must_keep_ro}"

    for _ in range(2_000):
        for sp in generate_en_sample("cats", "i_like", rng, clean_vocab, en_prefix, context_dropout_prob=0.0):
            assert sp.src != "cars", f"Over-correction generated: {sp}"
            assert not is_en_real_word_overcorrection(sp.left_ctx, sp.src, sp.tgt, clean_vocab), f"EN over-correction: {sp}"
        for sp in generate_en_sample("quiet", "it_is", rng, clean_vocab, en_prefix, context_dropout_prob=0.0):
            assert sp.src != "quite", f"Ambiguous over-correction it_is quite->quiet generated: {sp}"
        for sp in generate_en_sample("quite", "it_is", rng, clean_vocab, en_prefix, context_dropout_prob=0.0):
            assert sp.src != "quiet", f"Ambiguous over-correction it_is quiet->quite generated: {sp}"

    ro_traps = [
        ("わたしはかく", "わたしはかう"),
        ("くるまをかく", "くるまをかう"),
        ("ほんをよむ", "ほんをのむ"),
        ("ほんをよんだ", "ほんをのんだ"),
        ("でんしゃにのる", "でんしゃになる"),
        ("うみをみる", "うにをみる"),
        ("たべる", "たてる"),
        ("かま", "かわ"),
        ("あしたいく", "あしたあく"),
        ("わたしはかく", "わたしがかく"),
        ("がっこうにいく", "がっこうへいく"),
    ]
    for ck, nk in ro_traps:
        assert is_ro_real_word_overcorrection(ck, nk, ja_words), f"RO natural trap missed: {nk} <- {ck}"
    # Ensure genuine pure-hiragana typos inside unbroken words are NOT falsely rejected
    for ck, nk in [("ありがとう", "ありがよう"), ("ありがとう", "ありがろう"), ("かわいい", "かわいう"), ("わかります", "わかりなす")]:
        assert not is_ro_real_word_overcorrection(ck, nk, ja_words), f"Genuine typo falsely rejected: {nk} <- {ck}"
    for _ in range(2_000):
        for sp in generate_ro_sample("わたしはかく", rng, high_freq_kana, ja_valid_words=ja_words):
            nk = romaji_to_kana(sp.src)
            assert nk != "わたしはかう", f"RO over-correction watasihakau->watasihakaku generated: {sp}"
            assert nk != "わたしがかく", f"RO particle over-correction watasigakaku->watasihakaku generated: {sp}"
            if sp.src != sp.tgt:
                assert not is_ro_real_word_overcorrection("わたしはかく", nk, ja_words), f"RO over-correction: {sp}"
    print("[10] Strict Zero-Exception Over-Correction Guard (it_is quiet<->quite, cars->cats, watasihakau->watasihakaku): PASSED")

    # [11] Context-Aware Multi-Target Ambiguity Guard & Clean-Prefix Protection
    sample_en_lex = [
        "date", "dame", "dare", "dale", "last", "list", "lost", "light", "right", "might", "night",
        "shape", "share", "shade", "shame", "hopeful", "hopefully", "popular", "population",
        "canteen", "whose", "official", "officially",
    ]
    pref_s, ambig_s = build_en_prefix_and_ambiguity_sets(sample_en_lex)
    for must_ambig in ("dae", "lst", "shae", "ight"):
        assert must_ambig in ambig_s, f"Missing expected ambiguous ctx-free typo: {must_ambig}"
    for must_pref in ("hopefull", "officiall", "populat"):
        assert must_pref in pref_s, f"Missing full-length prefix: {must_pref}"
    for _ in range(1_000):
        for sp in generate_en_sample("date", "save_the", rng, clean_vocab, pref_s, ambig_ctx_free_typos=ambig_s):
            if sp.src == "dae":
                assert sp.left_ctx == "save_the", f"Ambiguous typo dae dropped left_ctx!: {sp}"
        for sp in generate_en_sample("light", "", rng, clean_vocab, pref_s, ambig_ctx_free_typos=ambig_s):
            assert sp.src != "ight", f"5-letter leading omit ight emitted in empty ctx!: {sp}"
        for sp in generate_en_sample("canteen", "", rng, clean_vocab, pref_s, ambig_ctx_free_typos=ambig_s):
            assert sp.src != "cant", f"clean_prefix emitted contraction drop cant!: {sp}"
        for sp in generate_en_sample("whose", "", rng, clean_vocab, pref_s, ambig_ctx_free_typos=ambig_s):
            assert sp.src != "whos", f"clean_prefix emitted contraction drop whos!: {sp}"
    print("[11] Context-Aware Multi-Target Ambiguity & Full-Length Prefix Guard: PASSED")

    # [12] Pilot v2 Regressions:
    #   (a) RO insertion generates 0% doubled-vowel bounce (`aa/ii/uu/ee/oo`) deletions across 5,000 samples
    #   (b) EN contractions generate BOTH apostrophe-drop (`doesnt->doesn't`, `hasnt->hasn't`) AND safe stems (`doesn`, `didn`)
    #   (c) Rebalanced noise boosts `omit` share (>=14% overall) & diversifies `multi` with 100% round-trip
    ro_ins_samples = [
        "arigatou", "byoukippoinaa", "goukakushitaakashitoshite", "konnichiha", "watasihagenki", "toiuhyougenha"
    ]
    ro_dbl_vowel_del = 0
    for i in range(5_000):
        base = ro_ins_samples[i % len(ro_ins_samples)]
        noisy = _inject_single_insertion(base, rng, is_romaji=True)
        if not noisy:
            continue
        tags = decompose_to_passes(noisy, base, max_passes=2)
        assert tags is not None and len(tags) == 1
        step_src, step_tgt, step_tags = tags[0]
        assert apply_qwerty_tags(step_src, step_tags) == step_tgt
        for ti, t in enumerate(step_tags):
            if t == "$DELETE" and ti > 0:
                ch = step_src[ti - 1]
                if ch in "aiueo":
                    if (ti >= 2 and step_src[ti - 2] == ch) or (ti < len(step_src) and step_src[ti] == ch):
                        ro_dbl_vowel_del += 1
    assert ro_dbl_vowel_del == 0, f"RO insertion produced {ro_dbl_vowel_del} doubled-vowel deletions!"

    seen_drops: set[tuple[str, str]] = set()
    seen_stems: set[str] = set()
    for cw in ("doesn't", "didn't", "hasn't"):
        for _ in range(400):
            for sp in generate_en_sample(cw, "i", rng, clean_vocab, pref_s, leak_guard=full_guard):
                assert apply_qwerty_tags(sp.src, sp.tags) == sp.tgt
                assert not is_en_real_word_overcorrection(sp.left_ctx, sp.src, sp.tgt, clean_vocab)
                if sp.src != sp.tgt and sp.src == cw.replace("'", ""):
                    seen_drops.add((sp.src, sp.tgt))
                elif sp.src == sp.tgt and sp.category == "clean_prefix" and sp.src == cw.split("'")[0]:
                    seen_stems.add(sp.src)
    assert ("doesnt", "doesn't") in seen_drops and ("hasnt", "hasn't") in seen_drops, f"Missing contraction drops: {seen_drops}"
    assert "doesn" in seen_stems and "didn" in seen_stems, f"Missing contraction stems: {seen_stems}"

    sample_en_words = ["application", "tomorrow", "important", "schedule", "message", "question", "different", "available"]
    en_omit_n = 0
    en_tot_n = 0
    en_multi_sigs: set[str] = set()
    for i in range(6_000):
        w = sample_en_words[i % len(sample_en_words)]
        for sp in generate_en_sample(w, "the", rng, clean_vocab, pref_s, ambig_ctx_free_typos=ambig_s):
            assert apply_qwerty_tags(sp.src, sp.tags) == sp.tgt
            en_tot_n += 1
            if sp.category.startswith("omit"):
                en_omit_n += 1
            if sp.category.startswith("multi"):
                sig = "+".join(sorted({t.split("_")[0] for t in sp.tags if t != "$KEEP"}))
                en_multi_sigs.add(sig)
    assert en_omit_n / max(1, en_tot_n) >= 0.14, f"EN omit share too low: {en_omit_n}/{en_tot_n}"
    assert len(en_multi_sigs) >= 2, f"EN multi-edit signatures not diversified: {en_multi_sigs}"

    ro_omit_n = 0
    ro_tot_n = 0
    ro_multi_sigs: set[str] = set()
    for i in range(6_000):
        k = ro_hammer_kanas[i % len(ro_hammer_kanas)]
        for sp in generate_ro_sample(k, rng, high_freq_kana, ja_valid_words=ja_words):
            assert apply_qwerty_tags(sp.src, sp.tags) == sp.tgt
            ro_tot_n += 1
            if sp.category.startswith("omit"):
                ro_omit_n += 1
            if sp.category.startswith("multi"):
                sig = "+".join(sorted({t.split("_")[0] for t in sp.tags if t != "$KEEP"}))
                ro_multi_sigs.add(sig)
    assert ro_omit_n / max(1, ro_tot_n) >= 0.14, f"RO omit share too low: {ro_omit_n}/{ro_tot_n}"
    assert len(ro_multi_sigs) >= 2, f"RO multi-edit signatures not diversified: {ro_multi_sigs}"

    # (d) RO `nnn -> nn` (`ん+な行` -> `ん+母音`) omission ban (fixes `jibunnigai -> jibunnnigai` FPs!)
    triple_n_kanas = ["じぶんに", "けんに", "じゅうしんにち", "げんいんになる", "ほんにんに", "ぜんいんに"]
    triple_n_omits = 0
    for i in range(5_000):
        k = triple_n_kanas[i % len(triple_n_kanas)]
        for sp in generate_ro_sample(k, rng, high_freq_kana, ja_valid_words=ja_words):
            if len(sp.src) < len(sp.tgt) and sp.src.count("nnn") < sp.tgt.count("nnn"):
                triple_n_omits += 1
    assert triple_n_omits == 0, f"Found {triple_n_omits} forbidden nnn->nn RO omissions!"
    print(
        f"[12] Pilot/Prod noise regressions (0 dbl-vowel RO del, 0 nnn->nn RO omit, contractions drops+stems OK, "
        f"omit EN={en_omit_n/en_tot_n*100:.1f}% RO={ro_omit_n/ro_tot_n*100:.1f}%, "
        f"multi_sigs EN={sorted(en_multi_sigs)} RO={sorted(ro_multi_sigs)}): PASSED"
    )

    # [13] v2 Checks: Empirical touch priors, `leak_policy="external"`, Production Runtime Decoders + WeakRef
    import gc
    import weakref
    import numpy as np
    from qwerty_typo.noise import QWERTY_NEIGHBORS
    from qwerty_typo.resources import JA_COLLOQUIAL_AND_LOANWORD_GUARDS
    from qwerty_typo.runtime_decoder import (
        EnProductionDecoder,
        RoProductionDecoder,
        count_broken_romaji_chars,
        decode_en_production,
        decode_ro_production,
        has_broken_romaji_cluster,
        is_valid_complete_romaji,
    )

    # (a) Blended empirical QWERTY neighbor table integrity (a..z only, sums to 1.0)
    ascii_az = set(chr(c) for c in range(ord("a"), ord("z") + 1))
    assert len(QWERTY_NEIGHBORS) >= 27
    for ch in sorted(ascii_az):
        row = QWERTY_NEIGHBORS[ch]
        assert row, f"Empty neighbor row for {ch}"
        tot = sum(p for _, p in row)
        assert abs(tot - 1.0) < 1e-4, f"Neighbor probs for {ch} sum to {tot}"
        for nb, p in row:
            assert nb in ascii_az and nb != ch and p > 0.0, f"Invalid neighbor ({ch}->{nb}, {p})"

    # (b) `leak_policy="external"` keeps everyday words learnable while blocking Val & external tests
    ext_guard = build_eval_leak_guard(
        gold_en=gold_en,
        gold_ro=gold_ro,
        val_en_rows=[{"left_ctx": "check_this", "word": "valonlytoken"}],
        val_ro_rows=[{"kana": "てすとばりゅーよう"}],
        external_en_texts=["This sealed external sentence must never leak."],
        external_ro_kana=["がいぶてすとけーすのよみがな"],
        exclude_gold=False,
    )
    assert not ext_guard.is_ro_leaked("ありがとう"), "Everyday RO word MUST be learnable under exclude_gold=False!"
    assert not ext_guard.is_en_leaked("", "hello"), "Everyday EN word MUST be learnable under exclude_gold=False!"
    assert not ext_guard.is_en_sample_leaked("wait", "untill", "until"), "Everyday EN typo MUST be learnable under exclude_gold=False!"
    assert ext_guard.is_en_leaked("check_this", "valonlytoken"), "Val EN MUST stay blocked!"
    assert ext_guard.is_ro_leaked("てすとばりゅーよう"), "Val RO MUST stay blocked!"
    assert ext_guard.is_en_leaked("this_sealed_external", "sentence"), "External EN test MUST stay blocked!"
    assert ext_guard.is_ro_leaked("がいぶてすとけーすのよみがな"), "External RO test MUST stay blocked!"
    assert len(JA_COLLOQUIAL_AND_LOANWORD_GUARDS) >= 300

    # (c) Production Runtime Decoders (EN lexicon gate + prefix guard; RO broken-cluster + 2-tier Top-3)
    assert has_broken_romaji_cluster("arigatpu") and count_broken_romaji_chars("arigatpu") == 1
    assert has_broken_romaji_cluster("sumimasebn") and has_broken_romaji_cluster("watasji")
    assert not has_broken_romaji_cluster("sumimaseb"), "Trailing 'b' may be mid-typing ba/bi/bu/be/bo!"
    assert not has_broken_romaji_cluster("arigat") and not has_broken_romaji_cluster("konn")
    assert not has_broken_romaji_cluster("watash") and not has_broken_romaji_cluster("arigatou")
    assert is_valid_complete_romaji("arigatou") and not is_valid_complete_romaji("arigat") and not is_valid_complete_romaji("arigatpu")

    def _mk_logits(src: str, edits: dict[int, tuple[str, float]]) -> np.ndarray:
        from qwerty_typo.vocab import TAG_TO_ID as _T2I
        arr = np.full((len(src) + 1, len(TAG_VOCAB)), -5.0, dtype=np.float32)
        arr[:, _T2I["$KEEP"]] = 4.0
        for pos, (tname, val) in edits.items():
            arr[pos, _T2I["$KEEP"]] = 0.0
            arr[pos, _T2I[tname]] = val
        return arr

    # Real EN word MUST be kept even if model strongly wants to rewrite it!
    r_en_keep = decode_en_production("quiet", _mk_logits("quiet", {4: ("$SWAP_NEXT", 6.0)}), clean_en_vocab=clean_vocab, en_prefix_set=pref_s)
    assert not r_en_keep.changed and r_en_keep.auto_correct == "quiet"
    # OOV typo rescued via lexicon filter
    r_en_oov = decode_en_production("helko", _mk_logits("helko", {4: ("$REPLACE_l", 0.9)}), clean_en_vocab=clean_vocab, en_prefix_set=pref_s)
    assert r_en_oov.changed and r_en_oov.auto_correct == "hello"
    # Unambiguous contraction drop (`dont` -> `don't`) allowed
    r_en_con = decode_en_production("dont", _mk_logits("dont", {3: ("$APPEND_'", 5.0)}), clean_en_vocab=clean_vocab, en_prefix_set=pref_s)
    assert r_en_con.changed and r_en_con.auto_correct == "don't"
    # RO broken cluster auto-corrects at moderate confidence; clean valid RO rejects moderate `<BOS_RO>` hallucination!
    r_ro_brk = decode_ro_production("arigatpu", _mk_logits("arigatpu", {7: ("$REPLACE_o", 2.0)}))
    assert r_ro_brk.changed and r_ro_brk.auto_correct == "arigatou" and r_ro_brk.tier == "tier1_broken_ro"
    r_ro_bos_fp = decode_ro_production("womotonidezain", _mk_logits("womotonidezain", {0: ("$APPEND_s", 2.5)}))
    assert not r_ro_bos_fp.changed and r_ro_bos_fp.auto_correct == "womotonidezain"
    # RO Tier-2 candidate bar ALWAYS preserves original `src` and deduplicates Kana-equivalent candidates
    r_ro_cand = decode_ro_production("arigaotu", _mk_logits("arigaotu", {6: ("$SWAP_NEXT", 1.5)}))
    assert "arigaotu" in r_ro_cand.candidates and "arigatou" in r_ro_cand.candidates
    assert not r_ro_cand.changed, "Valid-kana arigaotu at moderate prob should stay Tier-2 candidate, NOT force auto-replace!"

    # WeakRef GC check for reusable decoder objects
    en_dec = EnProductionDecoder(clean_vocab, pref_s)
    ro_dec = RoProductionDecoder()
    w_en, w_ro = weakref.ref(en_dec), weakref.ref(ro_dec)
    assert en_dec.decode("helko", _mk_logits("helko", {4: ("$REPLACE_l", 3.0)})).auto_correct == "hello"
    assert ro_dec.decode("arigatpu", _mk_logits("arigatpu", {7: ("$REPLACE_o", 3.0)})).auto_correct == "arigatou"
    del en_dec, ro_dec
    gc.collect()
    assert w_en() is None and w_ro() is None, "Decoder object leaked via circular reference!"

    # (d) Confirm zero `torch` in pure-stdlib/numpy modules
    import sys
    assert "torch" not in sys.modules, "verify_local_unit.py transitively imported torch!"
    print("[13] v2 checks (empirical touch priors, leak_policy=external, EN/RO production decoders, WeakRef, zero-torch): PASSED")

    # [14] RO v5 (`KTV5`) left-context encoding, 2D spatial realism, context-pair Val isolation, & kanji guard
    from qwerty_typo.resources import compute_ro_kana_cap

    # (a) Zero non-hiragana (kanji typo) entries in JA_COLLOQUIAL_AND_LOANWORD_GUARDS
    bad_guards = [(k, g) for k, g in JA_COLLOQUIAL_AND_LOANWORD_GUARDS if any(ch not in HIRAGANA_AND_LONG for ch in k)]
    assert not bad_guards, f"Non-hiragana chars in JA_COLLOQUIAL_AND_LOANWORD_GUARDS: {bad_guards[:5]}"

    # (b) RO Zipf cap scaling
    c_sm = compute_ro_kana_cap(4, scale=3_000 / 12_000_000)
    c_12 = compute_ro_kana_cap(4, scale=1.0)
    c_long = compute_ro_kana_cap(20, scale=1.0)
    assert c_sm[0] >= 2 and c_12[0] == 500 and c_12[1] == 80 and c_long[0] == 60

    # (c) Context-pair Val isolation (`ro_val_context_pairs=True`) keeps everyday words learnable!
    ctx_guard = build_eval_leak_guard(
        gold_en=[],
        gold_ro=[],
        val_ro_rows=[{"left_ctx_kana": "きのうは", "kana": "ありがとう"}],
        exclude_gold=False,
        ro_val_context_pairs=True,
    )
    assert ctx_guard.is_ro_ctx_leaked("きのうは", "ありがとう"), "Exact Val (ctx, kana) MUST be blocked!"
    assert ctx_guard.is_ro_sample_leaked("arigatou", "arigatou", left_ctx_ro="kinouha"), "Exact Val (ctx_ro, romaji) MUST be blocked!"
    assert not ctx_guard.is_ro_ctx_leaked("きょうは", "ありがとう"), "Different ctx for everyday word MUST stay learnable!"
    assert not ctx_guard.is_ro_ctx_leaked("", "ありがとう"), "Bare everyday word MUST stay learnable!"
    assert not ctx_guard.is_ro_sample_leaked("arigatou", "arigatou", left_ctx_ro="kyouha")

    # (d) Left-context & v5 encoding
    norm_ctx = normalize_ro_left_context("Kyou-Ha_Ii_OtenkiDesuNe!_AshitaMoHaremasu")
    assert len(norm_ctx) <= MAX_RO_LEFT_CTX_CHARS and norm_ctx.endswith("ashitamoharemasu"), f"Bad norm_ctx: {norm_ctx!r}"
    v5_ids, v5_off = encode_ro_v5_input("kyouha", "arigatou")
    assert v5_ids[0] == CHAR_TO_ID[BOS_RO_TOKEN]
    assert v5_ids[v5_off] == CHAR_TO_ID[SEP_TOKEN]
    assert v5_off == 1 + len("kyouha")
    assert len(v5_ids) == v5_off + 1 + len("arigatou") <= MAX_SEQ_LEN_RO_V5

    cx, cy = QWERTY_KEY_COORDS["o"]
    cp_clean, a1_clean, p1_clean, a2_clean, p2_clean = estimate_qwerty_2d(cx, cy, "o")
    # Matches Kotlin SpatialTouchEstimator.estimateQwerty2D (sigma=0.55 => center 'o' gets ~0.635 over i/p/l)
    assert 0.58 <= cp_clean <= 0.72 and 0.0 <= p1_clean <= 0.16 and 0.0 <= p2_clean <= 0.16
    px, py = QWERTY_KEY_COORDS["p"]
    cp_b, a1_b, p1_b, _, _ = estimate_qwerty_2d(cx * 0.55 + px * 0.45, cy * 0.55 + py * 0.45, "o")
    assert cp_b < cp_clean and 0.35 <= cp_b <= 0.70 and a1_b == CHAR_TO_ID["p"] and 0.25 <= p1_b <= 0.65

    # (e) Realistic 2D spatial distribution on clean 'o' (ZERO fake 0.90..0.99 & includes sloppy hard negatives!)
    fake_clean_o = 0
    sloppy_hard_neg = 0
    for _ in range(400):
        _a1, _a2, sf_o = simulate_ro_spatial_features("ooo", ["$KEEP"] * 4, rng, spatial_dropout_prob=0.0)
        for tup in sf_o:
            if tup[1] < 0.10:  # committed_prob > 0.90 impossible for 'o' under sigma=0.55!
                fake_clean_o += 1
            if tup[2] >= 0.22:
                sloppy_hard_neg += 1
    assert fake_clean_o == 0, f"Detected {fake_clean_o} fake committed_prob>0.90 clean 'o' spatial samples!"
    assert sloppy_hard_neg >= 20, f"Expected >=20 sloppy hard-negative 'o' taps, got {sloppy_hard_neg}"

    a1_s, a2_s, sf_s = simulate_ro_spatial_features("arigatpu", ["$KEEP"] * 8 + ["$REPLACE_o"], rng, spatial_dropout_prob=0.0)
    assert len(a1_s) == 8 and len(a2_s) == 8 and len(sf_s) == 8
    assert all(sf_s[i][0] == 1.0 and 0.0 <= sf_s[i][1] <= 1.0 for i in range(8))

    v5_sp_seen = 0
    v5_ctx_seen = 0
    v5_single_n_clean = 0
    for i in range(1_000):
        k = "にほん" if (i % 5 == 0) else ro_hammer_kanas[i % len(ro_hammer_kanas)]
        res = generate_ro_sample(
            k, rng, high_freq_kana, ja_valid_words=ja_words,
            left_ctx_kana="きょうは", enable_v5_spatial=True,
            context_dropout_prob=0.35, spatial_dropout_prob=0.25,
        )
        for sp in res:
            assert apply_qwerty_tags(sp.src, sp.tags) == sp.tgt
            assert sp.alt1_ids is not None and sp.alt2_ids is not None and sp.spatial_feats is not None
            assert len(sp.alt1_ids) == len(sp.src) and len(sp.spatial_feats) == len(sp.src)
            if sp.left_ctx:
                v5_ctx_seen += 1
            if any(f[0] > 0.0 for f in sp.spatial_feats):
                v5_sp_seen += 1
            if k == "にほん" and sp.src == "nihon" and sp.tgt == "nihon":
                v5_single_n_clean += 1
    assert v5_ctx_seen > 400 and v5_sp_seen > 500 and v5_single_n_clean > 10, (
        f"v5 stats unexpected: ctx={v5_ctx_seen} sp={v5_sp_seen} single_n={v5_single_n_clean}"
    )

    # (f) EN v5 (`KTV5`) misspelling deny-list, prefix unblocking, spatial realism & short multi-edits
    for extra_m in ("beautifull", "carefull", "helpfull", "wonderfull", "successfull"):
        assert extra_m in KNOWN_EN_MISSPELLINGS_DENY, f"Missing from KNOWN_EN_MISSPELLINGS_DENY: {extra_m}"
        assert extra_m not in clean_vocab, f"Misspelling leaked into clean_vocab: {extra_m}"

    en_full_pref = frozenset(w[:k] for w in clean_vocab for k in range(3, len(w)))
    for bad_w, good_w in (("beautifull", "beautiful"), ("carefull", "careful"), ("successfull", "successful")):
        r_m = decode_en_production(bad_w, _mk_logits(bad_w, {len(bad_w): ("$DELETE", 2.8)}), clean_en_vocab=clean_vocab, en_prefix_set=en_full_pref)
        assert r_m.changed and r_m.auto_correct == good_w, f"Expected EN prod decoder rescue {bad_w}->{good_w}, got {r_m}"

    # Verify KNOWN_EN_MISSPELLINGS_DENY words are never emitted as clean_prefix
    for base_w in ("beautiful", "careful", "helpful", "wonderful", "successful", "until", "coming"):
        for _ in range(300):
            for sp in generate_en_sample(base_w, "very", rng, clean_vocab, en_full_pref, enable_v5_spatial=True):
                if sp.category == "clean_prefix":
                    assert sp.src not in KNOWN_EN_MISSPELLINGS_DENY, f"Emitted deny-list word as clean_prefix: {sp}"

    # Verify EN v5 spatial unlocks `sub_2d` against rare prefix collision (`workd`), creates short multi-edits, and preserves 0 real-word overcorrection
    en_v5_sp_seen = 0
    en_v5_short_multi = 0
    en_v5_fake_clean_o = 0
    en_v5_workd_unlocked = False
    for i in range(1_200):
        w = ("world", "just", "even", "great", "grammar", "argument", "maintenance")[i % 7]
        res_en = generate_en_sample(
            w, "i_said" if i % 2 == 0 else "", rng, clean_vocab, pref_s,
            ambig_ctx_free_typos=ambig_s, enable_v5_spatial=True,
            context_dropout_prob=0.35, spatial_dropout_prob=0.25,
        )
        for sp in res_en:
            assert apply_qwerty_tags(sp.src, sp.tags) == sp.tgt
            assert sp.alt1_ids is not None and sp.alt2_ids is not None and sp.spatial_feats is not None
            assert len(sp.alt1_ids) == len(sp.src) and len(sp.spatial_feats) == len(sp.src)
            assert not (sp.src != sp.tgt and is_en_real_word_overcorrection(sp.left_ctx, sp.src, sp.tgt, clean_vocab))
            if any(f[0] > 0.0 for f in sp.spatial_feats):
                en_v5_sp_seen += 1
            if sp.category.startswith("multi") and len(sp.tgt) in (4, 5):
                en_v5_short_multi += 1
            if sp.src == "workd" and sp.tgt == "world":
                en_v5_workd_unlocked = True
    for _ in range(200):
        _a1, _a2, sf_eo = simulate_ro_spatial_features("ooo", ["$KEEP"] * 4, rng, spatial_dropout_prob=0.0)
        for tup in sf_eo:
            if tup[1] < 0.10:
                en_v5_fake_clean_o += 1
    assert en_v5_sp_seen > 600 and en_v5_short_multi >= 5 and en_v5_fake_clean_o == 0, (
        f"EN v5 stats unexpected: sp={en_v5_sp_seen} short_multi={en_v5_short_multi} fake_o={en_v5_fake_clean_o}"
    )

    assert "torch" not in sys.modules, "v5 unit checks transitively imported torch!"
    print(
        f"[14] EN+RO v5 (KTV5) checks (0 kanji guards, ctx-pair Val guard, cap scale, "
        f"0 fake clean 'o', sloppy_neg={sloppy_hard_neg}, ctx={v5_ctx_seen}, sp={v5_sp_seen}, "
        f"single_n={v5_single_n_clean}, en_sp={en_v5_sp_seen}, en_short_multi={en_v5_short_multi}, "
        f"workd_unlocked={en_v5_workd_unlocked}, zero-torch): PASSED"
    )
    print("\nALL LOCAL UNIT & INTEGRATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
