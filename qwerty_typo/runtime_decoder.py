"""Zero-PyTorch Production Runtime Decoders for Sumire QWERTY English & Romaji Typo Correction.

Strictly uses stdlib + NumPy ONLY (safe for corpus/QA/tooling imports without PyTorch!).
Designed to mirror the drop-in C++17 ARM64 NEON decoder (`cpp/qwerty_typo_decoder.{h,cpp}`) 1-to-1:

  - **English (`decode_en_production`)**:
      1. Valid lexicon word (`src in clean_en_vocab` and not an unambiguous contraction drop) -> KEEP (`0.00%` real-word FP).
      2. Valid mid-typing prefix (`src in en_prefix_set`) -> KEEP unless ultra-confident non-completion edit
         (`top_prob >= 0.92`, `keep_prob <= 0.04`, candidate in `clean_en_vocab`, and not `cand.startswith(src)`).
      3. OOV input -> rank calibrated primary + looser Top-5 candidates, filter strictly to valid lexicon words
         (or valid apostrophe contraction target), pick top valid word as `auto_correct` and up to `max_k` candidates.

  - **Romaji (`decode_ro_production`)**:
      - **Tier 1 (Safe Auto-Correct)**:
          * Broken internal ASCII cluster (e.g. `arigatpu`, `sumimaseb`, `watasji` — excluding valid <=2-char
            trailing unfinished consonant tails like `arigat`, `konn`, `watash`, `ts`, `ch`, `sh`, `ky`):
            auto-correct at `tau_broken = max(0.68, tau - 0.14)`, `mkp_broken = min(0.32, mkp + 0.12)` ONLY
            when output converts to pure hiragana OR strictly reduces leftover ASCII count.
          * Already valid pure-hiragana romaji (e.g. clean sentences or `arigayou`):
            require ultra-safe bar (`tau_clean = max(0.92, tau + 0.04)`, `mkp_clean = min(0.08, mkp)`),
            and for `<BOS_RO>` (`pos == 0`) require `top_prob >= 0.96 and keep_prob <= 0.03`!
      - **Tier 2 (Candidate-Bar / Lattice Top-K)**:
          * Always preserves original `src` (and `auto_correct` if changed), plus up to `max_k` distinct
            Kana-unique clean-hiragana candidates generated at `tau_cand = 0.58, mkp_cand = 0.42, del_tau_cand = 0.72`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import numpy as np

from .resources import KNOWN_EN_MISSPELLINGS_DENY, UNAMBIGUOUS_CONTRACTION_DROPS
from .romaji import romaji_to_kana
from .vocab import (
    DELETE_TAG,
    KEEP_TAG,
    RO_DISALLOWED_TAG_IDS,
    SWAP_NEXT_TAG,
    TAG_TO_ID,
    TAG_VOCAB,
    apply_qwerty_tags,
)

_HIRAGANA_OK_SET: frozenset[str] = frozenset([chr(c) for c in range(0x3041, 0x3097)] + ["ー"])
_VALID_PENDING_TAILS: frozenset[str] = frozenset(
    {
        "b", "c", "d", "f", "g", "h", "j", "k", "l", "m", "n", "p", "q", "r", "s", "t", "v", "w", "x", "y", "z",
        "by", "ch", "cy", "dh", "dw", "dy", "fy", "gw", "gy", "hw", "hy", "jy", "kw", "ky", "lt", "ly", "my",
        "nn", "ny", "py", "ry", "sh", "sw", "sy", "th", "ts", "tw", "ty", "vy", "wh", "wy", "xt", "xy", "zw", "zy",
    }
)


@dataclass(frozen=True)
class RuntimeDecodeResult:
    auto_correct: str
    candidates: list[str]
    changed: bool
    tier: str  # "keep" | "tier1_auto" | "tier1_broken_ro" | "tier1_lex_oov"
    confidence: float


def _softmax_edit_probs(edit_logits: np.ndarray, seq_len: int, mode: str) -> np.ndarray:
    logits = np.asarray(edit_logits[:seq_len], dtype=np.float32)
    if mode == "ro":
        logits = logits.copy()
        for tid in RO_DISALLOWED_TAG_IDS:
            if 0 <= tid < logits.shape[-1]:
                logits[:, tid] = -1e9
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / exps.sum(axis=-1, keepdims=True)


def _is_valid_tag_at_pos(pos: int, tag: str, src_len: int) -> bool:
    if pos == 0 and not tag.startswith("$APPEND_"):
        return False
    if tag == SWAP_NEXT_TAG and (pos == 0 or pos >= src_len):
        return False
    if (tag == DELETE_TAG or tag.startswith("$REPLACE_")) and pos == 0:
        return False
    return True


def _resolve_dp_dict(mode: str, decoder_params: Optional[dict[str, float]] = None) -> dict[str, float]:
    dp = decoder_params or {}
    tau = float(dp.get("tau", 0.80))
    if dp.get("max_keep_prob") is not None:
        mkp = float(dp["max_keep_prob"])
    else:
        mkp = min(0.35, max(0.14, round(1.0 - tau + 0.02, 4)))
    if dp.get("del_tau") is not None:
        del_tau = float(dp["del_tau"])
    else:
        del_tau = max(0.82, min(0.86, round(tau + 0.04, 4))) if mode == "ro" else max(0.78, min(0.84, round(tau + 0.02, 4)))
    return {
        "tau": round(tau, 4),
        "max_keep_prob": round(mkp, 4),
        "del_tau": round(del_tau, 4),
        "two_axis_max_keep": round(float(dp.get("two_axis_max_keep", 0.04)), 4),
        "two_axis_min_top1": round(float(dp.get("two_axis_min_top1", 0.38)), 4),
    }


def _decode_with_probs(
    src: str,
    probs: np.ndarray,
    *,
    tau: float,
    max_keep_prob: float,
    del_tau: float,
    two_axis_max_keep: float,
    two_axis_min_top1: float,
    bos_tau: Optional[float] = None,
    bos_max_keep_prob: Optional[float] = None,
) -> tuple[str, float]:
    keep_id = TAG_TO_ID[KEEP_TAG]
    src_len = len(src)
    seq_len = src_len + 1
    tags = [KEEP_TAG] * seq_len
    min_edit_prob = 1.0
    any_edit = False
    for pos in range(seq_len):
        p = probs[pos]
        top_id = int(np.argmax(p))
        if top_id == keep_id:
            continue
        tag = TAG_VOCAB[top_id]
        if not _is_valid_tag_at_pos(pos, tag, src_len):
            continue
        top_prob = float(p[top_id])
        keep_prob = float(p[keep_id])
        if pos == 0 and bos_tau is not None:
            eff_tau = bos_tau
            eff_mkp = bos_max_keep_prob if bos_max_keep_prob is not None else max_keep_prob
            ok = (top_prob >= eff_tau) and (keep_prob <= eff_mkp)
        else:
            eff_tau = del_tau if tag == DELETE_TAG else tau
            axis1 = (top_prob >= eff_tau) and (keep_prob <= max_keep_prob)
            axis2 = (keep_prob <= two_axis_max_keep) and (top_prob >= two_axis_min_top1)
            ok = axis1 or axis2
        if ok:
            tags[pos] = tag
            any_edit = True
            if top_prob < min_edit_prob:
                min_edit_prob = top_prob
    out = apply_qwerty_tags(src, tags)
    return out, (min_edit_prob if any_edit else 1.0)


def _generate_topk_with_probs(
    src: str,
    probs: np.ndarray,
    *,
    tau: float,
    max_keep_prob: float,
    del_tau: float,
    two_axis_max_keep: float,
    two_axis_min_top1: float,
    max_k: int = 5,
    min_branch_prob: float = 0.12,
    bos_tau: Optional[float] = None,
    bos_max_keep_prob: Optional[float] = None,
) -> list[tuple[str, float]]:
    """Return ranked `(candidate_str, score_prob)` pairs starting with primary decoded output."""
    keep_id = TAG_TO_ID[KEEP_TAG]
    src_len = len(src)
    seq_len = src_len + 1
    primary, prim_conf = _decode_with_probs(
        src,
        probs,
        tau=tau,
        max_keep_prob=max_keep_prob,
        del_tau=del_tau,
        two_axis_max_keep=two_axis_max_keep,
        two_axis_min_top1=two_axis_min_top1,
        bos_tau=bos_tau,
        bos_max_keep_prob=bos_max_keep_prob,
    )
    ranked: list[tuple[str, float]] = [(primary, prim_conf)]
    seen: set[str] = {primary}
    if max_k <= 1:
        return ranked

    base_tags = [KEEP_TAG] * seq_len
    branch_options: list[tuple[float, int, str]] = []
    branch_keep_cap = max(0.30, max_keep_prob + 0.10)
    for pos in range(seq_len):
        p = probs[pos]
        keep_prob = float(p[keep_id])
        top_id = int(np.argmax(p))
        if top_id != keep_id:
            tag = TAG_VOCAB[top_id]
            if _is_valid_tag_at_pos(pos, tag, src_len):
                top_prob = float(p[top_id])
                if pos == 0 and bos_tau is not None:
                    ok = (top_prob >= bos_tau) and (keep_prob <= (bos_max_keep_prob if bos_max_keep_prob is not None else max_keep_prob))
                else:
                    eff_tau = del_tau if tag == DELETE_TAG else tau
                    ok = (top_prob >= eff_tau and keep_prob <= max_keep_prob) or (
                        keep_prob <= two_axis_max_keep and top_prob >= two_axis_min_top1
                    )
                if ok:
                    base_tags[pos] = tag

        if keep_prob > branch_keep_cap:
            continue
        for tid in np.argsort(p)[::-1][:4]:
            tid_i = int(tid)
            if tid_i == keep_id:
                continue
            tag = TAG_VOCAB[tid_i]
            if not _is_valid_tag_at_pos(pos, tag, src_len):
                continue
            prob = float(p[tid_i])
            if prob >= min_branch_prob:
                branch_options.append((prob, pos, tag))

    branch_options.sort(key=lambda x: (-x[0], x[1], x[2]))
    for prob, pos, alt_tag in branch_options:
        if len(ranked) >= max_k:
            break
        if base_tags[pos] == alt_tag:
            continue
        mod = list(base_tags)
        mod[pos] = alt_tag
        cand = apply_qwerty_tags(src, mod)
        if cand not in seen:
            seen.add(cand)
            ranked.append((cand, prob))
    return ranked


def count_broken_romaji_chars(s: str) -> int:
    """Count non-hiragana characters left after Sumire `romaji_to_kana`, ignoring valid trailing typing tails."""
    if not s:
        return 0
    kana = romaji_to_kana(s)
    # Strip legitimate unfinished trailing ASCII consonant(s) (e.g. `arigat` -> `ありがt`, `konn` -> `こんn`, `watash` -> `わたsh`).
    tail_start = len(kana)
    while tail_start > 0 and kana[tail_start - 1] not in _HIRAGANA_OK_SET:
        tail_start -= 1
    body = kana[:tail_start]
    tail = kana[tail_start:]
    bad_body = sum(1 for ch in body if ch not in _HIRAGANA_OK_SET)
    if not tail:
        return bad_body
    # Valid pending consonant tail at end of input (length 1..2) is NOT a typo!
    if tail in _VALID_PENDING_TAILS:
        return bad_body
    return bad_body + len(tail)


def has_broken_romaji_cluster(s: str) -> bool:
    """Return True iff `s` contains non-kana ASCII clusters (excluding legitimate unfinished trailing consonants)."""
    return count_broken_romaji_chars(s) > 0


def is_valid_complete_romaji(s: str) -> bool:
    """Return True iff `s` converts completely to valid hiragana / prolonged mark (zero leftover ASCII)."""
    if not s:
        return False
    kana = romaji_to_kana(s)
    return bool(kana) and all(ch in _HIRAGANA_OK_SET for ch in kana)


def _is_valid_en_target(word: str, clean_en_vocab: frozenset[str] | set[str] | Callable[[str], bool]) -> bool:
    if not word:
        return False
    if callable(clean_en_vocab):
        return bool(clean_en_vocab(word))
    if word in clean_en_vocab:
        return True
    # Allow apostrophe-containing contractions whose dropped form is known unambiguous
    return "'" in word and word.replace("'", "") in UNAMBIGUOUS_CONTRACTION_DROPS


def _is_en_prefix(word: str, en_prefix_set: frozenset[str] | set[str] | Callable[[str], bool] | None) -> bool:
    if not word or en_prefix_set is None:
        return False
    if callable(en_prefix_set):
        return bool(en_prefix_set(word))
    return word in en_prefix_set


def decode_en_production(
    src: str,
    edit_logits: np.ndarray,
    *,
    clean_en_vocab: frozenset[str] | set[str] | Callable[[str], bool],
    en_prefix_set: frozenset[str] | set[str] | Callable[[str], bool] | None = None,
    decoder_params: Optional[dict[str, float]] = None,
    max_k: int = 3,
    allow_oov_rescue: bool = True,
) -> RuntimeDecodeResult:
    """Production English lexicon-gated decoder (0.00% overcorrection on valid lexicon words)."""
    if not src:
        return RuntimeDecodeResult(auto_correct=src, candidates=[src], changed=False, tier="keep", confidence=1.0)
    dp = _resolve_dp_dict("en", decoder_params)
    # 1. Valid real word (not an unambiguous contraction drop like `dont`/`cant`/`wont`) -> ALWAYS KEEP!
    in_vocab = (
        bool(clean_en_vocab(src)) if callable(clean_en_vocab) else (src in clean_en_vocab)
    )
    if in_vocab and src not in UNAMBIGUOUS_CONTRACTION_DROPS:
        return RuntimeDecodeResult(auto_correct=src, candidates=[src], changed=False, tier="keep", confidence=1.0)

    probs = _softmax_edit_probs(edit_logits, len(src) + 1, mode="en")

    # 2. Valid mid-typing prefix -> NEVER auto-complete (`cand.startswith(src)`), and require slightly
    #    stronger bar (`tau=0.86, mkp=0.10`) for non-completion edits (rescues `untill->until`, `workd->world`,
    #    `helo->hello` while blocking truncated-prefix FPs like `wednesd->wedness`, `instagr->instage`).
    if _is_en_prefix(src, en_prefix_set) and src not in UNAMBIGUOUS_CONTRACTION_DROPS and src not in KNOWN_EN_MISSPELLINGS_DENY:
        strict_pred, strict_conf = _decode_with_probs(
            src,
            probs,
            tau=max(dp["tau"], 0.86),
            max_keep_prob=min(dp["max_keep_prob"], 0.10),
            del_tau=max(dp["del_tau"], 0.86),
            two_axis_max_keep=min(dp["two_axis_max_keep"], 0.02),
            two_axis_min_top1=max(dp["two_axis_min_top1"], 0.50),
        )
        if strict_pred != src and not strict_pred.startswith(src) and _is_valid_en_target(strict_pred, clean_en_vocab):
            return RuntimeDecodeResult(
                auto_correct=strict_pred,
                candidates=[strict_pred, src][:max_k],
                changed=True,
                tier="tier1_auto",
                confidence=strict_conf,
            )
        return RuntimeDecodeResult(auto_correct=src, candidates=[src], changed=False, tier="keep", confidence=1.0)

    # 3. OOV word (or unambiguous contraction drop): calibrated primary + looser Top-5 valid-word rescue!
    primary, prim_conf = _decode_with_probs(
        src,
        probs,
        tau=dp["tau"],
        max_keep_prob=dp["max_keep_prob"],
        del_tau=dp["del_tau"],
        two_axis_max_keep=dp["two_axis_max_keep"],
        two_axis_min_top1=dp["two_axis_min_top1"],
    )
    valid_cands: list[tuple[str, float]] = []
    seen: set[str] = set()
    if primary != src and _is_valid_en_target(primary, clean_en_vocab):
        valid_cands.append((primary, prim_conf))
        seen.add(primary)

    if allow_oov_rescue:
        loose_ranked = _generate_topk_with_probs(
            src,
            probs,
            tau=min(dp["tau"], 0.48),
            max_keep_prob=max(dp["max_keep_prob"], 0.48),
            del_tau=min(dp["del_tau"], 0.62),
            two_axis_max_keep=max(dp["two_axis_max_keep"], 0.08),
            two_axis_min_top1=min(dp["two_axis_min_top1"], 0.34),
            max_k=6,
            min_branch_prob=0.10,
        )
        for cand, conf in loose_ranked:
            if cand != src and cand not in seen and _is_valid_en_target(cand, clean_en_vocab):
                valid_cands.append((cand, conf))
                seen.add(cand)

    if not valid_cands:
        return RuntimeDecodeResult(auto_correct=src, candidates=[src], changed=False, tier="keep", confidence=1.0)

    best_cand, best_conf = valid_cands[0]
    tier = "tier1_auto" if best_cand == primary else "tier1_lex_oov"
    out_cands: list[str] = [c for c, _ in valid_cands[:max_k]]
    if len(out_cands) < max_k and src not in out_cands:
        out_cands.append(src)
    return RuntimeDecodeResult(
        auto_correct=best_cand,
        candidates=out_cands[:max_k],
        changed=(best_cand != src),
        tier=tier,
        confidence=best_conf,
    )


def decode_ro_production(
    src: str,
    edit_logits: np.ndarray,
    *,
    decoder_params: Optional[dict[str, float]] = None,
    max_k: int = 3,
) -> RuntimeDecodeResult:
    """Two-tier production Romaji decoder (Tier 1 safe auto-correct + Tier 2 Kana-unique Top-K candidates)."""
    if not src:
        return RuntimeDecodeResult(auto_correct=src, candidates=[src], changed=False, tier="keep", confidence=1.0)
    dp = _resolve_dp_dict("ro", decoder_params)
    probs = _softmax_edit_probs(edit_logits, len(src) + 1, mode="ro")
    src_bad = count_broken_romaji_chars(src)
    is_broken = src_bad > 0

    # Tier 1: Safe Auto-Correct
    if is_broken:
        tau_t1 = max(0.68, round(dp["tau"] - 0.14, 4))
        mkp_t1 = min(0.32, round(dp["max_keep_prob"] + 0.12, 4))
        del_t1 = max(0.76, round(dp["del_tau"] - 0.08, 4))
        pred, conf = _decode_with_probs(
            src,
            probs,
            tau=tau_t1,
            max_keep_prob=mkp_t1,
            del_tau=del_t1,
            two_axis_max_keep=dp["two_axis_max_keep"],
            two_axis_min_top1=dp["two_axis_min_top1"],
        )
        pred_bad = count_broken_romaji_chars(pred)
        if pred != src and (pred_bad == 0 or pred_bad < src_bad):
            tier = "tier1_broken_ro"
            auto = pred
        else:
            auto, conf, tier = src, 1.0, "keep"
    else:
        # Already valid hiragana/pending romaji -> ultra-safe auto-correct bar + strict <BOS_RO> gate!
        tau_t1 = max(0.92, round(dp["tau"] + 0.04, 4))
        mkp_t1 = min(0.08, dp["max_keep_prob"])
        del_t1 = max(0.90, dp["del_tau"])
        pred, conf = _decode_with_probs(
            src,
            probs,
            tau=tau_t1,
            max_keep_prob=mkp_t1,
            del_tau=del_t1,
            two_axis_max_keep=min(0.02, dp["two_axis_max_keep"]),
            two_axis_min_top1=max(0.45, dp["two_axis_min_top1"]),
            bos_tau=0.96,
            bos_max_keep_prob=0.03,
        )
        if pred != src and is_valid_complete_romaji(pred) and romaji_to_kana(pred) != romaji_to_kana(src):
            tier = "tier1_auto"
            auto = pred
        else:
            auto, conf, tier = src, 1.0, "keep"

    # Tier 2: Candidate-Bar / Lattice Top-K (ALWAYS preserves original src + Kana-unique clean suggestions!)
    cands: list[str] = []
    seen_kana: set[str] = set()

    def _add_cand(c: str) -> None:
        if len(cands) >= max_k:
            return
        k = romaji_to_kana(c)
        if k in seen_kana:
            return
        seen_kana.add(k)
        cands.append(c)

    if auto != src:
        _add_cand(auto)
    _add_cand(src)

    if len(cands) < max_k:
        cand_ranked = _generate_topk_with_probs(
            src,
            probs,
            tau=0.58,
            max_keep_prob=0.42,
            del_tau=0.72,
            two_axis_max_keep=max(0.05, dp["two_axis_max_keep"]),
            two_axis_min_top1=min(0.32, dp["two_axis_min_top1"]),
            max_k=6,
            min_branch_prob=0.12,
            bos_tau=0.88,
            bos_max_keep_prob=0.10,
        )
        for cand, _p in cand_ranked:
            if len(cands) >= max_k:
                break
            if cand == src:
                continue
            cand_bad = count_broken_romaji_chars(cand)
            if cand_bad == 0 or (is_broken and cand_bad < src_bad):
                _add_cand(cand)

    return RuntimeDecodeResult(
        auto_correct=auto,
        candidates=cands,
        changed=(auto != src),
        tier=tier,
        confidence=conf,
    )


class EnProductionDecoder:
    """Reusable stateless-buffer EN lexicon-gated production decoder (zero circular refs)."""

    def __init__(
        self,
        clean_en_vocab: frozenset[str] | set[str],
        en_prefix_set: frozenset[str] | set[str] | None = None,
        decoder_params: Optional[dict[str, float]] = None,
        max_k: int = 3,
    ) -> None:
        self.clean_en_vocab = clean_en_vocab
        self.en_prefix_set = en_prefix_set
        self.decoder_params = _resolve_dp_dict("en", decoder_params)
        self.max_k = int(max_k)

    def decode(self, src: str, edit_logits: np.ndarray) -> RuntimeDecodeResult:
        return decode_en_production(
            src,
            edit_logits,
            clean_en_vocab=self.clean_en_vocab,
            en_prefix_set=self.en_prefix_set,
            decoder_params=self.decoder_params,
            max_k=self.max_k,
        )


class RoProductionDecoder:
    """Reusable stateless-buffer RO 2-tier production decoder (zero circular refs)."""

    def __init__(
        self,
        decoder_params: Optional[dict[str, float]] = None,
        max_k: int = 3,
    ) -> None:
        self.decoder_params = _resolve_dp_dict("ro", decoder_params)
        self.max_k = int(max_k)

    def decode(self, src: str, edit_logits: np.ndarray) -> RuntimeDecodeResult:
        return decode_ro_production(
            src,
            edit_logits,
            decoder_params=self.decoder_params,
            max_k=self.max_k,
        )
