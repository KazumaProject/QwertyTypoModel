"""Single Source of Truth for Sumire QWERTY English & Romaji typo vocabulary,
normalization, OSA Damerau-Levenshtein edit tagging, and 2-pass decomposition.

Zero external dependencies (stdlib only).
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Optional

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
BOS_RO_TOKEN = "<BOS_RO>"
BOS_EN_TOKEN = "<BOS_EN>"
SEP_TOKEN = "<SEP>"
SPACE_TOKEN = "_"

KEEP_TAG = "$KEEP"
DELETE_TAG = "$DELETE"
SWAP_NEXT_TAG = "$SWAP_NEXT"

ASCII_LOWER: tuple[str, ...] = tuple(chr(c) for c in range(ord("a"), ord("z") + 1))
ASCII_DIGITS: tuple[str, ...] = tuple(chr(c) for c in range(ord("0"), ord("9") + 1))
EXTRA_PUNCT: tuple[str, ...] = (".", ",", "?", "!")

# 28 edit target characters: a-z + apostrophe + hyphen (covers English contractions/hyphens & Romaji long vowel '-')
EDIT_TARGET_CHARS: tuple[str, ...] = ASCII_LOWER + ("'", "-")
EDIT_TARGET_SET: frozenset[str] = frozenset(EDIT_TARGET_CHARS)

CHAR_VOCAB: tuple[str, ...] = (
    PAD_TOKEN,
    UNK_TOKEN,
    BOS_RO_TOKEN,
    BOS_EN_TOKEN,
    SEP_TOKEN,
    SPACE_TOKEN,
    *ASCII_LOWER,
    *ASCII_DIGITS,
    "'",
    "-",
    *EXTRA_PUNCT,
)
CHAR_TO_ID: dict[str, int] = {ch: idx for idx, ch in enumerate(CHAR_VOCAB)}

TAG_VOCAB: tuple[str, ...] = (
    KEEP_TAG,
    DELETE_TAG,
    SWAP_NEXT_TAG,
    *(f"$REPLACE_{ch}" for ch in EDIT_TARGET_CHARS),
    *(f"$APPEND_{ch}" for ch in EDIT_TARGET_CHARS),
)
TAG_TO_ID: dict[str, int] = {t: idx for idx, t in enumerate(TAG_VOCAB)}
TAG_SET: frozenset[str] = frozenset(TAG_VOCAB)

MAX_SEQ_LEN = 96
MAX_SEQ_LEN_EN = 56  # 1 (<BOS_EN>) + 16 (left_ctx) + 1 (<SEP>) + 32 (word) = 50 (+ 6 margin for 2-pass)
MAX_SEQ_LEN_RO = 84  # 1 (<BOS_RO>) + 80 (romaji) = 81 (+ 3 margin for 2-pass)
MAX_RO_LEFT_CTX_CHARS = 24
MAX_SEQ_LEN_RO_V5 = 108  # 1 (<BOS_RO>) + 24 (left_ctx_ro) + 1 (<SEP>) + 80 (active_ro) + 2 margin
MAX_EN_LEFT_CTX_CHARS = 16
MAX_EN_LEFT_CTX_WORDS = 3
MAX_EN_WORD_LEN = 32
MAX_RO_INPUT_LEN = 80

VALID_TASKS: tuple[str, ...] = ("en", "ro", "unified")
RO_DISALLOWED_TAGS: frozenset[str] = frozenset({"$REPLACE_'", "$APPEND_'"})
RO_DISALLOWED_TAG_IDS: frozenset[int] = frozenset(TAG_TO_ID[t] for t in RO_DISALLOWED_TAGS)

assert len(CHAR_VOCAB) == 48, f"Expected 48 char tokens, got {len(CHAR_VOCAB)}"
assert len(TAG_VOCAB) == 59, f"Expected 59 tag tokens, got {len(TAG_VOCAB)}"

_DASH_TRANSLATION = str.maketrans(
    {
        "’": "'",
        "‘": "'",
        "`": "'",
        "´": "'",
        "ー": "-",
        "ｰ": "-",
        "−": "-",
        "―": "-",
        "–": "-",
        "—": "-",
    }
)
_RE_EN_CTX_DISALLOWED = re.compile(r"[^a-z0-9'\-]+")
_RE_SENT_BREAK = re.compile(r"[\n\r.!?;]+")
_RE_EN_WORD_VALID = re.compile(r"^[a-z]+(?:['-][a-z]+)*$")


def normalize_ascii_text(text: str) -> str:
    """Normalize raw text (NFKC, smart quotes, dashes/prolonged sound mark, lowercase)."""
    s = unicodedata.normalize("NFKC", text)
    s = s.translate(_DASH_TRANSLATION)
    return s.lower()


def normalize_en_left_context(
    raw_before: str,
    max_chars: int = MAX_EN_LEFT_CTX_CHARS,
    max_words: int = MAX_EN_LEFT_CTX_WORDS,
) -> str:
    """Single-Source-of-Truth normalizer for English left context (Python <-> Kotlin 1-byte parity).

    Rules:
      1. NFKC + quote/dash normalize + lowercase.
      2. Drop everything before the last sentence break (newline, `.`, `!`, `?`, `;`).
      3. Replace characters outside `[a-z0-9'-]` with spaces; strip leading/trailing `'`/`-`.
      4. Drop noisy numeric-heavy tokens (pure digits >= 4 chars or mixed alphanum like `18ct`).
      5. Take up to `max_words` trailing words whose `_`-joined length <= `max_chars` (never cut mid-word).
    """
    if not raw_before:
        return ""
    s = normalize_ascii_text(raw_before)
    parts = _RE_SENT_BREAK.split(s)
    tail = parts[-1] if parts else ""
    cleaned = _RE_EN_CTX_DISALLOWED.sub(" ", tail).strip()
    if not cleaned:
        return ""

    raw_tokens = cleaned.split()
    tokens: list[str] = []
    for tok in raw_tokens:
        t = tok.strip("'-")
        if not t:
            continue
        has_alpha = any("a" <= c <= "z" for c in t)
        has_digit = any("0" <= c <= "9" for c in t)
        # Drop mixed alphanum codes (`18ct`, `a1b2`) and long numbers (`3386`, `2026`)
        if has_digit and (has_alpha or len(t) >= 4):
            continue
        tokens.append(t)
    if not tokens:
        return ""

    selected: list[str] = []
    cur_len = 0
    for tok in reversed(tokens[-max_words:]):
        add_len = len(tok) + (1 if selected else 0)
        if cur_len + add_len > max_chars:
            break
        selected.append(tok)
        cur_len += add_len
    selected.reverse()
    return SPACE_TOKEN.join(selected)


def is_valid_en_word(word: str) -> bool:
    return bool(word) and 1 <= len(word) <= MAX_EN_WORD_LEN and bool(_RE_EN_WORD_VALID.match(word))


def encode_en_input(left_ctx: str, active_word: str) -> tuple[list[int], int]:
    """Build `[<BOS_EN>, *left_ctx, <SEP>, *active_word]` and return `(input_ids, edit_offset)`.

    `edit_offset` is the index of `<SEP>`, which acts identically to `<BOS>` for `active_word`.
    """
    unk_id = CHAR_TO_ID[UNK_TOKEN]
    ids = [CHAR_TO_ID[BOS_EN_TOKEN]]
    for ch in left_ctx:
        ids.append(CHAR_TO_ID.get(ch, unk_id))
    edit_offset = len(ids)
    ids.append(CHAR_TO_ID[SEP_TOKEN])
    for ch in active_word:
        ids.append(CHAR_TO_ID.get(ch, unk_id))
    return ids, edit_offset


def encode_ro_input(raw_romaji: str) -> tuple[list[int], int]:
    """Build `[<BOS_RO>, *raw_romaji]` and return `(input_ids, edit_offset=0)`."""
    unk_id = CHAR_TO_ID[UNK_TOKEN]
    ids = [CHAR_TO_ID[BOS_RO_TOKEN]]
    for ch in raw_romaji:
        ids.append(CHAR_TO_ID.get(ch, unk_id))
    return ids, 0


_RE_RO_CTX_DISALLOWED = re.compile(r"[^a-z\-]+")


def normalize_ro_left_context(
    raw_ro: str,
    max_chars: int = MAX_RO_LEFT_CTX_CHARS,
) -> str:
    """Normalize canonical Romaji left context: lowercase, `[a-z-]` only, tail-clipped to `max_chars`."""
    if not raw_ro or max_chars <= 0:
        return ""
    s = _RE_RO_CTX_DISALLOWED.sub("", raw_ro.lower())
    if len(s) > max_chars:
        s = s[-max_chars:]
    return s


def encode_ro_v5_input(left_ctx_ro: str, raw_romaji: str) -> tuple[list[int], int]:
    """Build `[<BOS_RO>, *left_ctx_ro, <SEP>, *raw_romaji]` and return `(input_ids, edit_offset)`."""
    unk_id = CHAR_TO_ID[UNK_TOKEN]
    ids = [CHAR_TO_ID[BOS_RO_TOKEN]]
    for ch in left_ctx_ro:
        ids.append(CHAR_TO_ID.get(ch, unk_id))
    edit_offset = len(ids)
    ids.append(CHAR_TO_ID[SEP_TOKEN])
    for ch in raw_romaji:
        ids.append(CHAR_TO_ID.get(ch, unk_id))
    return ids, edit_offset


def apply_qwerty_tags(src: str, tags: list[str]) -> str:
    """Apply a tag sequence of length `len(src) + 1` (index 0 = `<BOS>` or `<SEP>`, index `i+1` = `src[i]`)."""
    if len(tags) != len(src) + 1:
        raise ValueError(f"Expected {len(src) + 1} tags for len(src)={len(src)}, got {len(tags)}")

    out: list[str] = []
    bos_tag = tags[0]
    if bos_tag.startswith("$APPEND_"):
        out.append(bos_tag[8:])

    n = len(src)
    i = 0
    while i < n:
        t = tags[i + 1]
        if t == SWAP_NEXT_TAG and i + 1 < n:
            out.append(src[i + 1])
            out.append(src[i])
            next_t = tags[i + 2]
            if next_t.startswith("$APPEND_"):
                out.append(next_t[8:])
            i += 2
            continue
        elif t == KEEP_TAG:
            out.append(src[i])
        elif t == DELETE_TAG:
            pass
        elif t.startswith("$REPLACE_"):
            out.append(t[9:])
        elif t.startswith("$APPEND_"):
            out.append(src[i])
            out.append(t[8:])
        else:
            out.append(src[i])
        i += 1
    return "".join(out)


def _osa_backtrack(src: str, tgt: str) -> Optional[list[tuple[str, int, str]]]:
    """Optimal String Alignment (Damerau-Levenshtein) DP returning atomic edit operations."""
    n, m = len(src), len(tgt)
    inf = 1e9
    dp = [[inf] * (m + 1) for _ in range(n + 1)]
    bt: list[list[Optional[str]]] = [[None] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0

    for i in range(1, n + 1):
        dp[i][0] = i * 1.02
        bt[i][0] = "DEL"
    for j in range(1, m + 1):
        dp[0][j] = j * 1.02
        bt[0][j] = "INS"

    for i in range(1, n + 1):
        si = src[i - 1]
        for j in range(1, m + 1):
            tj = tgt[j - 1]
            if si == tj:
                best = dp[i - 1][j - 1]
                op = "KEEP"
            else:
                best = dp[i - 1][j - 1] + 1.01
                op = "SUB"

            del_cost = dp[i - 1][j] + 1.02
            if del_cost < best:
                best = del_cost
                op = "DEL"

            ins_cost = dp[i][j - 1] + 1.02
            if ins_cost < best:
                best = ins_cost
                op = "INS"

            if i >= 2 and j >= 2 and si == tgt[j - 2] and src[i - 2] == tj and si != src[i - 2]:
                swap_cost = dp[i - 2][j - 2] + 1.00
                if swap_cost < best:
                    best = swap_cost
                    op = "SWAP"

            dp[i][j] = best
            bt[i][j] = op

    ops: list[tuple[str, int, str]] = []
    i, j = n, m
    while i > 0 or j > 0:
        op = bt[i][j]
        if op == "KEEP":
            ops.append(("KEEP", i - 1, ""))
            i -= 1
            j -= 1
        elif op == "SUB":
            ops.append(("SUB", i - 1, tgt[j - 1]))
            i -= 1
            j -= 1
        elif op == "DEL":
            ops.append(("DEL", i - 1, ""))
            i -= 1
        elif op == "INS":
            ops.append(("INS", i - 1, tgt[j - 1]))
            j -= 1
        elif op == "SWAP":
            ops.append(("SWAP", i - 2, ""))
            i -= 2
            j -= 2
        else:
            return None
    ops.reverse()
    return ops


def compute_qwerty_edit_tags(
    src: str,
    tgt: str,
    tag_set: frozenset[str] = TAG_SET,
) -> Optional[list[str]]:
    """Compute minimal-edit tags transforming `src -> tgt` in 1 pass, or `None` if not 1-pass representable."""
    if src == tgt:
        return [KEEP_TAG] * (len(src) + 1)

    ops = _osa_backtrack(src, tgt)
    if ops is None:
        return None

    tags = [KEEP_TAG] * (len(src) + 1)
    edited_pos: set[int] = set()

    for op, src_idx, ch in ops:
        if op == "KEEP":
            continue
        elif op == "SUB":
            pos = src_idx + 1
            if pos in edited_pos or ch not in EDIT_TARGET_SET:
                return None
            t = f"$REPLACE_{ch}"
            if t not in tag_set:
                return None
            tags[pos] = t
            edited_pos.add(pos)
        elif op == "DEL":
            pos = src_idx + 1
            if pos in edited_pos:
                return None
            tags[pos] = DELETE_TAG
            edited_pos.add(pos)
        elif op == "SWAP":
            pos1 = src_idx + 1
            pos2 = src_idx + 2
            if pos1 in edited_pos or pos2 in edited_pos:
                return None
            tags[pos1] = SWAP_NEXT_TAG
            edited_pos.add(pos1)
            edited_pos.add(pos2)
        elif op == "INS":
            pos = src_idx + 1
            if pos in edited_pos:
                if pos >= 2 and tags[pos - 1] == SWAP_NEXT_TAG and tags[pos] == KEEP_TAG:
                    pass
                else:
                    return None
            if ch not in EDIT_TARGET_SET:
                return None
            t = f"$APPEND_{ch}"
            if t not in tag_set:
                return None
            tags[pos] = t
            edited_pos.add(pos)

    if apply_qwerty_tags(src, tags) != tgt:
        return None
    return tags


def decompose_to_passes(
    src: str,
    tgt: str,
    max_passes: int = 2,
    tag_set: frozenset[str] = TAG_SET,
) -> Optional[list[tuple[str, str, list[str]]]]:
    """Decompose `src -> tgt` into 1..`max_passes` guaranteed-valid tag steps.

    Guarantees 100% round-trip: `apply_qwerty_tags(step_src, step_tags) == step_tgt` for every step,
    and the final `step_tgt == tgt`.
    """
    direct = compute_qwerty_edit_tags(src, tgt, tag_set)
    if direct is not None:
        return [(src, tgt, direct)]
    if max_passes < 2:
        return None

    # Greedily apply the maximal non-conflicting subset of atomic ops as Pass 1
    steps: list[tuple[str, str, list[str]]] = []
    cur = src
    for _ in range(max_passes):
        direct = compute_qwerty_edit_tags(cur, tgt, tag_set)
        if direct is not None:
            steps.append((cur, tgt, direct))
            return steps

        ops = _osa_backtrack(cur, tgt)
        if ops is None:
            return None

        tags = [KEEP_TAG] * (len(cur) + 1)
        edited_pos: set[int] = set()
        applied_any = False

        for op, src_idx, ch in ops:
            if op == "KEEP":
                continue
            elif op == "SUB":
                pos = src_idx + 1
                if pos in edited_pos or ch not in EDIT_TARGET_SET:
                    continue
                t = f"$REPLACE_{ch}"
                if t in tag_set:
                    tags[pos] = t
                    edited_pos.add(pos)
                    applied_any = True
            elif op == "DEL":
                pos = src_idx + 1
                if pos in edited_pos:
                    continue
                tags[pos] = DELETE_TAG
                edited_pos.add(pos)
                applied_any = True
            elif op == "SWAP":
                pos1, pos2 = src_idx + 1, src_idx + 2
                if pos1 in edited_pos or pos2 in edited_pos:
                    continue
                tags[pos1] = SWAP_NEXT_TAG
                edited_pos.add(pos1)
                edited_pos.add(pos2)
                applied_any = True
            elif op == "INS":
                pos = src_idx + 1
                if pos in edited_pos and not (pos >= 2 and tags[pos - 1] == SWAP_NEXT_TAG and tags[pos] == KEEP_TAG):
                    continue
                if ch not in EDIT_TARGET_SET:
                    continue
                t = f"$APPEND_{ch}"
                if t in tag_set:
                    tags[pos] = t
                    edited_pos.add(pos)
                    applied_any = True

        if not applied_any:
            return None
        nxt = apply_qwerty_tags(cur, tags)
        if nxt == cur:
            return None
        steps.append((cur, nxt, tags))
        cur = nxt
        if cur == tgt:
            return steps

    return None


def classify_edit_type(src: str, tgt: str, tags: list[str]) -> str:
    if src == tgt:
        return "clean"
    has_bos_ins = tags[0].startswith("$APPEND_")
    has_ins = any(t.startswith("$APPEND_") for t in tags)
    has_del = any(t == DELETE_TAG for t in tags)
    has_swap = any(t == SWAP_NEXT_TAG for t in tags)
    has_sub = any(t.startswith("$REPLACE_") for t in tags)
    kinds = sum([has_ins, has_del, has_swap, has_sub])
    if kinds >= 2:
        return "multi_mixed"
    if has_bos_ins:
        return "omission_leading"
    if has_ins:
        return "omission"
    if has_del:
        return "extra_char"
    if has_swap:
        return "transposition"
    if has_sub:
        return "substitution"
    return "other"


def save_vocabs(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "char_vocab.json").write_text(
        json.dumps(list(CHAR_VOCAB), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "tag_vocab.json").write_text(
        json.dumps(list(TAG_VOCAB), ensure_ascii=False, indent=2), encoding="utf-8"
    )
