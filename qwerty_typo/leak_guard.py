"""Strict zero-leak deduplication guard against all evaluation benchmarks
(Gold 600, Fixed Val 40k, External real-typo benchmarks, AJIMEE / Anthy).

Zero external dependencies (stdlib only).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Iterable


def _sha16(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()


def _en_ngrams(text: str, n: int = 5) -> list[str]:
    toks = text.split()
    if len(toks) < n:
        return []
    return [" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)]


def _ja_char_ngrams(text: str, n: int = 12) -> list[str]:
    if len(text) < n:
        return []
    return [text[i : i + n] for i in range(len(text) - n + 1)]


@dataclass
class LeakAuditSummary:
    checked_en: int = 0
    blocked_en_exact: int = 0
    blocked_en_ngram: int = 0
    checked_ro: int = 0
    blocked_ro_exact: int = 0
    blocked_ro_ngram: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "checked_en": self.checked_en,
            "blocked_en_exact": self.blocked_en_exact,
            "blocked_en_ngram": self.blocked_en_ngram,
            "checked_ro": self.checked_ro,
            "blocked_ro_exact": self.blocked_ro_exact,
            "blocked_ro_ngram": self.blocked_ro_ngram,
        }


class EvalLeakGuard:
    """Exact + N-gram overlap blocker ensuring 0.000% contamination from eval sets."""

    def __init__(self, en_ngram_n: int = 5, ja_ngram_n: int = 12) -> None:
        self.en_ngram_n = en_ngram_n
        self.ja_ngram_n = ja_ngram_n
        self._en_exact: set[bytes] = set()
        self._en_empty_ctx_exact: set[bytes] = set()
        self._en_ngrams: set[bytes] = set()
        self._ro_exact: set[bytes] = set()
        self._ro_ngrams: set[bytes] = set()
        self.summary = LeakAuditSummary()

    def register_en_eval_texts(self, texts: Iterable[str]) -> int:
        added = 0
        for t in texts:
            norm = " ".join(t.lower().strip().split())
            if not norm:
                continue
            self._en_exact.add(_sha16(norm))
            for ng in _en_ngrams(norm, self.en_ngram_n):
                self._en_ngrams.add(_sha16(ng))
            added += 1
        return added

    def register_en_eval_pairs(self, pairs: Iterable[tuple[str, str]]) -> int:
        """Register `(left_ctx_with_underscores, word)` eval pairs (including empty left_ctx!)."""
        added = 0
        for left_ctx, word in pairs:
            ctx_sp = left_ctx.replace("_", " ").strip().lower()
            w = word.strip().lower()
            if not w:
                continue
            if not ctx_sp:
                self._en_empty_ctx_exact.add(_sha16(w))
            else:
                full = f"{ctx_sp} {w}"
                self._en_exact.add(_sha16(full))
                for ng in _en_ngrams(full, self.en_ngram_n):
                    self._en_ngrams.add(_sha16(ng))
            added += 1
        return added

    def register_ro_eval_kana(self, kana_list: Iterable[str]) -> int:
        added = 0
        for k in kana_list:
            norm = k.strip()
            if not norm:
                continue
            self._ro_exact.add(_sha16(norm))
            for ng in _ja_char_ngrams(norm, self.ja_ngram_n):
                self._ro_ngrams.add(_sha16(ng))
            added += 1
        return added

    def is_en_leaked(self, left_ctx: str, word: str) -> bool:
        self.summary.checked_en += 1
        ctx_sp = left_ctx.replace("_", " ").strip().lower()
        w = word.strip().lower()
        if not ctx_sp:
            if _sha16(w) in self._en_empty_ctx_exact:
                self.summary.blocked_en_exact += 1
                return True
            return False
        full = f"{ctx_sp} {w}"
        if _sha16(full) in self._en_exact:
            self.summary.blocked_en_exact += 1
            return True
        for ng in _en_ngrams(full, self.en_ngram_n):
            if _sha16(ng) in self._en_ngrams:
                self.summary.blocked_en_ngram += 1
                return True
        return False

    def is_ro_leaked(self, kana: str) -> bool:
        self.summary.checked_ro += 1
        norm = kana.strip()
        if _sha16(norm) in self._ro_exact:
            self.summary.blocked_ro_exact += 1
            return True
        for ng in _ja_char_ngrams(norm, self.ja_ngram_n):
            if _sha16(ng) in self._ro_ngrams:
                self.summary.blocked_ro_ngram += 1
                return True
        return False
