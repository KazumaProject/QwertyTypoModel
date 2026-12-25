"""Strict zero-leak deduplication guard against all evaluation benchmarks
(Gold 600 incl. all 224 empty-ctx EN + 25 clean_prefix RO, Fixed Val, External real-typo benchmarks, AJIMEE / Anthy).

Enforces BOTH:
  1. Clean corpus-level leak blocking (`is_en_leaked`, `is_ro_leaked`)
  2. Runtime dynamic-noise & post-context-dropout sample blocking (`is_en_sample_leaked`, `is_ro_sample_leaked`)

Zero external dependencies (stdlib only).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .romaji import romaji_to_kana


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


def _norm_ctx(left_ctx: str) -> str:
    return " ".join(left_ctx.replace("_", " ").strip().lower().split())


@dataclass
class LeakAuditSummary:
    checked_en: int = 0
    blocked_en_exact: int = 0
    blocked_en_ngram: int = 0
    checked_en_samples: int = 0
    blocked_en_samples: int = 0
    checked_ro: int = 0
    blocked_ro_exact: int = 0
    blocked_ro_ngram: int = 0
    checked_ro_samples: int = 0
    blocked_ro_samples: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "checked_en": self.checked_en,
            "blocked_en_exact": self.blocked_en_exact,
            "blocked_en_ngram": self.blocked_en_ngram,
            "checked_en_samples": self.checked_en_samples,
            "blocked_en_samples": self.blocked_en_samples,
            "checked_ro": self.checked_ro,
            "blocked_ro_exact": self.blocked_ro_exact,
            "blocked_ro_ngram": self.blocked_ro_ngram,
            "checked_ro_samples": self.checked_ro_samples,
            "blocked_ro_samples": self.blocked_ro_samples,
        }


class EvalLeakGuard:
    """Exact + N-gram + Runtime Generated-Sample overlap blocker ensuring 0.000% contamination."""

    def __init__(self, en_ngram_n: int = 5, ja_ngram_n: int = 12) -> None:
        self.en_ngram_n = en_ngram_n
        self.ja_ngram_n = ja_ngram_n
        self._en_exact: set[bytes] = set()
        self._en_empty_ctx_exact: set[bytes] = set()
        self._en_ngrams: set[bytes] = set()
        self._en_eval_triples: set[bytes] = set()
        self._ro_exact: set[bytes] = set()
        self._ro_ngrams: set[bytes] = set()
        self._ro_eval_pairs: set[bytes] = set()
        self._ro_eval_clean_srcs: set[str] = set()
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
        """Register `(left_ctx, word)` eval pairs (INCLUDING empty left_ctx!)."""
        added = 0
        for left_ctx, word in pairs:
            ctx_sp = _norm_ctx(left_ctx)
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
            # Also register identity triple `(ctx, w, w)` so dynamic clean generation never reproduces Val/Gold
            self._en_eval_triples.add(_sha16(f"{ctx_sp}\t{w}\t{w}"))
            added += 1
        return added

    def register_en_eval_triples(self, triples: Iterable[tuple[str, str, str]]) -> int:
        """Register exact `(left_ctx, src, tgt)` eval triples (ALL 300 Gold EN incl. 224 empty-ctx & prefixes!)."""
        added = 0
        for left_ctx, src, tgt in triples:
            ctx_sp = _norm_ctx(left_ctx)
            s = src.strip().lower()
            t = tgt.strip().lower()
            if not s or not t:
                continue
            self._en_eval_triples.add(_sha16(f"{ctx_sp}\t{s}\t{t}"))
            if not ctx_sp:
                self._en_empty_ctx_exact.add(_sha16(t))
                if s == t:
                    self._en_empty_ctx_exact.add(_sha16(s))
            else:
                full = f"{ctx_sp} {t}"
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

    def register_ro_eval_pairs(self, pairs: Iterable[tuple[str, str]]) -> int:
        """Register exact `(src_romaji, tgt_romaji)` eval pairs (ALL 300 Gold RO incl. ALL 25 clean_prefix!)."""
        added = 0
        for src, tgt in pairs:
            s = src.strip().lower()
            t = tgt.strip().lower()
            if not s or not t:
                continue
            self._ro_eval_pairs.add(_sha16(f"{s}\t{t}"))
            if s == t:
                self._ro_eval_clean_srcs.add(s)
            # Also register kana form of target (including pure-kana prefixes like `konni -> こんに`)
            tgt_kana = romaji_to_kana(t)
            if tgt_kana:
                self._ro_exact.add(_sha16(tgt_kana))
                for ng in _ja_char_ngrams(tgt_kana, self.ja_ngram_n):
                    self._ro_ngrams.add(_sha16(ng))
            added += 1
        return added

    def is_en_word_empty_ctx_blocked(self, word: str) -> bool:
        """Fast check whether dropping left_ctx to '' would collide with a held-out empty-ctx Gold/Val EN word."""
        w = word.strip().lower()
        return _sha16(w) in self._en_empty_ctx_exact

    def is_en_leaked(self, left_ctx: str, word: str) -> bool:
        self.summary.checked_en += 1
        ctx_sp = _norm_ctx(left_ctx)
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

    def is_en_sample_leaked(self, left_ctx: str, src: str, tgt: str) -> bool:
        """Check a dynamically generated (post-context-dropout) EN sample `(eff_ctx, src, tgt)`."""
        self.summary.checked_en_samples += 1
        ctx_sp = _norm_ctx(left_ctx)
        s = src.strip().lower()
        t = tgt.strip().lower()
        if _sha16(f"{ctx_sp}\t{s}\t{t}") in self._en_eval_triples:
            self.summary.blocked_en_samples += 1
            return True
        # Strictly forbid ANY empty-ctx sample (clean, prefix, or noisy) whose target OR clean src
        # is a held-out empty-ctx Gold/Val EN target!
        if not ctx_sp:
            if _sha16(t) in self._en_empty_ctx_exact or (s == t and _sha16(s) in self._en_empty_ctx_exact):
                self.summary.blocked_en_samples += 1
                return True
        else:
            full = f"{ctx_sp} {t}"
            if _sha16(full) in self._en_exact:
                self.summary.blocked_en_samples += 1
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

    def is_ro_sample_leaked(self, src: str, tgt: str) -> bool:
        """Check a dynamically generated RO sample `(src_romaji, tgt_romaji)` incl. clean_prefix & typos."""
        self.summary.checked_ro_samples += 1
        s = src.strip().lower()
        t = tgt.strip().lower()
        if _sha16(f"{s}\t{t}") in self._ro_eval_pairs:
            self.summary.blocked_ro_samples += 1
            return True
        if s == t and s in self._ro_eval_clean_srcs:
            self.summary.blocked_ro_samples += 1
            return True
        tgt_kana = romaji_to_kana(t)
        if tgt_kana and _sha16(tgt_kana) in self._ro_exact:
            self.summary.blocked_ro_samples += 1
            return True
        return False

    def register_external_eval_file(self, path: str | Path, mode: str) -> int:
        """Load optional external eval benchmark file (.jsonl or .txt) into LeakGuard."""
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"External eval file not found: {p}")
        added = 0
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if p.suffix.lower() == ".jsonl":
                    obj = json.loads(line)
                    if mode == "en":
                        if "src" in obj and "tgt" in obj:
                            added += self.register_en_eval_triples(
                                [(str(obj.get("left_ctx", "")), str(obj["src"]), str(obj["tgt"]))]
                            )
                        elif "word" in obj:
                            added += self.register_en_eval_pairs([(str(obj.get("left_ctx", "")), str(obj["word"]))])
                        elif "text" in obj:
                            added += self.register_en_eval_texts([str(obj["text"])])
                    else:
                        if "src" in obj and "tgt" in obj:
                            added += self.register_ro_eval_pairs([(str(obj["src"]), str(obj["tgt"]))])
                        if "kana" in obj:
                            added += self.register_ro_eval_kana([str(obj["kana"])])
                else:
                    if mode == "en":
                        added += self.register_en_eval_texts([line])
                    else:
                        added += self.register_ro_eval_kana([line])
        return added


def build_eval_leak_guard(
    gold_en: list[dict[str, Any]],
    gold_ro: list[dict[str, Any]],
    val_en_rows: list[dict[str, Any]] | None = None,
    val_ro_rows: list[dict[str, Any]] | None = None,
    external_en_files: Iterable[str | Path] = (),
    external_ro_files: Iterable[str | Path] = (),
) -> EvalLeakGuard:
    """Single-source-of-truth builder registering ALL 300 Gold EN + ALL 300 Gold RO + Val + External evals."""
    guard = EvalLeakGuard()
    # ALL 300 Gold EN (including ALL 224 empty-ctx entries & all 30 clean_prefix entries!)
    guard.register_en_eval_triples((g["left_ctx"], g["src"], g["tgt"]) for g in gold_en)
    # ALL 300 Gold RO (including ALL 25 clean_prefix entries & all typo pairs!)
    guard.register_ro_eval_pairs((g["src"], g["tgt"]) for g in gold_ro)
    if val_en_rows:
        guard.register_en_eval_pairs(
            (r.get("left_ctx", ""), r.get("word") or r["tgt"])
            for r in val_en_rows
        )
    if val_ro_rows:
        guard.register_ro_eval_kana(r["kana"] for r in val_ro_rows if "kana" in r)
    for fp in external_en_files:
        guard.register_external_eval_file(fp, mode="en")
    for fp in external_ro_files:
        guard.register_external_eval_file(fp, mode="ro")
    return guard
