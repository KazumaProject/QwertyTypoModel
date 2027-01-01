"""Strict input-level zero-leak guard against all evaluation benchmarks
(Gold 600 incl. all 225 empty-ctx EN + 25 clean_prefix RO, Fixed Val, External real-typo benchmarks, AJIMEE / Anthy).

Enforces BOTH:
  1. Clean corpus-level leak blocking (`is_en_leaked`, `is_ro_leaked`)
  2. Strict INPUT-LEVEL runtime dynamic-noise & post-context-dropout blocking (`is_en_sample_leaked`, `is_ro_sample_leaked`):
     - Blocks ANY target `tgt` for a held-out evaluation input `(ctx, src)` (e.g. `workd -> word` is blocked just like `workd -> world`; `wtashi -> atashi` is blocked just like `wtashi -> watashi`!)
     - Blocks held-out empty-ctx noisy EN typos (`workd`, `helko`, ...) under ANY context and ANY target!
     - Blocks ALL 300 Gold RO inputs (incl. ALL 25 `clean_prefix` like `arigat -> anything`) and Val RO kana inputs!

Zero external dependencies (stdlib only).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .romaji import kana_to_romaji, romaji_to_kana
from .vocab import normalize_ro_left_context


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
    """Exact + N-gram + Input-Level Runtime Generated-Sample blocker ensuring 0.000% contamination."""

    def __init__(self, en_ngram_n: int = 4, ja_ngram_n: int = 12) -> None:
        self.en_ngram_n = en_ngram_n
        self.ja_ngram_n = ja_ngram_n
        self._en_exact: set[bytes] = set()
        self._en_empty_ctx_exact: set[bytes] = set()
        self._en_ngrams: set[bytes] = set()
        # Input-level isolation: blocks ANY target `tgt` for held-out `(ctx, src)` inputs!
        self._en_eval_inputs: set[bytes] = set()
        # Global typo-input isolation: blocks empty-ctx noisy Gold EN `src` (`workd`, `helko`, ...) under ANY ctx/tgt!
        self._en_empty_ctx_noisy_srcs: set[bytes] = set()
        self._en_eval_triples: set[bytes] = set()

        self._ro_exact: set[bytes] = set()
        self._ro_ngrams: set[bytes] = set()
        # Input-level isolation: blocks ANY target `tgt` for held-out RO input `src` (`wtashi -> atashi`, `arigat -> arigato`)!
        self._ro_eval_srcs: set[bytes] = set()
        self._ro_eval_tgts: set[bytes] = set()
        self._ro_eval_pairs: set[bytes] = set()
        # Context-pair isolation for `ro_v3` Val: blocks `(left_ctx_kana, kana)` without banning everyday bare words.
        self._ro_ctx_exact: set[bytes] = set()
        self._ro_ctx_ro_exact: set[bytes] = set()
        self.summary = LeakAuditSummary()

    def register_en_eval_texts(self, texts: Iterable[str]) -> int:
        added = 0
        for t in texts:
            norm = " ".join(
                "".join(ch if ("a" <= ch <= "z" or "0" <= ch <= "9" or ch in "' -") else " " for ch in t.lower()).split()
            )
            if not norm:
                continue
            self._en_exact.add(_sha16(norm))
            for ng in _en_ngrams(norm, self.en_ngram_n):
                self._en_ngrams.add(_sha16(ng))
            added += 1
        return added

    def register_en_eval_pairs(self, pairs: Iterable[tuple[str, str]]) -> int:
        """Register `(left_ctx, word)` eval pairs (INCLUDING empty left_ctx!) with input-level isolation."""
        added = 0
        for left_ctx, word in pairs:
            ctx_sp = _norm_ctx(left_ctx)
            w = word.strip().lower()
            if not w:
                continue
            self._en_eval_inputs.add(_sha16(f"{ctx_sp}\t{w}"))
            self._en_eval_triples.add(_sha16(f"{ctx_sp}\t{w}\t{w}"))
            if not ctx_sp:
                self._en_empty_ctx_exact.add(_sha16(w))
            else:
                full = f"{ctx_sp} {w}"
                self._en_exact.add(_sha16(full))
                for ng in _en_ngrams(full, self.en_ngram_n):
                    self._en_ngrams.add(_sha16(ng))
            added += 1
        return added

    def register_en_eval_triples(self, triples: Iterable[tuple[str, str, str]]) -> int:
        """Register `(left_ctx, src, tgt)` eval triples with strict INPUT-LEVEL isolation.

        Blocks BOTH:
          - `(ctx, src)` -> ANY `tgt` (e.g. `("", "workd") -> "word"` is blocked!)
          - empty-ctx noisy `src` (`ctx == ""` and `src != tgt`) under ANY `ctx` and ANY `tgt`!
        """
        added = 0
        for left_ctx, src, tgt in triples:
            ctx_sp = _norm_ctx(left_ctx)
            s = src.strip().lower()
            t = tgt.strip().lower()
            if not s or not t:
                continue
            self._en_eval_inputs.add(_sha16(f"{ctx_sp}\t{s}"))
            self._en_eval_triples.add(_sha16(f"{ctx_sp}\t{s}\t{t}"))
            if not ctx_sp:
                self._en_empty_ctx_exact.add(_sha16(t))
                self._en_empty_ctx_exact.add(_sha16(s))
                if s != t:
                    self._en_empty_ctx_noisy_srcs.add(_sha16(s))
            else:
                full_t = f"{ctx_sp} {t}"
                full_s = f"{ctx_sp} {s}"
                self._en_exact.add(_sha16(full_t))
                self._en_exact.add(_sha16(full_s))
                for ng in _en_ngrams(full_t, self.en_ngram_n):
                    self._en_ngrams.add(_sha16(ng))
                for ng in _en_ngrams(full_s, self.en_ngram_n):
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

    def register_ro_eval_context_pairs(self, pairs: Iterable[tuple[str, str]]) -> int:
        """Register `(left_ctx_kana, kana)` RO Val pairs without globally banning everyday bare words."""
        added = 0
        for left_ctx_kana, kana in pairs:
            lck = (left_ctx_kana or "").strip()
            k = (kana or "").strip()
            if not k:
                continue
            if not lck:
                added += self.register_ro_eval_kana([k])
                continue
            self._ro_ctx_exact.add(_sha16(f"{lck}\t{k}"))
            ctx_ro = normalize_ro_left_context(kana_to_romaji(lck, profile="hepburn"))
            if ctx_ro:
                self._ro_ctx_ro_exact.add(_sha16(f"{ctx_ro}\t{k}"))
            added += 1
        return added

    def register_ro_eval_pairs(self, pairs: Iterable[tuple[str, str]]) -> int:
        """Register `(src_romaji, tgt_romaji)` eval pairs with strict INPUT-LEVEL isolation.

        Blocks ANY `tgt` for every registered eval input `src` (e.g. `wtashi -> atashi` and
        `arigat -> arigato` are BOTH blocked, not just exact `(src, tgt)` pairs!).
        """
        added = 0
        for src, tgt in pairs:
            s = src.strip().lower()
            t = tgt.strip().lower()
            if not s or not t:
                continue
            self._ro_eval_srcs.add(_sha16(s))
            self._ro_eval_tgts.add(_sha16(t))
            self._ro_eval_pairs.add(_sha16(f"{s}\t{t}"))
            tgt_kana = romaji_to_kana(t)
            if tgt_kana:
                self._ro_exact.add(_sha16(tgt_kana))
                for ng in _ja_char_ngrams(tgt_kana, self.ja_ngram_n):
                    self._ro_ngrams.add(_sha16(ng))
            src_kana = romaji_to_kana(s)
            if src_kana and s == t:
                self._ro_exact.add(_sha16(src_kana))
                for ng in _ja_char_ngrams(src_kana, self.ja_ngram_n):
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
        if _sha16(f"{ctx_sp}\t{w}") in self._en_eval_inputs:
            self.summary.blocked_en_exact += 1
            return True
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
        """Strict INPUT-LEVEL + TARGET-LEVEL check on a dynamically generated EN sample `(eff_ctx, src, tgt)`."""
        self.summary.checked_en_samples += 1
        ctx_sp = _norm_ctx(left_ctx)
        s = src.strip().lower()
        t = tgt.strip().lower()
        # 1. Input-level isolation: `(ctx, src)` -> ANY `tgt` is strictly forbidden!
        if _sha16(f"{ctx_sp}\t{s}") in self._en_eval_inputs:
            self.summary.blocked_en_samples += 1
            return True
        # 2. Global typo-input isolation: empty-ctx held-out Gold EN noisy `src` (`workd`) is forbidden under ANY ctx/tgt!
        if _sha16(s) in self._en_empty_ctx_noisy_srcs:
            self.summary.blocked_en_samples += 1
            return True
        # 3. Exact triple guard
        if _sha16(f"{ctx_sp}\t{s}\t{t}") in self._en_eval_triples:
            self.summary.blocked_en_samples += 1
            return True
        # 4. Empty-context isolation (prevents post-dropout contamination for both src and tgt)
        if not ctx_sp:
            if _sha16(t) in self._en_empty_ctx_exact or _sha16(s) in self._en_empty_ctx_exact:
                self.summary.blocked_en_samples += 1
                return True
        else:
            if _sha16(f"{ctx_sp} {t}") in self._en_exact or _sha16(f"{ctx_sp} {s}") in self._en_exact:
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

    def is_ro_ctx_leaked(self, left_ctx_kana: str, kana: str) -> bool:
        """Check bare/ngram external isolation plus exact `(left_ctx_kana, kana)` Val pair isolation."""
        if self.is_ro_leaked(kana):
            return True
        lck = (left_ctx_kana or "").strip()
        if lck and _sha16(f"{lck}\t{kana.strip()}") in self._ro_ctx_exact:
            self.summary.blocked_ro_exact += 1
            return True
        return False

    def is_ro_sample_leaked(self, src: str, tgt: str, left_ctx_ro: str = "") -> bool:
        """Strict INPUT-LEVEL + TARGET-LEVEL check on a dynamically generated RO sample `(src_romaji, tgt_romaji)`."""
        self.summary.checked_ro_samples += 1
        s = src.strip().lower()
        t = tgt.strip().lower()
        hs = _sha16(s)
        ht = _sha16(t)
        # 1. Input-level isolation: ANY held-out Gold RO input `src` (`wtashi`, `arigat`, ...) -> ANY `tgt` is forbidden!
        if hs in self._ro_eval_srcs or ht in self._ro_eval_srcs or ht in self._ro_eval_tgts:
            self.summary.blocked_ro_samples += 1
            return True
        if _sha16(f"{s}\t{t}") in self._ro_eval_pairs:
            self.summary.blocked_ro_samples += 1
            return True
        # 2. Kana-level isolation across ALL romanization variants (Hepburn/Kunrei/Mixed) for BOTH src and tgt!
        src_kana = romaji_to_kana(s)
        if src_kana and _sha16(src_kana) in self._ro_exact:
            self.summary.blocked_ro_samples += 1
            return True
        tgt_kana = romaji_to_kana(t)
        if tgt_kana and _sha16(tgt_kana) in self._ro_exact:
            self.summary.blocked_ro_samples += 1
            return True
        # 3. Context-pair Val isolation (only when `left_ctx_ro` matches a registered Val `(ctx_ro, kana)` pair).
        if left_ctx_ro and self._ro_ctx_ro_exact:
            if src_kana and _sha16(f"{left_ctx_ro}\t{src_kana}") in self._ro_ctx_ro_exact:
                self.summary.blocked_ro_samples += 1
                return True
            if tgt_kana and _sha16(f"{left_ctx_ro}\t{tgt_kana}") in self._ro_ctx_ro_exact:
                self.summary.blocked_ro_samples += 1
                return True
        return False

    def register_external_eval_in_memory(
        self,
        en_texts: Iterable[str] = (),
        ro_kana: Iterable[str] = (),
    ) -> tuple[int, int]:
        """Register in-memory external eval EN texts and RO kana phrases (zero temp files needed)."""
        en_added = self.register_en_eval_texts(en_texts)
        ro_added = self.register_ro_eval_kana(ro_kana)
        return en_added, ro_added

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
    external_en_texts: Iterable[str] = (),
    external_ro_kana: Iterable[str] = (),
    exclude_gold: bool = True,
    ro_val_context_pairs: bool = False,
) -> EvalLeakGuard:
    """Single-source-of-truth leak guard builder.

    - `exclude_gold=True` (legacy `strict_gold` mode): blocks ALL 300 Gold EN + ALL 300 Gold RO + Val + External evals.
    - `exclude_gold=False` (`v2`/`v3` `external` policy): keeps everyday core vocabulary (`ありがとう`, `hello`, `because`,
      etc.) learnable in training while STRICTLY isolating ALL Val splits + ALL external/sealed test splits
      (JFLEG, `real_keystrokes/test_sealed`, `clean-v2 test_sealed`, `JWTDv2 test`).
    - `ro_val_context_pairs=True` (`ro_v3`): isolates `val_ro` by `(left_ctx_kana, kana)` pair rather than
      bare `kana` so everyday words appearing in `val_ro` remain learnable with other contexts!
    """
    guard = EvalLeakGuard()
    if exclude_gold:
        guard.register_en_eval_triples((g["left_ctx"], g["src"], g["tgt"]) for g in gold_en)
        guard.register_ro_eval_pairs((g["src"], g["tgt"]) for g in gold_ro)
    if val_en_rows:
        guard.register_en_eval_pairs(
            (r.get("left_ctx", ""), r.get("word") or r["tgt"])
            for r in val_en_rows
        )
    if val_ro_rows:
        if ro_val_context_pairs:
            guard.register_ro_eval_context_pairs(
                (str(r.get("left_ctx_kana") or ""), str(r["kana"]))
                for r in val_ro_rows
                if "kana" in r
            )
        else:
            guard.register_ro_eval_kana(r["kana"] for r in val_ro_rows if "kana" in r)
    if external_en_texts or external_ro_kana:
        guard.register_external_eval_in_memory(en_texts=external_en_texts, ro_kana=external_ro_kana)
    for fp in external_en_files:
        guard.register_external_eval_file(fp, mode="en")
    for fp in external_ro_files:
        guard.register_external_eval_file(fp, mode="ro")
    return guard
