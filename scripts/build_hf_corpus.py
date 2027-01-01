#!/usr/bin/env python3
"""HF-Native Streaming Corpus Builder for Sumire QWERTY English & Romaji Typo Model.

Design guarantees:
  - ZERO local Mac SSD pressure: streams directly from permissive HF datasets on Colab,
    writes compact Zstd Parquet shards to /tmp, batch-commits to HF Dataset Repo via
    `HfApi.create_commit`, and immediately deletes /tmp shards.
  - Strict Permissive Licenses ONLY (ODC-By 1.0, Apache-2.0, MIT, BSD-3-Clause, CC-BY-2.0, CC0-1.0, SCOWL/HPND).
  - ZERO CC-BY-SA, ZERO NC, ZERO ND.
  - Built-in Zipf temperature cap (`cap(w)`), SCOWL-70 whitelist + misspelling deny-list,
    modern Japanese reading overrides, bunsetsu slicing, and 0.000% EvalLeakGuard.
  - Supports `--mode pilot` (1% = 300k EN + 150k RO), `--mode full` (30M EN + 15M RO),
    and `--mode smoke` (tiny local E2E test without HF upload via `--dry-run-dir`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import hashlib
import json
import os
import random
import re
import shutil
import sys
import tempfile
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Iterator, Optional

import pyarrow as pa
import pyarrow.parquet as pq

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qwerty_typo.gold_benchmark import build_gold_en_300, build_gold_ro_300, write_gold_benchmarks
from qwerty_typo.leak_guard import EvalLeakGuard, build_eval_leak_guard
from qwerty_typo.qa import HIRAGANA_AND_LONG, run_qa_audit_on_iterables
from qwerty_typo.resources import (
    EN_MINIMAL_PAIRS,
    JA_COLLOQUIAL_AND_LOANWORD_GUARDS,
    JA_GUARD_TEMPLATES,
    JA_PROPER_NOUN_PLACES,
    JA_PROPER_NOUN_SURNAMES,
    KNOWN_EN_MISSPELLINGS_DENY,
    MODERN_JA_READING_OVERRIDES,
    compute_en_word_cap,
    compute_ro_kana_cap,
    load_en_clean_lexicon,
)
from qwerty_typo.romaji import kana_to_romaji, romaji_to_kana
from qwerty_typo.vocab import (
    MAX_EN_LEFT_CTX_CHARS,
    MAX_RO_INPUT_LEN,
    is_valid_en_word,
    normalize_ascii_text,
    normalize_en_left_context,
    save_vocabs,
)

# ---------------------------------------------------------------------------
# Regexes & text filters
# ---------------------------------------------------------------------------

RE_EN_TOKEN = re.compile(r"[A-Za-z]+(?:['’\-][A-Za-z]+)*")
RE_URL = re.compile(r"https?://\S+|www\.\S+")
RE_CODE_BLOCK = re.compile(r"```.*?```", re.DOTALL)
RE_MD_PREFIX = re.compile(r"^\s*(?:[#>*\-+]+|\d+[.)．、])\s*")
RE_JA_SENT_SPLIT = re.compile(r"(?<=[。！？\n])")
RE_EN_SENT_SPLIT = re.compile(r"(?<=[.!?\n])\s+")
RE_HAS_JA = re.compile(r"[\u3041-\u3096\u30A1-\u30F6\u4E00-\u9FFF]")
RE_HAS_ASCII_LETTER = re.compile(r"[A-Za-z]")
RE_HAS_DIGIT = re.compile(r"[0-9０-９]")
RE_BAD_WEB_NOISE = re.compile(r"(?:http|www\.|\.com|\.jp|\.html|copyright|all rights reserved)", re.IGNORECASE)
RE_JA_BOILERPLATE = re.compile(
    r"(?:本文へジャンプ|メインコンテンツへ|メニューを飛ばす|ページトップへ|トップページへ戻る|"
    r"サイトマップ|プライバシーポリシー|特定商取引法|無断転載|著作権は|ご利用いただくためには|"
    r"ブラウザの設定|有効にしてください|カートに入れる|お気に入りに追加|新規会員登録|ログインはこちら|"
    r"関連記事一覧|シェアする|ツイートする|ブックマークする)"
)

RE_JA_DUP_PARTICLE = re.compile(r"(?:にに|のの|をを|はは|がが|でで|へへ|もも)")
_BAD_RO_END_POS = frozenset({"接頭辞", "連体詞", "接続詞"})
_BAD_RO_START_SURFACES = frozenset({"場合", "こと", "もの", "ため", "よう", "ところ", "わけ", "はず", "つもり"})
_ALLOWED_RO_PARTICLE_STARTS = frozenset({"を", "は", "が", "に", "で", "と", "から", "まで", "より", "ので", "のに", "とは", "へ"})
_BAD_RO_STANDALONE_END_KANA = frozenset({"の", "を", "が", "は", "に", "で", "と", "へ", "や", "も"})
_KATA_TO_HIRA = str.maketrans({chr(c): chr(c - 0x60) for c in range(0x30A1, 0x30F7)})
BUNSETSU_HEAD_POS = frozenset({"名詞", "代名詞", "動詞", "形容詞", "形状詞", "副詞", "連体詞", "接続詞", "感動詞", "接頭辞"})
NON_HEAD_POS2 = frozenset({"非自立可能", "非自立"})

EN_SCHEMA = pa.schema(
    [
        ("left_ctx", pa.string()),
        ("word", pa.string()),
        ("source", pa.uint8()),
        ("freq_tier", pa.uint8()),
        ("is_guard", pa.bool_()),
    ]
)

RO_SCHEMA = pa.schema(
    [
        ("left_ctx_kana", pa.string()),
        ("kana", pa.string()),
        ("source", pa.uint8()),
        ("len_bucket", pa.uint8()),
        ("is_guard", pa.bool_()),
    ]
)

# Source IDs
SRC_EN_FINEWEB = 1
SRC_EN_OASST = 2
SRC_EN_TATOEBA = 3
SRC_EN_LEXICON_SYNTH = 4
SRC_EN_GUARD = 5
SRC_EN_ULTRACHAT = 6

SRC_RO_FINEWEB2 = 11
SRC_RO_LLMJP = 12
SRC_RO_TATOEBA = 13
SRC_RO_GUARD = 14


# ---------------------------------------------------------------------------
# Streaming helpers with retry
# ---------------------------------------------------------------------------

def _list_hf_parquet_uris(repo_id: str, path_in_repo: str) -> list[str]:
    from huggingface_hub import HfApi

    api = HfApi()
    files = sorted(
        x.path
        for x in api.list_repo_tree(repo_id, path_in_repo=path_in_repo, repo_type="dataset")
        if x.path.endswith(".parquet")
    )
    return [f"hf://datasets/{repo_id}/{p}" for p in files]


def _iter_hf_parquet_uris(
    uris: list[str],
    text_field: str,
    max_docs: int,
    skip_docs: int = 0,
) -> Iterator[str]:
    """Stream directly from HF parquet files with column projection (`columns=[text_field]`)
    via `HfFileSystem` + `pyarrow.parquet.ParquetFile`.

    Avoids `datasets` 27k-file metadata resolution and full-row downloads (10x+ faster, zero hangs).
    """
    from huggingface_hub import HfFileSystem

    if not uris:
        return
    fs = HfFileSystem()
    seen = 0
    yielded = 0
    for uri in uris:
        fs_path = uri[len("hf://") :] if uri.startswith("hf://") else uri
        for attempt in range(5):
            try:
                with fs.open(fs_path, "rb") as f:
                    pf = pq.ParquetFile(f)
                    for rg_idx in range(pf.num_row_groups):
                        rg_rows = pf.metadata.row_group(rg_idx).num_rows
                        if seen + rg_rows <= skip_docs:
                            seen += rg_rows
                            continue
                        table = pf.read_row_group(rg_idx, columns=[text_field])
                        col = table.column(0).to_pylist()
                        for txt in col:
                            if seen < skip_docs:
                                seen += 1
                                continue
                            seen += 1
                            if isinstance(txt, str) and txt.strip():
                                yield txt
                                yielded += 1
                                if yielded >= max_docs:
                                    return
                break
            except Exception as e:
                wait = min(60, 5 * (2**attempt))
                print(f"[WARN] HF ParquetFile stream {fs_path} failed (attempt {attempt+1}/5): {e}. Retrying in {wait}s...", flush=True)
                time.sleep(wait)
        else:
            raise RuntimeError(f"Failed to stream {fs_path} after 5 retries")


def _iter_hf_text_stream(
    repo_id: str,
    name: Optional[str],
    split: str,
    text_field: str,
    max_docs: int,
    skip_docs: int = 0,
    lang_filter: Optional[tuple[str, str]] = None,
) -> Iterator[str]:
    from datasets import load_dataset

    for attempt in range(5):
        try:
            kwargs: dict[str, Any] = {"split": split, "streaming": True}
            if name is not None:
                kwargs["name"] = name
            ds = load_dataset(repo_id, **kwargs)
            seen = 0
            yielded = 0
            for row in ds:
                if lang_filter is not None:
                    fk, fv = lang_filter
                    if row.get(fk) != fv:
                        continue
                if seen < skip_docs:
                    seen += 1
                    continue
                seen += 1
                if text_field in ("conversations", "messages"):
                    convs = row.get(text_field)
                    if isinstance(convs, list):
                        for turn in convs:
                            if isinstance(turn, dict):
                                txt = turn.get("content") or turn.get("value") or ""
                                if isinstance(txt, str) and txt.strip():
                                    yield txt
                                    yielded += 1
                                    if yielded >= max_docs:
                                        return
                else:
                    txt = row.get(text_field)
                    if isinstance(txt, str) and txt.strip():
                        yield txt
                        yielded += 1
                        if yielded >= max_docs:
                            return
            return
        except Exception as e:
            wait = min(60, 5 * (2**attempt))
            print(f"[WARN] HF stream {repo_id} ({name}) failed (attempt {attempt+1}/5): {e}. Retrying in {wait}s...", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"Failed to stream {repo_id} ({name}) after 5 retries")


# ---------------------------------------------------------------------------
# English extraction & online Zipf frequency ranker
# ---------------------------------------------------------------------------

def extract_en_pairs_from_text(
    text: str,
    clean_en_vocab: frozenset[str],
) -> list[tuple[str, str]]:
    """Extract clean `(left_ctx, word)` pairs from raw English prose without splitting contractions."""
    if not text or len(text) < 15:
        return []
    cleaned = RE_CODE_BLOCK.sub(" ", text)
    cleaned = RE_URL.sub(" ", cleaned)
    pairs: list[tuple[str, str]] = []
    for sent in RE_EN_SENT_SPLIT.split(cleaned):
        sent = sent.strip()
        if len(sent) < 10 or len(sent) > 500 or RE_BAD_WEB_NOISE.search(sent):
            continue
        norm_sent = normalize_ascii_text(sent)
        matches = list(RE_EN_TOKEN.finditer(norm_sent))
        if len(matches) < 2:
            continue
        for idx, m in enumerate(matches):
            w = m.group(0).strip("'-")
            if len(w) < 2 or not is_valid_en_word(w):
                continue
            if w not in clean_en_vocab or w in KNOWN_EN_MISSPELLINGS_DENY:
                continue
            raw_left = norm_sent[: m.start()]
            left_ctx = normalize_en_left_context(raw_left, max_chars=MAX_EN_LEFT_CTX_CHARS)
            pairs.append((left_ctx, w))
    return pairs


def estimate_en_word_ranks(
    clean_en_vocab: frozenset[str],
    docs_iter: Iterator[str],
) -> dict[str, int]:
    """Compute modern English word ranks strictly from ODC-By FineWeb stream (zero CC-BY-SA wordfreq!)."""
    counts: Counter[str] = Counter()
    for doc in docs_iter:
        norm = normalize_ascii_text(RE_URL.sub(" ", doc))
        for m in RE_EN_TOKEN.finditer(norm):
            w = m.group(0).strip("'-")
            if w in clean_en_vocab and w not in KNOWN_EN_MISSPELLINGS_DENY:
                counts[w] += 1
    ranks: dict[str, int] = {}
    for rank_idx, (w, _) in enumerate(counts.most_common(), start=1):
        ranks[w] = rank_idx
    # Assign deterministic tail rank for unseen SCOWL words
    tail = len(ranks) + 1
    for w in sorted(clean_en_vocab):
        if w not in ranks:
            ranks[w] = tail
            tail += 1
    return ranks


# ---------------------------------------------------------------------------
# Japanese SudachiPy parallel worker for reading extraction & bunsetsu slicing
# ---------------------------------------------------------------------------

_WORKER_TOKENIZER: Any = None
_WORKER_MODE: Any = None


def _init_ja_worker() -> None:
    global _WORKER_TOKENIZER, _WORKER_MODE
    import sudachipy

    _WORKER_TOKENIZER = sudachipy.Dictionary(dict="core").create()
    _WORKER_MODE = sudachipy.SplitMode.C


def _ja_chunk_to_kana_slices(texts: list[str]) -> list[tuple[str, str, int, bool]]:
    """Worker: convert raw Japanese texts into clean modern smartphone hiragana bunsetsu/short sentences
    paired with preceding 1-2 bunsetsu `left_ctx_kana` (<=12 kana)."""
    global _WORKER_TOKENIZER, _WORKER_MODE
    if _WORKER_TOKENIZER is None:
        _init_ja_worker()

    out: list[tuple[str, str, int, bool]] = []
    for raw in texts:
        if not raw or not RE_HAS_JA.search(raw):
            continue
        cleaned = RE_CODE_BLOCK.sub("\n", raw)
        cleaned = RE_URL.sub(" ", cleaned)
        for sent in RE_JA_SENT_SPLIT.split(cleaned):
            sent = RE_MD_PREFIX.sub("", sent).strip()
            if len(sent) < 4 or len(sent) > 120:
                continue
            if (
                RE_HAS_ASCII_LETTER.search(sent)
                or RE_HAS_DIGIT.search(sent)
                or RE_BAD_WEB_NOISE.search(sent)
                or RE_JA_BOILERPLATE.search(sent)
            ):
                continue
            # Require predominantly Japanese characters
            ja_chars = len(RE_HAS_JA.findall(sent))
            if ja_chars / max(1, len(sent)) < 0.70:
                continue

            try:
                morphemes = _WORKER_TOKENIZER.tokenize(sent, _WORKER_MODE)
            except Exception:
                continue

            # Group into bunsetsu with MODERN_JA_READING_OVERRIDES and POS boundary metadata
            # Each bunsetsu stores (yomi, head_pos, head_surf, tail_pos)
            bunsetsu_list: list[tuple[str, str, str, str]] = []
            cur_yomi: list[str] = []
            cur_head_pos = ""
            cur_head_surf = ""
            cur_tail_pos = ""
            valid_sent = True
            consec_numerals = 0
            for m in morphemes:
                surf = m.surface()
                pos = m.part_of_speech()
                pos0 = pos[0] if pos else ""
                pos1 = pos[1] if len(pos) > 1 else ""
                if pos0 in ("補助記号", "空白"):
                    if cur_yomi:
                        bunsetsu_list.append(("".join(cur_yomi), cur_head_pos, cur_head_surf, cur_tail_pos))
                        cur_yomi = []
                    consec_numerals = 0
                    continue
                if pos0 == "記号":
                    valid_sent = False
                    break
                if pos1 == "数詞":
                    consec_numerals += 1
                    if consec_numerals >= 3:
                        valid_sent = False
                        break
                else:
                    consec_numerals = 0

                override = MODERN_JA_READING_OVERRIDES.get(surf)
                if override is not None:
                    yomi = override
                else:
                    rf = m.reading_form()
                    if not rf or rf == "*":
                        yomi = surf.translate(_KATA_TO_HIRA)
                    else:
                        yomi = rf.translate(_KATA_TO_HIRA)
                    if surf == "私" and yomi == "わたくし":
                        yomi = "わたし"
                    elif surf == "今日" and yomi == "こんにち":
                        yomi = "きょう"
                    elif surf == "日本" and yomi == "にっぽん":
                        yomi = "にほん"

                if not yomi or any(ch not in HIRAGANA_AND_LONG for ch in yomi):
                    valid_sent = False
                    break

                # Attach prefix (`接頭辞`: ご/お/非/未) to the FOLLOWING bunsetsu, never leave dangling at end!
                # Also merge 1-char suffix-like nouns (`機`, `者`, `用`, `法`, `時`, `化`) into preceding noun
                # so compound nouns (`精算機`, `釣銭機`, `利用者`) are never severed into broken slices (`きのどうにゅうが`).
                is_head = (pos0 in BUNSETSU_HEAD_POS) and (pos1 not in NON_HEAD_POS2)
                is_compound_tail_noun = cur_tail_pos == "名詞" and pos0 == "名詞" and len(surf) == 1
                if is_head and cur_yomi and cur_tail_pos != "接頭辞" and not is_compound_tail_noun:
                    bunsetsu_list.append(("".join(cur_yomi), cur_head_pos, cur_head_surf, cur_tail_pos))
                    cur_yomi = [yomi]
                    cur_head_pos = pos0
                    cur_head_surf = surf
                    cur_tail_pos = pos0
                else:
                    if not cur_yomi:
                        cur_head_pos = pos0
                        cur_head_surf = surf
                    cur_yomi.append(yomi)
                    cur_tail_pos = pos0

            if cur_yomi:
                bunsetsu_list.append(("".join(cur_yomi), cur_head_pos, cur_head_surf, cur_tail_pos))
            if not valid_sent or not bunsetsu_list:
                continue

            # Emit natural 1..6 bunsetsu slices matching smartphone composing lengths (3..42 kana, <=78 romaji)
            # Also emit a controlled fraction of valid particle-initial multi-bunsetsu slices (e.g. `をも〜`, `とは〜`)
            # so the model stops hallucinating `<BOS_RO>` `$APPEND_*` edits on clause-fragment inputs!
            nb = len(bunsetsu_list)
            for start in range(nb):
                _, start_pos, start_surf, _ = bunsetsu_list[start]
                is_particle_start = (start_pos == "助詞" and start_surf in _ALLOWED_RO_PARTICLE_STARTS)
                if start_pos in ("助動詞", "接尾辞") or start_surf in _BAD_RO_START_SURFACES:
                    continue
                if start_pos == "助詞" and not is_particle_start:
                    continue
                left_ctx_kana = "".join(bunsetsu_list[j][0] for j in range(max(0, start - 2), start))[-12:]
                acc = ""
                for span in range(1, min(7, nb - start + 1)):
                    seg_yomi, _, _, end_pos = bunsetsu_list[start + span - 1]
                    acc += seg_yomi
                    kl = len(acc)
                    if kl < (6 if is_particle_start else 3):
                        continue
                    if is_particle_start and span < 2:
                        continue
                    if kl > 42 or kl * 2 + 4 > MAX_RO_INPUT_LEN:
                        break
                    # Never end on dangling prefix/adnominal/conjunction (`ぶんしょうをご`) or dup-particle typo
                    if end_pos in _BAD_RO_END_POS or RE_JA_DUP_PARTICLE.search(acc):
                        continue
                    # For single-bunsetsu slices (span == 1), disallow dangling trailing particle (`りろんの`, `ぎじゅつが`)
                    if span == 1 and end_pos == "助詞" and acc[-1] in _BAD_RO_STANDALONE_END_KANA:
                        continue
                    if kl <= 6:
                        bucket = 0
                    elif kl <= 15:
                        bucket = 1
                    else:
                        bucket = 2
                    out.append((left_ctx_kana, acc, bucket, is_particle_start))
    return out


def _run_bounded_ja_stream(
    doc_iter: Iterator[str],
    workers: int,
    batch_docs: int,
    on_slices: Any,
) -> None:
    """Process a Japanese text stream with bounded in-flight ProcessPoolExecutor tasks.

    Prevents HTTP stream over-buffering and guarantees instant clean exit once `on_slices(slices)` returns True.
    """
    max_in_flight = max(2, workers * 2)
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_ja_worker,
    ) as ex:
        in_flight: set[concurrent.futures.Future] = set()
        buf: list[str] = []
        done_flag = False

        def _drain(block_all: bool = False) -> bool:
            nonlocal done_flag
            while in_flight and (block_all or len(in_flight) >= max_in_flight):
                finished, _ = concurrent.futures.wait(
                    in_flight, return_when=concurrent.futures.FIRST_COMPLETED
                )
                for fut in finished:
                    in_flight.remove(fut)
                    if done_flag:
                        continue
                    slices = fut.result()
                    if on_slices(slices):
                        done_flag = True
                if done_flag:
                    for fut in list(in_flight):
                        fut.cancel()
                    return True
            return done_flag

        for doc in doc_iter:
            buf.append(doc)
            if len(buf) >= batch_docs:
                in_flight.add(ex.submit(_ja_chunk_to_kana_slices, buf))
                buf = []
                if _drain(block_all=False):
                    break
        if buf and not done_flag:
            in_flight.add(ex.submit(_ja_chunk_to_kana_slices, buf))
        if not done_flag:
            _drain(block_all=True)


# ---------------------------------------------------------------------------
# Guard & Synthetic Long-Tail generators (CC0-1.0)
# ---------------------------------------------------------------------------

def generate_en_guard_rows(
    guard_words: frozenset[str],
    clean_en_vocab: frozenset[str],
    target_n: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    casual_slang = {
        "btw", "lol", "omg", "idk", "tbh", "imo", "imho", "fyi", "asap", "brb", "afk", "thx", "ty", "np",
        "gonna", "wanna", "gotta", "kinda", "sorta", "dunno", "yeah", "yep", "nope", "okay", "ok",
    }
    place_food = {
        "tokyo", "osaka", "kyoto", "shibuya", "shinjuku", "yokohama", "nagoya", "sapporo", "fukuoka",
        "anime", "manga", "ramen", "sushi", "karaoke", "matcha", "sakura",
    }
    tech_templates = ("i_use", "check_on", "open", "install", "update", "using", "in", "")
    casual_templates = ("hey", "i_am", "i_really", "well,", "okay,", "so", "")
    place_templates = ("in", "near", "love", "visit", "eat", "from", "")

    gw_list = sorted(w for w in guard_words if w in clean_en_vocab and is_valid_en_word(w))
    rows: list[dict[str, Any]] = []
    # Minimal pairs with rich unambiguous context
    mp_contexts: list[tuple[str, str]] = [
        ("he_came", "from"), ("message_sent", "from"), ("far_away", "from"),
        ("fill_out_this", "form"), ("application", "form"), ("in_the", "form"),
        ("over", "there"), ("is_anyone", "there"), ("put_it", "there"),
        ("in", "their"), ("that_is", "their"), ("with", "their"),
        ("i_think", "they're"), ("because", "they're"), ("know_if", "they're"),
        ("the_dog_wagged", "its"), ("on", "its"), ("lost", "its"),
        ("i_think", "it's"), ("because", "it's"), ("maybe", "it's"),
        ("is_that", "your"), ("check", "your"), ("send", "your"),
        ("i_think", "you're"), ("glad", "you're"), ("if", "you're"),
        ("better", "than"), ("more", "than"), ("other", "than"),
        ("and", "then"), ("back", "then"), ("until", "then"),
        ("very", "quiet"), ("please_be", "quiet"), ("stay", "quiet"),
        ("is", "quite"), ("not", "quite"), ("was", "quite"),
        ("do_not", "lose"), ("will", "lose"), ("might", "lose"),
        ("feels", "loose"), ("is_too", "loose"), ("came", "loose"),
        ("check_the", "weather"), ("nice", "weather"), ("bad", "weather"),
        ("know", "whether"), ("ask", "whether"), ("unsure", "whether"),
    ]
    rows: list[dict[str, Any]] = []
    # Deterministically enumerate unique guard combinations (O(unique), instant even in full 45M mode!)
    for ctx, w in mp_contexts:
        if w in clean_en_vocab:
            rows.append({"left_ctx": ctx, "word": w, "source": SRC_EN_GUARD, "freq_tier": 1, "is_guard": False})
    for w in gw_list:
        templates = casual_templates if w in casual_slang else (place_templates if w in place_food else tech_templates)
        for ctx in templates:
            rows.append({"left_ctx": ctx, "word": w, "source": SRC_EN_GUARD, "freq_tier": 6, "is_guard": True})
    rng.shuffle(rows)
    return rows[:target_n]


def generate_ro_guard_rows(target_n: int, rng: random.Random) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    curated: list[dict[str, Any]] = []
    for kana, is_g in JA_COLLOQUIAL_AND_LOANWORD_GUARDS:
        if any(ch not in HIRAGANA_AND_LONG for ch in kana):
            continue
        kl = len(kana)
        bucket = 0 if kl <= 6 else (1 if kl <= 15 else 2)
        curated.append({"left_ctx_kana": "", "kana": kana, "source": SRC_RO_GUARD, "len_bucket": bucket, "is_guard": is_g})
    for tmpl in JA_GUARD_TEMPLATES:
        if "{name}" in tmpl:
            for name in JA_PROPER_NOUN_SURNAMES:
                kana = tmpl.format(name=name)
                kl = len(kana)
                bucket = 0 if kl <= 6 else (1 if kl <= 15 else 2)
                rows.append({"left_ctx_kana": "", "kana": kana, "source": SRC_RO_GUARD, "len_bucket": bucket, "is_guard": True})
        else:
            for place in JA_PROPER_NOUN_PLACES:
                kana = tmpl.format(place=place)
                kl = len(kana)
                bucket = 0 if kl <= 6 else (1 if kl <= 15 else 2)
                rows.append({"left_ctx_kana": "", "kana": kana, "source": SRC_RO_GUARD, "len_bucket": bucket, "is_guard": True})
    rng.shuffle(curated)
    rng.shuffle(rows)
    return (curated + rows)[:target_n]


def collect_external_eval_texts_for_leak_guard(token: Optional[str] = None) -> tuple[list[str], list[str]]:
    """Fetch external/sealed eval texts/kana to enforce 0.000% contamination in `leak_policy='external'`.

    Registers:
      - EN: `jhu-clsp/jfleg` test sentences, `clean-v2/real_keystrokes/test_sealed.parquet` sentences,
            `clean-v2/data/test_sealed/part-00000.parquet` EN texts.
      - RO: `hpprc/JWTDv2` test pure-kana runs, `clean-v2/data/test_sealed/part-00000.parquet` JA kana runs.
    NOTE: Deliberately does NOT fetch or touch official AJIMEE / Anthy benchmarks.
    """
    from huggingface_hub import hf_hub_download

    en_texts: list[str] = []
    ro_kana: list[str] = []
    # Use len >= 6 so short everyday standalone words (`ありがとう`, `おはよう`, `すみません`)
    # stay learnable while test phrases/sentences are strictly isolated.
    re_hira = re.compile(r"[ぁ-ゖァ-ヶー]{6,}")

    with tempfile.TemporaryDirectory(prefix="sumire_ext_guard_") as td:
        p_jfleg = hf_hub_download("jhu-clsp/jfleg", repo_type="dataset", filename="data/test-00000-of-00001.parquet", local_dir=td)
        tbl = pq.read_table(p_jfleg)
        for s in tbl["sentence"].to_pylist():
            if s:
                en_texts.append(str(s))
        for corrs in tbl["corrections"].to_pylist():
            if isinstance(corrs, list):
                for c in corrs:
                    if c:
                        en_texts.append(str(c))

        p_rk = hf_hub_download(
            "KazumaNaka/sumire-qwerty-typo-clean-v2",
            repo_type="dataset",
            filename="real_keystrokes/test_sealed.parquet",
            local_dir=td,
            token=token,
        )
        tbl_rk = pq.read_table(p_rk, columns=["src", "tgt"])
        for s, t in zip(tbl_rk["src"].to_pylist(), tbl_rk["tgt"].to_pylist()):
            if s:
                en_texts.append(str(s))
            if t:
                en_texts.append(str(t))

        p_c2 = hf_hub_download(
            "KazumaNaka/sumire-qwerty-typo-clean-v2",
            repo_type="dataset",
            filename="data/test_sealed/part-00000.parquet",
            local_dir=td,
            token=token,
        )
        tbl_c2 = pq.read_table(p_c2, columns=["text", "lang"])
        for txt, lang in zip(tbl_c2["text"].to_pylist(), tbl_c2["lang"].to_pylist()):
            if not txt:
                continue
            ts = str(txt)
            if lang == "en":
                en_texts.append(ts)
            elif lang == "ja":
                hira = ts.translate(_KATA_TO_HIRA)
                for run in re_hira.findall(hira):
                    if all(ch in HIRAGANA_AND_LONG for ch in run):
                        ro_kana.append(run)
                if ts.isascii() and ts.isalpha() and len(ts) >= 3:
                    rk = romaji_to_kana(ts.lower())
                    if len(rk) >= 6 and all(ch in HIRAGANA_AND_LONG for ch in rk):
                        ro_kana.append(rk)

        p_jwtd = hf_hub_download("hpprc/JWTDv2", repo_type="dataset", filename="data/test-00000-of-00001.parquet", local_dir=td)
        tbl_jw = pq.read_table(p_jwtd, columns=["pre_text", "post_text"])
        for pre, post in zip(tbl_jw["pre_text"].to_pylist(), tbl_jw["post_text"].to_pylist()):
            for raw_t in (pre, post):
                if not raw_t:
                    continue
                hira = str(raw_t).translate(_KATA_TO_HIRA)
                for run in re_hira.findall(hira):
                    if all(ch in HIRAGANA_AND_LONG for ch in run):
                        ro_kana.append(run)

    return list(dict.fromkeys(en_texts)), list(dict.fromkeys(ro_kana))


# ---------------------------------------------------------------------------
# Atomic QA-Before-Publish HF Uploader (zero failed data & zero mixed shards!)
# ---------------------------------------------------------------------------

def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class AtomicHFPublisher:
    """Guarantees two strict production invariants:
      1. NEVER mixes old and new shards (fail-fast if target prefix exists without --overwrite;
         deletes obsolete files in the same atomic publish commit when --overwrite is set).
      2. NEVER publishes to the target prefix until 100% full-corpus 8-Gate QA passes!
         - In `local_stage=True` (smoke/pilot): keeps all files in /tmp until QA passes,
           then publishes in ONE single atomic commit.
         - In `local_stage=False` (full 45M): batch-uploads shards to an isolated `_staging/<run_id>/`
           prefix, runs full-corpus streaming QA, and atomically promotes to `<path_prefix>` via
           server-side `CommitOperationCopy` + deletes obsolete & staging files ONLY if QA passes.
    """

    def __init__(
        self,
        repo_id: Optional[str],
        path_prefix: str,
        dry_run_dir: Optional[Path] = None,
        batch_size: int = 8,
        overwrite: bool = False,
        local_stage: bool = True,
    ) -> None:
        self.repo_id = repo_id
        self.path_prefix = path_prefix.strip("/")
        self.dry_run_dir = dry_run_dir
        self.batch_size = batch_size
        self.overwrite = overwrite
        self.local_stage = local_stage
        self.run_id = time.strftime("%Y%m%d_%H%M%S")
        self.staging_prefix = f"_staging/{self.path_prefix}_{self.run_id}"
        self.api: Any = None
        self.existing_target_files: list[str] = []

        # Track staged files: rel_path -> (local_path_or_None, staged_remote_path_or_None, sha256, size_bytes)
        self.records: dict[str, tuple[Optional[Path], Optional[str], str, int]] = {}
        self.pending_staging: list[tuple[Path, str]] = []
        self.total_uploaded_bytes = 0
        self.total_commits = 0

        if self.dry_run_dir is not None:
            target_root = self.dry_run_dir / self.path_prefix if self.path_prefix else self.dry_run_dir
            if target_root.exists():
                existing = [str(p.relative_to(self.dry_run_dir)) for p in target_root.rglob("*") if p.is_file()]
                if existing and not self.overwrite:
                    raise RuntimeError(
                        f"Target dry-run prefix '{self.path_prefix}' already contains {len(existing)} files. "
                        "Refusing to mix old and new shards. Pass --overwrite to replace atomically or choose a new --path-prefix."
                    )
                self.existing_target_files = sorted(existing)
            self.dry_run_dir.mkdir(parents=True, exist_ok=True)
        elif self.repo_id:
            from huggingface_hub import HfApi

            self.api = HfApi()
            self.api.create_repo(repo_id=self.repo_id, repo_type="dataset", private=True, exist_ok=True)
            all_files = sorted(self.api.list_repo_files(repo_id=self.repo_id, repo_type="dataset"))
            pfx = f"{self.path_prefix}/" if self.path_prefix else ""
            existing = [f for f in all_files if (f.startswith(pfx) if pfx else not f.startswith("_staging/"))]
            if existing and not self.overwrite:
                raise RuntimeError(
                    f"Target prefix '{self.path_prefix}' already exists on {self.repo_id} ({len(existing)} files). "
                    "Refusing to mix old and new shards. Pass --overwrite to replace atomically after QA passes, "
                    "or choose a new --path-prefix."
                )
            self.existing_target_files = existing

    def remote_path(self, rel: str) -> str:
        rel = rel.lstrip("/")
        return f"{self.path_prefix}/{rel}" if self.path_prefix else rel

    def staging_remote_path(self, rel: str) -> str:
        rel = rel.lstrip("/")
        return f"{self.staging_prefix}/{rel}"

    def _create_commit_with_retry(self, operations: list[Any], commit_message: str) -> None:
        for attempt in range(5):
            try:
                self.api.create_commit(
                    repo_id=self.repo_id,
                    repo_type="dataset",
                    operations=operations,
                    commit_message=commit_message,
                )
                self.total_commits += 1
                return
            except Exception as e:
                wait = min(90, 10 * (2**attempt))
                print(
                    f"[WARN] HF create_commit failed (attempt {attempt+1}/5): {e}. Retrying in {wait}s...",
                    flush=True,
                )
                time.sleep(wait)
        raise RuntimeError(f"HF create_commit failed after 5 retries: {commit_message}")

    def stage_file(self, local_path: Path, rel: str, keep_local: bool = False) -> None:
        rel = rel.lstrip("/")
        sha = _file_sha256(local_path)
        size = local_path.stat().st_size
        if self.dry_run_dir is not None or self.local_stage:
            # Keep staged locally in tmp_dir until QA passes (0 HF mutations before QA!)
            self.records[rel] = (local_path, None, sha, size)
            return
        # Full mode: upload large parquet shards to isolated `_staging/` prefix to keep /tmp tiny
        if keep_local or not rel.endswith(".parquet"):
            self.records[rel] = (local_path, None, sha, size)
            return
        st_rp = self.staging_remote_path(rel)
        self.records[rel] = (None, st_rp, sha, size)
        self.pending_staging.append((local_path, st_rp))
        if len(self.pending_staging) >= self.batch_size:
            self.flush_staging()

    def flush_staging(self) -> None:
        if not self.pending_staging or self.dry_run_dir is not None or self.local_stage:
            return
        from huggingface_hub import CommitOperationAdd

        ops = [
            CommitOperationAdd(path_in_repo=rp, path_or_fileobj=str(lp))
            for lp, rp in self.pending_staging
        ]
        batch_bytes = sum(lp.stat().st_size for lp, _ in self.pending_staging)
        self._create_commit_with_retry(
            ops,
            f"Stage {len(self.pending_staging)} shards under {self.staging_prefix}",
        )
        self.total_uploaded_bytes += batch_bytes
        for lp, _ in self.pending_staging:
            if lp.exists():
                lp.unlink()
        print(
            f"[HF-STAGE] Staged {len(self.pending_staging)} files ({batch_bytes / (1024*1024):.1f} MB) -> "
            f"{self.staging_prefix} (total={self.total_uploaded_bytes / (1024*1024):.1f} MB)",
            flush=True,
        )
        self.pending_staging.clear()

    def iter_staged_parquet_rows(self, prefix_rel: str, scratch_dir: Path) -> Iterator[dict[str, Any]]:
        """Stream 100% of rows from all staged parquet shards matching `prefix_rel` (local or `_staging/`)."""
        matched = sorted(r for r in self.records if r.startswith(prefix_rel) and r.endswith(".parquet"))
        for rel in matched:
            lp, st_rp, _, _ = self.records[rel]
            if lp is not None and lp.is_file():
                tbl = pq.read_table(lp)
                for row in tbl.to_pylist():
                    yield row
            elif st_rp is not None and self.repo_id:
                from huggingface_hub import hf_hub_download

                dl = Path(
                    hf_hub_download(
                        repo_id=self.repo_id,
                        repo_type="dataset",
                        filename=st_rp,
                        local_dir=str(scratch_dir),
                    )
                )
                try:
                    tbl = pq.read_table(dl)
                    for row in tbl.to_pylist():
                        yield row
                finally:
                    dl.unlink(missing_ok=True)

    def record_qa_failure(self, qa_path: Path) -> None:
        """Record failure diagnostics in `_staging/` ONLY (live target prefix stays 100% untouched!)."""
        if self.dry_run_dir is not None or self.local_stage or not self.repo_id:
            print(f"[QA-FAIL] Target '{self.path_prefix}' was NOT modified (0 HF commits).", flush=True)
            return
        from huggingface_hub import CommitOperationAdd

        self._create_commit_with_retry(
            [CommitOperationAdd(path_in_repo=self.staging_remote_path("FAILED_QA.json"), path_or_fileobj=str(qa_path))],
            f"Record QA failure diagnostics under {self.staging_prefix} (live {self.path_prefix} untouched)",
        )

    def publish_atomically(self, commit_message: str) -> None:
        """Publish ALL verified files to `path_prefix` in ONE atomic commit (replacing any obsolete files)."""
        self.flush_staging()
        new_target_paths = {self.remote_path(rel) for rel in self.records}

        if self.dry_run_dir is not None:
            # Clean obsolete files under dry-run target prefix
            for old_rel in self.existing_target_files:
                if old_rel not in new_target_paths:
                    (self.dry_run_dir / old_rel).unlink(missing_ok=True)
            for rel, (lp, _, _, size) in sorted(self.records.items()):
                assert lp is not None and lp.is_file()
                dest = self.dry_run_dir / self.remote_path(rel)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(lp, dest)
                self.total_uploaded_bytes += size
            print(
                f"[DRY-RUN] Atomically published {len(self.records)} files "
                f"({self.total_uploaded_bytes / (1024*1024):.2f} MB) -> {self.dry_run_dir / self.path_prefix}",
                flush=True,
            )
            return

        from huggingface_hub import CommitOperationAdd, CommitOperationCopy, CommitOperationDelete

        ops: list[Any] = []
        # 1. Delete obsolete files under target prefix so old and new shards can NEVER coexist
        for old_rp in self.existing_target_files:
            if old_rp not in new_target_paths:
                ops.append(CommitOperationDelete(path_in_repo=old_rp))

        # 2. Add/Copy all verified files into target prefix
        staged_to_cleanup: list[str] = []
        upload_bytes = 0
        for rel, (lp, st_rp, _, size) in sorted(self.records.items()):
            target_rp = self.remote_path(rel)
            if lp is not None and lp.is_file():
                ops.append(CommitOperationAdd(path_in_repo=target_rp, path_or_fileobj=str(lp)))
                upload_bytes += size
            elif st_rp is not None:
                ops.append(CommitOperationCopy(src_path_in_repo=st_rp, path_in_repo=target_rp))
                staged_to_cleanup.append(st_rp)
            else:
                raise RuntimeError(f"Missing staged file source for {rel}")

        # 3. Clean up temporary `_staging/` entries in the exact same atomic commit
        for st_rp in staged_to_cleanup:
            ops.append(CommitOperationDelete(path_in_repo=st_rp))

        self._create_commit_with_retry(ops, commit_message)
        self.total_uploaded_bytes += upload_bytes
        print(
            f"[HF-PUBLISH] Atomically published {len(self.records)} verified files -> "
            f"{self.repo_id}/{self.path_prefix} (commits={self.total_commits}, "
            f"uploaded={self.total_uploaded_bytes / (1024*1024):.2f} MB)",
            flush=True,
        )

    def file_checksums(self) -> dict[str, dict[str, Any]]:
        return {
            rel: {"sha256": sha, "bytes": size}
            for rel, (_, _, sha, size) in sorted(self.records.items())
        }


def _write_parquet_zstd(rows: list[dict[str, Any]], schema: pa.Schema, out_path: Path) -> None:
    cols = {field.name: [r[field.name] for r in rows] for field in schema}
    table = pa.Table.from_pydict(cols, schema=schema)
    pq.write_table(table, out_path, compression="zstd", compression_level=6)


# ---------------------------------------------------------------------------
# Main build pipeline
# ---------------------------------------------------------------------------

def run_build(args: argparse.Namespace) -> None:
    t0 = time.time()
    rng = random.Random(args.seed)
    clean_en_vocab, _, guard_words = load_en_clean_lexicon()
    print(f"[INIT] Loaded SCOWL-70 + Sumire manual clean EN lexicon: {len(clean_en_vocab):,} words", flush=True)

    if args.mode == "smoke":
        en_target = 6_000
        ro_target = 3_000
        shard_size = 3_000
        val_en_n = 500
        val_ro_n = 500
        rank_docs = 500
        cap_scale = en_target / 30_000_000
        path_prefix = args.path_prefix or "smoke"
    elif args.mode == "pilot":
        en_target = 300_000
        ro_target = 150_000
        shard_size = 150_000
        val_en_n = 5_000
        val_ro_n = 5_000
        rank_docs = 30_000
        cap_scale = en_target / 30_000_000
        path_prefix = args.path_prefix or "pilot"
    elif args.mode == "medium":
        en_target = 10_000_000
        ro_target = 5_000_000
        shard_size = 500_000
        val_en_n = 10_000
        val_ro_n = 10_000
        rank_docs = 100_000
        cap_scale = en_target / 30_000_000
        path_prefix = args.path_prefix or "v2_15m"
    elif args.mode == "ro_v3_smoke":
        en_target = 0
        ro_target = 3_000
        shard_size = 3_000
        val_en_n = 0
        val_ro_n = 500
        rank_docs = 0
        cap_scale = 0.0
        path_prefix = args.path_prefix or "ro_v3_smoke"
    elif args.mode == "ro_v3":
        en_target = 0
        ro_target = 12_000_000
        shard_size = 500_000
        val_en_n = 0
        val_ro_n = 15_000
        rank_docs = 0
        cap_scale = 0.0
        path_prefix = args.path_prefix or "ro_v3_12m"
    elif args.mode == "v3_smoke":
        en_target = 6_000
        ro_target = 3_000
        shard_size = 3_000
        val_en_n = 500
        val_ro_n = 500
        rank_docs = 500
        cap_scale = en_target / 30_000_000
        path_prefix = args.path_prefix or "v3_smoke"
    elif args.mode == "v3":
        en_target = 12_000_000
        ro_target = 12_000_000
        shard_size = 500_000
        val_en_n = 15_000
        val_ro_n = 15_000
        rank_docs = 100_000
        cap_scale = en_target / 30_000_000
        path_prefix = args.path_prefix or "v3_24m"
    else:  # full
        en_target = 30_000_000
        ro_target = 15_000_000
        shard_size = 500_000
        val_en_n = 20_000
        val_ro_n = 20_000
        rank_docs = 150_000
        cap_scale = 1.0
        path_prefix = args.path_prefix or "v1"

    tmp_dir = Path(tempfile.mkdtemp(prefix="sumire_qwerty_build_"))
    try:
        uploader = AtomicHFPublisher(
            repo_id=None if args.dry_run_dir else args.hf_repo,
            path_prefix=path_prefix,
            dry_run_dir=Path(args.dry_run_dir) if args.dry_run_dir else None,
            batch_size=args.batch_commit_size,
            overwrite=bool(args.overwrite),
            local_stage=args.mode in ("smoke", "pilot", "ro_v3_smoke", "v3_smoke"),
        )

        # 1. Configure LeakGuard according to leak_policy ("external" keeps everyday words learnable;
        #    "strict_gold" preserves legacy Gold exclusion).
        gold_dir = tmp_dir / "eval"
        gold_en_path, gold_ro_path = write_gold_benchmarks(gold_dir)
        gold_en = build_gold_en_300()
        gold_ro = build_gold_ro_300()
        ext_en_texts: list[str] = []
        ext_ro_kana: list[str] = []
        if args.leak_policy == "external" and not args.offline_synth_smoke:
            print("[LEAK-GUARD] Loading external/sealed eval splits (JFLEG, real_keystrokes/test_sealed, clean-v2 test_sealed, JWTDv2 test)...", flush=True)
            ext_en_texts, ext_ro_kana = collect_external_eval_texts_for_leak_guard(
                token=os.environ.get("HF_TOKEN", "").strip() or None
            )
            print(f"[LEAK-GUARD] Registered external eval isolation: EN_texts={len(ext_en_texts):,}, RO_kana={len(ext_ro_kana):,}", flush=True)
        leak_guard = build_eval_leak_guard(
            gold_en=gold_en,
            gold_ro=gold_ro,
            external_en_files=args.external_eval_en,
            external_ro_files=args.external_eval_ro,
            external_en_texts=ext_en_texts,
            external_ro_kana=ext_ro_kana,
            exclude_gold=(args.leak_policy == "strict_gold"),
        )
        uploader.stage_file(gold_en_path, "eval/gold_en_300.jsonl", keep_local=True)
        uploader.stage_file(gold_ro_path, "eval/gold_ro_300.jsonl", keep_local=True)

        # Stage vocabs & NOTICE
        vocab_dir = tmp_dir / "meta"
        save_vocabs(vocab_dir)
        uploader.stage_file(vocab_dir / "char_vocab.json", "meta/char_vocab.json", keep_local=True)
        uploader.stage_file(vocab_dir / "tag_vocab.json", "meta/tag_vocab.json", keep_local=True)
        notice_copy = tmp_dir / "NOTICE"
        shutil.copy2(REPO_ROOT / "NOTICE", notice_copy)
        uploader.stage_file(notice_copy, "NOTICE", keep_local=True)

        # 2. Resolve explicit Parquet shard lists (Val uses file 0; Train uses files 1+ for physical isolation!)
        fineweb_en_uris: list[str] = []
        fineweb_ja_uris: list[str] = []
        if not args.offline_synth_smoke:
            if en_target > 0:
                fineweb_en_uris = _list_hf_parquet_uris("HuggingFaceFW/fineweb", "sample/10BT")
            fineweb_ja_uris = _list_hf_parquet_uris("HuggingFaceFW/fineweb-2", "data/jpn_Jpan/train")
            print(f"[INIT] Resolved Parquet URIs: FineWeb-EN={len(fineweb_en_uris)}, FineWeb2-JA={len(fineweb_ja_uris)}", flush=True)

        val_en_rows: list[dict[str, Any]] = []
        en_seen_hashes: set[bytes] = set()
        en_buf: list[dict[str, Any]] = []
        en_shard_idx = 0
        en_written = 0

        is_v3_en = args.mode in ("v3", "v3_smoke")
        if en_target > 0:
            # Build English rank table (from FineWeb ODC-By file 0, zero CC-BY-SA wordfreq!)
            if args.offline_synth_smoke:
                print("[EN] Offline synthetic smoke mode enabled (no network streams)", flush=True)
                en_ranks = {w: i + 1 for i, w in enumerate(sorted(clean_en_vocab))}
            else:
                print(f"[EN] Estimating modern English ranks from FineWeb file 0 ({rank_docs:,} docs, ODC-By 1.0)...", flush=True)
                rank_iter = _iter_hf_parquet_uris(fineweb_en_uris[:1], "text", max_docs=rank_docs, skip_docs=0)
                en_ranks = estimate_en_word_ranks(clean_en_vocab, rank_iter)
                print(f"[EN] Ranked {len(en_ranks):,} clean SCOWL words.", flush=True)

            # 3. Build Fixed Val EN from file 0 (physically disjoint from Train files 1+, 100% deduplicated!)
            print(f"[EN] Collecting fixed Val EN ({val_en_n:,})...", flush=True)

            def _en_pair_hash(left_ctx: str, word: str) -> bytes:
                return hashlib.blake2b(f"{left_ctx}\t{word}".encode("utf-8"), digest_size=12).digest()

            if args.offline_synth_smoke:
                sample_words = sorted(w for w in clean_en_vocab if len(w) >= 3)[:20_000]
                for i in range(val_en_n):
                    w = sample_words[i % len(sample_words)]
                    ctx = normalize_en_left_context(f"test context {i % 500}")
                    h = _en_pair_hash(ctx, w)
                    if h in en_seen_hashes:
                        continue
                    en_seen_hashes.add(h)
                    val_en_rows.append({"left_ctx": ctx, "word": w, "source": SRC_EN_FINEWEB, "freq_tier": 2, "is_guard": False})
            else:
                val_en_iter = _iter_hf_parquet_uris(fineweb_en_uris[:1], "text", max_docs=50_000, skip_docs=rank_docs)
                val_word_counts: Counter[str] = Counter()
                for doc in val_en_iter:
                    for ctx, w in extract_en_pairs_from_text(doc, clean_en_vocab):
                        if is_v3_en and not ctx:
                            continue
                        if val_word_counts[w] >= 15:
                            continue
                        h = _en_pair_hash(ctx, w)
                        if h in en_seen_hashes or leak_guard.is_en_leaked(ctx, w):
                            continue
                        en_seen_hashes.add(h)
                        val_word_counts[w] += 1
                        _, tier, _ = compute_en_word_cap(en_ranks.get(w, 150_000), scale=1.0)
                        val_en_rows.append({"left_ctx": ctx, "word": w, "source": SRC_EN_FINEWEB, "freq_tier": tier, "is_guard": False})
                        if len(val_en_rows) >= val_en_n:
                            break
                    if len(val_en_rows) >= val_en_n:
                        break
            # Register ALL val_en pairs (including empty left_ctx!) into LeakGuard
            leak_guard.register_en_eval_pairs((r["left_ctx"], r["word"]) for r in val_en_rows)
            val_en_path = tmp_dir / "val_en.parquet"
            _write_parquet_zstd(val_en_rows, EN_SCHEMA, val_en_path)
            uploader.stage_file(val_en_path, "eval/val_en.parquet", keep_local=True)

            # 4. Build Train EN shards with online Zipf cap(w) + 100% deduplication
            print(f"[EN] Building Train EN ({en_target:,} rows, shard={shard_size:,})...", flush=True)
            en_counts: Counter[str] = Counter()
            en_caps = {w: compute_en_word_cap(rk, scale=cap_scale) for w, rk in en_ranks.items()}

            def _flush_en_shard(force: bool = False) -> None:
                nonlocal en_shard_idx, en_written
                while len(en_buf) >= shard_size or (force and en_buf):
                    chunk = en_buf[:shard_size]
                    del en_buf[: len(chunk)]
                    rel = f"en_train/shard_{en_shard_idx:04d}.parquet"
                    p = tmp_dir / f"en_shard_{en_shard_idx:04d}.parquet"
                    _write_parquet_zstd(chunk, EN_SCHEMA, p)
                    uploader.stage_file(p, rel)
                    en_written += len(chunk)
                    en_shard_idx += 1
                    print(f"[EN] Progress: {en_written:,}/{en_target:,} (unique_pairs={len(en_seen_hashes):,}, unique_words={len(en_counts):,})", flush=True)

            # 4a. Guard + Minimal Pairs (strictly deduplicated!)
            en_guard_target = max(200, int(en_target * 0.04))
            for row in generate_en_guard_rows(guard_words, clean_en_vocab, en_guard_target, rng):
                h = _en_pair_hash(row["left_ctx"], row["word"])
                if h in en_seen_hashes or leak_guard.is_en_leaked(row["left_ctx"], row["word"]):
                    continue
                en_seen_hashes.add(h)
                en_buf.append(row)
                en_counts[row["word"]] += 1
                if len(en_buf) >= shard_size:
                    _flush_en_shard()

            # 4b. Stream Permissive EN sources (OpenAssistant Apache-2.0 -> FineWeb ODC-By 1.0)
            if args.offline_synth_smoke:
                vocab_list = sorted(clean_en_vocab)
                while en_written + len(en_buf) < en_target:
                    w = rng.choice(vocab_list)
                    ctx = normalize_en_left_context(f"i want to {rng.choice(vocab_list[:2000])}")
                    h = _en_pair_hash(ctx, w)
                    if h in en_seen_hashes or leak_guard.is_en_leaked(ctx, w):
                        continue
                    cap, tier, p_keep = en_caps.get(w, (30, 6, 1.0))
                    if en_counts[w] >= cap or (p_keep < 1.0 and rng.random() > p_keep):
                        continue
                    en_seen_hashes.add(h)
                    en_counts[w] += 1
                    en_buf.append({"left_ctx": ctx, "word": w, "source": SRC_EN_FINEWEB, "freq_tier": tier, "is_guard": False})
                    if len(en_buf) >= shard_size:
                        _flush_en_shard()
            else:
                if is_v3_en:
                    en_sources: list[tuple[int, int, Iterator[str]]] = [
                        (
                            SRC_EN_OASST,
                            int(en_target * 0.15),
                            _iter_hf_text_stream("OpenAssistant/oasst2", None, "train", "text", max_docs=250_000, lang_filter=("lang", "en")),
                        ),
                        (
                            SRC_EN_ULTRACHAT,
                            int(en_target * 0.30),
                            _iter_hf_text_stream("HuggingFaceH4/ultrachat_200k", None, "train_sft", "messages", max_docs=600_000),
                        ),
                        (
                            SRC_EN_FINEWEB,
                            en_target,
                            _iter_hf_parquet_uris(
                                fineweb_en_uris[1:], "text",
                                max_docs=25_000_000, skip_docs=0,
                            ),
                        ),
                    ]
                else:
                    en_sources = [
                        (
                            SRC_EN_OASST,
                            int(en_target * 0.12),
                            _iter_hf_text_stream("OpenAssistant/oasst2", None, "train", "text", max_docs=200_000, lang_filter=("lang", "en")),
                        ),
                        (
                            SRC_EN_FINEWEB,
                            en_target,
                            _iter_hf_parquet_uris(
                                fineweb_en_uris[1:], "text",
                                max_docs=20_000_000, skip_docs=0,
                            ),
                        ),
                    ]
                for src_id, src_limit, doc_iter in en_sources:
                    src_added = 0
                    for doc in doc_iter:
                        if en_written + len(en_buf) >= en_target or src_added >= src_limit:
                            break
                        for ctx, w in extract_en_pairs_from_text(doc, clean_en_vocab):
                            cap, tier, p_keep = en_caps.get(w, (30, 6, 1.0))
                            if en_counts[w] >= cap or (p_keep < 1.0 and rng.random() > p_keep):
                                continue
                            h = _en_pair_hash(ctx, w)
                            if h in en_seen_hashes or leak_guard.is_en_leaked(ctx, w):
                                continue
                            en_seen_hashes.add(h)
                            en_counts[w] += 1
                            en_buf.append({"left_ctx": ctx, "word": w, "source": src_id, "freq_tier": tier, "is_guard": False})
                            src_added += 1
                            if len(en_buf) >= shard_size:
                                _flush_en_shard()
                            if en_written + len(en_buf) >= en_target or src_added >= src_limit:
                                break
            _flush_en_shard(force=True)
            uploader.flush_staging()

            # Free large EN dedup/cap tables BEFORE spawning SudachiPy ProcessPoolExecutor workers (prevents fork OOM!)
            en_seen_hashes.clear()
            en_counts.clear()
            en_caps.clear()
            gc.collect()
        else:
            print("[EN] Skipping EN corpus stage (RO-only mode).", flush=True)

        # 5. Build Val RO + Train RO via parallel SudachiPy workers
        is_ro_v3 = args.mode in ("ro_v3", "ro_v3_smoke", "v3", "v3_smoke")
        ro_cap_scale = max(0.01, ro_target / 12_000_000.0)
        print(f"[RO] Building Val RO ({val_ro_n:,}) & Train RO ({ro_target:,}) with {args.workers} workers (ctx_dedup={is_ro_v3})...", flush=True)
        val_ro_rows: list[dict[str, Any]] = []
        ro_seen_hashes: set[bytes] = set()
        ro_kana_counts: Counter[str] = Counter()
        ro_buf: list[dict[str, Any]] = []
        ro_shard_idx = 0
        ro_written = 0

        def _ro_key_hash(lck: str, kana: str) -> bytes:
            key = f"{lck}\t{kana}" if is_ro_v3 else kana
            return hashlib.blake2b(key.encode("utf-8"), digest_size=12).digest()

        def _flush_ro_shard(force: bool = False) -> None:
            nonlocal ro_shard_idx, ro_written
            while len(ro_buf) >= shard_size or (force and ro_buf):
                chunk = ro_buf[:shard_size]
                del ro_buf[: len(chunk)]
                rel = f"ro_train/shard_{ro_shard_idx:04d}.parquet"
                p = tmp_dir / f"ro_shard_{ro_shard_idx:04d}.parquet"
                _write_parquet_zstd(chunk, RO_SCHEMA, p)
                uploader.stage_file(p, rel)
                ro_written += len(chunk)
                ro_shard_idx += 1
                print(f"[RO] Progress: {ro_written:,}/{ro_target:,} (unique={len(ro_seen_hashes):,}, unique_kana={len(ro_kana_counts):,})", flush=True)

        if args.offline_synth_smoke:
            verbs = ("をみる", "へいく", "でまつ", "をよぶ", "ときく", "をはなす", "をしらべる", "をたずねる")
            for p_idx, place in enumerate(JA_PROPER_NOUN_PLACES):
                if len(val_ro_rows) >= val_ro_n:
                    break
                for n_idx, name in enumerate(JA_PROPER_NOUN_SURNAMES):
                    if len(val_ro_rows) >= val_ro_n:
                        break
                    val_lck = "きのうは" if is_ro_v3 else ""
                    k = f"{place}で{name}さん{verbs[(p_idx + n_idx) % len(verbs)]}"
                    h = _ro_key_hash(val_lck, k)
                    if h in ro_seen_hashes or (leak_guard.is_ro_ctx_leaked(val_lck, k) if is_ro_v3 else leak_guard.is_ro_leaked(k)):
                        continue
                    ro_seen_hashes.add(h)
                    val_ro_rows.append({"left_ctx_kana": val_lck, "kana": k, "source": SRC_RO_FINEWEB2, "len_bucket": 1, "is_guard": False})
            if is_ro_v3:
                leak_guard.register_ro_eval_context_pairs((r["left_ctx_kana"], r["kana"]) for r in val_ro_rows)
            else:
                leak_guard.register_ro_eval_kana(r["kana"] for r in val_ro_rows)
            val_ro_path = tmp_dir / "val_ro.parquet"
            _write_parquet_zstd(val_ro_rows, RO_SCHEMA, val_ro_path)
            uploader.stage_file(val_ro_path, "eval/val_ro.parquet", keep_local=True)

            suffixes = ("ね", "よ", "か", "かな", "よね", "ですね", "ですよ", "でした", "ます", "ました")
            smoke_ctxs = ("きょうは", "あしたは", "")
            for i in range(ro_target * 5):
                if ro_written + len(ro_buf) >= ro_target:
                    break
                name = JA_PROPER_NOUN_SURNAMES[i % len(JA_PROPER_NOUN_SURNAMES)]
                place = JA_PROPER_NOUN_PLACES[(i // len(JA_PROPER_NOUN_SURNAMES)) % len(JA_PROPER_NOUN_PLACES)]
                tail = suffixes[(i // (len(JA_PROPER_NOUN_SURNAMES) * len(JA_PROPER_NOUN_PLACES))) % len(suffixes)]
                lck = smoke_ctxs[i % len(smoke_ctxs)] if is_ro_v3 else ""
                k = f"{name}さんは{place}へいく{tail}"
                h = _ro_key_hash(lck, k)
                if h in ro_seen_hashes or (leak_guard.is_ro_ctx_leaked(lck, k) if is_ro_v3 else leak_guard.is_ro_leaked(k)):
                    continue
                ro_seen_hashes.add(h)
                ro_kana_counts[k] += 1
                ro_buf.append({"left_ctx_kana": lck, "kana": k, "source": SRC_RO_GUARD, "len_bucket": 1, "is_guard": True})
                if len(ro_buf) >= shard_size:
                    _flush_ro_shard()
            _flush_ro_shard(force=True)
            uploader.flush_staging()
        else:
            # First add curated Japanese guard rows
            ro_guard_target = max(150, int(ro_target * 0.05))
            ro_guard_rows = generate_ro_guard_rows(ro_guard_target, rng)

            # 5a. Val RO using file 0 ONLY (physically disjoint from Train files 1+!)
            val_ro_stream = _iter_hf_parquet_uris(fineweb_ja_uris[:1], "text", max_docs=50_000, skip_docs=0)

            def _on_val_ro_slices(slice_list: list[tuple[str, str, int, bool]]) -> bool:
                for left_ctx_kana, kana, bkt, is_ps in slice_list:
                    if is_ps:
                        continue
                    if is_ro_v3 and not left_ctx_kana:
                        continue
                    h = _ro_key_hash(left_ctx_kana, kana)
                    if h in ro_seen_hashes or (leak_guard.is_ro_ctx_leaked(left_ctx_kana, kana) if is_ro_v3 else leak_guard.is_ro_leaked(kana)):
                        continue
                    ro_seen_hashes.add(h)
                    val_ro_rows.append({"left_ctx_kana": left_ctx_kana, "kana": kana, "source": SRC_RO_FINEWEB2, "len_bucket": bkt, "is_guard": False})
                    if len(val_ro_rows) >= val_ro_n:
                        return True
                return False

            _run_bounded_ja_stream(val_ro_stream, workers=args.workers, batch_docs=64, on_slices=_on_val_ro_slices)
            print(f"[RO] Collected fixed Val RO: {len(val_ro_rows):,}", flush=True)
            if is_ro_v3:
                leak_guard.register_ro_eval_context_pairs((r["left_ctx_kana"], r["kana"]) for r in val_ro_rows)
            else:
                leak_guard.register_ro_eval_kana(r["kana"] for r in val_ro_rows)
            val_ro_path = tmp_dir / "val_ro.parquet"
            _write_parquet_zstd(val_ro_rows, RO_SCHEMA, val_ro_path)
            uploader.stage_file(val_ro_path, "eval/val_ro.parquet", keep_local=True)

            # Add guard rows after Val is registered (strictly deduplicated through ro_seen_hashes!)
            for row in ro_guard_rows:
                lck_g = str(row.get("left_ctx_kana") or "")
                h = _ro_key_hash(lck_g, row["kana"])
                if h in ro_seen_hashes or (leak_guard.is_ro_ctx_leaked(lck_g, row["kana"]) if is_ro_v3 else leak_guard.is_ro_leaked(row["kana"])):
                    continue
                ro_seen_hashes.add(h)
                ro_kana_counts[row["kana"]] += 1
                ro_buf.append(row)
                if len(ro_buf) >= shard_size:
                    _flush_ro_shard()

            # 5b. Train RO streams (llm-jp Apache-2.0/MIT higher share -> FineWeb-2 jpn_Jpan files 1+ ODC-By 1.0)
            ro_sources: list[tuple[int, int, Iterator[str]]] = [
                (
                    SRC_RO_LLMJP,
                    int(ro_target * (0.15 if is_ro_v3 else 0.12)),
                    _iter_hf_text_stream("llm-jp/oasst2-33k-ja", None, "train", "conversations", max_docs=150_000 if is_ro_v3 else 100_000),
                ),
                (
                    SRC_RO_LLMJP,
                    int(ro_target * (0.35 if is_ro_v3 else 0.28)),
                    _iter_hf_text_stream("llm-jp/magpie-sft-v1.0", None, "train", "conversations", max_docs=600_000 if is_ro_v3 else 400_000),
                ),
                (
                    SRC_RO_FINEWEB2,
                    ro_target,
                    _iter_hf_parquet_uris(
                        fineweb_ja_uris[1:], "text",
                        max_docs=25_000_000 if is_ro_v3 else 15_000_000, skip_docs=0,
                    ),
                ),
            ]
            # Balance length buckets with headroom (bucket 1+2 = 115%) so 5M/12M/15M builds cannot deadlock if bucket 0 saturates
            bucket_caps = {
                0: int(ro_target * 0.27),
                1: int(ro_target * 0.60),
                2: int(ro_target * 0.55),
            }
            bucket_counts: Counter[int] = Counter()
            particle_start_cap = int(ro_target * 0.08)
            particle_start_count = [0]

            for src_id, src_limit, doc_iter in ro_sources:
                if ro_written + len(ro_buf) >= ro_target:
                    break
                src_added = [0]

                def _on_train_ro_slices(slice_list: list[tuple[str, str, int, bool]]) -> bool:
                    for left_ctx_kana, kana, bkt, is_ps in slice_list:
                        if bucket_counts[bkt] >= bucket_caps[bkt]:
                            continue
                        if is_ps and particle_start_count[0] >= particle_start_cap:
                            continue
                        if is_ro_v3:
                            max_cap, soft_knee, tail_p = compute_ro_kana_cap(len(kana), scale=ro_cap_scale)
                            cur_cnt = ro_kana_counts[kana]
                            if cur_cnt >= max_cap:
                                continue
                            if cur_cnt >= soft_knee and rng.random() > tail_p:
                                continue
                        h = _ro_key_hash(left_ctx_kana, kana)
                        if h in ro_seen_hashes or (leak_guard.is_ro_ctx_leaked(left_ctx_kana, kana) if is_ro_v3 else leak_guard.is_ro_leaked(kana)):
                            continue
                        ro_seen_hashes.add(h)
                        ro_kana_counts[kana] += 1
                        bucket_counts[bkt] += 1
                        if is_ps:
                            particle_start_count[0] += 1
                        ro_buf.append({"left_ctx_kana": left_ctx_kana, "kana": kana, "source": src_id, "len_bucket": bkt, "is_guard": False})
                        src_added[0] += 1
                        if len(ro_buf) >= shard_size:
                            _flush_ro_shard()
                        if ro_written + len(ro_buf) >= ro_target or src_added[0] >= src_limit:
                            return True
                    return False

                _run_bounded_ja_stream(
                    doc_iter,
                    workers=args.workers,
                    batch_docs=128 if args.mode != "full" else 256,
                    on_slices=_on_train_ro_slices,
                )
            _flush_ro_shard(force=True)
            uploader.flush_staging()

        # Release build hash tables before full-corpus streaming QA
        en_seen_hashes.clear()
        ro_seen_hashes.clear()
        ro_kana_counts.clear()
        gc.collect()

        # 6. Run FULL-CORPUS 8-Gate QA audit across 100% of ALL staged shards BEFORE publishing to target prefix!
        print(
            f"[QA] Running FULL-CORPUS 8-gate QA audit over 100% of staged rows "
            f"(EN={en_written:,}, RO={ro_written:,}) BEFORE publishing to '{path_prefix}'...",
            flush=True,
        )
        qa_scratch = tmp_dir / "qa_dl"
        qa_scratch.mkdir(parents=True, exist_ok=True)
        qa_report = run_qa_audit_on_iterables(
            en_rows_iter=uploader.iter_staged_parquet_rows("en_train/", qa_scratch),
            ro_rows_iter=uploader.iter_staged_parquet_rows("ro_train/", qa_scratch),
            val_en_rows=val_en_rows,
            val_ro_rows=val_ro_rows,
            expected_en_min=en_target,
            expected_ro_min=ro_target,
            expected_val_en_min=val_en_n,
            expected_val_ro_min=val_ro_n,
            noise_sample_n=min(20_000, en_written + ro_written),
            seed=args.seed,
            external_en_files=args.external_eval_en,
            external_ro_files=args.external_eval_ro,
            external_en_texts=ext_en_texts,
            external_ro_kana=ext_ro_kana,
            leak_policy=args.leak_policy,
            ro_context_dedup=is_ro_v3,
            en_val_nonempty_ctx=is_v3_en,
        )
        qa_report["build_meta"] = {
            "mode": args.mode,
            "path_prefix": path_prefix,
            "en_target": en_target,
            "ro_target": ro_target,
            "en_written": en_written,
            "ro_written": ro_written,
            "en_shards": en_shard_idx,
            "ro_shards": ro_shard_idx,
            "val_en": len(val_en_rows),
            "val_ro": len(val_ro_rows),
            "seed": args.seed,
            "elapsed_sec": round(time.time() - t0, 1),
            "leak_guard_build_summary": leak_guard.summary.to_dict(),
        }
        qa_path = tmp_dir / "qa_audit_report.json"
        qa_path.write_text(json.dumps(qa_report, ensure_ascii=False, indent=2), encoding="utf-8")

        print(json.dumps({k: v for k, v in qa_report.items() if k != "inspection_samples"}, ensure_ascii=False, indent=2))
        if not qa_report["all_passed"]:
            uploader.record_qa_failure(qa_path)
            print(
                f"[QA] FAILED: One or more of the 8 QA gates did not pass! "
                f"Target prefix '{path_prefix}' was NOT modified.",
                file=sys.stderr,
            )
            sys.exit(2)

        # 7. QA PASSED -> write MANIFEST.json + qa_audit_report.json and publish ATOMICALLY!
        uploader.stage_file(qa_path, "audit/qa_audit_report.json", keep_local=True)
        git_sha = ""
        try:
            import subprocess
            git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True).strip()
        except Exception:
            pass
        manifest = {
            "schema_version": 3,
            "git_sha": git_sha,
            "mode": args.mode,
            "leak_policy": args.leak_policy,
            "ro_context_dedup": is_ro_v3,
            "en_val_nonempty_ctx": is_v3_en,
            "path_prefix": path_prefix,
            "seed": args.seed,
            "qa_all_passed": True,
            "counts": {
                "en_rows": en_written,
                "ro_rows": ro_written,
                "val_en_rows": len(val_en_rows),
                "val_ro_rows": len(val_ro_rows),
                "en_shards": en_shard_idx,
                "ro_shards": ro_shard_idx,
            },
            "files": uploader.file_checksums(),
        }
        manifest_path = tmp_dir / "MANIFEST.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        uploader.stage_file(manifest_path, "MANIFEST.json", keep_local=True)

        uploader.publish_atomically(
            commit_message=f"Publish QA-verified {args.mode} corpus under {path_prefix} (EN={en_written:,}, RO={ro_written:,})"
        )
        print(f"[DONE] Build, Full-Corpus 8-Gate QA & Atomic Publish PASSED in {time.time() - t0:.1f}s (EN={en_written:,}, RO={ro_written:,})", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        gc.collect()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build HF-native Sumire QWERTY English & Romaji corpus.")
    p.add_argument("--mode", choices=("smoke", "pilot", "medium", "full", "ro_v3_smoke", "ro_v3", "v3_smoke", "v3"), default="pilot")
    p.add_argument("--hf-repo", type=str, default="KazumaNaka/sumire-qwerty-typo-corpus-v1")
    p.add_argument("--path-prefix", type=str, default="")
    p.add_argument("--dry-run-dir", type=str, default="", help="Write shards locally into a temp dir instead of HF push")
    p.add_argument("--offline-synth-smoke", action="store_true", help="Offline synthetic smoke test (no HF download)")
    p.add_argument("--workers", type=int, default=max(2, min(8, os.cpu_count() or 2)))
    p.add_argument("--batch-commit-size", type=int, default=8)
    p.add_argument("--overwrite", action="store_true", help="Atomically replace existing prefix ONLY AFTER QA passes")
    p.add_argument("--leak-policy", choices=("external", "strict_gold"), default="external", help="'external' keeps everyday words learnable while isolating Val+external tests; 'strict_gold' preserves legacy Gold exclusion")
    p.add_argument("--external-eval-en", action="append", default=[], help="Optional external EN eval file (.jsonl/.txt) to block")
    p.add_argument("--external-eval-ro", action="append", default=[], help="Optional external RO eval file (.jsonl/.txt) to block")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    run_build(parse_args())
