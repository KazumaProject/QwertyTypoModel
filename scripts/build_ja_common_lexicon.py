#!/usr/bin/env python3
"""Build strictly-permissive modern Japanese common hiragana reading lexicon (`resources/ja_common_words.txt.gz`).

Sources (100% Permissive, ZERO CC-BY-SA / NC / ND):
  - HuggingFaceFW/fineweb-2 `jpn_Jpan` file 0 (ODC-By 1.0)
  - SudachiDict core (Apache-2.0)
  - Sumire curated surnames, places, and modern reading overrides (CC0-1.0)

Used by `qwerty_typo/noise.py` and `qwerty_typo/qa.py` to prevent synthetic Romaji typos
from accidentally colliding with natural valid Japanese words/inflections (e.g., `watasihakau -> watasihakaku`).
"""

from __future__ import annotations

import gzip
import sys
import time
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import sudachipy
from huggingface_hub import HfApi, HfFileSystem

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qwerty_typo.qa import HIRAGANA_AND_LONG
from qwerty_typo.resources import (
    JA_PROPER_NOUN_PLACES,
    JA_PROPER_NOUN_SURNAMES,
    MODERN_JA_READING_OVERRIDES,
)

OUT_PATH = REPO_ROOT / "resources" / "ja_common_words.txt.gz"
KATA_TO_HIRA = str.maketrans({chr(c): chr(c - 0x60) for c in range(0x30A1, 0x30F7)})
CONTENT_POS = frozenset({"名詞", "代名詞", "動詞", "形容詞", "形状詞", "副詞", "連体詞", "接続詞", "感動詞"})


def main(max_docs: int = 15_000) -> None:
    t0 = time.time()
    tok = sudachipy.Dictionary(dict="core").create()
    mode = sudachipy.SplitMode.C

    api = HfApi()
    ja_files = sorted(
        x.path
        for x in api.list_repo_tree("HuggingFaceFW/fineweb-2", path_in_repo="data/jpn_Jpan/train", repo_type="dataset")
        if x.path.endswith(".parquet")
    )
    fs = HfFileSystem()
    word_counts: Counter[str] = Counter()
    stem_counts: Counter[str] = Counter()
    docs_read = 0

    with fs.open(f"datasets/HuggingFaceFW/fineweb-2/{ja_files[0]}", "rb") as f:
        pf = pq.ParquetFile(f)
        for rg in range(min(20, pf.num_row_groups)):
            col = pf.read_row_group(rg, columns=["text"]).column(0).to_pylist()
            for txt in col:
                if not isinstance(txt, str) or len(txt) < 10:
                    continue
                docs_read += 1
                if docs_read > max_docs:
                    break
                ms = tok.tokenize(txt[:1200], mode)
                cur_stem: list[str] = []
                cur_is_pred = False
                for m in ms:
                    pos = m.part_of_speech()
                    p0 = pos[0] if pos else ""
                    surf = m.surface()
                    if p0 in ("補助記号", "空白", "記号"):
                        if cur_is_pred and len(cur_stem) >= 2:
                            s = "".join(cur_stem)
                            if 2 <= len(s) <= 8 and all(c in HIRAGANA_AND_LONG for c in s):
                                stem_counts[s] += 1
                        cur_stem = []
                        cur_is_pred = False
                        continue
                    y = MODERN_JA_READING_OVERRIDES.get(surf)
                    if y is None:
                        rf = m.reading_form()
                        y = (surf if (not rf or rf == "*") else rf).translate(KATA_TO_HIRA)
                        if surf == "私" and y == "わたくし":
                            y = "わたし"
                        elif surf == "今日" and y == "こんにち":
                            y = "きょう"
                        elif surf == "日本" and y == "にっぽん":
                            y = "にほん"
                    if not y or any(c not in HIRAGANA_AND_LONG for c in y):
                        cur_stem = []
                        cur_is_pred = False
                        continue
                    if p0 in CONTENT_POS and 2 <= len(y) <= 8:
                        word_counts[y] += 1
                    if p0 in ("動詞", "形容詞", "形状詞"):
                        if cur_is_pred and len(cur_stem) >= 2:
                            s = "".join(cur_stem)
                            if 2 <= len(s) <= 8:
                                stem_counts[s] += 1
                        cur_stem = [y]
                        cur_is_pred = True
                    elif cur_is_pred and p0 in ("助動詞", "接尾辞"):
                        cur_stem.append(y)
                        s = "".join(cur_stem)
                        if 2 <= len(s) <= 8:
                            stem_counts[s] += 1
                    else:
                        if cur_is_pred and len(cur_stem) >= 2:
                            s = "".join(cur_stem)
                            if 2 <= len(s) <= 8:
                                stem_counts[s] += 1
                        cur_stem = []
                        cur_is_pred = False
            if docs_read > max_docs:
                break

    ja_words = (
        {w for w, c in word_counts.items() if c >= 3}
        | {w for w, c in stem_counts.items() if c >= 4}
        | set(JA_PROPER_NOUN_SURNAMES)
        | set(JA_PROPER_NOUN_PLACES)
        | {v for v in MODERN_JA_READING_OVERRIDES.values() if 2 <= len(v) <= 8 and all(c in HIRAGANA_AND_LONG for c in v)}
    )
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(OUT_PATH, "wt", encoding="utf-8") as gz:
        for w in sorted(ja_words):
            gz.write(w + "\n")
    print(
        f"Wrote {OUT_PATH} ({len(ja_words):,} words/inflections, {OUT_PATH.stat().st_size / 1024:.1f} KB) "
        f"from {docs_read:,} FineWeb-2 docs in {time.time() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()
