#!/usr/bin/env python3
"""Stream-audit an already-built HF Dataset Repo without filling local SSD.

Downloads only QA report + lightweight random sample from HF parquet shards into /tmp,
verifies all 6 QA gates, prints human-inspection tables, and deletes /tmp on exit.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qwerty_typo.qa import run_qa_audit_on_records


def main() -> None:
    p = argparse.ArgumentParser(description="Audit Sumire QWERTY corpus directly from HF Dataset Repo.")
    p.add_argument("--hf-repo", type=str, default="KazumaNaka/sumire-qwerty-typo-corpus-v1")
    p.add_argument("--path-prefix", type=str, default="pilot")
    p.add_argument("--max-shards", type=int, default=2)
    p.add_argument("--print-samples", type=int, default=20)
    args = p.parse_args()

    api = HfApi()
    files = sorted(api.list_repo_files(repo_id=args.hf_repo, repo_type="dataset"))
    prefix = args.path_prefix.strip("/")
    en_shards = [f for f in files if f.startswith(f"{prefix}/en_train/") and f.endswith(".parquet")]
    ro_shards = [f for f in files if f.startswith(f"{prefix}/ro_train/") and f.endswith(".parquet")]
    print(f"[AUDIT] Repo={args.hf_repo} prefix={prefix} en_shards={len(en_shards)} ro_shards={len(ro_shards)}")

    tmp_dir = Path(tempfile.mkdtemp(prefix="sumire_qwerty_audit_"))
    try:
        en_rows = []
        for sf in en_shards[: args.max_shards]:
            lp = hf_hub_download(repo_id=args.hf_repo, repo_type="dataset", filename=sf, local_dir=tmp_dir)
            tbl = pq.read_table(lp)
            en_rows.extend(tbl.to_pylist()[:50_000])
            Path(lp).unlink(missing_ok=True)

        ro_rows = []
        for sf in ro_shards[: args.max_shards]:
            lp = hf_hub_download(repo_id=args.hf_repo, repo_type="dataset", filename=sf, local_dir=tmp_dir)
            tbl = pq.read_table(lp)
            ro_rows.extend(tbl.to_pylist()[:50_000])
            Path(lp).unlink(missing_ok=True)

        val_en_rows = []
        val_en_file = f"{prefix}/eval/val_en.parquet"
        if val_en_file in files:
            lp = hf_hub_download(repo_id=args.hf_repo, repo_type="dataset", filename=val_en_file, local_dir=tmp_dir)
            val_en_rows = pq.read_table(lp).to_pylist()
            Path(lp).unlink(missing_ok=True)

        val_ro_rows = []
        val_ro_file = f"{prefix}/eval/val_ro.parquet"
        if val_ro_file in files:
            lp = hf_hub_download(repo_id=args.hf_repo, repo_type="dataset", filename=val_ro_file, local_dir=tmp_dir)
            val_ro_rows = pq.read_table(lp).to_pylist()
            Path(lp).unlink(missing_ok=True)

        report = run_qa_audit_on_records(
            en_rows=en_rows,
            ro_rows=ro_rows,
            val_en_rows=val_en_rows or None,
            val_ro_rows=val_ro_rows or None,
            noise_sample_n=20_000,
            seed=123,
        )
        print(json.dumps({k: v for k, v in report.items() if k != "inspection_samples"}, ensure_ascii=False, indent=2))

        n = args.print_samples
        print("\n=== Human Inspection: EN Clean Samples ===")
        for r in report["inspection_samples"]["en_clean"][:n]:
            print(f"  ctx={r['left_ctx']!r:18s} word={r['word']!r:16s} tier={r['freq_tier']} guard={r['is_guard']}")

        print("\n=== Human Inspection: RO Clean Samples ===")
        for r in report["inspection_samples"]["ro_clean"][:n]:
            print(f"  kana={r['kana']!r:24s} bkt={r['len_bucket']} guard={r['is_guard']}")

        print("\n=== Human Inspection: EN Noisy Samples ===")
        for r in report["inspection_samples"]["en_noisy"][:n]:
            print(f"  [{r['cat']:10s}] ctx={r['ctx']!r:16s} {r['src']} -> {r['tgt']}")

        print("\n=== Human Inspection: RO Noisy Samples ===")
        for r in report["inspection_samples"]["ro_noisy"][:n]:
            print(f"  [{r['cat']:10s}] {r['src']} -> {r['tgt']}  (kana={r['kana']})")

        if not report["all_passed"]:
            sys.exit(2)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
