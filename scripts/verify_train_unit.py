#!/usr/bin/env python3
"""Unit, BF16-grad-flow, KTV4 INT8 binary parity, and WeakReference memory-leak tests
for `qwerty_typo.model`, `qwerty_typo.dataset`, and `qwerty_typo.evaluator`.
"""

from __future__ import annotations

import gc
import sys
import tempfile
import weakref
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qwerty_typo.evaluator import compute_typo_metrics, katakana_to_hiragana
from qwerty_typo.model import (
    KTV4Int8NumpyRunner,
    QwertyTypoV4Model,
    decode_qwerty_from_logits,
    decode_qwerty_topk_from_logits,
    export_pt_to_ktv4_bin,
    predict_qwerty_batch,
    safe_encode_input,
    verify_ktv4_int8_parity,
)
from qwerty_typo.vocab import (
    CHAR_VOCAB,
    KEEP_TAG,
    MAX_SEQ_LEN,
    TAG_TO_ID,
    TAG_VOCAB,
)


def main() -> None:
    torch.manual_seed(1234)
    np.random.seed(1234)

    # [1] Device selection with REAL BF16 autocast enabled on CUDA or Apple MPS
    if torch.cuda.is_available():
        device = torch.device("cuda")
        use_bf16 = bool(torch.cuda.is_bf16_supported())
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        use_bf16 = True
    else:
        device = torch.device("cpu")
        use_bf16 = False
    print(f"[1] Training unit test device={device}, use_bf16={use_bf16}")

    # [2] Forward + backward + ALL trainable parameter non-zero finite gradient check under BF16
    model = QwertyTypoV4Model(d_model=64, n_heads=4, num_layers=2, d_ff=128, dropout=0.0).to(device)
    en_ids, en_off, _ = safe_encode_input("en", "i_went_to", "scool")
    ro_ids, ro_off, _ = safe_encode_input("ro", "", "watasihagenki")
    assert en_off == 1 + len("i_went_to") and ro_off == 0
    max_t = max(len(en_ids), len(ro_ids))
    inp = torch.zeros((2, max_t), dtype=torch.long, device=device)
    mask = torch.zeros((2, max_t), dtype=torch.long, device=device)
    labels = torch.full((2, max_t), -100, dtype=torch.long, device=device)

    inp[0, : len(en_ids)] = torch.tensor(en_ids, dtype=torch.long, device=device)
    mask[0, : len(en_ids)] = 1
    labels[0, en_off : len(en_ids)] = TAG_TO_ID[KEEP_TAG]
    labels[0, en_off + 2] = TAG_TO_ID["$APPEND_h"]

    inp[1, : len(ro_ids)] = torch.tensor(ro_ids, dtype=torch.long, device=device)
    mask[1, : len(ro_ids)] = 1
    labels[1, : len(ro_ids)] = TAG_TO_ID[KEEP_TAG]
    labels[1, 5] = TAG_TO_ID["$REPLACE_s"]

    criterion = torch.nn.CrossEntropyLoss(ignore_index=-100)
    if use_bf16 and device.type in ("cuda", "mps"):
        with torch.amp.autocast(device.type, dtype=torch.bfloat16):
            logits = model(inp, mask)
    else:
        logits = model(inp, mask)
    assert logits.shape == (2, max_t, len(TAG_VOCAB))
    loss = criterion(logits.float().reshape(-1, len(TAG_VOCAB)), labels.reshape(-1))
    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing grad on {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad on {name}"
        gn = float(param.grad.detach().float().norm().item())
        assert gn > 0.0, f"Zero grad on {name}"
    print(f"[2] BF16 forward/backward & all {sum(1 for _ in model.parameters())} param grads non-zero: PASSED")

    # [3] KTV4 INT8 binary export + exact binary layout + NumPy reference runner numerical parity
    with tempfile.TemporaryDirectory(prefix="qwerty_ktv4_unit_") as td:
        pt_path = Path(td) / "test.pt"
        bin_path = Path(td) / "test_ktv4.bin"
        ckpt = {"model": model.state_dict(), "config": model.export_config()}
        torch.save(ckpt, pt_path)
        info = export_pt_to_ktv4_bin(pt_path, bin_path)
        assert bin_path.is_file() and info["ktv4_bin_bytes"] > 64

        samples = [
            ("en", "i_went_to", "scool"),
            ("en", "", "definately"),
            ("ro", "", "watasihagenki"),
            ("ro", "", "konnnitiha"),
        ]
        parity = verify_ktv4_int8_parity(model, bin_path, samples)
        assert parity["int8_top1_tag_parity"] >= 0.90, f"Low INT8 parity: {parity}"
        print(f"[3] KTV4 INT8 export ({info['ktv4_bin_bytes']:,} bytes) & parity {parity}: PASSED")

        # [4] WeakReference memory leak check for KTV4Int8NumpyRunner & QwertyTypoV4Model
        runner = KTV4Int8NumpyRunner(bin_path)
        ref_runner = weakref.ref(runner)
        _ = runner.infer(en_ids)
        del runner
        gc.collect()
        assert ref_runner() is None, "Memory leak: KTV4Int8NumpyRunner was not garbage-collected!"

    # [5] 2-axis decoder & Top-K branch + long-sequence clipping guard
    synthetic_logits = np.full((6, len(TAG_VOCAB)), -8.0, dtype=np.float32)
    synthetic_logits[:, TAG_TO_ID[KEEP_TAG]] = 6.0
    # Change 'scool' -> 'school' via $APPEND_h at pos 2 ('c')
    synthetic_logits[2, TAG_TO_ID[KEEP_TAG]] = -8.0
    synthetic_logits[2, TAG_TO_ID["$APPEND_h"]] = 6.0
    synthetic_logits[2, TAG_TO_ID["$APPEND_k"]] = 4.6
    dec = decode_qwerty_from_logits("scool", synthetic_logits, tau=0.75)
    assert dec == "school", f"Expected 'school', got {dec!r}"
    cands = decode_qwerty_topk_from_logits("scool", synthetic_logits, tau=0.75, max_k=3)
    assert "school" in cands and "sckool" in cands, f"Expected top-k branches, got {cands}"

    long_ids, _, _ = safe_encode_input("ro", "", "a" * 150)
    assert len(long_ids) <= MAX_SEQ_LEN, f"Clipping guard failed: len={len(long_ids)}"
    preds = predict_qwerty_batch(model, [("i_like", "cats"), ("", "a" * 120)], mode="en", device=torch.device("cpu"))
    assert len(preds) == 2
    print("[4] 2-axis decoder, Top-K branching, and MAX_SEQ_LEN clipping guard: PASSED")

    # [6] Evaluator metrics (Romaji + Kana equivalence + Katakana->Hiragana)
    assert katakana_to_hiragana("カイトウケッカ") == "かいとうけっか"
    m = compute_typo_metrics(
        [
            {"src": "watasi", "tgt": "watasi", "category": "clean"},
            {"src": "wtashi", "tgt": "watashi", "category": "omit"},
        ],
        ["watashi", "watashi"],
        is_romaji=True,
    )
    assert m["kana_metrics"]["kana_clean_acc"] == 1.0 and m["kana_metrics"]["kana_fpr"] == 0.0
    assert m["kana_metrics"]["kana_em"] == 1.0
    print("[5] Evaluator Romaji/Kana-equivalence metrics: PASSED")

    # [7] WeakReference check on QwertyTypoV4Model
    ref_model = weakref.ref(model)
    del model, ckpt, logits, loss, inp, mask, labels
    gc.collect()
    assert ref_model() is None, "Memory leak: QwertyTypoV4Model was not garbage-collected!"
    print("[6] WeakReference memory-leak regression checks (Model & KTV4 runner): PASSED")

    print("\nALL TRAINING & KTV4 UNIT CHECKS PASSED.")


if __name__ == "__main__":
    main()
