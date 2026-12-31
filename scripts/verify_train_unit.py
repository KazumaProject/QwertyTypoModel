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
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from qwerty_typo.dataset import CorpusSplitData, DynamicQwertyTrainDataset
from qwerty_typo.evaluator import compute_typo_metrics, katakana_to_hiragana
from qwerty_typo.leak_guard import EvalLeakGuard
from qwerty_typo.noise import NoisySample
from qwerty_typo.model import (
    MODEL_PRESETS,
    KTV4Int8NumpyRunner,
    QwertyTypoV4Model,
    decode_qwerty_from_logits,
    decode_qwerty_topk_from_logits,
    export_pt_to_ktv4_bin,
    predict_qwerty_batch,
    resolve_decoder_params,
    safe_encode_input,
    verify_ktv4_int8_parity,
)
from train_qwerty_typo import ModelEMA, _SkipBatchSampler, _stratified_gold_slice
from qwerty_typo.vocab import (
    BOS_EN_TOKEN,
    BOS_RO_TOKEN,
    CHAR_TO_ID,
    KEEP_TAG,
    MAX_SEQ_LEN,
    MAX_SEQ_LEN_EN,
    MAX_SEQ_LEN_RO,
    TAG_TO_ID,
    TAG_VOCAB,
)


def _check_split_preset_model(preset_name: str, device: torch.device, use_bf16: bool) -> None:
    cfg_p = MODEL_PRESETS[preset_name]
    task = str(cfg_p["task"])
    d_model = int(cfg_p["d_model"])
    n_heads = int(cfg_p["n_heads"])
    num_layers = int(cfg_p["num_layers"])
    d_ff = int(cfg_p["d_ff"])
    max_len = int(cfg_p["max_len"])
    assert d_model % 16 == 0 and d_ff % 16 == 0 and (d_model // n_heads) % 4 == 0, (
        f"Preset {preset_name} is not ARM NEON SDOT aligned!"
    )

    model = QwertyTypoV4Model(
        d_model=d_model,
        n_heads=n_heads,
        num_layers=num_layers,
        d_ff=d_ff,
        max_len=max_len,
        dropout=0.0,
        task=task,
    ).to(device)
    expected_bos = CHAR_TO_ID[BOS_EN_TOKEN] if task == "en" else CHAR_TO_ID[BOS_RO_TOKEN]
    assert model.bos_id == expected_bos and model.max_len == max_len

    if task == "en":
        ids, off, clipped = safe_encode_input("en", "i_went_to", "scool", max_len=max_len)
        samples = [("en", "i_went_to", "scool"), ("en", "", "definately"), ("en", "please_check", "form")]
    else:
        ids, off, clipped = safe_encode_input("ro", "", "watasihagenki", max_len=max_len)
        samples = [("ro", "", "watasihagenki"), ("ro", "", "konnnitiha"), ("ro", "", "arigatpu")]

    inp = torch.tensor([ids], dtype=torch.long, device=device)
    mask = torch.ones_like(inp)
    labels = torch.full_like(inp, -100)
    labels[0, off : off + len(clipped) + 1] = TAG_TO_ID[KEEP_TAG]
    labels[0, off + 1] = TAG_TO_ID["$APPEND_h"]

    criterion = torch.nn.CrossEntropyLoss(ignore_index=-100)
    if use_bf16 and device.type in ("cuda", "mps"):
        with torch.amp.autocast(device.type, dtype=torch.bfloat16):
            logits = model(inp, mask)
    else:
        logits = model(inp, mask)
    loss = criterion(logits.float().reshape(-1, len(TAG_VOCAB)), labels.reshape(-1))
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), f"[{preset_name}] Bad grad on {name}"
        assert float(param.grad.detach().float().norm().item()) > 0.0, f"[{preset_name}] Zero grad on {name}"

    with tempfile.TemporaryDirectory(prefix=f"qwerty_{preset_name}_") as td:
        pt_path = Path(td) / "best_model.pt"
        bin_path = Path(td) / "model.bin"
        ckpt = {"model": model.state_dict(), "config": model.export_config()}
        torch.save(ckpt, pt_path)
        info = export_pt_to_ktv4_bin(pt_path, bin_path)
        size_mb = float(info["ktv4_bin_mb"])
        assert 1.5 <= size_mb <= 2.5, f"[{preset_name}] Expected 1.5-2.5 MB, got {size_mb} MB"
        assert info["bos_id"] == expected_bos and info["max_len"] == max_len

        parity = verify_ktv4_int8_parity(model, bin_path, samples)
        assert parity["int8_top1_tag_parity"] >= 0.90, f"[{preset_name}] Low INT8 parity: {parity}"
        print(
            f"  [{preset_name}] params={ckpt['config']['num_params']:,} size={size_mb:.3f}MB "
            f"bos_id={info['bos_id']} max_len={info['max_len']} parity={parity}: PASSED"
        )

        runner = KTV4Int8NumpyRunner(bin_path)
        ref_runner = weakref.ref(runner)
        _ = runner.infer(ids)
        del runner
        gc.collect()
        assert ref_runner() is None, f"[{preset_name}] Memory leak: KTV4Int8NumpyRunner retained!"

    ref_model = weakref.ref(model)
    del model, ckpt, logits, loss, inp, mask, labels
    gc.collect()
    assert ref_model() is None, f"[{preset_name}] Memory leak: QwertyTypoV4Model retained!"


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

    # [2] Split EN (`en_v4_2mb`) & RO (`ro_v4_2mb`) BF16 grad flow, NEON alignment, size, parity, WeakRef leak check
    _check_split_preset_model("en_v4_2mb", device, use_bf16)
    _check_split_preset_model("ro_v4_2mb", device, use_bf16)
    print("[2] Split EN/RO preset BF16 grad flow, KTV4 size (1.5-2.5MB), parity & WeakRef checks: PASSED")

    # [3] Unified tiny forward/backward + ALL trainable parameter non-zero finite gradient check
    model = QwertyTypoV4Model(d_model=64, n_heads=4, num_layers=2, d_ff=128, dropout=0.0, task="unified").to(device)
    en_ids, en_off, _ = safe_encode_input("en", "i_went_to", "scool", max_len=MAX_SEQ_LEN)
    ro_ids, ro_off, _ = safe_encode_input("ro", "", "watasihagenki", max_len=MAX_SEQ_LEN)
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
    print(f"[3] Unified BF16 forward/backward & all {sum(1 for _ in model.parameters())} param grads non-zero: PASSED")

    # [4] 2-axis decoder, Top-K branch, RO apostrophe ban, and max_len clipping guard
    synthetic_logits = np.full((6, len(TAG_VOCAB)), -8.0, dtype=np.float32)
    synthetic_logits[:, TAG_TO_ID[KEEP_TAG]] = 6.0
    synthetic_logits[2, TAG_TO_ID[KEEP_TAG]] = -8.0
    synthetic_logits[2, TAG_TO_ID["$APPEND_h"]] = 6.0
    synthetic_logits[2, TAG_TO_ID["$APPEND_k"]] = 4.6
    dec = decode_qwerty_from_logits("scool", synthetic_logits, mode="en", tau=0.75)
    assert dec == "school", f"Expected 'school', got {dec!r}"
    cands = decode_qwerty_topk_from_logits("scool", synthetic_logits, mode="en", tau=0.75, max_k=3)
    assert "school" in cands and "sckool" in cands, f"Expected top-k branches, got {cands}"

    # Verify RO mode strictly blocks `$REPLACE_'` and `$APPEND_'` even when they have highest logit
    ro_bad_logits = np.full((6, len(TAG_VOCAB)), -8.0, dtype=np.float32)
    ro_bad_logits[:, TAG_TO_ID[KEEP_TAG]] = 6.0
    ro_bad_logits[2, TAG_TO_ID[KEEP_TAG]] = -8.0
    ro_bad_logits[2, TAG_TO_ID["$REPLACE_'"]] = 9.0
    ro_bad_logits[2, TAG_TO_ID["$APPEND_'"]] = 8.5
    ro_bad_logits[2, TAG_TO_ID["$REPLACE_t"]] = 1.0
    ro_dec = decode_qwerty_from_logits("watas", ro_bad_logits, mode="ro", tau=0.50)
    ro_topk = decode_qwerty_topk_from_logits("watas", ro_bad_logits, mode="ro", tau=0.50, max_k=3)
    assert "'" not in ro_dec and all("'" not in c for c in ro_topk), (
        f"RO apostrophe ban failed! dec={ro_dec!r} topk={ro_topk!r}"
    )

    long_en_ids, _, _ = safe_encode_input("en", "a" * 80, "b" * 80, max_len=MAX_SEQ_LEN_EN)
    assert len(long_en_ids) <= MAX_SEQ_LEN_EN, f"EN clipping guard failed: len={len(long_en_ids)}"
    long_ro_ids, _, _ = safe_encode_input("ro", "", "a" * 150, max_len=MAX_SEQ_LEN_RO)
    assert len(long_ro_ids) <= MAX_SEQ_LEN_RO, f"RO clipping guard failed: len={len(long_ro_ids)}"
    preds = predict_qwerty_batch(model, [("i_like", "cats"), ("", "a" * 120)], mode="en", device=device, use_bf16=use_bf16)
    assert len(preds) == 2
    print("[4] 2-axis decoder, Top-K branching, RO apostrophe ban, and EN/RO max_len clipping guard: PASSED")

    # [5] Single-task DynamicQwertyTrainDataset & WeakReference check
    dummy_data = CorpusSplitData(
        en_rows=[("i_like", "coffee", False)],
        ro_rows=[("ありがとう", False)],
        val_en_rows=[],
        val_ro_rows=[],
        gold_en=[],
        gold_ro=[],
        clean_en_vocab=frozenset({"i", "like", "coffee"}),
        en_prefix_set=frozenset(),
        ambig_ctx_free_typos=frozenset(),
        high_freq_kana=frozenset(),
        ja_valid_words=frozenset({"ありがとう"}),
        train_leak_guard=EvalLeakGuard(),
        manifest={},
    )
    ds_en = DynamicQwertyTrainDataset(dummy_data, task="en", max_len=MAX_SEQ_LEN_EN)
    ds_ro = DynamicQwertyTrainDataset(dummy_data, task="ro", max_len=MAX_SEQ_LEN_RO, ro_repeat=1)
    assert len(ds_en) == 1 and len(ds_ro) == 1
    e_ids, e_lbl = ds_en[0]
    r_ids, r_lbl = ds_ro[0]
    assert e_ids[0] == CHAR_TO_ID[BOS_EN_TOKEN] and len(e_ids) <= MAX_SEQ_LEN_EN and len(e_ids) == len(e_lbl)
    assert r_ids[0] == CHAR_TO_ID[BOS_RO_TOKEN] and len(r_ids) <= MAX_SEQ_LEN_RO and len(r_ids) == len(r_lbl)
    ref_ds_en, ref_ds_ro = weakref.ref(ds_en), weakref.ref(ds_ro)
    del ds_en, ds_ro, dummy_data
    gc.collect()
    assert ref_ds_en() is None and ref_ds_ro() is None, "Memory leak: DynamicQwertyTrainDataset retained!"
    print("[5] Single-task EN/RO DynamicQwertyTrainDataset & WeakRef check: PASSED")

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
    print("[6] Evaluator Romaji/Kana-equivalence metrics: PASSED")

    # [7] Pilot v2 Regressions: sinusoidal pos_emb, decoupled decoder params, RO long concat,
    #     EN contraction upsampling, stratified INT8 slice, MPS multi-chunk parity, and EMA WeakRef check.
    pos_w = model.pos_emb.weight.detach().float().cpu()
    assert torch.isfinite(pos_w).all()
    p64, p65 = pos_w[64], pos_w[65]
    cos_sim = float(torch.nn.functional.cosine_similarity(p64.unsqueeze(0), p65.unsqueeze(0)).item())
    assert cos_sim > 0.90, f"Sinusoidal pos_emb[64..65] not smooth! cos_sim={cos_sim:.4f}"

    dp_en_70 = resolve_decoder_params(mode="en", tau=0.70)
    assert dp_en_70["max_keep_prob"] > 0.25, f"max_keep_prob still clamped at tau=0.70: {dp_en_70}"
    dp_en_85 = resolve_decoder_params(mode="en", tau=0.85)
    assert dp_en_85["del_tau"] <= 0.84, f"EN del_tau too high at tau=0.85: {dp_en_85}"
    dp_ro_65 = resolve_decoder_params(mode="ro", tau=0.65)
    assert dp_ro_65["del_tau"] >= 0.82, f"RO del_tau too low at tau=0.65: {dp_ro_65}"
    dp_ro_85 = resolve_decoder_params(mode="ro", tau=0.85)
    assert dp_ro_85["del_tau"] <= 0.86, f"RO del_tau too high at tau=0.85: {dp_ro_85}"

    # Verify _SkipBatchSampler deterministically skips k batches for mid-epoch resume
    base_batches = [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]
    skipped = list(_SkipBatchSampler(base_batches, 2))
    assert skipped == [[4, 5], [6, 7], [8, 9]] and len(_SkipBatchSampler(base_batches, 2)) == 3

    # Verify RO long-sequence concatenation emits >=55..<=84 tokens & EN contraction upsampling works
    long_data = CorpusSplitData(
        en_rows=[("i", "doesn't", False), ("i_like", "coffee", False)],
        ro_rows=[("ありがとうございます", False), ("きょうはいいおてんきですね", False), ("あしたのよていをかくにんする", False)],
        val_en_rows=[],
        val_ro_rows=[],
        gold_en=[],
        gold_ro=[],
        clean_en_vocab=frozenset({"i", "like", "coffee", "doesn't"}),
        en_prefix_set=frozenset(),
        ambig_ctx_free_typos=frozenset(),
        high_freq_kana=frozenset(),
        ja_valid_words=frozenset({"ありがとう"}),
        train_leak_guard=EvalLeakGuard(),
        manifest={},
    )
    ds_en_c = DynamicQwertyTrainDataset(long_data, task="en", max_len=MAX_SEQ_LEN_EN, en_contraction_repeat=3)
    assert len(ds_en_c) == 4, f"Expected 3x contraction upsampling (1*3 + 1 = 4), got {len(ds_en_c)}"
    real_sp = [
        NoisySample(
            src="helo",
            tgt="hello",
            tags=["$KEEP", "$KEEP", "$KEEP", "$APPEND_l", "$KEEP"],
            category="real_keystroke_en",
            left_ctx="say",
            mode="en",
        )
    ]
    ds_en_real = DynamicQwertyTrainDataset(
        long_data, task="en", max_len=MAX_SEQ_LEN_EN, en_contraction_repeat=3,
        real_en_samples=real_sp, real_en_repeat=3,
    )
    assert len(ds_en_real) == 7 and len(ds_en_real.estimated_lengths()) == len(ds_en_real)
    for i in range(len(ds_en_real)):
        _ids, _lbls = ds_en_real[i]
        assert len(_ids) == len(_lbls)
    ds_uni_real = DynamicQwertyTrainDataset(
        long_data, task="unified", max_len=MAX_SEQ_LEN, en_contraction_repeat=3,
        ro_repeat=1, real_en_samples=real_sp, real_en_repeat=3,
    )
    assert len(ds_uni_real) == 10 and len(ds_uni_real.estimated_lengths()) == len(ds_uni_real)
    for i in range(len(ds_uni_real)):
        _ids, _lbls = ds_uni_real[i]
        assert len(_ids) == len(_lbls)
    ds_ro_l = DynamicQwertyTrainDataset(long_data, task="ro", max_len=MAX_SEQ_LEN_RO, ro_repeat=10, ro_long_concat_prob=0.5)
    long_seen = [len(ds_ro_l[i][0]) for i in range(len(ds_ro_l))]
    assert max(long_seen) >= 55 and max(long_seen) <= MAX_SEQ_LEN_RO, f"RO long concat failed: max={max(long_seen)}"

    # Verify stratified slice includes both clean and noisy categories
    fake_gold = (
        [{"category": "clean", "src": f"c{i}", "tgt": f"c{i}"} for i in range(50)]
        + [{"category": "omit", "src": f"o{i}", "tgt": f"oo{i}"} for i in range(30)]
        + [{"category": "swap", "src": f"s{i}", "tgt": f"ss{i}"} for i in range(30)]
    )
    strat = _stratified_gold_slice(fake_gold, n=60)
    assert len(strat) == 60
    assert sum(1 for x in strat if x["src"] != x["tgt"]) >= 30, "Stratified slice missing noisy items!"

    # Verify multi-chunk batched inference parity on `device` (guards against MPS non_blocking UAF!)
    chunk_items = [("", f"watasihagenki{i}") for i in range(96)]
    model_cpu = QwertyTypoV4Model(d_model=64, n_heads=4, num_layers=2, d_ff=128, dropout=0.0, task="unified")
    model_cpu.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()})
    model_cpu.eval()
    preds_dev = predict_qwerty_batch(model, chunk_items, mode="ro", device=device, batch_size=16, use_bf16=use_bf16, max_passes=1)
    preds_cpu = predict_qwerty_batch(model_cpu, chunk_items, mode="ro", device=torch.device("cpu"), batch_size=16, use_bf16=False, max_passes=1)
    assert preds_dev == preds_cpu, f"Multi-chunk {device} vs CPU parity mismatch!"
    del model_cpu

    # Verify ModelEMA update/swap/restore & WeakReference zero-leak
    ema = ModelEMA(model, decay=0.9)
    ema.update(model)
    bak = ema.swap_into(model)
    ModelEMA.restore_from(model, bak)
    ref_ema = weakref.ref(ema)
    ref_ds_en_c, ref_ds_ro_l = weakref.ref(ds_en_c), weakref.ref(ds_ro_l)
    ref_ds_en_real, ref_ds_uni_real = weakref.ref(ds_en_real), weakref.ref(ds_uni_real)
    del ema, bak, ds_en_c, ds_en_real, ds_uni_real, ds_ro_l, long_data
    gc.collect()
    assert ref_ema() is None and ref_ds_en_c() is None and ref_ds_ro_l() is None and ref_ds_en_real() is None and ref_ds_uni_real() is None, "Memory leak in EMA or Dataset!"
    print(f"[7] Pilot v2 regressions (sinusoidal cos={cos_sim:.4f}, decoupled dp, RO long max={max(long_seen)}, multi-chunk {device} parity, EMA WeakRef): PASSED")

    # [8] WeakReference check on unified QwertyTypoV4Model
    ref_model = weakref.ref(model)
    del model, logits, loss, inp, mask, labels
    gc.collect()
    assert ref_model() is None, "Memory leak: QwertyTypoV4Model was not garbage-collected!"
    print("[8] WeakReference memory-leak regression checks (Model & KTV4 runner & Dataset & EMA): PASSED")

    print("\nALL TRAINING & KTV4 UNIT CHECKS PASSED.")


if __name__ == "__main__":
    main()
