"""KTV4-compatible Pre-LN Transformer Encoder, 2-axis decoder, INT8 binary exporter,
and pure-NumPy INT8 parity runner for Sumire QWERTY English & Romaji Typo Correction.

100% binary & mathematical parity with Sumire's zero-dependency C++ ARM NEON engine
(`app/src/main/cpp/kana_typo_neon.cpp`, magic=`KTV4`, version=1):
  - `vocab_size = 48`, `num_tags = 59`, `max_len = 96`
  - Pre-LN Transformer Encoder with `eps=1e-5` LayerNorm and exact erf GELU
  - Row-wise symmetric INT8 Linear weights + dynamic per-token INT8 activations
  - `<BOS_EN> <left_ctx> <SEP> <active_word>` (English) and `<BOS_RO> <raw_romaji>` (Romaji)

NOTE: Do NOT import this module from `qwerty_typo/__init__.py` so corpus/QA tools remain
free of PyTorch dependencies.
"""

from __future__ import annotations

import hashlib
import math
import struct
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .vocab import (
    BOS_EN_TOKEN,
    BOS_RO_TOKEN,
    CHAR_TO_ID,
    CHAR_VOCAB,
    DELETE_TAG,
    KEEP_TAG,
    MAX_EN_LEFT_CTX_CHARS,
    MAX_RO_INPUT_LEN,
    MAX_RO_LEFT_CTX_CHARS,
    MAX_SEQ_LEN,
    MAX_SEQ_LEN_EN,
    MAX_SEQ_LEN_RO,
    MAX_SEQ_LEN_RO_V5,
    PAD_TOKEN,
    RO_DISALLOWED_TAG_IDS,
    SEP_TOKEN,
    SWAP_NEXT_TAG,
    TAG_TO_ID,
    TAG_VOCAB,
    UNK_TOKEN,
    VALID_TASKS,
    apply_qwerty_tags,
    encode_en_input,
    encode_ro_input,
    encode_ro_v5_input,
)

KTV4_MAGIC = b"KTV4"
KTV4_FORMAT_VERSION = 1
KTV5_MAGIC = b"KTV5"
KTV5_FORMAT_VERSION = 1

# All preset dimensions satisfy ARM NEON SDOT / 4-lane alignment:
# d_model % 16 == 0, d_ff % 16 == 0, (d_model // n_heads) % 4 == 0
MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "en_v4_2mb": {
        "task": "en",
        "d_model": 192,
        "n_heads": 6,
        "num_layers": 5,
        "d_ff": 768,
        "max_len": MAX_SEQ_LEN_EN,
    },
    "ro_v4_2mb": {
        "task": "ro",
        "d_model": 192,
        "n_heads": 6,
        "num_layers": 5,
        "d_ff": 768,
        "max_len": MAX_SEQ_LEN_RO,
    },
    "en_v4_1_8mb": {
        "task": "en",
        "d_model": 192,
        "n_heads": 6,
        "num_layers": 4,
        "d_ff": 768,
        "max_len": MAX_SEQ_LEN_EN,
    },
    "ro_v4_1_8mb": {
        "task": "ro",
        "d_model": 192,
        "n_heads": 6,
        "num_layers": 4,
        "d_ff": 768,
        "max_len": MAX_SEQ_LEN_RO,
    },
    "en_v5_5mb": {
        "task": "en",
        "format": "ktv5",
        "d_model": 256,
        "n_heads": 8,
        "num_layers": 6,
        "d_ff": 1024,
        "max_len": MAX_SEQ_LEN_EN,
        "spatial_feat_dim": 4,
        "max_left_ctx_chars": MAX_EN_LEFT_CTX_CHARS,
    },
    "ro_v5_5mb": {
        "task": "ro",
        "format": "ktv5",
        "d_model": 256,
        "n_heads": 8,
        "num_layers": 6,
        "d_ff": 1024,
        "max_len": MAX_SEQ_LEN_RO_V5,
        "spatial_feat_dim": 4,
        "max_left_ctx_chars": MAX_RO_LEFT_CTX_CHARS,
    },
    "unified_v4_5mb": {
        "task": "unified",
        "d_model": 256,
        "n_heads": 8,
        "num_layers": 6,
        "d_ff": 1024,
        "max_len": MAX_SEQ_LEN,
    },
}


def default_preset_for_task(task: str) -> str:
    if task == "en":
        return "en_v4_2mb"
    if task == "ro":
        return "ro_v4_2mb"
    if task == "unified":
        return "unified_v4_5mb"
    raise ValueError(f"Unknown task {task!r}; expected one of {VALID_TASKS}")


def ktv4_bin_filename_for_task(task: str) -> str:
    if task == "en":
        return "model_qwerty_en_v4_int8.bin"
    if task == "ro":
        return "model_qwerty_ro_v4_int8.bin"
    if task == "unified":
        return "model_qwerty_v4_int8.bin"
    raise ValueError(f"Unknown task {task!r}; expected one of {VALID_TASKS}")


def bin_filename_for_model(task: str, spatial_feat_dim: int = 0) -> str:
    if spatial_feat_dim > 0:
        if task == "en":
            return "model_qwerty_en_v5_int8.bin"
        if task == "ro":
            return "model_qwerty_ro_v5_int8.bin"
        if task == "unified":
            return "model_qwerty_v5_int8.bin"
    return ktv4_bin_filename_for_task(task)


class PreLNEncoderBlock(nn.Module):
    """Explicit Pre-LN Transformer Encoder block matching `kana_typo_neon.cpp` 1-to-1."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm1 = nn.LayerNorm(d_model, eps=1e-5)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model, eps=1e-5)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.ffn_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        # Compute softmax in FP32 for numerical stability under BF16/FP16 autocast and C++ parity
        scores = torch.matmul(q, k.transpose(-2, -1)).float() * self.scale + attn_bias
        attn = F.softmax(scores, dim=-1).to(dtype=v.dtype)
        attn = self.attn_drop(attn)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        x = x + self.resid_drop(self.o_proj(ctx))

        h2 = self.norm2(x)
        # Exact erf GELU matches `applyGeluExact` in `kana_typo_neon.cpp`
        ff = self.fc2(self.ffn_drop(F.gelu(self.fc1(h2), approximate="none")))
        x = x + self.resid_drop(ff)
        return x


class QwertyTypoV4Model(nn.Module):
    """English-only, Romaji-only, or unified QWERTY typo correction encoder (KTV4 INT8 NEON compatible)."""

    def __init__(
        self,
        vocab_size: int = len(CHAR_VOCAB),
        num_tags: int = len(TAG_VOCAB),
        d_model: int = 256,
        n_heads: int = 8,
        num_layers: int = 6,
        d_ff: int = 1024,
        max_len: int = MAX_SEQ_LEN,
        dropout: float = 0.1,
        pad_id: int = CHAR_TO_ID[PAD_TOKEN],
        task: str = "unified",
        spatial_feat_dim: int = 0,
        max_left_ctx_chars: int = 0,
    ):
        super().__init__()
        if task not in VALID_TASKS:
            raise ValueError(f"Invalid task {task!r}; expected one of {VALID_TASKS}")
        self.task = task
        self.vocab_size = vocab_size
        self.num_tags = num_tags
        self.d_model = d_model
        self.n_heads = n_heads
        self.num_layers = num_layers
        self.d_ff = d_ff
        self.max_len = max_len
        self.pad_id = pad_id
        self.bos_id = CHAR_TO_ID[BOS_EN_TOKEN] if task == "en" else CHAR_TO_ID[BOS_RO_TOKEN]
        self.spatial_feat_dim = int(spatial_feat_dim)
        self.max_left_ctx_chars = int(max_left_ctx_chars)

        self.char_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_emb = nn.Embedding(max_len, d_model)
        if self.spatial_feat_dim > 0:
            self.alt_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
            self.spatial_proj = nn.Parameter(torch.empty(self.spatial_feat_dim, d_model))
        else:
            self.alt_emb = None
            self.spatial_proj = None
        self.emb_drop = nn.Dropout(dropout)

        self.layers = nn.ModuleList(
            [PreLNEncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model, eps=1e-5)
        self.classifier = nn.Linear(d_model, num_tags)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.char_emb.weight, mean=0.0, std=0.02)
        if self.pad_id is not None:
            with torch.no_grad():
                self.char_emb.weight[self.pad_id].zero_()
        if self.alt_emb is not None and self.spatial_proj is not None:
            nn.init.normal_(self.alt_emb.weight, mean=0.0, std=0.02)
            if self.pad_id is not None:
                with torch.no_grad():
                    self.alt_emb.weight[self.pad_id].zero_()
            nn.init.normal_(self.spatial_proj, mean=0.0, std=0.02)
        with torch.no_grad():
            pos = torch.arange(self.max_len, dtype=torch.float32).unsqueeze(1)
            div = torch.exp(
                torch.arange(0, self.d_model, 2, dtype=torch.float32)
                * (-math.log(10000.0) / self.d_model)
            )
            pe = torch.zeros((self.max_len, self.d_model), dtype=torch.float32)
            pe[:, 0::2] = torch.sin(pos * div)
            pe[:, 1::2] = torch.cos(pos * div)
            self.pos_emb.weight.copy_(pe * 0.05)
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.xavier_uniform_(mod.weight)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        alt1_ids: Optional[torch.Tensor] = None,
        alt2_ids: Optional[torch.Tensor] = None,
        spatial_feats: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        _, seq_len = input_ids.shape
        if seq_len > self.max_len:
            raise ValueError(f"Sequence length {seq_len} exceeds model max_len {self.max_len}")
        pos = torch.arange(seq_len, device=input_ids.device, dtype=torch.long).unsqueeze(0)
        x = self.char_emb(input_ids) + self.pos_emb(pos)
        if self.spatial_feat_dim > 0 and self.spatial_proj is not None and self.alt_emb is not None and spatial_feats is not None:
            sf = spatial_feats.to(dtype=x.dtype)
            if alt1_ids is not None:
                x = x + sf[..., 2:3] * self.alt_emb(alt1_ids)
            if alt2_ids is not None:
                x = x + sf[..., 3:4] * self.alt_emb(alt2_ids)
            x = x + torch.matmul(sf, self.spatial_proj.to(dtype=x.dtype))
        x = self.emb_drop(x)

        # FP32 additive attention bias [B, 1, 1, T]: 0.0 for valid tokens, -1e4 for padding
        attn_bias = (1.0 - attention_mask.to(dtype=torch.float32)) * (-10000.0)
        attn_bias = attn_bias.unsqueeze(1).unsqueeze(2)

        for layer in self.layers:
            x = layer(x, attn_bias)
        x = self.final_norm(x)
        return self.classifier(x)

    def export_config(self) -> dict[str, Any]:
        is_ktv5 = self.spatial_feat_dim > 0
        return {
            "model_type": f"sumire_qwerty_{self.task}_{'v5' if is_ktv5 else 'v4'}",
            "format": "ktv5" if is_ktv5 else "ktv4",
            "task": self.task,
            "vocab_size": self.vocab_size,
            "num_tags": self.num_tags,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "num_layers": self.num_layers,
            "d_ff": self.d_ff,
            "max_len": self.max_len,
            "pad_id": self.pad_id,
            "bos_id": self.bos_id,
            "bos_ro_id": CHAR_TO_ID[BOS_RO_TOKEN],
            "bos_en_id": CHAR_TO_ID[BOS_EN_TOKEN],
            "sep_id": CHAR_TO_ID[SEP_TOKEN],
            "keep_id": TAG_TO_ID[KEEP_TAG],
            "spatial_feat_dim": self.spatial_feat_dim,
            "max_left_ctx_chars": self.max_left_ctx_chars,
            "num_params": sum(p.numel() for p in self.parameters()),
        }


def quantize_linear_rowwise_int8(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-output-channel (row-wise) INT8 quantization for `[out_features, in_features]`."""
    w = np.asarray(weight, dtype=np.float32)
    max_abs = np.max(np.abs(w), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(w / scales[:, None]), -127, 127).astype(np.int8)
    return scales, q


def export_pt_to_ktv4_bin(
    pt_path_or_ckpt: Path | dict[str, Any],
    out_bin_path: Path,
) -> dict[str, Any]:
    """Export a trained `QwertyTypoV4Model` checkpoint to a `KTV4` v1 INT8 binary."""
    if isinstance(pt_path_or_ckpt, (str, Path)):
        ckpt = torch.load(pt_path_or_ckpt, map_location="cpu", weights_only=False)
    else:
        ckpt = pt_path_or_ckpt

    cfg = ckpt["config"]
    sd = ckpt["model"]

    vocab_size = int(cfg["vocab_size"])
    num_tags = int(cfg["num_tags"])
    d_model = int(cfg["d_model"])
    n_heads = int(cfg["n_heads"])
    num_layers = int(cfg["num_layers"])
    d_ff = int(cfg["d_ff"])
    max_len = int(cfg["max_len"])
    pad_id = int(cfg["pad_id"])
    task = str(cfg.get("task", "unified"))
    default_bos = CHAR_TO_ID[BOS_EN_TOKEN] if task == "en" else CHAR_TO_ID[BOS_RO_TOKEN]
    bos_id = int(cfg.get("bos_id", default_bos))
    spatial_feat_dim = int(cfg.get("spatial_feat_dim", 0))
    max_left_ctx_chars = int(cfg.get("max_left_ctx_chars", 0))
    is_ktv5 = spatial_feat_dim > 0

    def arr(key: str) -> np.ndarray:
        return sd[key].detach().cpu().float().numpy()

    def write_linear(f, prefix: str) -> None:
        w = arr(f"{prefix}.weight")
        b = arr(f"{prefix}.bias").astype(np.float32)
        scales, q = quantize_linear_rowwise_int8(w)
        f.write(scales.tobytes(order="C"))
        f.write(b.tobytes(order="C"))
        f.write(q.tobytes(order="C"))

    out_bin_path = Path(out_bin_path)
    out_bin_path.parent.mkdir(parents=True, exist_ok=True)
    with out_bin_path.open("wb") as f:
        header = struct.pack(
            "<4s15I",
            KTV5_MAGIC if is_ktv5 else KTV4_MAGIC,
            KTV5_FORMAT_VERSION if is_ktv5 else KTV4_FORMAT_VERSION,
            vocab_size,
            num_tags,
            d_model,
            n_heads,
            num_layers,
            d_ff,
            max_len,
            pad_id,
            bos_id,
            spatial_feat_dim if is_ktv5 else 0,
            max_left_ctx_chars if is_ktv5 else 0,
            0,
            0,
            0,
        )
        assert len(header) == 64
        f.write(header)

        f.write(arr("char_emb.weight").astype(np.float32).tobytes(order="C"))
        f.write(arr("pos_emb.weight").astype(np.float32).tobytes(order="C"))
        if is_ktv5:
            f.write(arr("alt_emb.weight").astype(np.float32).tobytes(order="C"))
            f.write(arr("spatial_proj").astype(np.float32).tobytes(order="C"))

        for i in range(num_layers):
            p = f"layers.{i}"
            f.write(arr(f"{p}.norm1.weight").astype(np.float32).tobytes(order="C"))
            f.write(arr(f"{p}.norm1.bias").astype(np.float32).tobytes(order="C"))
            write_linear(f, f"{p}.q_proj")
            write_linear(f, f"{p}.k_proj")
            write_linear(f, f"{p}.v_proj")
            write_linear(f, f"{p}.o_proj")
            f.write(arr(f"{p}.norm2.weight").astype(np.float32).tobytes(order="C"))
            f.write(arr(f"{p}.norm2.bias").astype(np.float32).tobytes(order="C"))
            write_linear(f, f"{p}.fc1")
            write_linear(f, f"{p}.fc2")

        f.write(arr("final_norm.weight").astype(np.float32).tobytes(order="C"))
        f.write(arr("final_norm.bias").astype(np.float32).tobytes(order="C"))
        write_linear(f, "classifier")

    raw_bytes = out_bin_path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    size_mb = len(raw_bytes) / (1024 * 1024)
    return {
        "task": task,
        "format": "ktv5" if is_ktv5 else "ktv4",
        "bos_id": bos_id,
        "max_len": max_len,
        "spatial_feat_dim": spatial_feat_dim,
        "max_left_ctx_chars": max_left_ctx_chars,
        "ktv4_bin_path": str(out_bin_path),
        "ktv4_bin_bytes": len(raw_bytes),
        "ktv4_bin_mb": round(size_mb, 3),
        "sha256": sha256,
    }


export_pt_to_bin = export_pt_to_ktv4_bin


class KTV4Int8NumpyRunner:
    """Bit-accurate NumPy reference runner for `KTV4` v1 INT8 binaries (`kana_typo_neon.cpp`).

    Verifies binary layout integrity AND lets Python evaluate the actual INT8 quantized model
    without requiring Android / NDK compilation.
    """

    def __init__(self, bin_path: Path):
        data = Path(bin_path).read_bytes()
        if len(data) < 64:
            raise ValueError(f"KTV4 binary too small: {len(data)} bytes")
        header = struct.unpack_from("<4s15I", data, 0)
        magic, ver = header[0], header[1]
        if (magic, ver) == (KTV4_MAGIC, KTV4_FORMAT_VERSION):
            self.format = "ktv4"
            self.spatial_feat_dim = 0
            self.max_left_ctx_chars = 0
        elif (magic, ver) == (KTV5_MAGIC, KTV5_FORMAT_VERSION):
            self.format = "ktv5"
            self.spatial_feat_dim = header[11]
            self.max_left_ctx_chars = header[12]
        else:
            raise ValueError(f"Invalid KTV4/KTV5 header: magic={magic!r} ver={ver}")

        self.vocab_size = header[2]
        self.num_tags = header[3]
        self.d_model = header[4]
        self.n_heads = header[5]
        self.num_layers = header[6]
        self.d_ff = header[7]
        self.max_len = header[8]
        self.pad_id = header[9]
        self.bos_id = header[10]

        off = 64

        def read_f32(shape: tuple[int, ...]) -> np.ndarray:
            nonlocal off
            count = 1
            for s in shape:
                count *= s
            nbytes = count * 4
            if off + nbytes > len(data):
                raise ValueError(f"Truncated KTV4 binary at offset {off} (need {nbytes})")
            out = np.frombuffer(data, dtype="<f4", count=count, offset=off).reshape(shape).copy()
            off += nbytes
            return out

        def read_i8(shape: tuple[int, ...]) -> np.ndarray:
            nonlocal off
            count = 1
            for s in shape:
                count *= s
            if off + count > len(data):
                raise ValueError(f"Truncated KTV4 binary at offset {off} (need {count})")
            out = np.frombuffer(data, dtype=np.int8, count=count, offset=off).reshape(shape).copy()
            off += count
            return out

        def read_ln(dim: int) -> tuple[np.ndarray, np.ndarray]:
            return read_f32((dim,)), read_f32((dim,))

        def read_qlinear(in_dim: int, out_dim: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            scales = read_f32((out_dim,))
            bias = read_f32((out_dim,))
            weights = read_i8((out_dim, in_dim))
            return scales, bias, weights

        self.char_emb = read_f32((self.vocab_size, self.d_model))
        self.pos_emb = read_f32((self.max_len, self.d_model))
        if self.spatial_feat_dim > 0:
            self.alt_emb = read_f32((self.vocab_size, self.d_model))
            self.spatial_proj = read_f32((self.spatial_feat_dim, self.d_model))
        else:
            self.alt_emb = None
            self.spatial_proj = None
        self.layers: list[dict[str, Any]] = []
        for _ in range(self.num_layers):
            self.layers.append(
                {
                    "norm1": read_ln(self.d_model),
                    "q_proj": read_qlinear(self.d_model, self.d_model),
                    "k_proj": read_qlinear(self.d_model, self.d_model),
                    "v_proj": read_qlinear(self.d_model, self.d_model),
                    "o_proj": read_qlinear(self.d_model, self.d_model),
                    "norm2": read_ln(self.d_model),
                    "fc1": read_qlinear(self.d_model, self.d_ff),
                    "fc2": read_qlinear(self.d_ff, self.d_model),
                }
            )
        self.final_norm = read_ln(self.d_model)
        self.classifier = read_qlinear(self.d_model, self.num_tags)
        if off != len(data):
            raise ValueError(f"Unexpected trailing bytes in KTV4 binary: parsed {off}, total {len(data)}")

    @staticmethod
    def _layernorm(x: np.ndarray, params: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        w, b = params
        mean = x.mean(axis=-1, keepdims=True)
        var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
        return (x - mean) / np.sqrt(var + np.float32(1e-5)) * w + b

    @staticmethod
    def _quantize_act(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        max_abs = np.max(np.abs(x), axis=-1)
        scales = np.where(max_abs > 1e-8, max_abs / 127.0, 0.0).astype(np.float32)
        inv = np.where(max_abs > 1e-8, 127.0 / max_abs, 0.0).astype(np.float32)
        xq = np.clip(np.rint(x * inv[:, None]), -127, 127).astype(np.int8)
        return xq, scales

    @staticmethod
    def _qlinear_prequant(
        xq: np.ndarray,
        x_scales: np.ndarray,
        lin: tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> np.ndarray:
        w_scales, bias, qw = lin
        # Exact int32 accumulation matching ARM SDOT (`vdotq_s32`)
        acc = xq.astype(np.int32) @ qw.T.astype(np.int32)
        return acc.astype(np.float32) * (x_scales[:, None] * w_scales[None, :]) + bias[None, :]

    @staticmethod
    def _gelu_exact(x: np.ndarray) -> np.ndarray:
        inv_sqrt2 = np.float32(0.7071067811865475)
        vec_erf = np.vectorize(math.erf, otypes=[np.float32])
        return np.float32(0.5) * x * (np.float32(1.0) + vec_erf(x * inv_sqrt2))

    def infer(
        self,
        input_ids: Sequence[int],
        alt1_ids: Optional[Sequence[int]] = None,
        alt2_ids: Optional[Sequence[int]] = None,
        spatial_feats: Optional[np.ndarray | Sequence[Sequence[float]]] = None,
    ) -> np.ndarray:
        seq_len = len(input_ids)
        if seq_len == 0 or seq_len > self.max_len:
            raise ValueError(f"Invalid seq_len={seq_len} (max={self.max_len})")
        ids = np.array(
            [cid if 0 <= cid < self.vocab_size else 1 for cid in input_ids],
            dtype=np.int64,
        )
        x = (self.char_emb[ids] + self.pos_emb[:seq_len]).astype(np.float32)
        if self.spatial_feat_dim > 0 and self.alt_emb is not None and self.spatial_proj is not None and spatial_feats is not None:
            sf = np.asarray(spatial_feats, dtype=np.float32)
            if sf.shape == (seq_len, self.spatial_feat_dim):
                if alt1_ids is not None:
                    a1 = np.array([c if 0 <= c < self.vocab_size else 0 for c in alt1_ids], dtype=np.int64)
                    x = x + sf[:, 2:3] * self.alt_emb[a1]
                if alt2_ids is not None:
                    a2 = np.array([c if 0 <= c < self.vocab_size else 0 for c in alt2_ids], dtype=np.int64)
                    x = x + sf[:, 3:4] * self.alt_emb[a2]
                x = x + (sf @ self.spatial_proj)

        nh = self.n_heads
        hd = self.d_model // nh
        attn_scale = np.float32(1.0 / math.sqrt(hd))

        for lp in self.layers:
            h = self._layernorm(x, lp["norm1"])
            xq, xs = self._quantize_act(h)
            q = self._qlinear_prequant(xq, xs, lp["q_proj"]).reshape(seq_len, nh, hd).transpose(1, 0, 2)
            k = self._qlinear_prequant(xq, xs, lp["k_proj"]).reshape(seq_len, nh, hd).transpose(1, 0, 2)
            v = self._qlinear_prequant(xq, xs, lp["v_proj"]).reshape(seq_len, nh, hd).transpose(1, 0, 2)

            scores = (q @ k.transpose(0, 2, 1)) * attn_scale
            scores = scores - scores.max(axis=-1, keepdims=True)
            exps = np.exp(scores)
            probs = exps / exps.sum(axis=-1, keepdims=True)
            ctx = (probs @ v).transpose(1, 0, 2).reshape(seq_len, self.d_model)

            cxq, cxs = self._quantize_act(ctx)
            x = x + self._qlinear_prequant(cxq, cxs, lp["o_proj"])

            h2 = self._layernorm(x, lp["norm2"])
            h2q, h2s = self._quantize_act(h2)
            ff = self._gelu_exact(self._qlinear_prequant(h2q, h2s, lp["fc1"]))
            ffq, ffs = self._quantize_act(ff)
            x = x + self._qlinear_prequant(ffq, ffs, lp["fc2"])

        h_fin = self._layernorm(x, self.final_norm)
        fq, fs = self._quantize_act(h_fin)
        return self._qlinear_prequant(fq, fs, self.classifier)


def safe_encode_input(
    mode: str,
    left_ctx: str,
    src: str,
    max_len: int = MAX_SEQ_LEN,
    *,
    use_ro_v5: bool = False,
) -> tuple[list[int], int, str]:
    """Encode EN, RO (KTV4), or RO v5 (KTV5 with left context) safely within `max_len`."""
    if mode == "en":
        ctx_budget = min(MAX_EN_LEFT_CTX_CHARS, max(0, max_len - 3))
        ctx = left_ctx[-ctx_budget:] if ctx_budget > 0 and len(left_ctx) > ctx_budget else ("" if ctx_budget == 0 else left_ctx)
        max_src = max(1, max_len - len(ctx) - 2)
        clipped = src[:max_src]
        ids, edit_offset = encode_en_input(ctx, clipped)
        return ids, edit_offset, clipped
    if mode == "ro_v5" or (mode == "ro" and use_ro_v5):
        ctx_budget = min(MAX_RO_LEFT_CTX_CHARS, max(0, max_len - 4))
        ctx = left_ctx[-ctx_budget:] if ctx_budget > 0 and len(left_ctx) > ctx_budget else ("" if ctx_budget == 0 else left_ctx)
        max_src = min(MAX_RO_INPUT_LEN, max(1, max_len - len(ctx) - 2))
        clipped = src[:max_src]
        ids, edit_offset = encode_ro_v5_input(ctx, clipped)
        return ids, edit_offset, clipped
    max_src = min(MAX_RO_INPUT_LEN, max(1, max_len - 1))
    clipped = src[:max_src]
    ids, edit_offset = encode_ro_input(clipped)
    return ids, edit_offset, clipped


def _mask_disallowed_logits_for_mode(edit_logits: np.ndarray, mode: str) -> np.ndarray:
    """Mask out tags that are invalid for `mode` (e.g., apostrophe tags in Romaji) before softmax."""
    if mode != "ro":
        return edit_logits
    masked = np.array(edit_logits, dtype=np.float32, copy=True)
    for tid in RO_DISALLOWED_TAG_IDS:
        if 0 <= tid < masked.shape[-1]:
            masked[:, tid] = -1e9
    return masked


def resolve_decoder_params(
    *,
    mode: str = "en",
    tau: float = 0.78,
    max_keep_prob: Optional[float] = None,
    del_tau: Optional[float] = None,
    two_axis_max_keep: float = 0.04,
    two_axis_min_top1: float = 0.38,
) -> dict[str, float]:
    """Resolve consistent 2-axis decoder parameters without silently clamping `tau < 0.86`."""
    eff_tau = float(tau)
    if max_keep_prob is None:
        eff_max_keep = min(0.35, max(0.14, round(1.0 - eff_tau + 0.02, 4)))
    else:
        eff_max_keep = float(max_keep_prob)
    if del_tau is None:
        if mode == "ro":
            eff_del_tau = max(0.82, min(0.86, round(eff_tau + 0.04, 4)))
        else:
            eff_del_tau = max(0.78, min(0.84, round(eff_tau + 0.02, 4)))
    else:
        eff_del_tau = float(del_tau)
    return {
        "tau": round(eff_tau, 4),
        "max_keep_prob": round(eff_max_keep, 4),
        "del_tau": round(eff_del_tau, 4),
        "two_axis_max_keep": round(float(two_axis_max_keep), 4),
        "two_axis_min_top1": round(float(two_axis_min_top1), 4),
    }


def decode_qwerty_from_logits(
    src: str,
    edit_logits: np.ndarray,
    *,
    mode: str = "en",
    tau: float = 0.78,
    max_keep_prob: Optional[float] = None,
    del_tau: Optional[float] = None,
    two_axis_max_keep: float = 0.04,
    two_axis_min_top1: float = 0.38,
) -> str:
    """2-axis edit-tag decoder matching Sumire Android runtime safety rules.

    `edit_logits` has shape `[len(src) + 1, num_tags]`, where index 0 corresponds to
    `<SEP>` (EN) or `<BOS_RO>` (RO) and index `i + 1` corresponds to `src[i]`.
    """
    dp = resolve_decoder_params(
        mode=mode,
        tau=tau,
        max_keep_prob=max_keep_prob,
        del_tau=del_tau,
        two_axis_max_keep=two_axis_max_keep,
        two_axis_min_top1=two_axis_min_top1,
    )
    eff_tau_base = dp["tau"]
    eff_max_keep = dp["max_keep_prob"]
    eff_del_tau = dp["del_tau"]
    eff_two_axis_keep = dp["two_axis_max_keep"]
    eff_two_axis_top1 = dp["two_axis_min_top1"]

    keep_id = TAG_TO_ID[KEEP_TAG]
    seq_len = len(src) + 1
    logits = _mask_disallowed_logits_for_mode(edit_logits[:seq_len], mode)
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exps = np.exp(shifted)
    probs = exps / exps.sum(axis=-1, keepdims=True)

    tags = [KEEP_TAG] * seq_len
    for pos in range(seq_len):
        p = probs[pos]
        top_id = int(np.argmax(p))
        if top_id == keep_id:
            continue
        tag = TAG_VOCAB[top_id]
        if pos == 0 and not tag.startswith("$APPEND_"):
            continue
        if tag == SWAP_NEXT_TAG and (pos == 0 or pos >= len(src)):
            continue
        if (tag == DELETE_TAG or tag.startswith("$REPLACE_")) and pos == 0:
            continue

        top_prob = float(p[top_id])
        keep_prob = float(p[keep_id])
        eff_tau = eff_del_tau if tag == DELETE_TAG else eff_tau_base
        axis1 = (top_prob >= eff_tau) and (keep_prob <= eff_max_keep)
        axis2 = (keep_prob <= eff_two_axis_keep) and (top_prob >= eff_two_axis_top1)
        if axis1 or axis2:
            tags[pos] = tag

    return apply_qwerty_tags(src, tags)


def decode_qwerty_topk_from_logits(
    src: str,
    edit_logits: np.ndarray,
    *,
    mode: str = "en",
    tau: float = 0.78,
    max_keep_prob: Optional[float] = None,
    del_tau: Optional[float] = None,
    two_axis_max_keep: float = 0.04,
    two_axis_min_top1: float = 0.38,
    max_k: int = 3,
) -> list[str]:
    """Generate up to `max_k` ranked candidate strings (primary + runner-up branches for Layer 2 verification)."""
    dp = resolve_decoder_params(
        mode=mode,
        tau=tau,
        max_keep_prob=max_keep_prob,
        del_tau=del_tau,
        two_axis_max_keep=two_axis_max_keep,
        two_axis_min_top1=two_axis_min_top1,
    )
    eff_tau_base = dp["tau"]
    eff_max_keep = dp["max_keep_prob"]
    eff_del_tau = dp["del_tau"]
    eff_two_axis_keep = dp["two_axis_max_keep"]
    eff_two_axis_top1 = dp["two_axis_min_top1"]

    primary = decode_qwerty_from_logits(
        src,
        edit_logits,
        mode=mode,
        tau=eff_tau_base,
        max_keep_prob=eff_max_keep,
        del_tau=eff_del_tau,
        two_axis_max_keep=eff_two_axis_keep,
        two_axis_min_top1=eff_two_axis_top1,
    )
    cands: list[str] = [primary]
    if max_k <= 1:
        return cands

    keep_id = TAG_TO_ID[KEEP_TAG]
    seq_len = len(src) + 1
    logits = _mask_disallowed_logits_for_mode(edit_logits[:seq_len], mode)
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exps = np.exp(shifted)
    probs = exps / exps.sum(axis=-1, keepdims=True)

    branch_keep_cap = max(0.25, eff_max_keep + 0.08)
    base_tags = [KEEP_TAG] * seq_len
    branch_options: list[tuple[float, int, str]] = []
    for pos in range(seq_len):
        p = probs[pos]
        keep_prob = float(p[keep_id])
        top_id = int(np.argmax(p))
        if top_id != keep_id:
            tag = TAG_VOCAB[top_id]
            valid = not (pos == 0 and not tag.startswith("$APPEND_")) and not (
                tag == SWAP_NEXT_TAG and (pos == 0 or pos >= len(src))
            ) and not ((tag == DELETE_TAG or tag.startswith("$REPLACE_")) and pos == 0)
            if valid:
                eff_tau = eff_del_tau if tag == DELETE_TAG else eff_tau_base
                if (float(p[top_id]) >= eff_tau and keep_prob <= eff_max_keep) or (
                    keep_prob <= eff_two_axis_keep and float(p[top_id]) >= eff_two_axis_top1
                ):
                    base_tags[pos] = tag

        if keep_prob > branch_keep_cap:
            continue
        for tid in np.argsort(p)[::-1][:3]:
            tid_i = int(tid)
            if tid_i == keep_id:
                continue
            if mode == "ro" and tid_i in RO_DISALLOWED_TAG_IDS:
                continue
            tag = TAG_VOCAB[tid_i]
            if pos == 0 and not tag.startswith("$APPEND_"):
                continue
            if tag == SWAP_NEXT_TAG and (pos == 0 or pos >= len(src)):
                continue
            if (tag == DELETE_TAG or tag.startswith("$REPLACE_")) and pos == 0:
                continue
            prob = float(p[tid_i])
            if prob >= 0.14:
                branch_options.append((prob, pos, tag))

    branch_options.sort(key=lambda x: -x[0])
    for _prob, pos, alt_tag in branch_options:
        if len(cands) >= max_k:
            break
        if base_tags[pos] == alt_tag:
            continue
        mod = list(base_tags)
        mod[pos] = alt_tag
        cand_s = apply_qwerty_tags(src, mod)
        if cand_s not in cands:
            cands.append(cand_s)
    return cands


def _build_spatial_batch_tensors(
    encoded: list[tuple[list[int], int, str]],
    spatial_list: Optional[Sequence[Optional[tuple[Sequence[int], Sequence[int], Sequence[Sequence[float]]]]]],
    batch_idxs: Sequence[int],
    max_t: int,
    feat_dim: int,
    device: torch.device,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    if feat_dim <= 0 or spatial_list is None:
        return None, None, None
    bsz = len(batch_idxs)
    alt1_t = torch.zeros((bsz, max_t), dtype=torch.long)
    alt2_t = torch.zeros((bsz, max_t), dtype=torch.long)
    sf_t = torch.zeros((bsz, max_t, feat_dim), dtype=torch.float32)
    any_sp = False
    for row_i, orig_idx in enumerate(batch_idxs):
        sp_entry = spatial_list[orig_idx]
        if sp_entry is None:
            continue
        a1, a2, feats = sp_entry
        _, edit_off, clipped_src = encoded[row_i]
        act_start = edit_off + 1
        use_len = min(len(clipped_src), len(a1), len(a2), len(feats))
        if use_len <= 0:
            continue
        any_sp = True
        alt1_t[row_i, act_start : act_start + use_len] = torch.tensor(a1[:use_len], dtype=torch.long)
        alt2_t[row_i, act_start : act_start + use_len] = torch.tensor(a2[:use_len], dtype=torch.long)
        sf_t[row_i, act_start : act_start + use_len] = torch.tensor(feats[:use_len], dtype=torch.float32)
    if not any_sp:
        return None, None, None
    return alt1_t.to(device), alt2_t.to(device), sf_t.to(device)


@torch.no_grad()
def predict_qwerty_batch(
    model: QwertyTypoV4Model,
    items: Sequence[tuple[str, str]],
    *,
    mode: str,
    device: torch.device,
    tau: float = 0.78,
    max_keep_prob: Optional[float] = None,
    del_tau: Optional[float] = None,
    two_axis_max_keep: float = 0.04,
    two_axis_min_top1: float = 0.38,
    max_passes: int = 2,
    batch_size: int = 256,
    use_bf16: bool = False,
    spatial_inputs: Optional[Sequence[Optional[tuple[Sequence[int], Sequence[int], Sequence[Sequence[float]]]]]] = None,
) -> list[str]:
    """Run 1-pass or 2-pass batched neural typo correction over `(left_ctx, src)` pairs."""
    model.eval()
    pad_id = CHAR_TO_ID[PAD_TOKEN]
    feat_dim = int(getattr(model, "spatial_feat_dim", 0))
    use_ro_v5 = mode == "ro" and feat_dim > 0
    current = [src for _, src in items]
    ctxs = [ctx for ctx, _ in items]
    active_indices = list(range(len(items)))

    for pass_i in range(max_passes):
        if not active_indices:
            break
        next_active: list[int] = []
        for start in range(0, len(active_indices), batch_size):
            batch_idxs = active_indices[start : start + batch_size]
            encoded = [
                safe_encode_input(mode, ctxs[i], current[i], max_len=model.max_len, use_ro_v5=use_ro_v5)
                for i in batch_idxs
            ]
            max_t = max(len(ids) for ids, _, _ in encoded)
            inp = torch.full((len(batch_idxs), max_t), pad_id, dtype=torch.long)
            mask = torch.zeros((len(batch_idxs), max_t), dtype=torch.long)
            for row_i, (ids, _, _) in enumerate(encoded):
                inp[row_i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
                mask[row_i, : len(ids)] = 1
            # Do NOT use non_blocking=True on unpinned CPU tensors (causes Metal DMA UAF on Apple MPS!)
            inp = inp.to(device)
            mask = mask.to(device)
            # Only pass original spatial features on pass 0 (or if sequence length unchanged)
            eff_sp_list = spatial_inputs if (pass_i == 0) else None
            alt1_t, alt2_t, sf_t = _build_spatial_batch_tensors(encoded, eff_sp_list, batch_idxs, max_t, feat_dim, device)

            if use_bf16 and device.type in ("cuda", "mps"):
                with torch.amp.autocast(device.type, dtype=torch.bfloat16):
                    logits = model(inp, mask, alt1_ids=alt1_t, alt2_ids=alt2_t, spatial_feats=sf_t)
            else:
                logits = model(inp, mask, alt1_ids=alt1_t, alt2_ids=alt2_t, spatial_feats=sf_t)
            logits_np = logits.float().cpu().numpy()

            for row_i, orig_idx in enumerate(batch_idxs):
                _, edit_off, clipped_src = encoded[row_i]
                edit_logits = logits_np[row_i, edit_off : edit_off + len(clipped_src) + 1]
                pred = decode_qwerty_from_logits(
                    clipped_src,
                    edit_logits,
                    mode=mode,
                    tau=tau,
                    max_keep_prob=max_keep_prob,
                    del_tau=del_tau,
                    two_axis_max_keep=two_axis_max_keep,
                    two_axis_min_top1=two_axis_min_top1,
                )
                if pred != clipped_src:
                    # Preserve unclipped tail if input exceeded max_len
                    tail = current[orig_idx][len(clipped_src) :]
                    current[orig_idx] = pred + tail
                    next_active.append(orig_idx)
        active_indices = next_active

    return current


@torch.no_grad()
def predict_qwerty_topk_batch(
    model: QwertyTypoV4Model,
    items: Sequence[tuple[str, str]],
    *,
    mode: str,
    device: torch.device,
    tau: float = 0.78,
    max_keep_prob: Optional[float] = None,
    del_tau: Optional[float] = None,
    two_axis_max_keep: float = 0.04,
    two_axis_min_top1: float = 0.38,
    max_k: int = 3,
    batch_size: int = 256,
    use_bf16: bool = False,
    spatial_inputs: Optional[Sequence[Optional[tuple[Sequence[int], Sequence[int], Sequence[Sequence[float]]]]]] = None,
) -> list[list[str]]:
    """Run Top-K candidate decoding (with 2nd pass on primary if changed) for Layer 2 rescue metrics."""
    model.eval()
    pad_id = CHAR_TO_ID[PAD_TOKEN]
    feat_dim = int(getattr(model, "spatial_feat_dim", 0))
    use_ro_v5 = mode == "ro" and feat_dim > 0
    out: list[list[str]] = [[] for _ in range(len(items))]

    for start in range(0, len(items), batch_size):
        end = min(len(items), start + batch_size)
        batch_idxs = list(range(start, end))
        chunk = items[start:end]
        encoded = [
            safe_encode_input(mode, ctx, src, max_len=model.max_len, use_ro_v5=use_ro_v5)
            for ctx, src in chunk
        ]
        max_t = max(len(ids) for ids, _, _ in encoded)
        inp = torch.full((len(chunk), max_t), pad_id, dtype=torch.long)
        mask = torch.zeros((len(chunk), max_t), dtype=torch.long)
        for row_i, (ids, _, _) in enumerate(encoded):
            inp[row_i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            mask[row_i, : len(ids)] = 1
        # Do NOT use non_blocking=True on unpinned CPU tensors (causes Metal DMA UAF on Apple MPS!)
        inp = inp.to(device)
        mask = mask.to(device)
        alt1_t, alt2_t, sf_t = _build_spatial_batch_tensors(encoded, spatial_inputs, batch_idxs, max_t, feat_dim, device)

        if use_bf16 and device.type in ("cuda", "mps"):
            with torch.amp.autocast(device.type, dtype=torch.bfloat16):
                logits = model(inp, mask, alt1_ids=alt1_t, alt2_ids=alt2_t, spatial_feats=sf_t)
        else:
            logits = model(inp, mask, alt1_ids=alt1_t, alt2_ids=alt2_t, spatial_feats=sf_t)
        logits_np = logits.float().cpu().numpy()

        for row_i, (_ctx, orig_src) in enumerate(chunk):
            _, edit_off, clipped_src = encoded[row_i]
            edit_logits = logits_np[row_i, edit_off : edit_off + len(clipped_src) + 1]
            cands = decode_qwerty_topk_from_logits(
                clipped_src,
                edit_logits,
                mode=mode,
                tau=tau,
                max_keep_prob=max_keep_prob,
                del_tau=del_tau,
                two_axis_max_keep=two_axis_max_keep,
                two_axis_min_top1=two_axis_min_top1,
                max_k=max_k,
            )
            tail = orig_src[len(clipped_src) :]
            out[start + row_i] = [c + tail for c in cands]

    # Also include 2-pass refined primary if different (covers decomposed multi-edit cases!)
    two_pass = predict_qwerty_batch(
        model,
        items,
        mode=mode,
        device=device,
        tau=tau,
        max_keep_prob=max_keep_prob,
        del_tau=del_tau,
        two_axis_max_keep=two_axis_max_keep,
        two_axis_min_top1=two_axis_min_top1,
        max_passes=2,
        batch_size=batch_size,
        use_bf16=use_bf16,
        spatial_inputs=spatial_inputs,
    )
    for i, p2 in enumerate(two_pass):
        if p2 not in out[i]:
            if len(out[i]) < max_k:
                out[i].append(p2)
            else:
                out[i][-1] = p2
    return out


def verify_ktv4_int8_parity(
    model: QwertyTypoV4Model,
    ktv4_bin_path: Path,
    sample_inputs: Sequence[tuple[str, str, str]],
    *,
    tau: float = 0.78,
    max_keep_prob: Optional[float] = None,
    del_tau: Optional[float] = None,
    two_axis_max_keep: float = 0.04,
    two_axis_min_top1: float = 0.38,
    spatial_inputs: Optional[Sequence[Optional[tuple[Sequence[int], Sequence[int], Sequence[Sequence[float]]]]]] = None,
) -> dict[str, Any]:
    """Compare FP32 PyTorch logits vs exported `KTV4`/`KTV5` INT8 NumPy reference runner."""
    runner = KTV4Int8NumpyRunner(ktv4_bin_path)
    feat_dim = int(getattr(model, "spatial_feat_dim", 0))
    has_spatial = feat_dim > 0
    assert runner.max_len == model.max_len, f"Header max_len mismatch: {runner.max_len} != {model.max_len}"
    assert runner.bos_id == model.bos_id, f"Header bos_id mismatch: {runner.bos_id} != {model.bos_id}"
    assert runner.spatial_feat_dim == feat_dim, f"Header spatial_feat_dim mismatch: {runner.spatial_feat_dim} != {feat_dim}"
    model_cpu = model.to("cpu").eval()

    total_pos = 0
    top1_agree = 0
    max_abs_diffs: list[float] = []
    exact_str_agree = 0

    with torch.no_grad():
        for idx, (mode, left_ctx, src) in enumerate(sample_inputs):
            ids, edit_off, clipped = safe_encode_input(
                mode, left_ctx, src, max_len=model.max_len, use_ro_v5=(mode == "ro" and has_spatial)
            )
            seq_len = len(ids)
            inp = torch.tensor([ids], dtype=torch.long)
            mask = torch.ones_like(inp)
            sp_entry = spatial_inputs[idx] if (spatial_inputs is not None and idx < len(spatial_inputs)) else None
            if has_spatial and sp_entry is not None:
                a1_raw, a2_raw, f_raw = sp_entry
                act_start = edit_off + 1
                use_len = min(len(clipped), len(a1_raw), len(a2_raw), len(f_raw))
                a1_full = [0] * seq_len
                a2_full = [0] * seq_len
                sf_full = np.zeros((seq_len, feat_dim), dtype=np.float32)
                for k in range(use_len):
                    a1_full[act_start + k] = int(a1_raw[k])
                    a2_full[act_start + k] = int(a2_raw[k])
                    sf_full[act_start + k] = f_raw[k]
                pt_logits = model_cpu(
                    inp,
                    mask,
                    alt1_ids=torch.tensor([a1_full], dtype=torch.long),
                    alt2_ids=torch.tensor([a2_full], dtype=torch.long),
                    spatial_feats=torch.from_numpy(sf_full).unsqueeze(0),
                )[0].float().numpy()
                int8_logits = runner.infer(ids, alt1_ids=a1_full, alt2_ids=a2_full, spatial_feats=sf_full)
            else:
                pt_logits = model_cpu(inp, mask)[0].float().numpy()
                int8_logits = runner.infer(ids)

            pt_edit = pt_logits[edit_off : edit_off + len(clipped) + 1]
            q_edit = int8_logits[edit_off : edit_off + len(clipped) + 1]
            agree = int((pt_edit.argmax(axis=-1) == q_edit.argmax(axis=-1)).sum())
            total_pos += len(clipped) + 1
            top1_agree += agree
            max_abs_diffs.append(float(np.max(np.abs(pt_edit - q_edit))))

            pt_str = decode_qwerty_from_logits(
                clipped,
                pt_edit,
                mode=mode,
                tau=tau,
                max_keep_prob=max_keep_prob,
                del_tau=del_tau,
                two_axis_max_keep=two_axis_max_keep,
                two_axis_min_top1=two_axis_min_top1,
            )
            q_str = decode_qwerty_from_logits(
                clipped,
                q_edit,
                mode=mode,
                tau=tau,
                max_keep_prob=max_keep_prob,
                del_tau=del_tau,
                two_axis_max_keep=two_axis_max_keep,
                two_axis_min_top1=two_axis_min_top1,
            )
            if pt_str == q_str:
                exact_str_agree += 1

    return {
        "format": runner.format,
        "max_len": runner.max_len,
        "bos_id": runner.bos_id,
        "spatial_feat_dim": runner.spatial_feat_dim,
        "samples_checked": len(sample_inputs),
        "positions_checked": total_pos,
        "int8_top1_tag_parity": round(top1_agree / max(1, total_pos), 4),
        "int8_decoded_str_parity": round(exact_str_agree / max(1, len(sample_inputs)), 4),
        "mean_max_abs_logit_diff": round(float(np.mean(max_abs_diffs)) if max_abs_diffs else 0.0, 4),
    }
