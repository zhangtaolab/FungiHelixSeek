#!/usr/bin/env python3
"""Sliding-window inference for the FungiHelixSeek-Anno token classifier.

The checkpoint ships only the 17-class BILOU classifier; the 4-class reading
frame head is a frozen linear probe (``phase_head.safetensors``) applied to the
final hidden states. Per-base outputs are averaged over overlapping windows.
"""

from __future__ import annotations

import gzip
import importlib
import logging
import re
import shutil
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

logger = logging.getLogger(__name__)

WINDOW = 8192
STRIDE = 4096
PHASE_HEAD_NAME = "phase_head.safetensors"
MODEL_DTYPE = torch.bfloat16
NON_CUDA_MODEL_DTYPE = torch.float32
ATTN_IMPLEMENTATION = "sdpa"
FP32_ALLOWED_PARAMETER_SUFFIXES = (".A_log", ".dt_bias")

BOUNDARY_LABELS = (1, 3, 4, 5, 7, 8, 9, 11, 12, 13, 15, 16)
N_LABELS = 17
N_PHASE = 4

_COMPLEMENT = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def read_fasta(path: Path) -> dict[str, str]:
    """Read a plain or gzip-compressed FASTA into ``{name: sequence}``."""
    opener = gzip.open if str(path).endswith((".gz", ".bgz")) else open
    seqs: dict[str, str] = {}
    name: str | None = None
    chunks: list[str] = []

    def finish_record():
        if name is None:
            return
        if not chunks:
            raise ValueError(f"{path}: empty sequence for contig {name}")
        if name in seqs:
            raise ValueError(f"{path}: duplicate contig ID {name}")
        seqs[name] = "".join(chunks).upper()

    with opener(path, "rt") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                finish_record()
                header = line[1:].split(maxsplit=1)
                if not header:
                    raise ValueError(f"{path}: missing FASTA contig ID")
                name = header[0]
                chunks = []
            elif name is None:
                raise ValueError(f"{path}: expected a FASTA header before sequence data")
            else:
                chunks.append(line)
    finish_record()
    if not seqs:
        raise ValueError(f"{path}: empty FASTA")
    return seqs


def write_fasta(seqs: dict[str, str], path: Path, width: int = 60) -> None:
    with open(path, "w") as fh:
        for name, seq in seqs.items():
            fh.write(f">{name}\n")
            for i in range(0, len(seq), width):
                fh.write(seq[i:i + width] + "\n")


def reverse_complement(seq: str) -> str:
    return seq.translate(_COMPLEMENT)[::-1]


def _copy_remote_code_files(model_path: Path) -> Path:
    """Mirror ``scripts/huggingface/common.copy_remote_code_files`` so the
    dynamic-module loader can resolve ``mlp.py`` before it is cached."""
    from transformers.utils import HF_MODULES_CACHE

    cache_dir = Path(HF_MODULES_CACHE) / "transformers_modules" / model_path.name
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "__init__.py").touch()
    pycache = cache_dir / "__pycache__"
    if pycache.exists():
        shutil.rmtree(pycache)
    for py_file in model_path.glob("*.py"):
        shutil.copy2(py_file, cache_dir / py_file.name)
    importlib.invalidate_caches()
    return cache_dir


def _resolve_model_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda":
        return MODEL_DTYPE
    return NON_CUDA_MODEL_DTYPE


def _validate_loaded_model(
    model: torch.nn.Module,
    requested_attention: str,
    target_dtype: torch.dtype,
) -> tuple[str, dict[str, int], int]:
    config = getattr(model, "config", None)
    actual_attention = getattr(config, "_attn_implementation", None)
    if not isinstance(actual_attention, str) or actual_attention != requested_attention:
        raise RuntimeError(
            f"Requested attention implementation {requested_attention!r}, but the "
            f"loaded model resolved to {actual_attention!r}")

    dtype_counts: dict[str, int] = {}
    allowed_fp32 = 0
    floating_count = 0
    unexpected: list[str] = []
    for name, parameter in model.named_parameters():
        if not parameter.is_floating_point():
            continue
        floating_count += 1
        dtype_name = str(parameter.dtype)
        dtype_counts[dtype_name] = dtype_counts.get(dtype_name, 0) + 1
        if parameter.dtype == target_dtype:
            continue
        if (target_dtype == torch.bfloat16
                and parameter.dtype == torch.float32
                and name.endswith(FP32_ALLOWED_PARAMETER_SUFFIXES)):
            allowed_fp32 += 1
            continue
        unexpected.append(f"{name} ({parameter.dtype})")

    if floating_count == 0:
        raise RuntimeError(
            f"Loaded model has no floating-point parameters to validate for "
            f"target {target_dtype}")

    if unexpected:
        shown = ", ".join(unexpected[:5])
        if len(unexpected) > 5:
            shown += f", ... ({len(unexpected)} total)"
        if target_dtype == torch.bfloat16:
            exception_note = (
                f"with FP32 allowed only for names ending in "
                f"{FP32_ALLOWED_PARAMETER_SUFFIXES}")
        else:
            exception_note = "with no dtype exceptions allowed"
        raise RuntimeError(
            f"Unexpected parameter dtypes for target {target_dtype}: expected all "
            f"floating parameters in {target_dtype}, {exception_note}; got {shown}")
    return actual_attention, dict(sorted(dtype_counts.items())), allowed_fp32


def _read_phase_head(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Load the model's phase head or an explicitly supplied legacy NPZ."""
    from safetensors import SafetensorError
    from safetensors.torch import load_file

    if not path.is_file():
        raise FileNotFoundError(
            f"Phase head not found at {path}. Download the complete annotation model "
            "or specify --phase-head.")
    try:
        if path.suffix.lower() == ".npz":
            with np.load(path, allow_pickle=False) as data:
                return torch.from_numpy(data["weight"]), torch.from_numpy(data["bias"])
        state = load_file(str(path), device="cpu")
        prefix = "" if "weight" in state else "phase_head."
        return state[prefix + "weight"], state[prefix + "bias"]
    except (KeyError, SafetensorError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid phase head {path}: {exc}") from exc


def load_model(model_path: Path, device: torch.device, phase_head: Path | str | None = "auto"):
    """Load the token classifier and its phase head from the same directory.

    An explicit file overrides the default. Pass None to disable phase prediction.
    Returns ``(model, tokenizer, has_phase)``.
    """
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    model_path = Path(model_path)
    _copy_remote_code_files(model_path)
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path), trust_remote_code=True, do_lower_case=False)
    target_dtype = _resolve_model_dtype(device)
    model = AutoModelForTokenClassification.from_pretrained(
        str(model_path), trust_remote_code=True,
        torch_dtype=target_dtype, attn_implementation=ATTN_IMPLEMENTATION)
    actual_attention, dtype_counts, allowed_fp32 = _validate_loaded_model(
        model, ATTN_IMPLEMENTATION, target_dtype)
    model.to(device).eval()
    logger.info(
        "Loaded annotation model: device=%s attention_requested=%s "
        "attention_actual=%s model_dtype_requested=%s "
        "parameter_dtype_counts=%s fp32_exceptions=%d",
        device, ATTN_IMPLEMENTATION, actual_attention, target_dtype,
        dtype_counts, allowed_fp32)

    if phase_head is None:
        return model, tokenizer, False
    builtin = getattr(model, "phase_head", None)
    if phase_head == "auto" and builtin is not None:
        weight, bias = builtin.weight.detach(), builtin.bias.detach()
    else:
        path = model_path / PHASE_HEAD_NAME if phase_head == "auto" else Path(phase_head)
        weight, bias = _read_phase_head(path)
        logger.info("Loaded phase head from %s", path)

    width = getattr(model.config, "hidden_size", None)
    if (weight.ndim != 2 or weight.shape[0] != N_PHASE or bias.shape != (N_PHASE,)
            or (width is not None and weight.shape[1] != width)
            or not torch.isfinite(weight).all() or not torch.isfinite(bias).all()):
        raise ValueError(
            f"Expected a finite phase weight of shape ({N_PHASE}, {width}) and "
            f"bias ({N_PHASE},), got {tuple(weight.shape)} and {tuple(bias.shape)}")
    model._anno_phase_head = weight.float().to(device), bias.float().to(device)
    return model, tokenizer, True


def _window_starts(length: int, window: int, stride: int) -> list[int]:
    if length <= window:
        return [0]
    starts = list(range(0, length - window + 1, stride))
    if starts[-1] != length - window:
        starts.append(length - window)
    return starts


def _phase_probs(model, hidden: torch.Tensor) -> torch.Tensor:
    weight, bias = model._anno_phase_head
    return torch.softmax(hidden @ weight.t() + bias, dim=-1)


def _compact_mask_layers(model, device: torch.device):
    """Only the bidirectional HelixSeek SDPA backbone uses this mask layout."""
    config = getattr(model, "config", None)
    if (device.type != "cuda"
            or getattr(config, "model_type", None) != "HelixSeek"
            or getattr(config, "model_mode", None) != "mlm"
            or getattr(config, "_attn_implementation", None) != "sdpa"):
        return ()
    layers = getattr(getattr(model, "model", None), "layers", ())
    return layers if any(getattr(layer, "is_linear_attn", False) for layer in layers) else ()


def _base_lookup(tokenizer) -> np.ndarray | None:
    """Use direct indexing only for the checkpoint's single-base ESM vocabulary."""
    from transformers import EsmTokenizer

    if type(tokenizer) is not EsmTokenizer:
        return None
    vocab = tokenizer.get_vocab()
    bases = "ACGTN"
    if {token for token in vocab if not token.startswith("<")} != set(bases):
        return None
    lookup = np.zeros(256, dtype=np.int64)
    for base in bases:
        lookup[ord(base)] = vocab[base]
    return lookup


def _restore_window_mask(layer, args, kwargs):
    """Restore each layer's all-visible mask without a dense [B, 1, L, L] bias."""
    if "attention_mask" in kwargs and kwargs["attention_mask"] is None:
        hidden = args[0] if args else kwargs["hidden_states"]
        if getattr(layer, "is_linear_attn", False):
            # KDA needs a 2-D mask to retain its packed-sequence execution.
            kwargs["attention_mask"] = hidden.new_ones(hidden.shape[:2], dtype=torch.long)
        else:
            # A missing bias can switch SDPA kernels and change BF16 predictions.
            kwargs["attention_mask"] = hidden.new_zeros((1, 1, 1, hidden.shape[1]))
    return args, kwargs


@torch.inference_mode()
def predict_contig(model, tokenizer, seq: str, device: torch.device,
                   batch_size: int, has_phase: bool, window: int = WINDOW,
                   stride: int = STRIDE, overlap_avg: bool = True, *,
                   legacy_attention_mask: bool = False):
    """Per-base 17-class probabilities, 4-class phase probabilities and
    boundary scores for one contig."""
    # Preserve one token per base, including runs of IUPAC ambiguity codes.
    seq = re.sub("[^ACGTN]", "N", seq.upper())
    length = len(seq)
    starts = _window_starts(length, window, stride)
    acc17 = np.zeros((length, N_LABELS), dtype=np.float64)
    acc_phase = np.zeros((length, N_PHASE), dtype=np.float64)
    acc_bnd = np.zeros(length, dtype=np.float64)
    counts = np.zeros(length, dtype=np.float64)
    use_amp = device.type == "cuda"
    layers = () if legacy_attention_mask else _compact_mask_layers(model, device)
    lookup = _base_lookup(tokenizer) if layers else None

    for batch_start in range(0, len(starts), batch_size):
        batch = starts[batch_start:batch_start + batch_size]
        windows = [seq[s:s + window] for s in batch]
        with ExitStack() as hooks:
            # Only equal-length, single-base windows are guaranteed to need no padding.
            if lookup is not None and all(len(w) == len(windows[0]) for w in windows):
                bases = np.frombuffer("".join(windows).encode("ascii"), dtype=np.uint8)
                ids = lookup[bases].reshape(len(batch), -1)
                input_ids = torch.as_tensor(ids, device=device)
                attention_mask = None
                for layer in layers:
                    hooks.enter_context(
                        layer.register_forward_pre_hook(_restore_window_mask, with_kwargs=True))
            else:
                enc = tokenizer(windows, return_tensors="pt", padding=True,
                                add_special_tokens=False)
                input_ids = enc["input_ids"].to(device)
                attention_mask = enc["attention_mask"].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = model(input_ids=input_ids, attention_mask=attention_mask,
                            output_hidden_states=has_phase)

        probs = out.logits.float().softmax(dim=-1).cpu().numpy()
        bnd = probs[:, :, list(BOUNDARY_LABELS)].sum(axis=-1)
        phase = None
        if has_phase:
            hidden = out.hidden_states[-1].float()
            phase = _phase_probs(model, hidden).float().cpu().numpy()

        for row, start in enumerate(batch):
            n = len(windows[row])
            if overlap_avg:
                acc17[start:start + n] += probs[row, :n]
                acc_bnd[start:start + n] += bnd[row, :n]
                counts[start:start + n] += 1.0
                if phase is not None:
                    acc_phase[start:start + n] += phase[row, :n]
            else:
                acc17[start:start + n] = probs[row, :n]
                acc_bnd[start:start + n] = bnd[row, :n]
                counts[start:start + n] = 1.0
                if phase is not None:
                    acc_phase[start:start + n] = phase[row, :n]

    counts = np.maximum(counts, 1.0)
    acc17 /= counts[:, None]
    acc_bnd /= counts
    acc_phase /= counts[:, None]

    if not has_phase:
        acc_phase[:] = 1.0 / N_PHASE
    return acc17.astype(np.float32), acc_phase.astype(np.float32), \
        acc_bnd.astype(np.float32)


__all__ = [
    "read_fasta", "write_fasta", "reverse_complement", "load_model",
    "predict_contig", "BOUNDARY_LABELS", "N_LABELS", "N_PHASE",
]
