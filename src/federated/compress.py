"""Bandwidth stressor: sparsify and quantise client updates, count the bytes.

**Top-k sparsification.** Send only the ``density`` fraction of update entries
with the largest magnitude; the server treats the rest as zero.

**Error feedback.** Whatever was not sent is remembered on the client and
added to next round's update, so small-but-consistent changes eventually cross
the threshold instead of being lost forever:

    e_0 = 0
    c_t = topk(d_t + e_{t-1})
    e_t = (d_t + e_{t-1}) - c_t

**Quantisation.** ``value_bits`` = 32 (fp32), 16 (fp16) or 8 (symmetric int8
with one fp32 scale per update).

**Wire size.** values + positions. Positions cost the cheaper of a 4-byte
index per kept value or a 1-bit-per-parameter mask. That choice matters:
at 1% density, indices are already half the payload.
"""

from __future__ import annotations

import math
from typing import Dict

import torch


def index_bytes(n_total: int, k: int) -> int:
    if k >= n_total:
        return 0  # dense: positions are implicit
    return min(4 * k, math.ceil(n_total / 8))


def payload_bytes(n_total: int, k: int, value_bits: int = 32) -> int:
    """Exact uplink bytes for one update with ``k`` of ``n_total`` values kept."""
    scale = 4 if value_bits == 8 else 0  # int8 carries one fp32 scale
    return math.ceil(k * value_bits / 8) + index_bytes(n_total, k) + scale


def quantise(values: torch.Tensor, bits: int) -> torch.Tensor:
    """Round-trip ``values`` through a ``bits``-bit representation."""
    if bits == 32:
        return values
    if bits == 16:
        return values.half().float()
    if bits == 8:
        scale = values.abs().max().clamp_min(1e-12) / 127.0
        return torch.round(values / scale).clamp(-127, 127) * scale
    raise ValueError(f"value_bits must be 32, 16 or 8, got {bits}")


def topk_mask(vec: torch.Tensor, k: int) -> torch.Tensor:
    if k >= vec.numel():
        return torch.ones_like(vec, dtype=torch.bool)
    mask = torch.zeros_like(vec, dtype=torch.bool)
    mask[torch.topk(vec.abs(), k, sorted=False).indices] = True
    return mask


class Compressor:
    """Per-client stateful compressor (the error-feedback memory is per client)."""

    def __init__(self, density: float = 1.0, error_feedback: bool = True, value_bits: int = 32):
        if not 0 < density <= 1:
            raise ValueError(f"density must be in (0, 1], got {density}")
        self.density = density
        self.error_feedback = error_feedback
        self.value_bits = value_bits
        self.residual: Dict[int, torch.Tensor] = {}

    def compress(self, client_id: int, vec: torch.Tensor) -> tuple[torch.Tensor, int]:
        """Return (what the server receives, bytes on the wire)."""
        n = vec.numel()
        k = n if self.density >= 1 else max(1, int(round(self.density * n)))
        if self.error_feedback:
            vec = vec + self.residual.get(client_id, torch.zeros_like(vec))
        mask = topk_mask(vec, k)
        sent = torch.zeros_like(vec)
        sent[mask] = quantise(vec[mask], self.value_bits)
        if self.error_feedback:
            self.residual[client_id] = vec - sent  # includes quantisation error
        return sent, payload_bytes(n, k, self.value_bits)
