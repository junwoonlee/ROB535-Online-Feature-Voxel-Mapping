"""Optional CUDA kernels for the dense dictionary decoder.

The dense decoder is two GEMMs around a row-wise temperature softmax.  cuBLAS
already handles the GEMMs very well for the unusually wide 1152-D NARADIO
features, so this module fuses the scale and softmax operations and tiles one
dictionary row per Triton program.  The implementation is JIT compiled for the
GPU on which it runs; unsupported devices fall back to PyTorch in the caller.
"""

from __future__ import annotations

import torch

try:  # Triton is optional for CPU-only installs and older CUDA environments.
    import triton
    import triton.language as tl
except (ImportError, ModuleNotFoundError):  # pragma: no cover - environment dependent
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def _temperature_softmax_forward(
        logits_ptr,
        row_stride,
        column_count: tl.constexpr,
        inverse_temperature: tl.constexpr,
        block_columns: tl.constexpr,
    ):
        row = tl.program_id(0)
        columns = tl.arange(0, block_columns)
        mask = columns < column_count
        logits = tl.load(
            logits_ptr + row * row_stride + columns,
            mask=mask,
            other=-float("inf"),
        ).to(tl.float32)
        scaled = logits * inverse_temperature
        scaled = scaled - tl.max(scaled, axis=0)
        numerator = tl.exp(scaled)
        probabilities = numerator / tl.sum(numerator, axis=0)
        tl.store(
            logits_ptr + row * row_stride + columns,
            probabilities,
            mask=mask,
        )

    @triton.jit
    def _temperature_softmax_backward(
        probabilities_ptr,
        grad_output_ptr,
        grad_input_ptr,
        row_stride,
        column_count: tl.constexpr,
        inverse_temperature: tl.constexpr,
        block_columns: tl.constexpr,
    ):
        row = tl.program_id(0)
        columns = tl.arange(0, block_columns)
        mask = columns < column_count
        offsets = row * row_stride + columns
        probabilities = tl.load(
            probabilities_ptr + offsets,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        grad_output = tl.load(
            grad_output_ptr + offsets,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        centered = grad_output - tl.sum(grad_output * probabilities, axis=0)
        grad_input = centered * probabilities * inverse_temperature
        tl.store(grad_input_ptr + offsets, grad_input, mask=mask)


class _FusedTemperatureSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits: torch.Tensor, temperature: float) -> torch.Tensor:
        if triton is None:
            raise RuntimeError("Triton is not installed")
        if not logits.is_cuda or logits.dtype != torch.float32 or logits.ndim != 2:
            raise ValueError("fused temperature softmax requires a CUDA FP32 matrix")
        if not logits.is_contiguous():
            raise ValueError("fused temperature softmax requires contiguous logits")
        row_count, column_count = (int(logits.shape[0]), int(logits.shape[1]))
        if column_count <= 0:
            return logits
        resolved_temperature = max(float(temperature), 1e-6)
        block_columns = triton.next_power_of_2(column_count)
        if block_columns > 65536:
            raise ValueError(f"dictionary width {column_count} is too large for fused softmax")
        num_warps = 4 if block_columns <= 1024 else 8
        # The GEMM output is disposable. Reusing it for probabilities avoids a
        # second batch x dictionary allocation and is valid because GEMM's
        # backward saves its inputs, not its output.
        ctx.mark_dirty(logits)
        _temperature_softmax_forward[(row_count,)](
            logits,
            logits.stride(0),
            column_count=column_count,
            inverse_temperature=1.0 / resolved_temperature,
            block_columns=block_columns,
            num_warps=num_warps,
        )
        ctx.temperature = resolved_temperature
        ctx.save_for_backward(logits)
        return logits

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (probabilities,) = ctx.saved_tensors
        grad_output = grad_output.contiguous()
        grad_input = torch.empty_like(grad_output, dtype=torch.float32)
        row_count, column_count = (
            int(probabilities.shape[0]),
            int(probabilities.shape[1]),
        )
        block_columns = triton.next_power_of_2(column_count)
        num_warps = 4 if block_columns <= 1024 else 8
        _temperature_softmax_backward[(row_count,)](
            probabilities,
            grad_output,
            grad_input,
            probabilities.stride(0),
            column_count=column_count,
            inverse_temperature=1.0 / float(ctx.temperature),
            block_columns=block_columns,
            num_warps=num_warps,
        )
        return grad_input, None


def fused_temperature_softmax(
    logits: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    """Return row-wise ``softmax(logits / temperature)`` using Triton.

    The input must be a disposable contiguous CUDA FP32 tensor because the
    probabilities overwrite it in-place to reduce peak training memory.
    """

    return _FusedTemperatureSoftmax.apply(logits, float(temperature))


def fused_decoder_available() -> bool:
    return triton is not None and torch.cuda.is_available()
