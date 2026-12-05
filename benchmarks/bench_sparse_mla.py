"""Pair GB200 sparse MLA training steps on synthetic grouped selections.

Use --lengths 32768 65536 131072 262144 524288 for the long sweep. The
512K run may need expandable CUDA allocator segments to avoid fragmentation.
"""

import argparse
from importlib.metadata import version
from statistics import median

import torch

from delta_matching.mla import GLM53_FLASH_HEADS, GLM53_FLASH_LATENT_DIM, GLM53_FLASH_SCALE, sparse_mla


POOL = 4
TOPK = 2048
WIDTH = TOPK + POOL - 1
FA4_WIDTH = ((WIDTH + 127) // 128) * 128
CHUNK = 4096


def selected_tokens(length, device, seed):
    """Select complete four-token groups across each prefix and its live tail."""
    indices = torch.full((1, length, WIDTH), -1, dtype=torch.int32, device=device)
    group_slots = torch.arange(TOPK // POOL, device=device)[None, :]
    token_slots = torch.arange(POOL, device=device)
    for start in range(0, length, CHUNK):
        stop = min(start + CHUNK, length)
        end = torch.arange(start + 1, stop + 1, device=device)[:, None]
        groups = end // POOL
        retained = groups.clamp(max=TOPK // POOL)
        # Rotate the strata across queries to exercise noncontiguous reads.
        order = (group_slots * 173 + end * 107 + seed) % (TOPK // POOL)
        stratum = torch.where(groups >= TOPK // POOL, order, group_slots)
        first = stratum * groups // retained.clamp_min(1)
        last = (stratum + 1) * groups // retained.clamp_min(1)
        offset = (end * 1289 + stratum * 1499 + seed) % (last - first).clamp_min(1)
        keys = (first + offset)[:, :, None] * POOL + token_slots
        keys = torch.where((group_slots < retained)[:, :, None], keys, -1)
        indices[0, start:stop, :TOPK] = keys.flatten(1)
        tail = groups * POOL + token_slots[:-1]
        indices[0, start:stop, TOPK:] = torch.where(tail < end, tail, -1)
    return indices


def benchmark(length, iterations, warmup, seed):
    from flash_attn.cute.interface import flash_attn_func

    rng = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn((1, length, GLM53_FLASH_HEADS, GLM53_FLASH_LATENT_DIM),
                    dtype=torch.bfloat16, device="cuda", generator=rng, requires_grad=True)
    latent = torch.randn((1, length, GLM53_FLASH_LATENT_DIM), dtype=q.dtype, device=q.device,
                        generator=rng, requires_grad=True)
    dout = torch.randn(q.shape, dtype=q.dtype, device=q.device, generator=rng)
    indices = selected_tokens(length, q.device, seed)
    fa4_indices = torch.nn.functional.pad(indices, (0, FA4_WIDTH - WIDTH), value=-1)

    def bf16():
        # Passing the same latent view in both slots selects absorbed sparse MLA.
        shared = latent.unsqueeze(2)
        return flash_attn_func(q, shared, shared, gather_kv_indices=fa4_indices,
                               softmax_scale=GLM53_FLASH_SCALE, causal=True,
                               gather_bwd_recompute_p=True, gather_bwd_token_chunk=CHUNK)[0]

    def fp8():
        # The public path pads the same selected token IDs inside the timed call.
        return sparse_mla(q, latent, indices, query_chunk=CHUNK)

    arms = (bf16, fp8)
    for forward in arms:
        for _ in range(warmup):
            torch.autograd.grad(forward(), (q, latent), dout)
    torch.cuda.synchronize()

    times = [[], []]
    peaks = [[], []]
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    for iteration in range(iterations):
        order = (0, 1) if iteration % 2 == 0 else (1, 0)
        for arm in order:
            resident = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start.record()
            out = arms[arm]()
            gradients = torch.autograd.grad(out, (q, latent), dout)
            stop.record()
            stop.synchronize()
            times[arm].append(start.elapsed_time(stop))
            peaks[arm].append(torch.cuda.max_memory_allocated() - resident)
            del out, gradients

    speedup = median(base / trial for base, trial in zip(*times, strict=True))
    return median(times[0]), median(times[1]), speedup, int(median(peaks[0])), int(median(peaks[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", nargs="+", type=int, default=[32768, 65536], help="Full-prefill token counts")
    parser.add_argument("--iters", type=int, default=7, help="Paired forward and backward repetitions")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--seed", type=int, default=903)
    args = parser.parse_args()
    if min(*args.lengths, args.iters, args.warmup) <= 0:
        parser.error("lengths, iterations and warmup must be positive")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        parser.error("the benchmark requires an SM100 CUDA GPU")

    print(f"{torch.cuda.get_device_name()}, PyTorch {torch.__version__}, FA4 {version('flash-attn-4')}")
    print("| Tokens | BF16 step (ms) | FP8 step (ms) | Paired speedup | BF16 peak (bytes) | FP8 peak (bytes) |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: |")
    for length in args.lengths:
        bf16_ms, fp8_ms, speedup, bf16_peak, fp8_peak = benchmark(length, args.iters, args.warmup, args.seed)
        print(f"| {length:,} | {bf16_ms:.3f} | {fp8_ms:.3f} | {speedup:.3f}× | "
              f"{bf16_peak:,} | {fp8_peak:,} |", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
