"""Equal-shard zigzag context parallelism for SM100 sparse MLA."""

import torch
import torch.distributed as dist
from torch.autograd.function import once_differentiable
import triton
import triton.language as tl

from ._mla_sm100 import _backward, _forward
from .mla import _prepare_indices
from .mla_quant import _e4m3_scale, _pack_e4m3, _scale_from_max


@triton.jit
def _remap_ids_kernel(source, output, local, width: tl.constexpr, padded: tl.constexpr,
                      rank, size: tl.constexpr, block: tl.constexpr):
    offset = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    query, slot = offset // padded, offset % padded
    half = local // 2
    key = tl.load(source + query * width + slot, (query < local) & (slot < width), other=-1)
    position = tl.where(query < half, rank * half + query,
                        (2 * size - 1 - rank) * half + query - half)
    valid = (key >= 0) & (key < local * size) & (key <= position)
    key_block = key // half
    owner = tl.minimum(key_block, 2 * size - 1 - key_block)
    owner_slot = key % half + tl.where(key_block < size, 0, half)
    tl.store(output + offset, tl.where(valid, owner * local + owner_slot, -1), query < local)


def _remap_ids(selected, rank, size):
    if size == 1:
        return _prepare_indices(selected)
    local, width = selected.shape[1:]
    padded = triton.cdiv(width, 128) * 128
    result = selected.new_empty((1, local, padded))
    _remap_ids_kernel[(triton.cdiv(local * padded, 1024),)](selected, result, local, width, padded, rank, size, 1024)
    return result


def _global_scales(values, group, size):
    local = tuple(_e4m3_scale(x, power_of_two=True) for x in values)
    if size == 1:
        return tuple(scale for scale, _ in local), tuple(maximum for _, maximum in local)
    maxima = torch.stack([maximum for _, maximum in local])
    dist.all_reduce(maxima, op=dist.ReduceOp.MAX, group=group)
    scales = _scale_from_max(maxima, power_of_two=True)
    # FA4 receives separate aligned scale pointers, including the second scalar.
    return tuple(x.reshape(1, 1).clone() for x in scales.unbind()), tuple(maxima.unbind())


class _SparseMLACP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, latent, selected, group, rank, size, scale, chunk, packed):
        with torch.cuda.device(q.device):
            (qs, cs), _ = _global_scales((q, latent), group, size)
            c8 = _pack_e4m3(latent, cs)
            if size > 1:
                # NCCL transports FP8 values as uninterpreted bytes.
                wire = c8[0].view(torch.uint8)
                gathered = wire.new_empty((1, size * wire.size(0), wire.size(1)))
                work = dist.all_gather_into_tensor(gathered[0], wire, group=group, async_op=True)
            q8 = _pack_e4m3(q, qs)
            indices = _remap_ids(selected, rank, size)
            if size > 1:
                work.wait()
                c8 = gathered.view(c8.dtype)
            out, lse = _forward(q8, c8, indices, qs, cs, scale, causal=size == 1)
        ctx.save_for_backward(q8, c8, qs, cs, indices, lse)
        ctx.options = group, size, scale, chunk, packed
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dout):
        q8, c8, qs, cs, indices, lse = ctx.saved_tensors
        group, size, scale, chunk, packed = ctx.options
        with torch.cuda.device(q8.device):
            dout = dout.contiguous()
            grad_scale = max_grad = None
            if size > 1:
                (grad_scale,), (max_grad,) = _global_scales((dout,), group, size)
            dq, dc, gain = _backward(q8, c8, qs, cs, dout, indices, lse, scale, size == 1, chunk, packed,
                                     grad_scale=grad_scale, max_grad=max_grad)
            if size > 1:
                # Every rank contributes, even when it only requests its query gradient.
                # Keep the reduced values in replay scale so rank-local overflow cannot erase cancellation.
                local = dc.new_empty((dc.size(1) // size, dc.size(2)))
                dist.reduce_scatter_tensor(local, dc[0].contiguous(), op=dist.ReduceOp.SUM, group=group)
                dc = local.unsqueeze(0)
            if gain != 1:
                dc.mul_(gain)
            dlatent = dc.to(torch.bfloat16)
        return dq, dlatent, None, None, None, None, None, None, None


def sparse_mla_cp(q, latent, selected, *, group, softmax_scale, query_chunk, accumulation):
    """Run with local rank ordering in a caller-owned NCCL process group."""
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("sparse MLA context parallelism requires initialized torch.distributed")
    if group is dist.GroupMember.NON_GROUP_MEMBER:
        raise ValueError("the caller must belong to the context-parallel group")
    if not isinstance(group, dist.ProcessGroup):
        raise TypeError("group must be a torch.distributed.ProcessGroup")
    rank, size = dist.get_rank(group), dist.get_world_size(group)
    if rank < 0 or size < 1:
        raise ValueError("the caller must belong to the context-parallel group")
    if dist.get_backend(group) != dist.Backend.NCCL:
        raise ValueError("sparse MLA context parallelism requires an NCCL process group")
    if latent.size(1) != q.size(1):
        raise ValueError("context-parallel query and latent shards must have equal token counts")
    if size > 1 and q.size(1) % 2:
        raise ValueError("each rank needs an even token count for equal front and back zigzag blocks")
    if q.size(1) * size > torch.iinfo(torch.int32).max:
        raise ValueError("the global sequence must fit in int32 indices")
    return _SparseMLACP.apply(q.contiguous(), latent.contiguous(), selected.contiguous(), group, rank, size,
                              softmax_scale, query_chunk, accumulation == "fp16")
