# delta-matching

<div align="center">
  <a href="https://arxiv.org/abs/2609.37852"><img src="https://img.shields.io/static/v1?label=arXiv&amp;message=Delta-Matching&amp;color=red&amp;logo=arxiv" alt="Delta-Matching on arXiv"></a> &ensp;
  <a href="https://huggingface.co/collections/cx-cmu/delta-matching"><img src="https://img.shields.io/static/v1?label=Hugging%20Face&amp;message=Model%20Checkpoints&amp;color=yellow&amp;logo=huggingface" alt="Model checkpoints on Hugging Face"></a> &ensp;
  <a href="https://jet-ai-projects.github.io/delta-matching/"><img src="https://img.shields.io/static/v1?label=&amp;message=Blog%20post&amp;color=00A86B" alt="Blog post"></a> &ensp;
  <a href="https://github.com/cxcscmu/delta-matching-train"><img src="https://img.shields.io/static/v1?label=GitHub&amp;message=Training%20Pipeline&amp;color=blue&amp;logo=github" alt="Training pipeline on GitHub"></a>
</div>

This repository contains the official kernel implementation of Delta-Matching, along with an implementation of naive FP8 attention.

https://github.com/user-attachments/assets/60775448-b069-4c0b-8a5c-fd1fefe94b07


fp8 attention for training on Hopper with the **Delta-Matching** backward: the attention core runs in fp8 in both
directions, and the backward's softmax-gradient centering term (delta) is built from the kernel's own fp8 P / dP
pair instead of the conventional `rowsum(dO * O)`. That keeps the row-sum identity `rowsum(dS) = 0` at fp32 round-off
inside the fp8 arithmetic, which is what lets an all-fp8 attention backward train without the slow divergence a stale
delta causes. The same binary also runs the conventional ("stale") delta, so the two can be compared on the same code.





It is a drop-in for flash-attention call sites: same tensor layout, same signature, one import to change.

```python
from delta_matching import dm_attn_func            # or: from delta_matching import flash_attn_func

o = dm_attn_func(q, k, v, causal=True, mode="matched")   # q (B, N, H, D), k / v (B, N, Hk, D) bf16 -> o (B, N, H, D)
o = dm_attn_func(q, k, v, causal=True, mode="stale")     # the conventional delta, for comparison
```

## What it supports

| | |
|---|---|
| hardware | NVIDIA Hopper (sm90), CUDA 13, PyTorch >= 2.12, Triton (the quantization producers) |
| head dims | 128 and 256 (one binary serves both) |
| layout | flash-attention: `(batch, seqlen, nheads, headdim)`, bf16 in, bf16 out; GQA / MQA (`nheads % nheads_k == 0`) |
| attention | self-attention (q, k, v share `seqlen`); causal (both modes) or full (stale mode only); `seqlen % 256 == 0` at head dim 128, `seqlen % 128 == 0` at head dim 256; `batch * nheads <= 65535`; `softmax_scale` fixed at `headdim ** -0.5`; no dropout, sliding windows, softcap, alibi, variable-length batches or KV cache |
| numerics | Q, K, V, dO as e4m3 codes with per-block fp32 scales (K centered by its per-head mean); a faithful per-row, per-32-key P basis in the forward; the backward's five matmuls in fp8; deterministic O, dQ, dK, dV |
| modes | `"matched"`: delta from the backward's own fp8 P / dP (pass 0 of the kernel), `rowsum(dS) = 0` to fp32 round-off. `"stale"`: delta = `rowsum(dO * O)` |

Inputs outside this contract raise `ValueError`, `TypeError` or `NotImplementedError` naming the constraint; the compiled
ops check their own inputs too (`RuntimeError`). `dm_attn_func_bhnd` takes `(batch, nheads, seqlen, headdim)` and returns
the kernel's native `(batch, seqlen, nheads, headdim)` output. `flash_attn_func` has flash-attention 2's signature
(`dropout_p, softmax_scale, causal, window_size, softcap, alibi_slopes, deterministic, return_attn_probs`, then `mode`)
and raises `NotImplementedError` for the arguments this kernel does not implement; `deterministic` is accepted and
ignored, since every output is deterministic.

## Accuracy

Every operand (Q, K, V, P, dO, dS) is rounded to e4m3, so the error against fp32 attention is the fp8 rounding floor: on
Gaussian inputs about 0.04 relative for O and dV and 0.06 for dQ and dK (`tests/test_dm_attn.py` bounds them at twice
that). Like any fp8 attention, the forward loses accuracy as the logit range grows: with q and k scaled by 3, 10 and 30,
the relative error of O is 0.12, 0.28 and 0.33, the same as FlashAttention-3's own fp8 forward (0.12, 0.28, 0.33);
models with qk-norm stay in the first regime.

## Install

```bash
git clone https://github.com/jet-ai-projects/delta-matching
cd delta-matching
pip install "setuptools>=77" wheel ninja           # the build tools (the install below does not isolate the build)
MAX_JOBS=8 pip install --no-build-isolation .     # builds against the installed torch, which must be a CUDA 13 (cu130) build
```

The kernels compile against the `hopper/` headers of flash-attention at commit `0251105a2fb19d2957484b7f023cd8c115286ced`
and against CUTLASS at commit `7127592069c2fe01b041e174ba4345ef9b279671`. Both sets of headers are carried unmodified in
`third_party/flash-attention` (see `third_party/README.md`; `python tools/vendor_hopper_headers.py --check` verifies them
against `third_party/MANIFEST.sha256`), so no submodule or separate checkout is needed; `DM_FA_SRC` points the build at
another flash-attention checkout instead. `nvcc` 13 must be found (set `CUDA_HOME` to the CUDA 13 toolkit, e.g. `/usr/local/cuda-13.0`, if it is not);
the build takes about 1.5 minutes with `MAX_JOBS=8` on a large node. Tested with PyTorch 2.12.0+cu130 and Triton 3.7.0.
`python -m delta_matching.jit`, run inside the checkout, is the alternative to pip: it builds into `delta_matching/_jit`
and links `delta_matching/_C.so` (the loader refuses a package directory that holds both a pip-built and a JIT-built
library); the package is then imported from the checkout, so run Python from there or put it on `PYTHONPATH`. A source
distribution carries `third_party/` as well.

Build variants (each is a different binary; build them from a copy of the checkout, since a build stamps the package):
`DM_DBG=1` adds instrumented ops (row-sum residual and checksum workspaces; the shipped numerics are unchanged);
`DM_BF16_DP=1` keeps the dP matmul in bf16 at head dim 128 (the exemption SageBwd, arXiv 2603.02170, makes with fp16;
a different numerics arm, for baselines only). A `DM_BF16_DP=1` library serves the `bwd_fp8_bf16dp` op for the `dm_port`
route of the training repository, delta-matching-train (`https://github.com/cxcscmu/delta-matching-train`);
`dm_attn_func` refuses it with a clear error, and `build_bf16dp()` on the loaded ops tells the builds apart.

## Context parallelism

`delta_matching.context_parallel.matched_attention` accepts a caller-owned PyTorch
process group and BF16 tensors in `[batch, local_tokens, heads, head_dim]` layout.
It uses causal zigzag self-attention with grouped-query heads at dimensions 128
and 256 on Hopper SM90 and Blackwell SM100.

For a Blackwell-only installation, build the Python package without the Hopper
extension; the `sm100` extra installs the CuTe DSL runtime (nvidia-cutlass-dsl,
apache-tvm-ffi, torch-c-dlpack-ext). FlashAttention-4's CuTe package and the
parts of quack it uses are carried in-tree as `delta_matching._fa4` and
`delta_matching._quack`, so neither flash-attention nor quack-kernels is
installed. See the [SM100 build guide](delta_matching/sm100/README.md). The
context-parallel path was tested with PyTorch 2.15.0+cu132 on both architectures.
The carried modules are isolated from an installed flash-attn-4 or quack, but
installing flash-attn-4 normally (with its dependencies) can still move the shared
nvidia-cutlass-dsl: flash-attn-4 leaves it unbounded, and pip does not enforce
pins that live only inside this package's `sm100` extra.

```bash
DM_BUILD_SM100_ONLY=1 python -m pip install --no-build-isolation ".[sm100]"
```

Select the CUDA device for each rank before initializing NCCL and calling the
operator. The example assumes an initialized process group and full-length
projections on the rank's CUDA device.

```python
import torch.distributed as dist
from delta_matching.context_parallel import matched_attention, zigzag_indices

rank = dist.get_rank(cp_group)
size = dist.get_world_size(cp_group)
indices = zigzag_indices(rank, size, q_full.shape[1], q_full.device)
local_out = matched_attention(
    q_full.index_select(1, indices), k_full.index_select(1, indices), v_full.index_select(1, indices),
    group=cp_group,
)
```

A framework with zigzag-sharded tokens can pass its local projections directly.
Each shard contains two equal-length spans in the order returned by
`zigzag_indices`, using rank numbers within the CP group. Local tensor shapes
must agree across ranks. All members must call the operator and its backward in
the same order. Pass `group=None` to use WORLD after distributed initialization,
or a single rank when distributed is uninitialized.

| Local token count must be a multiple of | D128 | D256 |
| --- | ---: | ---: |
| SM100 | 256 | 256 |
| SM90 with CP1 | 256 | 128 |
| SM90 with CP greater than one | 512 | 256 |

Keep the group alive through backward. The output is the local zigzag shard.
The caller handles any output gathering and parameter gradient synchronization.
Forward saves the local encoded Q/K/V and log-sum-exp. Backward replays
encoded K/V to compute matched delta and gradients. On SM90, supported D128
and D256 shapes reuse bounded panels of E4M3 dS in the native backward. Other
SM90 shapes use dS recomputation, as does D256 SM100. The same API supports first-order
`torch.compile(matched_attention, fullgraph=True)` with CUDA Graph capture
disabled for the CP custom operators.

The SM90 panel capacity is controlled by `DM_BWD_WS_LIMIT_GB` (default 8 GiB).
Shapes or capacities outside the native panel policy use the recomputing path.

## Sparse absorbed MLA on SM100

`delta_matching.mla.sparse_mla` is an experimental training operator for the
GLM-5.3-Flash absorbed geometry. It accepts BF16 queries `[1, Q, 64, 512]`,
a BF16 latent shared by keys and values `[1, K, 512]`, and int32 physical token
indices `[1, Q, T]` with up to 2,176 slots. This operator covers the absorbed
query–latent dot product and shared-latent value reduction. It takes
preselected indices and has no separate rotary score input. The default
softmax scale is `1/16`. Causal masking aligns the ends of the query and
key sequences. Output and input gradients are BF16.

```python
from delta_matching.mla import sparse_mla

output = sparse_mla(absorbed_queries, shared_latent, selected_indices)
```

For the GLM-5.3-Flash four-token indexer, pass `grouped=True` with causal,
equal-length queries and latents. Selector slots `0:2048` contain complete
four-token groups aligned to four physical token IDs. Slots `2048:2051`
contain the live causal tail. Fill unused slots with `-1`. The operator
checks the layout and uses general sparse MLA for other selectors.

```python
output = sparse_mla(absorbed_queries, shared_latent, selected_indices, grouped=True)
```

Eager first-order autograd uses straight-through gradients on encoded
operands. The statistics pass computes the softmax correction from the
same FP8 score and upstream-gradient operands used in backward replay.
Replay uses TMA sparse latent loads and emits FP8 score gradients one
query chunk at a time. The latent reduction merges FP16 chunk updates
in FP32, uses FP32 for heavily repeated keys, and retries in FP32 after
overflow. Set `accumulation="fp32"` to reduce rounding in the latent sum.
Both modes use nondeterministic atomics for the latent gradient.
The grouped path uses a two-bank reduction for the first slab, a compact
query-gradient loader, and context-sized chunks when `query_chunk` is
omitted. It verifies the provisional dO scale against all gradient values
and replays with the exact scale on a mismatch.

`delta_matching.mla.sparse_mla_cp` accepts a caller-owned NCCL process
group. In a group of size `P`, group rank `r` owns zigzag sequence blocks
`r` and `2 * P - 1 - r`, in that order. Each rank supplies equally sized
query and shared-latent shards. Selector rows follow the local zigzag query
order and their values are global token IDs. For `P > 1`, the local token
count is even and identical across ranks.
All ranks call forward and backward in the same order with the same options.
In training, every rank runs backward through this operator with at least
one local operand requiring a gradient. The operator exchanges FP8 latent
codes and reduce-scatters latent gradients in FP32 before casting to BF16.

```python
from delta_matching.mla import sparse_mla_cp

output = sparse_mla_cp(local_queries, local_latent, selected_global, group=cp_group)
```

The tested GB200 environment used PyTorch 2.15.0+cu132, Triton 3.9.0, CUTLASS
DSL 4.8.1 and FlashAttention-4 at commit b2edfab9, which is carried in-tree
(`delta_matching/_fa4`). The local CuTe specializations are FlashAttention-4's
sources with the patches in `tools/mla_patches/` applied, stored in
`delta_matching/_mla_kernels/`; they are checked against their pinned digests
before compiling.

```sh
python -m pytest tests/test_mla.py tests/test_mla_gain.py tests/test_mla_grouped.py tests/test_mla_grouped_indices.py tests/test_mla_cp.py
python -m benchmarks.bench_sparse_mla --grouped --lengths 32768 65536 131072
torchrun --standalone --nproc-per-node=2 -m benchmarks.bench_sparse_mla \
    --context-parallel --lengths 65536 131072
```

## Tests and benchmarks

```bash
pip install pytest
python -m pytest tests/   # all applicable tests for the installed runtime and device
python -m pytest tests/test_sm100.py tests/test_sm100_hd128_rectangular.py tests/test_sm100_hd256.py
python -m pytest tests/test_context_parallel_compile.py   # graph tests with stand-in kernels and an SM100 layout test
python benchmarks/bench.py --D 128 --N 8192   # ms per forward and per forward+backward, against flash-attention if installed
```

(`python -m pytest` puts the current directory on the path, which a JIT build needs; after `pip install .` plain
`pytest` works too.)

## Memory, long context, CUDA graphs

The standalone Hopper backward materializes its dS' tiles in e4m3 over `batch * nheads * seqlen^2` bytes per call (1 GiB at batch 1,
16 heads, seqlen 8192; 64 GiB at 64k). When that would exceed `DM_BWD_WS_LIMIT_GB`, the backward runs per KV-head group
or per query head (and takes the matched delta per group); the result is bitwise the single call's. The first call for a
new shape runs host-side self-checks and builds cached tables, so warm up every shape before capturing a CUDA graph
(capturing the forward after a warm-up call is tested). `torch.compile` around a model that calls `dm_attn_func` gives the
eager results (forward and backward, tested).

## Runtime knobs (environment)

| variable | default | meaning |
|---|---|---|
| `DM_SO` | (the built `_C`) | load this shared library instead |
| `DM_BWD_HEAD_GROUPS` | `auto` | split the backward per KV-head group (`kv`) or per query head (`head`) when the dS' workspace would exceed `DM_BWD_WS_LIMIT_GB`; `off` never splits |
| `DM_BWD_WS_LIMIT_GB` | 8 | the workspace limit above |
| `DM_BWD_STREAMS` | 1 | run the per-group backward calls on K CUDA streams (bitwise the sequential result; each stream holds its own workspace) |
| `DM_PRODUCER_SELFCHECK` | 1 | self-check the fused producers on the first use of every shape (a mismatch warns) |
| `DM_FUSED_TWIN` | 0 | write the transposed operand twins inside the quantizer pass (a two-store Triton kernel that some ptxas versions miscompile; self-checked) |
| `DM_TWIN_MODE` | 2 | with `DM_FUSED_TWIN=1`: how the fused kernel transposes (2 = transposed addressing; 1 = `tl.trans`, which some ptxas versions miscompile) |
| `DM_DEBUG` | unset | print the backward and delta launch configurations to stderr (the forward prints nothing) |

The Python-side knobs are read once, when `delta_matching` is imported, so set them before the import; `DM_SO` is read when the library is first loaded and `DM_DEBUG` at every launch.

## Layout

```
csrc/               the CUDA / C++ sources (torch library `delta_matching`: fwd_fp8, bwd_fp8, bwd_fp8_t, delta_fp8, twin_pi,
                    build flags); csrc/README.md maps the files and the development tags in their comments
delta_matching/     the package: attn (the API route), core (loader, block contract, matched delta, input contract, plain
                    route), split (long-context head groups), producers / quant / doq / twins (Triton quantizers), jit, _buildcfg;
                    sm100/ (the Blackwell CuTe DSL kernels); _fa4/ (FlashAttention-4's CuTe package, carried: see
                    _fa4/UPSTREAM.md); _mla_kernels/ (FlashAttention-4's sparse MLA kernels with tools/mla_patches applied);
                    _quack/ (the parts of quack-kernels 0.6.5 that _fa4 and sm100 use, carried: see _quack/UPSTREAM.md)
tests/              pytest; benchmarks/bench.py
third_party/        the pinned flash-attention `hopper/` headers and CUTLASS `include/` that the Hopper build compiles
                    against (unmodified copies, listed with their digests in MANIFEST.sha256)
tools/              vendor_hopper_headers.py: re-derives or checks third_party/ from an upstream checkout; vendor_fa4.py:
                    re-derives or checks delta_matching/_fa4, _mla_kernels (from the patches in mla_patches/) and _quack
```

## Numerics identity

The build flags in `delta_matching/_buildcfg.py` are the certified flag set of the kernel: **Delta-Matching-128 v3**
for head dim 128 and **Delta-Matching-256 v1** for head dim 256. They are part of the kernel's numerical identity,
not tuning knobs; `delta_matching.kernel_version()` stamps the package version, a hash of `csrc/`, the pinned
flash-attention commit, and the path and variant flag (`bf16_dp`) of the library actually loaded into training logs.

## License

Apache License 2.0 (see `LICENSE` and `NOTICE`). Parts of `csrc/` are adapted from FlashAttention-3 and keep its
copyright notice: those portions stay under flash-attention's BSD 3-Clause license, and the kernels build against
flash-attention and CUTLASS, both BSD 3-Clause (license texts in `THIRD_PARTY_NOTICES.md`). `delta_matching/_fa4` carries
FlashAttention-4's CuTe package under its BSD 3-Clause license, with its `LICENSE` and `AUTHORS`, and `delta_matching/_quack`
carries parts of quack under its Apache License 2.0, with its `LICENSE`.


## Citation
If you use this codebase, or otherwise found our work valuable, please cite:
```
@misc{tang2026deltamatching,
  title         = {{Delta-Matching}: Closing the Final Gap of Native 8-bit Training for {LLMs}},
  author        = {Haozhan Tang and Hao Kang and Han Cai and Song Han and Chenyan Xiong},
  year          = {2026},
  eprint        = {2609.37852},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2609.37852}
}
```
