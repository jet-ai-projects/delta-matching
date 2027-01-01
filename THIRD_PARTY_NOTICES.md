# Third-party notices

## flash-attention (FlashAttention-3 and FlashAttention-4)

This repository is licensed under the Apache License 2.0 (`LICENSE`). Several files in `csrc/` are adapted from the
`hopper/` directory of flash-attention (https://github.com/Dao-AILab/flash-attention, commit
`0251105a2fb19d2957484b7f023cd8c115286ced`) and keep its copyright notice ("Copyright (c) 2024, Jay Shah, Ganesh
Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao."): the adapted portions stay under flash-attention's BSD
3-Clause terms below, and our changes to those files are under the Apache License 2.0. The kernels also compile against
flash-attention's headers, which are carried unmodified in `third_party/flash-attention/hopper`; flash-attention's
`LICENSE` and `AUTHORS` files are beside that directory, in `third_party/flash-attention`. The contributors are listed
in that AUTHORS file.

FlashAttention-4's CuTe DSL package (`flash_attn/cute` at commit `b2edfab9f8fa81205884cdc9c0b8859cd32934d3`) is
carried in `delta_matching/_fa4`: the 54 files that delta_matching's imports reach, copied with the module prefixes in
their import statements changed from `flash_attn.cute` to `delta_matching._fa4` and from `quack` to
`delta_matching._quack` (285 lines in 37 files: 247 and 38) and nothing else, except `testing.py`, which keeps only
`maybe_fake_tensor_mode` and `is_fake_mode`. Its `LICENSE` (the text below) and `AUTHORS` (Tri Dao, Jay
Shah, Ted Zadouri, Markus Hoehnerbach, Vijay Thakkar, Timmy Liu, Driss Guessous, Reuben Stern) are carried beside them,
and `delta_matching/_fa4/MANIFEST.json` lists every file with its SHA-256 upstream and in-tree. The files keep their own
copyright lines (among them “Copyright (c) 2026, Colfax International.” and NVIDIA CORPORATION & AFFILIATES). The sparse
MLA patches in `tools/mla_patches/` adapt two of these files (`flash_bwd_mla_sm100.py` and
`flash_bwd_mla_dq_dqv_sm100_h64.py`); the five patched sources derived from them, stored in
`delta_matching/_mla_kernels/`, use the same BSD 3-Clause terms.

```
BSD 3-Clause License

Copyright (c) 2022, the respective contributors, as shown by the AUTHORS file.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## quack

Eleven modules of quack (https://github.com/Dao-AILab/quack, the `quack-kernels` 0.6.5 wheel on PyPI) are carried in
`delta_matching/_quack`: `compile_utils`, `copy_utils`, `cute_dsl_utils`, `layout_utils`, `sm90_utils`, `rounding`,
`utils` and `dsl/cute_tensor`, `dsl/cute_tensor_indexing`, `dsl/mixed_constexpr_if`, `dsl/cute_dsl_ptxas`, copied with
the module prefix in their import statements changed from `quack` to `delta_matching._quack` and nothing else; the two
files that change (`copy_utils.py`, `sm90_utils.py`) carry a notice saying so on their first line, and the two
generated `__init__.py` files hold only quack's own package-init imports, rewritten the same way, under a two-line
header (`dsl/__init__.py` also keeps its copyright line). The files keep their copyright lines (Tri Dao, Wentao Guo,
Ted Zadouri, Vijay Thakkar, the QuACK team, as stated in the files that carry a notice). quack is licensed under the
Apache License, Version 2.0, the license of this repository (`LICENSE`); its own copy is `delta_matching/_quack/LICENSE`,
and `delta_matching/_fa4/MANIFEST.json` lists every file with its SHA-256 upstream and in-tree.

## CUTLASS

The kernels are written with CUTLASS / CuTe (https://github.com/NVIDIA/cutlass, commit
`7127592069c2fe01b041e174ba4345ef9b279671`); its `include/` directory is carried unmodified in
`third_party/flash-attention/csrc/cutlass/include`, with its `LICENSE.txt`. License:

```
Copyright (c) 2017 - 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: BSD-3-Clause

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
this list of conditions and the following disclaimer in the documentation
and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
contributors may be used to endorse or promote products derived from
this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

Certain files within this repository are subject to separate licensing terms:

- The files located in the `python/CuTeDSL` directory are licensed under the
  NVIDIA End User License Agreement (EULA). Please refer to
  https://docs.nvidia.com/cutlass/media/docs/pythonDSL/license.html
  for the full terms.
```
