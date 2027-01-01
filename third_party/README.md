# third_party

Headers that the Hopper (SM90) library `delta_matching._C` compiles against. They are unmodified copies of upstream
files, kept at the paths the former git submodule used, so `delta_matching/_buildcfg.py` passes the compiler the same
include directories as before:

| Path | Upstream | Commit | Licence |
|---|---|---|---|
| `flash-attention/hopper/*.h`, `*.hpp` (33 files) | https://github.com/Dao-AILab/flash-attention, `hopper/` | `0251105a2fb19d2957484b7f023cd8c115286ced` | BSD 3-Clause (`flash-attention/LICENSE`, `flash-attention/AUTHORS`) |
| `flash-attention/csrc/cutlass/include/**` (805 files) | https://github.com/NVIDIA/cutlass, `include/` | `7127592069c2fe01b041e174ba4345ef9b279671` | BSD 3-Clause (`flash-attention/csrc/cutlass/LICENSE.txt`) |

Only headers are carried: no flash-attention or CUTLASS source file is compiled from here, and nothing in this directory
is imported at run time. The build reaches 18 of the 33 flash-attention headers and about a quarter of the CUTLASS
headers; whole directories are kept so that no include can be missing.

`MANIFEST.sha256` lists the SHA-256 of every file under `flash-attention/`.

```bash
python tools/vendor_hopper_headers.py --check                         # the tree matches the manifest
python tools/vendor_hopper_headers.py --check --fa-src <checkout>     # and the manifest matches upstream bytes
python tools/vendor_hopper_headers.py --fa-src <checkout>             # re-derive the tree and the manifest
```

`<checkout>` is a flash-attention checkout at the commit above with its `csrc/cutlass` submodule initialised. Do not edit
the files here by hand; change the pin and re-derive instead. `DM_FA_SRC=<checkout>` makes a build use another tree.
