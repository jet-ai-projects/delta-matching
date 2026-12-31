"""FlashAttention-4's sparse-MLA kernel sources with delta_matching's patches applied, carried in-tree (derived by
tools/vendor_fa4.py; see delta_matching/_fa4/UPSTREAM.md).  They are not imported as submodules of this package:
delta_matching/_mla_fa4.py and _mla_grouped_kernels.py load each file, after checking its pinned digest, under the
module name its kernel symbols carry (_delta_matching_mla_*)."""
