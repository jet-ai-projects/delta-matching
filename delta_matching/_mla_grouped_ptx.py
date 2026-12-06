"""Tensor-memory fences and scale setup for grouped SM100 sparse MLA."""

import cutlass
import cutlass.cute as cute
from cutlass import Int32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

from .sm100.cute_ptx_sm100 import tmem_st_x4
from .sm100.fp8_e8m0_scale_sm100 import pack_bytes4, pow2_exponent_byte


@dsl_user_op
def tc_fence_after(*, loc=None, ip=None):
    llvm.inline_asm(None, [], "tcgen05.fence::after_thread_sync;", "", has_side_effects=True,
                    is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def tc_fence_before(*, loc=None, ip=None):
    llvm.inline_asm(None, [], "tcgen05.fence::before_thread_sync;", "", has_side_effects=True,
                    is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@cute.jit
def stamp_dc_scales(base, warp, value_scale, score_scale, interleaved: cutlass.Constexpr[bool] = False):
    lane_address = base + Int32((warp * 32) << 16)
    unit = Int32(0x7F7F7F7F)
    value = pow2_exponent_byte(value_scale)
    score = pow2_exponent_byte(score_scale)
    if const_expr(interleaved):
        both = pack_bytes4(value, score, value, score)
    else:
        both = pack_bytes4(value, value, score, score)
    # The two A scale tiles use unit scales. B's four K32 lanes carry
    # the independent value and score contraction scales.
    tmem_st_x4(lane_address + 448, unit, unit, unit, unit)
    tmem_st_x4(lane_address + 452, unit, unit, unit, unit)
    tmem_st_x4(lane_address + 456, both, both, both, both)
    cute.arch.fence_view_async_tmem_store()
