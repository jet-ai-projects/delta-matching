"""Apply a power-of-two replay gain at the native SM100 MLA dQ cast."""

import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Uint16
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op


# Restore the normalized FP32 significand first, then round it once at the
# BF16 boundary. An intermediate FP32 scale product can underflow, overflow,
# or round the result a second time in the BF16 subnormal range.
_SCALE_TO_BF16_RNE = """{
    .reg .pred is_sub, is_zero, is_special, is_normal;
    .reg .b32 bits, sign, frac, be, shift, m, sub_e, e, drop, half, parity, addend, rounded, magnitude, normal_bit;
    mov.b32 bits, $1;
    shr.u32 sign, bits, 16;
    and.b32 sign, sign, 0x8000;
    bfe.u32 be, bits, 23, 8;
    and.b32 frac, bits, 0x7fffff;
    setp.eq.u32 is_sub, be, 0;
    and.b32 bits, bits, 0x7fffffff;
    setp.eq.u32 is_zero, bits, 0;
    setp.eq.u32 is_special, be, 255;
    clz.b32 shift, frac;
    sub.u32 shift, shift, 8;
    shl.b32 m, frac, shift;
    or.b32 normal_bit, frac, 0x800000;
    selp.b32 m, m, normal_bit, is_sub;
    sub.s32 sub_e, 1, shift;
    selp.s32 e, sub_e, be, is_sub;
    add.s32 e, e, $2;
    setp.gt.s32 is_normal, e, 0;
    sub.s32 drop, 1, e;
    max.s32 drop, drop, 0;
    min.s32 drop, drop, 9;
    add.u32 drop, drop, 16;
    sub.u32 shift, drop, 1;
    shl.b32 half, 1, shift;
    shr.u32 parity, m, drop;
    and.b32 parity, parity, 1;
    sub.u32 addend, half, 1;
    add.u32 addend, addend, parity;
    add.u32 rounded, m, addend;
    shr.u32 rounded, rounded, drop;
    max.s32 e, e, 0;
    shl.b32 magnitude, e, 7;
    add.u32 magnitude, magnitude, rounded;
    @is_normal sub.u32 magnitude, magnitude, 128;
    min.u32 magnitude, magnitude, 0x7f80;
    @is_zero mov.b32 magnitude, 0;
    or.b32 magnitude, magnitude, sign;
    cvt.u16.u32 $0, magnitude;
    @is_special cvt.rn.bf16.f32 $0, $1;
    }"""


@dsl_user_op
def _round_scaled_bf16(value, exponent, *, loc=None, ip=None):
    """Round an FP32 accumulator times 2**exponent directly to BF16."""
    args = [Float32(value).ir_value(loc=loc, ip=ip), Int32(exponent).ir_value(loc=loc, ip=ip)]
    bits = llvm.inline_asm(T.i16(), args, _SCALE_TO_BF16_RNE, "=h,f,r", has_side_effects=False, is_align_stack=False,
                           asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return Uint16(bits).bitcast(BFloat16)


@cute.jit
def _power_of_two_scale(value):
    """Return the unbiased exponent and whether the scale is a positive normal power of two."""
    bits = value.bitcast(Int32)
    field = (bits >> 23) & 255
    valid = bits >= 0 and (bits & 0x7fffff) == 0 and field > 0 and field < 255
    return field - 127, valid
