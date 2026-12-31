# Reduced copy of flash_attn/cute/testing.py (FlashAttention-4, Dao-AILab/flash-attention b2edfab9f8fa81205884cdc9c0b8859cd32934d3): only
# maybe_fake_tensor_mode and is_fake_mode, byte-identical, with the imports they need, so that einops is not
# required.  Written by tools/vendor_fa4.py; see UPSTREAM.md.

from contextlib import nullcontext
from functools import wraps

from torch._guards import active_fake_mode
from torch._subclasses.fake_tensor import FakeTensorMode


def maybe_fake_tensor_mode(fake: bool = True):
    """
    One way to populate/pre-compile cache is to use torch fake tensor mode,
    which does not allocate actual GPU tensors but retains tensor shape/dtype
    metadata for cute.compile.
    """

    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            with FakeTensorMode() if fake else nullcontext():
                return fn(*args, **kwargs)

        return wrapper

    return decorator


def is_fake_mode() -> bool:
    return active_fake_mode() is not None
