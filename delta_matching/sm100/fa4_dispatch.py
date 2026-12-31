"""Bind the pinned FA4 host dispatch code to a private native launcher."""

from types import FunctionType

import delta_matching._fa4.interface as fi


def _bind(function, namespace):
    bound = FunctionType(function.__code__, namespace, function.__name__,
                         function.__defaults__, function.__closure__)
    bound.__kwdefaults__ = function.__kwdefaults__
    bound.__annotations__ = function.__annotations__
    return bound


def _bind_cached(original, entry, namespace, compile_cache):
    launcher = _bind(original, namespace)
    namespace[entry] = launcher
    launcher.compile_cache = compile_cache
    return launcher


def bind_fa4_forward(compile_cache, **overrides):
    """Use our kernel configuration and cache without changing FA4's globals."""
    original = fi._flash_attn_fwd
    namespace = dict(original.__globals__, **overrides)
    # The selector helper resolves its globals itself. The main entry also
    # looks up its own name to access the function's compile cache.
    namespace["_get_fwd_config"] = _bind(namespace["_get_fwd_config"], namespace)
    return _bind_cached(original, "_flash_attn_fwd", namespace, compile_cache)


def bind_fa4_postprocess(compile_cache):
    """Record the native caller's postprocess launches through a private cache wrapper."""
    original = fi._bwd_postprocess_convert
    return _bind_cached(original, "_bwd_postprocess_convert", dict(original.__globals__), compile_cache)
