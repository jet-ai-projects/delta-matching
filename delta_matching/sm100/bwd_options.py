"""Thread-local D128 backward options with a live environment default."""

import threading
from contextlib import contextmanager

from .launch_cache_sm100 import env


_options = threading.local()


def d128_options() -> str:
    value = getattr(_options, "value", None)
    return env("DM_BWD_OPTS", "") if value is None else value


@contextmanager
def use_d128_options(value: str):
    previous = getattr(_options, "value", None)
    _options.value = value
    try:
        yield
    finally:
        _options.value = previous
