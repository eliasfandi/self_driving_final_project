"""Make hydra-core 1.2.0 (pinned by NAVSIM) import on Python 3.11.

Hydra 1.2 uses dataclass instances as field defaults. Python 3.11 rejects those
because they are unhashable, so make them hashable while the field is created.
"""
import dataclasses
import inspect

_orig_get_field = dataclasses._get_field
_accepts_kw_only = "default_kw_only" in inspect.signature(_orig_get_field).parameters


def _get_field(cls, a_name, a_type, default_kw_only=False):
    default = getattr(cls, a_name, dataclasses.MISSING)
    restore = None
    previous = None
    if (
        not isinstance(default, dataclasses.Field)
        and default is not dataclasses.MISSING
        and getattr(type(default), "__hash__", "missing") is None
    ):
        restore = type(default)
        previous = restore.__dict__.get("__hash__", dataclasses.MISSING)
        try:
            restore.__hash__ = object.__hash__
        except TypeError:
            restore = None
    try:
        if _accepts_kw_only:
            return _orig_get_field(cls, a_name, a_type, default_kw_only)
        return _orig_get_field(cls, a_name, a_type)
    finally:
        if restore is not None:
            if previous is dataclasses.MISSING:
                del restore.__hash__
            else:
                restore.__hash__ = previous


dataclasses._get_field = _get_field
