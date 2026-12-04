"""Deprecation warning helper that attributes warnings to the user's call site.

Python's default warning filter shows ``DeprecationWarning`` only when the
warning's attributed module is ``__main__`` (PEP 565). A hardcoded
``stacklevel=2`` inside internal helpers (such as ``_session.py`` called from
``runtime_core.py`` or ``sdk.py``) attributes the warning to an internal
``arcana.*`` module, causing Python to silently suppress it for end users.

``emit_deprecation_warning`` walks the call stack to the first frame outside
the ``arcana`` package so Constitution Chapter VI deprecation notices are
visibly surfaced in user scripts by default.
"""

from __future__ import annotations

import inspect
import warnings

_SKIP_MODULE_PREFIXES: tuple[str, ...] = (
    "arcana",
    "contextlib",
    "asyncio",
)


def _should_skip_module(mod: str) -> bool:
    return any(
        mod == prefix or mod.startswith(f"{prefix}.")
        for prefix in _SKIP_MODULE_PREFIXES
    )


def emit_deprecation_warning(message: str) -> None:
    """Emit a ``DeprecationWarning`` attributed to the first user caller frame."""
    stacklevel = 2
    frame = inspect.currentframe()
    try:
        if frame is not None:
            caller = frame.f_back
            # stacklevel=2 inside warnings.warn() points to frame.f_back.
            level = 2
            while caller is not None:
                mod = str(caller.f_globals.get("__name__", ""))
                if not _should_skip_module(mod):
                    stacklevel = level
                    break
                caller = caller.f_back
                level += 1
    finally:
        del frame

    warnings.warn(message, DeprecationWarning, stacklevel=stacklevel)
