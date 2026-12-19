# Copyright (C) 2026 Apple Inc. All Rights Reserved.
# Adapted from demos/compare/compare_demo/slots.py. See LICENSE.

def default_compile_enabled(platform: str) -> bool:
    """Preserve the upstream default except on native Windows."""
    return platform != "win32"


def select_sampler(model, name: str, compile_model: bool):
    """Select a CUDA sampler without invoking Dynamo when eager mode is requested."""
    if compile_model:
        return getattr(model, name)
    module = getattr(model, "_orig_mod", model)
    raw = getattr(getattr(type(module), name), "_torchdynamo_orig_callable", None)
    if raw is None:
        return getattr(module, name)
    return raw.__get__(module, type(module))
