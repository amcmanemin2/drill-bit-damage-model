"""Drill bit damage model code.

Model lookup by module name: model_code.<name> defines Model and VARIANTS.
"""
from __future__ import annotations

import importlib
import os


def set_threads(default: int = 3) -> int:
    """Cap BLAS/torch threads so parallel jobs share the machine. Uses $DAMAGE_THREADS."""
    n = int(os.environ.get("DAMAGE_THREADS", default))
    try:
        import torch

        torch.set_num_threads(n)
    except ImportError:
        pass
    return n


def get_module(name: str):
    return importlib.import_module(f"model_code.{name}")


def variants(name: str) -> dict[str, dict]:
    return dict(get_module(name).VARIANTS)


def build(name: str, variant: str, **overrides):
    mod = get_module(name)
    cfg = {**mod.VARIANTS[variant], **overrides}
    m = mod.Model(**cfg)
    m.module_name = name
    return m
