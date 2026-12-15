"""Small helpers so the app runs on older and newer Streamlit releases alike."""

from __future__ import annotations

import inspect
from functools import lru_cache

import streamlit as st


def _version() -> tuple[int, int]:
    try:
        major, minor = st.__version__.split(".")[:2]
        return int(major), int(minor)
    except ValueError:
        return (0, 0)


@lru_cache(maxsize=None)
def _new_width_api(fn) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return _version() >= (1, 50) and "width" in params


def stretch(fn) -> dict:
    """Keyword arguments that make `fn` fill its container's width."""
    return {"width": "stretch"} if _new_width_api(fn) else {"use_container_width": True}
