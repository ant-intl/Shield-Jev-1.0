"""Shield-Jev 1.0 pluggable end-to-end data, mixture, augmentation, and training pipeline."""


from __future__ import annotations
from .registry import STAGES, get_plugin, list_plugins, register_plugin

__all__ = [
    'STAGES',
    'get_plugin',
    'list_plugins',
    'register_plugin',
]
__version__ = '0.1.0'
