"""Vendored Microsoft BEATs audio encoder architecture (MIT License).

Source: https://github.com/microsoft/unilm/tree/master/beats
Bundled inside `wadidaw.models.beats` so training, inference, and Docker deployments
never need runtime `git clone` or `sys.path` mutations.
"""

from .BEATs import BEATs, BEATsConfig

__all__ = ["BEATs", "BEATsConfig"]
