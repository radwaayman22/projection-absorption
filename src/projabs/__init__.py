"""Projection absorption for Transformer self-attention.

Reference implementation of the experiments in "Analytical Reduction of
Redundancy in Transformer Architectures: A Mathematical Approach in Parameter
Optimization".
"""

from .attention import AbsorbedOperators, absorbed_attention, reference_attention
from .compact import CompactAttention, fit_side
from .extract import AttentionSite, AttnWeights, find_attention_sites
from .patch import AttentionPatch, InputRecorder, RopeNotAbsorbable, fit_compact

__version__ = "1.0.0"

__all__ = [
    "AbsorbedOperators", "absorbed_attention", "reference_attention", "CompactAttention", "fit_side",
    "AttentionSite", "AttnWeights", "find_attention_sites", "AttentionPatch", "InputRecorder",
    "RopeNotAbsorbable", "fit_compact", "__version__",
]
