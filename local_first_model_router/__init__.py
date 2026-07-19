"""Experimental local-first OpenAI-compatible inference router."""

from .classifier import RiskDecision, RoutingDecision
from .embedding import EmbeddingClassifier, EmbeddingDecision
from .routing import RoutePlan, Router, fast_path

__all__ = [
    "EmbeddingClassifier", "EmbeddingDecision", "RoutePlan", "RiskDecision", "Router",
    "RoutingDecision", "fast_path",
]

__version__ = "0.1.0"
