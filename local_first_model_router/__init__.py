"""Experimental local-first OpenAI-compatible inference router."""

from .classifier import RiskDecision, RoutingDecision
from .routing import RoutePlan, Router, fast_path

__all__ = ["RoutePlan", "RiskDecision", "Router", "RoutingDecision", "fast_path"]

__version__ = "0.1.0"
