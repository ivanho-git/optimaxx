"""Analyzer module for Optimax."""

from optimax.analyzer.analyzer import analyze, ModelAnalyzer
from optimax.analyzer.models import ModelProfile, LayerInfo, TensorProfile
from optimax.analyzer.recommendation import (
    generate_recommendations,
    Recommendation,
    RecommendationEngine,
    RiskLevel,
    Compatibility,
)

__all__ = [
    "analyze",
    "ModelAnalyzer",
    "ModelProfile",
    "LayerInfo",
    "TensorProfile",
    "generate_recommendations",
    "Recommendation",
    "RecommendationEngine",
    "RiskLevel",
    "Compatibility",
]
