"""Negotiation-outcome verifier (external meta-orchestrator, defensive scope)."""
from .command import (
    Objective, Outcome, RewardAndScrapeCommand, DATASETS, UTILITY_DIRECTIONS,
)
from .scoring import compute_utility, compute_reward
from .service import ObjectiveVerifier, CrossNodeError

__all__ = [
    "Objective", "Outcome", "RewardAndScrapeCommand", "DATASETS",
    "UTILITY_DIRECTIONS", "compute_utility", "compute_reward",
    "ObjectiveVerifier", "CrossNodeError",
]
