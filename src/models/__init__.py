"""Model interfaces for the recommender scaffold."""

from src.models.baselines import PopularityRecommender, UserItemBiasRecommender
from src.models.deep_recommender import DeepRecommender
from src.models.hybrid_recommender import HybridDeepRecommender
from src.models.recommender import Recommendation

__all__ = [
    "DeepRecommender",
    "HybridDeepRecommender",
    "PopularityRecommender",
    "Recommendation",
    "UserItemBiasRecommender",
]
