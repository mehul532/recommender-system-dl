"""Recommendation record shared by the inference helpers and the app."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Recommendation:
    """A single ranked recommendation result."""

    movie_id: int
    score: float
