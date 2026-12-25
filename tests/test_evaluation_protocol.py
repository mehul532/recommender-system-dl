"""Tests for the evaluation protocol the README describes."""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

import pandas as pd
import pytest
import torch

from src.data import DatasetConfig
from src.data.dataset import _split_ratings_by_user
from src.models import DeepRecommender, HybridDeepRecommender, PopularityRecommender
from src.training import (
    DeepTrainingConfig,
    HybridTrainingConfig,
    TrainingConfig,
    run_baseline_experiments,
    run_deep_experiments,
    run_hybrid_experiments,
)
from src.training.comparison import _select_best_model
from src.training.evaluation import evaluate_precision_at_k, evaluate_rmse


def test_split_holds_out_the_latest_ratings_of_each_user() -> None:
    """Validation follows training in time and test follows validation."""

    movie_ids = list(range(20, 0, -1))
    ratings = pd.DataFrame(
        {
            "user_id": [1] * 20 + [2] * 20,
            "movie_id": movie_ids + movie_ids,
            "timestamp": list(range(100, 120)) + list(range(500, 520)),
        }
    ).sample(frac=1, random_state=0)

    train, val, test = _split_ratings_by_user(ratings)

    for user_id, first_timestamp in ((1, 100), (2, 500)):
        times = [
            sorted(split.loc[split["user_id"] == user_id, "timestamp"] - first_timestamp)
            for split in (train, val, test)
        ]
        assert times == [list(range(16)), [16, 17], [18, 19]]


def test_precision_at_k_matches_a_hand_count() -> None:
    """Rated movies are not recommended and only ratings of 4 or more count as hits."""

    train = pd.DataFrame(
        {
            "user_idx": [0, 1, 2, 1, 2, 2],
            "movie_idx": [0, 0, 0, 1, 1, 2],
            "rating": [4.0] * 6,
        }
    )
    movies = pd.DataFrame({"movie_id": [1, 2, 3, 4], "movie_idx": [0, 1, 2, 3]})
    held_out = pd.DataFrame(
        {"user_idx": [0, 0, 1], "movie_idx": [1, 2, 2], "rating": [5.0, 3.0, 4.0]}
    )

    metrics = evaluate_precision_at_k(
        PopularityRecommender().fit(train, movies), held_out, seen_ratings=train, top_k=2
    )

    # User 0 is shown movies 1 and 2 and liked movie 1; user 1 is shown 2 and 3 and liked 2.
    assert metrics == {
        "precision": 0.5,
        "evaluated_users": 2,
        "users_with_relevant_items": 2,
    }


def test_rmse_matches_a_hand_value() -> None:
    """One error of 1 and one of 0 give the square root of one half."""

    @dataclass
    class ConstantModel:
        def predict(self, ratings: pd.DataFrame) -> pd.Series:
            return pd.Series(4.0, index=ratings.index)

    ratings = pd.DataFrame({"rating": [5.0, 4.0]})

    assert evaluate_rmse(ConstantModel(), ratings) == {"rmse": sqrt(0.5), "count": 2}


def test_baseline_never_learns_from_held_out_ratings(tmp_path) -> None:
    """Changing only test ratings moves the test RMSE and nothing on validation."""

    reports = {}
    for name, last_rating in (("low", 1), ("high", 5)):
        config = TrainingConfig(
            dataset=_write_movielens_files(tmp_path / name, last_rating=last_rating),
            reports_dir=tmp_path / name / "reports",
        )
        reports[name] = run_baseline_experiments(config)["baselines"]["user_item_bias"]

    assert reports["low"]["validation"] == reports["high"]["validation"]
    assert reports["low"]["test"] != reports["high"]["test"]


@pytest.mark.parametrize(
    ("config_class", "run_experiments"),
    [
        (DeepTrainingConfig, run_deep_experiments),
        (HybridTrainingConfig, run_hybrid_experiments),
    ],
    ids=["deep", "hybrid"],
)
def test_network_runs_repeat_and_never_learn_from_test_ratings(
    tmp_path, config_class, run_experiments
) -> None:
    """The same seed gives the same report; other test ratings change the test RMSE only."""

    def run(name: str, last_rating: int, seed: int) -> dict[str, object]:
        root = tmp_path / name
        dataset = _write_movielens_files(root, last_rating=last_rating)
        run_baseline_experiments(TrainingConfig(dataset=dataset, reports_dir=root))
        return run_experiments(
            config_class(dataset=dataset, reports_dir=root, models_dir=root, epochs=2, seed=seed)
        )

    first = run("first", last_rating=1, seed=7)
    repeat = run("repeat", last_rating=1, seed=7)
    other_test = run("other_test", last_rating=5, seed=7)
    other_seed = run("other_seed", last_rating=1, seed=8)

    assert first["config"]["seed"] == 7
    assert (repeat["validation"], repeat["test"]) == (first["validation"], first["test"])
    assert other_test["validation"] == first["validation"]
    assert other_test["test"] != first["test"]
    assert other_seed["validation"] != first["validation"]


@pytest.mark.parametrize("model_family", ["deep", "hybrid"])
def test_networks_keep_the_weights_of_the_best_validation_epoch(model_family) -> None:
    """Training pulls predictions past the validation ratings, so the last epoch is not the best."""

    torch.manual_seed(0)
    pairs = {"user_idx": [0, 0, 1, 1], "movie_idx": [0, 1, 0, 1]}
    train = pd.DataFrame({**pairs, "rating": [5.0, 5.0, 5.0, 5.0]})
    val = pd.DataFrame({**pairs, "rating": [3.0, 3.0, 3.0, 3.0]})
    model = _build_model(
        model_family, epochs=200, learning_rate=0.05, early_stopping_patience=20
    ).fit(train, val)

    assert model.stopped_early
    assert model.training_history[-1]["validation_rmse"] > model.best_validation_rmse
    assert evaluate_rmse(model, val)["rmse"] == pytest.approx(model.best_validation_rmse)


def test_hybrid_predictions_depend_on_the_genres() -> None:
    """The hybrid network must use the genre features it is given."""

    torch.manual_seed(0)
    network = _build_model("hybrid").model.eval()
    users, movies = torch.tensor([0, 1]), torch.tensor([0, 1])

    without_genres = network(users, movies, torch.zeros(2, 2))
    with_genres = network(users, movies, torch.ones(2, 2))

    assert not torch.allclose(without_genres, with_genres)


def test_best_model_is_the_one_with_the_lowest_rmse() -> None:
    """The comparison report names the smallest error as the best."""

    scores = {"baseline": {"test_rmse": 0.93}, "deep_model": {"test_rmse": 0.94}}

    assert _select_best_model(scores, split_name="test_rmse") == "baseline"


def _build_model(model_family: str, **overrides):
    """Build a tiny two-user, two-movie network."""

    config = {"num_users": 2, "num_movies": 2, "embedding_dim": 4, "hidden_dim": 8, **overrides}
    if model_family == "deep":
        return DeepRecommender(**config)
    genres = pd.DataFrame(
        {"movie_id": [1, 2], "movie_idx": [0, 1], "genre_action": [1, 0], "genre_drama": [0, 1]}
    )
    return HybridDeepRecommender(movie_genre_features=genres, **config)


def _write_movielens_files(root, last_rating: int) -> DatasetConfig:
    """Write two users with ten ratings each; the latest one is the whole test set."""

    raw_dir = root / "raw"
    raw_dir.mkdir(parents=True)
    (raw_dir / "users.dat").write_text("1::F::25::10::48067\n2::M::35::16::12345")
    (raw_dir / "movies.dat").write_text(
        "\n".join(f"{movie_id}::Movie {movie_id} (1995)::Comedy" for movie_id in range(1, 11))
    )
    (raw_dir / "ratings.dat").write_text(
        "\n".join(
            f"{user_id}::{movie_id}::{last_rating if movie_id == 10 else 2 + movie_id % 3}"
            f"::{1_000_000_000 + movie_id}"
            for user_id in (1, 2)
            for movie_id in range(1, 11)
        )
    )
    return DatasetConfig(raw_dir=raw_dir, processed_dir=root / "processed")
