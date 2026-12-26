# Hybrid Deep-Learning Recommender (MovieLens 1M)

[![tests](https://github.com/mehul532/recommender-system-dl/actions/workflows/tests.yml/badge.svg)](https://github.com/mehul532/recommender-system-dl/actions/workflows/tests.yml)

A complete recommender system on MovieLens 1M (1,000,209 ratings, 6,040 users, 3,883 movies): bias baselines, a PyTorch deep embedding model, and a hybrid model, compared under one offline evaluation protocol with a Streamlit demo app.

## Results

Each user's ratings are split in time order: the most recent 10% form the test set, the 10% before that the validation set, and the rest the training set (train 805,443 / validation 97,383 / test 97,383). No held-out rating is earlier than anything the models trained on for that user (ratings given in the same second are ordered by movie ID); the split is per user, not a single global cutoff, so other users' training ratings can be later in calendar time.

| Model | Validation RMSE | Test RMSE |
| --- | ---: | ---: |
| Bias baseline | 0.9130 | 0.9306 |
| Deep model | 0.9179 | 0.9367 |
| Hybrid model | 0.9149 | 0.9323 |

In this one run the bias baseline has the lowest RMSE on both validation and test, and the hybrid model beats the deep model. It does not show that the networks cannot beat the baseline: both had their best epoch at the 10-epoch cap without stopping early (`best_epoch: 10`, `stopped_early: false` in their reports), so they were still improving when training ended. The repository records no tuning for any model, the runs were not seeded, and the baseline leads the hybrid model by only 0.0017.

Ranking was measured for the popularity baseline only: a test Precision@10 of 0.040, counting ratings of 4 or higher as relevant. Full metrics are tracked in `reports/`: `baseline_metrics.json`, `deep_model_metrics.json`, `hybrid_model_metrics.json`, `model_comparison.json`.

## Architecture

- `src/data/` — MovieLens 1M parsing, dataset config, and train/validation/test splits (`dataset.py`)
- `src/models/` — popularity and user-item bias baselines (`baselines.py`), deep embedding model (`deep_recommender.py`), hybrid model (`hybrid_recommender.py`), recommendation record (`recommender.py`)
- `src/training/` — training entry points (`train.py`, `deep_train.py`, `hybrid_train.py`), RMSE / precision@k evaluation (`evaluation.py`), model comparison (`comparison.py`)
- `src/inference/` — prediction and per-user recommendation helpers (`predict.py`)
- `src/app/` — Streamlit demo app (`streamlit_app.py`)

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest
```

Training needs [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/), which is not in the repository:

```bash
curl -LO https://files.grouplens.org/datasets/movielens/ml-1m.zip
unzip ml-1m.zip -d data/raw           # data/raw/ml-1m/ratings.dat, movies.dat, users.dat
```

Train each model and write its report artifact to `reports/`:

```bash
python -m src.training.train          # popularity + bias baselines
python -m src.training.deep_train     # deep embedding model
python -m src.training.hybrid_train   # hybrid model
```

The networks stop early on validation RMSE; `--epochs 50` gives them room to do so, and `--seed` sets the random seed.

Launch the Streamlit demo:

```bash
streamlit run src/app/streamlit_app.py
```

## Project layout

```text
.
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── notebooks/
├── reports/
├── src/
│   ├── app/
│   ├── data/
│   ├── inference/
│   ├── models/
│   └── training/
└── tests/
```

## License

MIT. See [LICENSE](LICENSE).
