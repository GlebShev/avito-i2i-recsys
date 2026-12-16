"""Read contiguous candidate lists, fit a ranker and score whole requests."""
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

CACHE = Path("cache")
DISCOUNT = 1 / np.log2(np.arange(2, 12))
IDCG = np.r_[0, DISCOUNT.cumsum()]


def columns():
    return (CACHE / "features.txt").read_text().split()


def layout():
    return np.dtype([(name, "<i4") for name in ("user", "anchor", "item", "label", "total")] +
                    [("x", "<f4", (len(columns()),))])


def read_fold(day):
    return np.memmap(CACHE / f"{day}.bin", dtype=layout(), mode="r")


def boundaries(rows):
    changed = (rows["user"][1:] != rows["user"][:-1]) | (rows["anchor"][1:] != rows["anchor"][:-1])
    return np.r_[0, np.flatnonzero(changed) + 1, len(rows)]


def top_indices(bounds, scores, k=10):
    # Stable ties preserve the retrieval order.
    return (start + np.argsort(-scores[start:end], kind="stable")[:k]
            for start, end in zip(bounds[:-1], bounds[1:]))


def per_query(rows, scores, eligible=None):
    """Keep the original number of contacts even if retrieval missed some."""
    bounds = boundaries(rows)
    total = rows["total"][bounds[:-1]]
    y = rows["label"]
    if eligible is not None:
        y = y * eligible
    hits = np.add.reduceat(y, bounds[:-1])
    dcg = np.array([y[idx] @ DISCOUNT[:len(idx)] for idx in top_indices(bounds, scores)])
    return dcg / IDCG[np.minimum(total, 10)], hits / total


def evaluate(rows, scores, day=1, eligible=None):
    queries, positives, _ = map(int, (CACHE / f"{day}.txt").read_text().split())
    ndcg, recall = per_query(rows, scores, eligible)
    return dict(ndcg=ndcg.sum() / positives, recall=recall.sum() / positives,
                ndcg_all=ndcg.sum() / queries)


def by_history(rows, scores):
    sizes = rows["x"][boundaries(rows)[:-1], columns().index("unique")]
    ndcg, recall = per_query(rows, scores)
    initial, _ = per_query(rows, -rows["x"][:, columns().index("retrieval")])
    data = pd.DataFrame(dict(recall=recall, retrieval=initial, ndcg=ndcg))
    data["segment"] = pd.cut(sizes, [0, 1, 5, 20, 100, np.inf],
                             labels=["1", "2–5", "6–20", "21–100", "101+"])
    groups = data.groupby("segment", observed=True)
    return groups.size().to_frame("queries").join(groups.mean())


def training_data(days, objective, keep):
    rng = np.random.default_rng(42)
    labels, totals, groups = [], [], []
    # LightGBM accepts a contiguous matrix. Write it one fold at a time
    # instead of holding both structured records and a float copy in RAM.
    path = CACHE / "train.f32"
    with path.open("wb") as file:
        for day in days:
            rows = read_fold(day)
            if objective == "lambdarank":
                offsets = boundaries(rows)
                hits = np.add.reduceat(rows["label"], offsets[:-1])
                sizes = np.diff(offsets)
                groups.append(sizes[hits > 0])
                mask = np.repeat(hits > 0, sizes)
            else:
                mask = (rows["label"] > 0) | (rng.random(len(rows)) < keep)
            labels.append(rows["label"][mask])
            totals.append(rows["total"][mask])
            rows["x"][mask].tofile(file)
    x = np.memmap(path, dtype="<f4", mode="r").reshape(-1, len(columns()))
    weights = 1 / IDCG[np.minimum(np.concatenate(totals), 10)]
    return x, np.concatenate(labels), weights, np.concatenate(groups) if groups else None


def train(days, objective, rounds, keep):
    x, y, weights, groups = training_data(days, objective, keep)
    print(f"{objective}: {len(y):,} pairs, {y.sum():,} hits")
    params = dict(objective=objective, learning_rate=.055, num_leaves=19,
                  min_data_in_leaf=120, lambda_l2=2, max_bin=127, feature_fraction=.84,
                  num_threads=3, seed=42, deterministic=True, force_col_wise=True, verbosity=-1)
    if objective == "lambdarank":
        params.update(lambdarank_truncation_level=12, min_data_in_leaf=80)
    dataset = lgb.Dataset(x, label=y, weight=weights, group=groups, feature_name=columns())
    return lgb.train(params, dataset, num_boost_round=rounds)


def predict(model, rows, rounds=None):
    names = columns()
    x = rows["x"]
    if model.feature_name() != names:
        x = x[:, [names.index(f) for f in model.feature_name()]]
    return model.predict(x, raw_score=True, num_iteration=rounds, num_threads=3)
