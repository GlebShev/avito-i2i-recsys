"""Reproduce the two CSV files, or retrain on temporal splits."""
import argparse
import gc
import json
from pathlib import Path
import shutil
import subprocess

import os

# Use a single BLAS thread for the small dense layers.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import lightgbm as lgb
import numpy as np

from src.prepare import prepare
from src.neural import NeuralRanker
from src.context import ContextRanker
from src.ranking import CACHE, by_history, columns, evaluate, predict, read_fold, train
from src.submission import batches, check, prefetch, request_batches, score, write_csv

DATA = Path("bootcamp_w1_2027-public_dataset")
MODELS = Path("models")
# Positive values count complete days before the public cutoff.
DAYS = (2, 3, 4, 5, 6)
NEURAL_WEIGHT = .85
CONTEXT_WEIGHT = .30
CONFIG = [("binary", 180, .35), ("lambdarank", 175, 1.)]


def build(data):
    if not (CACHE / "groups.txt").exists():
        prepare(data, CACHE)
    subprocess.run(["c++", "-std=c++17", "-O3", "src/engine.cpp", "-o", CACHE / "engine"], check=True)


def make_folds(days):
    for day in days:
        path = CACHE / f"{day}.bin"
        if path.exists():
            continue
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as out:
            subprocess.run([CACHE / "engine", CACHE, str(day), "100", "train"], stdout=out, check=True)
        tmp.replace(path)


def fit(days, directory):
    directory.mkdir(exist_ok=True)
    models = []
    for objective, rounds, keep in CONFIG:
        model = train(days, objective, rounds, keep)
        model.save_model(directory / f"{objective}.txt")
        models.append((model, .5))
        gc.collect()
    shutil.copyfile(CACHE / "features.txt", directory / "features.txt")
    return models


def validate():
    make_folds((1, *DAYS))
    models = fit(DAYS, CACHE / "valid")
    rows = read_fold(1)
    f = dict(zip(columns(), rows["x"].T))
    results = {}
    for name, value, mask in [
        ("Popularity", f["hot"], f["region"] > 0),
        ("Personal", f["personal_score"], f["personal"] > 0),
        ("Co-visitation", f["cf"], f["graph"] > 0),
    ]:
        results[name] = evaluate(rows, np.where(mask, value, -np.inf), eligible=mask)
    results["Retrieval"] = evaluate(rows, -f["retrieval"])
    blended = np.zeros(len(rows))
    for (model, w), (name, _, _) in zip(models, CONFIG):
        pred = predict(model, rows)
        results[name] = evaluate(rows, pred)
        blended += w * pred
    results["Two trees"] = evaluate(rows, blended)
    net = NeuralRanker(MODELS / "nn_final.npz", split="valid")
    neural = net.predict(rows)
    results["MLP"] = evaluate(rows, neural)
    blended = (1 - NEURAL_WEIGHT) * blended + NEURAL_WEIGHT * neural
    results["MLP + trees"] = evaluate(rows, blended)
    context = ContextRanker(MODELS / "context.npz", split="valid")
    pred = np.concatenate([context.predict(batch) for batch in request_batches([rows], 500)])
    results["Attention"] = evaluate(rows, pred)
    blended = (1 - CONTEXT_WEIGHT) * blended + CONTEXT_WEIGHT * pred
    results["Ensemble"] = evaluate(rows, blended)
    by_history(rows, blended).to_csv(CACHE / "history.csv", float_format="%.6f")
    print(json.dumps(results, indent=2))
    (CACHE / "metrics.json").write_text(json.dumps(results, indent=2))
    return results


def generate(data, public_only=False):
    shutil.copyfile(MODELS / "features.txt", CACHE / "features.txt")
    models = [(lgb.Booster(model_file=MODELS / f"{name}.txt"), .5) for name, _, _ in CONFIG]
    net = NeuralRanker(MODELS / "nn_final.npz")
    context = ContextRanker(MODELS / "context.npz")
    predictions = {}
    public = request_batches(prefetch(batches("public")))
    score(models, net, context, public, predictions, NEURAL_WEIGHT, CONTEXT_WEIGHT)
    write_csv(data, predictions)
    if not public_only:
        # Keep each already ranked public request exactly as delivered.
        score(models, net, context, prefetch(batches("extra")), predictions, NEURAL_WEIGHT, CONTEXT_WEIGHT)
        write_csv(data, predictions, extra=True)
    del predictions
    check(data, Path("answer.csv"))
    if not public_only:
        check(data, Path("answer_extra.csv"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--validate", action="store_true", help="Evaluate on the last day")
    parser.add_argument("--train", action="store_true", help="Refit the two tree models")
    parser.add_argument("--public-only", action="store_true", help="Generate just answer.csv")
    args = parser.parse_args()
    build(args.data_dir)
    if args.validate:
        validate()
        if not args.train:
            return
    if args.train:
        make_folds((1, *DAYS))
        fit((1, *DAYS), MODELS)
    generate(args.data_dir, args.public_only)


if __name__ == "__main__":
    main()
