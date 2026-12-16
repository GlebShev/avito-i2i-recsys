"""Score batches of complete requests and write both files in the original order."""
import csv
import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .ranking import CACHE, boundaries, layout, predict, top_indices


def batches(scope):
    dtype = layout()
    cmd = [CACHE / "engine", CACHE, "0", "100", scope]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        tail = b""
        while block := proc.stdout.read(100_000 * dtype.itemsize):
            rows = np.frombuffer(tail + block, dtype=dtype)
            cut = boundaries(rows)[-2]
            tail = rows[cut:].tobytes()
            if cut:
                yield rows[:cut]
        if proc.wait():
            raise RuntimeError("Feature generation failed")
        if tail:
            yield np.frombuffer(tail, dtype=dtype)


def prefetch(source):
    # Let the feature process start on the next batch during prediction.
    with ThreadPoolExecutor(max_workers=1) as reader:
        future = reader.submit(next, source, None)
        while (rows := future.result()) is not None:
            future = reader.submit(next, source, None)
            yield rows


def request_batches(source, size=1000):
    """Fixed batch boundaries keep floating-point ties stable for the submitted CSV."""
    pieces, count = [], 0
    for rows in source:
        ends = boundaries(rows)
        first = 0
        while first < len(ends) - 1:
            stop = min(first + size - count, len(ends) - 1)
            pieces.append(rows[ends[first]:ends[stop]])
            count += stop - first
            if count == size:
                yield np.concatenate(pieces)
                pieces, count = [], 0
            first = stop
    if pieces:
        yield np.concatenate(pieces)


def score(models, network, context, sources, predictions, weight, ctx_weight):
    for rows in sources:
        tree = sum(w * predict(m, rows) for m, w in models)
        scores = (1 - weight) * tree + weight * network.predict(rows)
        scores = (1 - ctx_weight) * scores + ctx_weight * context.predict(rows)
        for ix in top_indices(boundaries(rows), scores):
            key = int(rows["user"][ix[0]]), int(rows["anchor"][ix[0]])
            if key not in predictions:
                predictions[key] = " ".join(map(str, rows["item"][ix].tolist()))


def write_csv(data, predictions, extra=False, dest=Path(".")):
    suffix = "_extra" if extra else ""
    requests = pq.read_table(data / f"requests{suffix}.parquet").to_pandas()
    path = dest / f"answer{suffix}.csv"
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["request_id", "item_ids"])
        for q in requests.itertuples(index=False):
            writer.writerow([q.request_id, predictions.get((q.user_id, q.anchor_item_id), "")])
    print(path, path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest())


def check(data, path):
    """Verify the actual CSV against catalog, requests and all previous contacts."""
    name = path.name.replace("answer", "requests").replace(".csv", ".parquet")
    req = pq.read_table(data / name).to_pandas()
    cat = np.memmap(CACHE / "catalog.bin", dtype="<i4", mode="r").reshape(-1, 4)
    index = pd.Index(cat[:, 0])
    sizes = np.loadtxt(CACHE / "groups.txt", dtype=int, usecols=0)
    groups = np.repeat(np.arange(len(sizes), dtype=np.int16), sizes)
    history = np.memmap(CACHE / "history.bin", dtype="<i4", mode="r").reshape(-1, 3)
    contacts = set()
    for pos in range(0, len(history), 2_000_000):
        chunk = history[pos:pos+2_000_000]
        messages = chunk[chunk[:, 2] % 4 == 2]
        contacts.update((int(u) << 32) + int(i) for u, i in messages[:, :2])
    lengths = []
    with path.open(encoding="utf-8") as file:
        reader = csv.reader(file)
        assert next(reader) == ["request_id", "item_ids"]
        for start in range(0, len(req), 25_000):
            block = req.iloc[start:start+25_000]
            item_lists = []
            for rid in block.request_id:
                actual, values = next(reader)
                assert actual == rid
                ids = list(map(int, values.split()))
                assert len(set(ids)) == len(ids) <= 10
                item_lists.append(ids)
            n = np.array(list(map(len, item_lists)))
            a = index.get_indexer(block.anchor_item_id)
            values = np.fromiter((v for items in item_lists for v in items), dtype=np.int32)
            i = index.get_indexer(values)
            anchor = np.repeat(a, n)
            assert np.all(i >= 0) and np.all(i != anchor)
            assert np.array_equal(groups[i], groups[anchor])
            pairs = (np.repeat(block.user_id.to_numpy(np.int64), n) << 32) + i
            assert contacts.isdisjoint(pairs.tolist())
            for j in np.flatnonzero(n < 10):
                g = groups[a[j]]
                user = int(block.user_id.iloc[j])
                offset = sizes[:g].sum()
                allowed = sum((user << 32) + int(it) not in contacts and it != a[j]
                              for it in range(offset, offset + sizes[g]))
                assert n[j] == allowed
            lengths.extend(n.tolist())
        assert next(reader, None) is None
    if path.name == "answer.csv":
        assert path.stat().st_size <= 5_000_000
    print(f"{path}: {len(lengths):,} requests, {lengths.count(10):,} complete top-10 lists")
