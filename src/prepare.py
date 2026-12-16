"""Pack events by (catalog microcategory, region) for the streaming ranker."""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

EVENTS = ["view", "favorite", "first_text_message"]


def prepare(data: Path, cache: Path):
    cache.mkdir(exist_ok=True, parents=True)
    pa.set_cpu_count(3)
    cat = pq.ParquetFile(data / "catalog.parquet").read()
    cat = cat.filter(pc.is_valid(cat["region_id"])).to_pandas()
    cat.sort_values(["microcat_id", "region_id"], inplace=True, ignore_index=True)
    index = pd.Index(cat.item_id)
    group = cat.groupby(["microcat_id", "region_id"], sort=False).ngroup().to_numpy(np.int16)
    sizes = np.bincount(group)
    cat[["item_id", "location_id", "microcat_id", "region_id"]].to_numpy(np.int32).tofile(cache / "catalog.bin")
    print(f"Catalog: {len(cat):,} items, {len(sizes)} groups")
    del cat

    req = pq.read_table(data / "requests_extra.parquet").to_pandas()
    test = pq.read_table(data / "requests.parquet").to_pandas()
    anchor = index.get_indexer(req.anchor_item_id)
    is_public = req.request_id.isin(test.request_id).to_numpy()
    queries = np.column_stack([group[anchor], req.user_id, anchor, is_public])
    queries.astype(np.int32).tofile(cache / "queries.bin")
    del queries, req, test

    # Each block is independently sorted. The offsets let us read just one group.
    offsets = []
    kinds = pa.array(EVENTS, type=pa.large_string())
    history = pq.ParquetFile(data / "history.parquet")
    columns = ["user_id", "item_id", "event_time_offset_us", "event_type"]
    with (cache / "history.bin").open("wb") as out:
        for i, batch in enumerate(history.iter_batches(3_000_000, columns=columns)):
            user, item, time, event = batch.columns
            ids = index.get_indexer(item.to_numpy()).astype(np.int32)
            keep = np.flatnonzero(ids >= 0)
            groups = group[ids[keep]]
            offsets.append(np.bincount(groups, minlength=len(sizes)))
            order = keep[groups.argsort(kind="stable")]
            rows = np.empty((len(order), 3), dtype=np.int32)
            rows[:, 0] = user.to_numpy()[order]
            rows[:, 1] = ids[order]
            # Time is exact to the second. Low two bits encode the event.
            seconds = (time.to_numpy() // 1_000_000).astype(np.int32)
            rows[:, 2] = (seconds * 4 + pc.index_in(event, value_set=kinds).to_numpy())[order]
            rows.tofile(out)
            if i % 5 == 0:
                print(f"Block {i + 1}: {out.tell() // 12:,} events")
    np.savetxt(cache / "groups.txt", np.column_stack([sizes, np.array(offsets).T]), fmt="%d")


if __name__ == "__main__":
    prepare(Path("bootcamp_w1_2027-public_dataset"), Path("cache"))
