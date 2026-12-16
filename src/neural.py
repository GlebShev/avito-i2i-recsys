"""Export listwise samples and run the Colab models with NumPy."""
import numpy as np

from .ranking import CACHE, boundaries, columns, read_fold


def quantize(x):
    return np.rint(np.sign(x) * np.log1p(np.abs(x)) * 8).clip(-127, 127).astype(np.int8)


def pack(days=(1, 2, 3, 4, 5, 6), path=CACHE / "t4_full.npz"):
    data = {"names": columns()}
    for day in days:
        r = read_fold(day)
        offsets = boundaries(r)
        # Only queries with a hit have a non-constant listwise loss.
        hits = np.add.reduceat(r["label"], offsets[:-1])
        q = np.flatnonzero(hits)
        x = np.zeros((len(q), 100, len(columns())), np.int8)
        y = np.full((len(q), 100), -1, np.int8)
        for k, j in enumerate(q):
            rows = r[offsets[j]:offsets[j+1]]
            x[k, :len(rows)] = quantize(rows["x"])
            y[k, :len(rows)] = rows["label"]
        data[f"x{day}"] = x
        data[f"y{day}"] = y
        data[f"n{day}"] = r["total"][offsets[q]]
        data[f"count{day}"] = int((CACHE / f"{day}.txt").read_text().split()[1])
        print(day, x.shape)
    np.savez_compressed(path, **data)
    print(path, path.stat().st_size)


class NeuralRanker:
    """The same three linear layers as in colab_final.ipynb, with dropout off."""

    def __init__(self, path, split="final"):
        with np.load(path) as data:
            assert list(data["names"]) == columns()
            self.mean = data[f"{split}_mean"]
            self.std = data[f"{split}_std"]
            self.models = []
            for j in range(3):
                layers = []
                for layer in (0, 3, 6):
                    key = f"{split}_{j}_{layer}"
                    layers.append((data[key + ".weight"].T.copy(), data[key + ".bias"]))
                self.models.append(layers)

    def forward(self, x):
        x = np.clip((quantize(x) - self.mean) / self.std, -6, 6)
        total = np.zeros(len(x), dtype=np.float64)
        for layers in self.models:
            h = x
            for w, b in layers[:-1]:
                h = h @ w + b
                np.maximum(h, 0, out=h)
            w, b = layers[-1]
            total += (h @ w + b)[:, 0]
        return total / len(self.models)

    def predict(self, rows):
        return np.concatenate([self.forward(rows["x"][i:i+8192])
                               for i in range(0, len(rows), 8192)])


if __name__ == "__main__":
    pack()
