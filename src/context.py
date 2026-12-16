"""Inference for listwise attention, including short candidate lists."""
import numpy as np

from .neural import quantize
from .ranking import boundaries, columns


class ContextRanker:
    def __init__(self, path, split="final"):
        with np.load(path) as data:
            assert list(data["names"]) == columns()
            self.mean = data[f"{split}_mean"]
            self.std = data[f"{split}_std"]
            self.nets = []
            for j in range(2):
                net = {}
                for name in ("encode.0", "encode.3", "attention", "base", "head.0", "head.3", "head.5"):
                    key = f"{split}_{j}_{name}"
                    net[name] = (data[key + ".weight"].T.copy(), data[key + ".bias"])
                self.nets.append(net)

    @staticmethod
    def forward(net, x, starts):
        def linear(x, layer):
            w, b = net[layer]
            return x @ w + b

        def relu(x):
            return np.maximum(x, 0, out=x)

        h = relu(linear(relu(linear(x, "encode.0")), "encode.3"))
        sizes = np.diff(np.r_[starts, len(x)])
        logits = linear(h, "attention")
        logits -= np.repeat(np.maximum.reduceat(logits, starts, axis=0), sizes, axis=0)
        weights = np.exp(logits)
        weights /= np.repeat(np.add.reduceat(weights, starts, axis=0), sizes, axis=0)
        values = (weights[:, :, None] * h.reshape(-1, 4, 16)).reshape(-1, 64)
        pooled = np.add.reduceat(values, starts, axis=0)
        context = np.repeat(pooled, sizes, axis=0)
        inputs = np.concatenate([h, context, h * context], axis=1)
        out = relu(linear(relu(linear(inputs, "head.0")), "head.3"))
        return (linear(h, "base") + linear(out, "head.5"))[:, 0]

    def predict_codes(self, codes, offsets):
        scores = []
        for j in range(0, len(offsets) - 1, 96):
            ends = offsets[j:j+97]
            x = np.clip((codes[ends[0]:ends[-1]] - self.mean) / self.std, -6, 6)
            score = [self.forward(net, x, ends[:-1] - ends[0]) for net in self.nets]
            scores.append(np.mean(score, axis=0))
        return np.concatenate(scores)

    def predict(self, rows):
        return self.predict_codes(quantize(rows["x"]), boundaries(rows))
