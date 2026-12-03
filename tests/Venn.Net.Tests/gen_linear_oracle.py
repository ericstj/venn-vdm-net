"""Generate linear-head optimizer parity data with the upstream Venn implementation."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1])
from venn.heads.linear_choice import fit_multinomial, logits

rng = np.random.default_rng(23)
x = rng.normal(size=(36, 4))
x /= np.linalg.norm(x, axis=1, keepdims=True)
y = np.tile(np.arange(3), 12)
weights = rng.uniform(0.5, 1.5, len(y))
options = rng.normal(size=(3, 4))
options /= np.linalg.norm(options, axis=1, keepdims=True)
c = 0.7
w, b = fit_multinomial(x, y, 3, c, weights)
test = rng.normal(size=(5, 4))
test /= np.linalg.norm(test, axis=1, keepdims=True)
data = {"vectors": x.tolist(), "targets": y.tolist(), "weights": weights.tolist(),
        "options": options.tolist(), "c": c, "w": w.tolist(), "b": b.tolist(),
        "test": test.tolist(), "logits": logits(test, w, b).tolist()}
Path(__file__).with_name("linear_oracle.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
