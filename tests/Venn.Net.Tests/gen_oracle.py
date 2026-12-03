"""Generate parity data with the upstream Venn checkout and published head bundle.

Usage: python gen_oracle.py <venn-checkout> <model-directory>
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1])
from venn.server import DecisionService

rng = np.random.default_rng(42)
question = rng.normal(size=768).astype(np.float32)
options = rng.normal(size=(3, 768)).astype(np.float32)
states = rng.normal(size=(3, 768)).astype(np.float32)
labels = ["account", "billing", "support"]
with tempfile.TemporaryDirectory() as temporary:
    os.environ["VENN_HOME"] = temporary
    service = DecisionService(model_dir=sys.argv[2], cache_path=Path(temporary) / "cache.sqlite",
                              registry_path=Path(temporary) / "calibrations.json")
    results = []
    for count, state in zip([3, 1, 3], states):
        opt = [{"label": labels[i], "vector": options[i].tolist()} for i in range(count)]
        base = {"instructions_vec": question.tolist(), "options": opt}
        questions = {"choice": {**base, "type": "Choice"},
                     "score": {**base, "type": "Score", "scores": list(range(2, 2 + count))},
                     "noul": {**base, "type": "Noul", "threshold": .4}}
        answers = service.decide({"state": state.tolist(), "questions": questions})["answers"]
        prepared, _, _, _, _ = service.prepared_question("choice", base, "Choice")
        import torch
        normalized = torch.nn.functional.normalize(torch.tensor(state)[None], dim=-1)
        logits = prepared.logits(normalized)[0].tolist()
        results.append({"count": count, "state": state.tolist(), "logits": logits, "answers": answers})
    data = {"question": question.tolist(), "options": options.tolist(), "labels": labels, "results": results}
    Path(__file__).with_name("oracle.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
