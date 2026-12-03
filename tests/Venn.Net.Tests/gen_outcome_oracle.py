"""Generate nearest-outcome decision fixtures from the upstream FAISS adapter.

Usage: python gen_outcome_oracle.py <venn-checkout>
"""
import hashlib
import json
import sys
from pathlib import Path

import faiss
import numpy as np

sys.path.insert(0, sys.argv[1])
from venn.adapters import FaissOutcomeAdapter
from venn.outcomes import OutcomeService
from venn.profiles import VectorTag

tag = VectorTag("experimental:oracle", "a" * 40, "test-4", 4)
labels = ["account", "billing", "support"]
rng = np.random.default_rng(71)
partitions, cases = {}, []
for option_index, label in enumerate(labels):
    vectors = rng.normal(size=(18, 4)).astype(np.float32)
    index = faiss.IndexFlatL2(4)
    index.add(vectors)
    ids, outcomes, metadata, exact = [], [], [], {}
    for i, vector in enumerate(vectors):
        case_id = f"{label}-{i}"
        outcome = (option_index + 1) * 0.3 + i * 0.01
        attributes = {"region": "east" if i % 2 == 0 else "west"}
        ids.append(case_id)
        outcomes.append(outcome)
        metadata.append(attributes)
        exact[hashlib.sha256(vector.astype(np.float16).tobytes()).digest()] = i
        cases.append({"option": label, "id": case_id, "vector": vector.tolist(), "outcome": outcome, "metadata": attributes})
    partitions[label] = {"index": index, "ids": ids, "outcomes": outcomes, "metadata": metadata, "exact_positions": exact}

service = OutcomeService()
float_store = service.register_store(FaissOutcomeAdapter(partitions, tag=tag, query_dtype="float32"))
half_store = service.register_store(FaissOutcomeAdapter(partitions, tag=tag, query_dtype="float16"))
inputs = [
    {"state": [1.0, 0.2, -0.5, 0.3], "options": labels, "k": 5},
    {"state": [0.2, 0.1, 0.7, -0.3], "options": labels, "k": 7, "min_support": 2,
     "filters": {"region": "west"}, "goal": "minimize"},
    {"state": cases[5]["vector"], "options": labels, "k": 4, "exact_match": True},
    {"state": [-0.5, 0.2, 0.7, 0.1], "options": ["account", "missing"], "k": 3, "unsupported_value": 5.0},
]
results = []
for item in inputs:
    question = {key: value for key, value in item.items() if key != "state"}
    question.update(type="nearest_outcome", store=half_store if item.get("exact_match") else float_store)
    answer = service.decide_batch([{"vector": item["state"], "tag": tag.to_dict()}], {"q": question},
                                  rng=np.random.default_rng(0))["results"][0]["answers"]["q"]
    results.append({"input": item, "answer": answer})
Path(__file__).with_name("outcome_oracle.json").write_text(json.dumps({"cases": cases, "results": results},
    separators=(",", ":")), encoding="utf-8")
