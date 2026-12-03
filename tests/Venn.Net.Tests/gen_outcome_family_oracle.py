"""Generate and verify upstream outcome-family interchange fixtures.

Usage: python gen_outcome_family_oracle.py generate <venn-checkout>
       python gen_outcome_family_oracle.py verify <venn-checkout> <family.pt> <cases.json>
"""
import hashlib
import json
import sys
from pathlib import Path

import faiss
import numpy as np
import torch

sys.path.insert(0, sys.argv[2])
from venn.heads import outcome
from venn.adapters import FaissOutcomeAdapter
from venn.outcomes import OutcomeService
from venn.profiles import VectorTag


if sys.argv[1] == "generate":
    torch.set_num_threads(2)
    faiss.omp_set_num_threads(2)
    labels = ["account", "billing", "support"]
    tag = VectorTag("experimental:oracle", "a" * 40, "test-3", 3, ("query", "context"))
    random = np.random.default_rng(13)
    partitions = {}
    for label in labels:
        vectors = random.normal(size=(128, 3)).astype(np.float32)
        index = faiss.IndexFlatL2(3)
        index.add(vectors)
        partitions[label] = {"index": index, "ids": [f"{label}-{i}" for i in range(len(vectors))],
            "outcomes": random.normal(size=len(vectors)).tolist(),
            "exact_positions": {hashlib.sha256(row.astype(np.float16).tobytes()).digest(): i for i, row in enumerate(vectors)}}
    # A non-contiguous option matrix exercises PyTorch tensor strides.
    option_vectors = np.array([[9, 1, 9, 0, 9], [9, 0, 9, 1, 9], [9, 0.5, 9, -0.5, 9]], np.float32)[:, 1::2]
    service = OutcomeService(head_device="cpu")
    store = service.register_store(FaissOutcomeAdapter(partitions, tag=tag, query_dtype="float16"))
    service.register_family("oracle", from_store=store, options=labels, option_vectors=option_vectors, goal="minimize",
        exact_match=True, unsupported_value=-0.2, k=5, rank=2, seed=3, fit={"max_epochs": 2, "batch": 128})
    family = service.families["oracle"]
    head = family["head"]
    with torch.no_grad():
        left_storage = torch.zeros((2, 4))
        left_storage[:, 1:] = head.left.weight
        head.left.weight = torch.nn.Parameter(left_storage[:, 1:])
    family["memory_question"]["custom"] = "preserved"
    family["report"]["note"] = "upstream \u03a9"
    path = Path(__file__).with_name("outcome_family_upstream.pt")
    outcome.save_family(path, family)
    states = np.array([[1, 0, 0], [0.1, -0.5, 1], [0, 0, 0]], dtype=np.float32)
    scores = outcome.predict(head, states, option_vectors)
    cases = [{"state": row.tolist(), "scores": values.tolist(), "answer": family["options"][int(np.argmax(values))]}
             for row, values in zip(states, scores)]
    Path(__file__).with_name("outcome_family_oracle.json").write_text(json.dumps(cases, ensure_ascii=True,
        separators=(",", ":")), encoding="utf-8")
elif sys.argv[1] == "verify":
    family = outcome.load_family(sys.argv[3], device="cpu")
    payload = json.loads(Path(sys.argv[4]).read_text(encoding="utf-8"))
    assert family["options"] == payload["options"]
    assert family["tag"] == payload["tag"]
    assert family["objective"] == payload["objective"]
    assert family["goal"] == payload["goal"]
    assert family["memory_question"] == payload["memory_question"]
    assert family["report"]["records"]["total"] == payload["total"]
    states = np.asarray([row["state"] for row in payload["cases"]], dtype=np.float32)
    expected = np.asarray([row["scores"] for row in payload["cases"]], dtype=np.float64)
    actual = outcome.predict(family["head"], states, family["option_vectors"])
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)
    for row, values in zip(payload["cases"], actual):
        assert family["options"][int(np.argmax(values))] == row["answer"]
else:
    raise ValueError("Use generate or verify")
