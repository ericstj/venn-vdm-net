"""Generate and verify interoperable residual families using an upstream Venn checkout.

Usage: python gen_residual_family_oracle.py generate <checkout> <model-directory>
       python gen_residual_family_oracle.py verify <checkout> <model-directory> <registry-dir> <cases.json>

Fixtures omit the ``.universal.pt`` file: upstream registration copies the published universal head unchanged, which
the generator asserts, so tests write it from the model bundle.
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

mode, checkout, model_dir, *extra = sys.argv[1:]
sys.path.insert(0, checkout)
from venn.heads.family import FamilyQuestion
from venn.server import DecisionService


def service(registry, temporary):
    os.environ["VENN_HOME"] = str(temporary)
    return DecisionService(model_dir=model_dir, cache_path=temporary / "cache.sqlite",
                           registry_path=registry / "calibrations.json")


LABELS = ["account", "billing", "support"]


def rows_for(rng, count, fields):
    rows, targets = [], []
    for index in range(count):
        label = index % 3
        parts = []
        for field in range(fields or 1):
            row = np.zeros(768, dtype=np.float32)
            row[label] = 1
            row[3 + field] = 0.3
            row[:8] += rng.normal(0, 0.25, 8).astype(np.float32)
            row[8:] += rng.normal(0, 0.01, 760).astype(np.float32)
            parts.append(row / np.linalg.norm(row))
        rows.append(np.stack(parts) if fields else parts[0])
        targets.append(label)
    return rows, targets


def generate():
    target = Path(__file__).parent
    options = (np.eye(3, 768, dtype=np.float32) + np.eye(3, 768, 5, dtype=np.float32) * 0.2) * 1.5
    question = np.eye(1, 768, 4, dtype=np.float32)[0] * 0.8
    registered = [{"label": label, "vector": vector.tolist()} for label, vector in zip(LABELS, options)]
    oracle = {}
    for kind, count, fields, cv in (("lowrank", 45, 0, {"folds": 2, "max_epochs": 3}),
                                    ("fields", 45, 2, {"folds": 2, "max_epochs": 2}),
                                    ("mlp", 1002, 0, {"folds": 2, "max_epochs": 1})):
        rng = np.random.default_rng(42 + count + fields)
        rows, targets = rows_for(rng, count, fields)
        examples = [{"state": row.tolist(), "label": LABELS[t]} for row, t in zip(rows, targets)]
        with tempfile.TemporaryDirectory() as tmp:
            temporary = Path(tmp)
            judge = service(temporary, temporary)
            name = f"residual-{kind}"
            judge.register_family(name, examples, registered, question.tolist(), cv=cv)
            entry = judge.families[name]
            published = judge.head.state_dict()
            assert all(torch.equal(value, published[key]) for key, value in entry["universal"].state_dict().items())
            metadata_path = next((temporary / "families").glob("*.json"))
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            stem = f"residual_family_{kind}"
            shutil.copyfile(temporary / "families" / (metadata["weights"] + ".pt"), target / (stem + ".pt"))
            metadata["weights"] = stem
            (target / (stem + ".json")).write_text(json.dumps(metadata, separators=(",", ":")), encoding="utf-8")

            probe = rng.normal(0, 1, (fields, 768) if fields else 768).astype(np.float32)
            if fields:
                states = [rows[0], rows[16] * np.array([[2.0], [0.5]], dtype=np.float32), probe]
            else:
                states = [rows[0], rows[16] * 2.5, rows[31] * 0.25, probe]
            subsets = [LABELS, ["support", "account"], ["billing", "support", "account"], ["billing"]]
            cases = []
            for i, state in enumerate(states):
                for j, subset in enumerate(subsets):
                    selected = [registered[LABELS.index(label)] for label in subset]
                    threshold = 0.9 if (i + j) % 3 == 0 else None
                    spec = {"type": "Choice", "family": name, "instructions_vec": question.tolist(), "options": selected,
                            "threshold": threshold}
                    answer = judge.decide({"state": state.tolist(), "questions": {"choice": spec}})["answers"]["choice"]
                    vectors = np.array([vector["vector"] for vector in selected], dtype=np.float32)
                    logits = FamilyQuestion(entry, question, vectors).logits(torch.tensor(state)[None])[0].tolist()
                    cases.append({"state": state.tolist(), "labels": subset, "threshold": threshold, "logits": logits,
                                  "answer": answer})
            oracle[kind] = cases
    (target / "residual_family_oracle.json").write_text(json.dumps(oracle, separators=(",", ":")), encoding="utf-8")


def verify(registry, case_file):
    payload = json.loads(Path(case_file).read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        judge = service(Path(registry), Path(tmp))
        entry = judge.families[payload["name"]]
        assert entry["temperature"] == payload["temperature"]
        assert entry["k2_fallback"] == payload["k2_fallback"]
        options = {option["label"]: option for option in payload["options"]}
        for case in payload["cases"]:
            selected = [options[label] for label in case["labels"]]
            spec = {"type": "Choice", "family": payload["name"], "instructions_vec": payload["question"],
                    "options": selected, "threshold": case["threshold"]}
            actual = judge.decide({"state": case["state"], "questions": {"choice": spec}})["answers"]["choice"]
            expected = case["expected"]
            assert actual["answer"] == expected["Answer"], (actual, expected)
            assert actual["calibrated"] == expected["Calibrated"]
            assert abs(actual["confidence"] - expected["Confidence"]) < 2e-5, (actual, expected)
            for label, probability in expected["Probabilities"].items():
                assert abs(actual["probabilities"][label] - probability) < 2e-5, (label, actual, expected)
            vectors = np.array([option["vector"] for option in selected], dtype=np.float32)
            question = np.array(payload["question"], dtype=np.float32)
            logits = FamilyQuestion(entry, question, vectors).logits(torch.tensor(case["state"], dtype=torch.float32)[None])[0]
            assert np.allclose(logits.numpy(), case["logits"], atol=5e-5), (logits, case["logits"])
        print(f"Upstream Venn loaded the .NET family and matched {len(payload['cases'])} decisions.")


if mode == "generate":
    generate()
elif mode == "verify" and len(extra) == 2:
    verify(*extra)
else:
    raise SystemExit(__doc__)
