"""Generate and verify interoperable linear families using an upstream Venn checkout.

Usage: python gen_linear_family_oracle.py generate <checkout> <model-directory>
       python gen_linear_family_oracle.py verify <checkout> <model-directory> <registry-dir> <cases.json>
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
from venn.server import DecisionService
from venn.heads.linear_choice import fit_multinomial, logits


def service(registry, temporary):
    os.environ["VENN_HOME"] = str(temporary)
    return DecisionService(model_dir=model_dir, cache_path=temporary / "cache.sqlite",
                           registry_path=registry / "calibrations.json")


def generate():
    rng = np.random.default_rng(42)
    options = np.eye(3, 768, dtype=np.float32)
    labels = ["account", "billing", "support"]
    question = np.eye(1, 768, 3, dtype=np.float32)[0]
    rows, targets = [], []
    for label in range(3):
        for _ in range(15):
            row = np.zeros(768, dtype=np.float32)
            row[label] = 1
            row[:4] += rng.normal(0, 0.18, 4).astype(np.float32)
            row /= np.linalg.norm(row)
            rows.append(row)
            targets.append(label)
    registered = [{"label": label, "vector": vector.tolist()} for label, vector in zip(labels, options)]
    examples = [{"state": {"vector": row.tolist()}, "label": labels[target]} for row, target in zip(rows, targets)]
    with tempfile.TemporaryDirectory() as tmp:
        temporary = Path(tmp)
        judge = service(temporary, temporary)
        judge.register_family("portable-upstream", examples, registered, question.tolist(), form="linear", cv={"folds": 2})
        family_store = temporary / "families"
        metadata_path = next(family_store.glob("*.json"))
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        weights_path = family_store / (metadata["weights"] + ".npz")
        target = Path(__file__).parent
        shutil.copyfile(weights_path, target / "linear_family_upstream.npz")
        metadata["weights"] = "linear_family_upstream"
        (target / "linear_family_upstream.json").write_text(json.dumps(metadata, separators=(",", ":")), encoding="utf-8")
        with np.load(weights_path) as weights:
            np.savez_compressed(target / "linear_family_variant.npz",
                                W=np.asfortranarray(weights["W"].astype(">f4")), b=weights["b"].astype(">f8"))
        cases = []
        states = [rows[0], rows[16] * 2.5, rows[31] * 0.25]
        subsets = [labels, ["support", "account"], ["billing", "support", "account"]]
        for state, subset in zip(states, subsets):
            selected = [registered[labels.index(label)] for label in subset]
            spec = {"type": "Choice", "family": "portable-upstream", "instructions_vec": question.tolist(), "options": selected}
            answer = judge.decide({"state": state.tolist(), "questions": {"choice": spec}})["answers"]["choice"]
            full = {**spec, "options": registered}
            prepared, _, _, _, _ = judge.prepared_question("choice", full, "Choice")
            logits = prepared.logits(torch.tensor(state)[None])[0][:-1].tolist()
            cases.append({"state": state.tolist(), "labels": subset, "logits": logits, "answer": answer})
        (target / "linear_family_oracle.json").write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")


def verify(registry, case_file):
    payload = json.loads(Path(case_file).read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        judge = service(Path(registry), Path(tmp))
        if "fit_vectors" in payload:
            vectors = np.asarray(payload["fit_vectors"], dtype=np.float32)
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
            weights, bias = fit_multinomial(vectors, payload["fit_targets"], len(payload["options"]), payload["fit_c"])
            reference = logits(vectors, weights, bias)
            family = judge.families[payload["name"]]["head"]
            actual = logits(vectors, family.W.numpy(), family.b.numpy())
            np.testing.assert_allclose(actual, reference, rtol=2e-4, atol=2e-4)
        options = {option["label"]: option for option in payload["options"]}
        for case in payload["cases"]:
            spec = {"type": "Choice", "family": payload["name"], "instructions_vec": payload["question"],
                    "options": [options[label] for label in case["labels"]], "threshold": case["threshold"]}
            actual = judge.decide({"state": case["state"], "questions": {"choice": spec}})["answers"]["choice"]
            expected = case["expected"]
            assert actual["answer"] == expected["Answer"], (actual, expected)
            assert actual["calibrated"] == expected["Calibrated"]
            assert abs(actual["confidence"] - expected["Confidence"]) < 2e-5
            for label, probability in expected["Probabilities"].items():
                assert abs(actual["probabilities"][label] - probability) < 2e-5, (label, actual, expected)
        print(f"Upstream Venn loaded the .NET family and matched {len(payload['cases'])} decisions.")


if mode == "generate":
    generate()
elif mode == "verify" and len(extra) == 2:
    verify(*extra)
else:
    raise SystemExit(__doc__)
