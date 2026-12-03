"""Generate and verify interoperable regression families using an upstream Venn checkout.

Usage: python gen_regression_family_oracle.py generate <checkout> <model-directory>
       python gen_regression_family_oracle.py verify <checkout> <model-directory> <registry-dir> <cases.json>

States are drawn from ``numpy.random.default_rng(seed).random`` so tests regenerate them bit-for-bit; the oracle stores
targets, texts, splits, upstream's reports and answers. Text-only families bypass the reader: the service's ``embed``
returns the given vectors.
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

mode, checkout, model_dir, *extra = sys.argv[1:]
sys.path.insert(0, checkout)
from venn.server import DecisionService


def service(registry, temporary):
    os.environ["VENN_HOME"] = str(temporary)
    return DecisionService(model_dir=model_dir, cache_path=temporary / "cache.sqlite",
                           registry_path=registry / "calibrations.json")


def states(seed, count):
    rng = np.random.default_rng(seed)
    values = rng.random((count, 768)) - 0.5
    values[:, :4] *= 8
    probe = rng.random(768) - 0.5
    return values.astype(np.float32), probe.astype(np.float32)


CASES = [
    # name, seed, rows, register_family keywords
    ("ridge", 11, 60, {"seed": 3}),
    ("ridge-primal", 12, 2000, {"split": {"train": list(range(900)), "selection": list(range(900, 1000)),
                                          "report": list(range(1000, 2000))}}),
    ("ridge-cv", 13, 30, {"seed": 5, "split": {"train": list(range(24)), "selection": list(range(24, 30))},
                          "alphas": [0.5, 5.0], "cv": {"folds": 3, "repeats": 2}}),
    ("kernel", 14, 50, {"form": "kernel_ridge", "seed": 1}),
    ("inputs", 15, 40, {"inputs": ["log_words", "log_chars"], "prompt": "SentenceSimilarity", "seed": 2}),
    ("kernel-inputs", 16, 40, {"form": "kernel_ridge", "inputs": ["log_chars"], "alphas": [0.1, 1.0],
                               "cv": {"folds": 4, "repeats": 2}}),
]


def generate():
    target = Path(__file__).parent
    oracle = {}
    for name, seed, count, options in CASES:
        values, probe = states(seed, count)
        weights = np.zeros(768)
        weights[:4] = [1.0, -0.5, 0.25, 2.0]
        noise = np.random.default_rng(seed + 1000).random(count) - 0.5
        texts = None
        y = values.astype(np.float64) @ weights + 0.3 * noise
        if options.get("inputs"):
            texts = [" ".join(["word"] * (1 + i % 7)) + "!" * (i % 3) for i in range(count)]
            y = y + 0.4 * np.array([len(t.split()) for t in texts])
        y = [float(v) for v in y]
        examples = [{"state": text if texts else row.tolist(), "target": value}
                    for row, text, value in zip(values, texts or [None] * count, y)]
        with tempfile.TemporaryDirectory() as tmp:
            temporary = Path(tmp)
            judge = service(temporary, temporary)
            judge.embed = lambda batch, prompt="Classification": values
            report = judge.register_family(f"regression-{name}", examples, objective="regress", target="target", **options)
            entry = judge.families[f"regression-{name}"]
            metadata_path = next((temporary / "families").glob("*.json"))
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            stem = f"regression_family_{name}"
            shutil.copyfile(temporary / "families" / (metadata["weights"] + ".npz"), target / (stem + ".npz"))
            metadata["weights"] = stem
            (target / (stem + ".json")).write_text(json.dumps(metadata, indent=2), encoding="utf-8")

            probes = np.stack([values[0], values[5] * 2.5, probe])
            probe_texts = [texts[0], texts[5], "a brand new probe text"] if texts else None
            judge.embed = lambda batch, prompt="Classification": probes
            answers = judge.regression_answers(entry, probes, probe_texts)
            oracle[name] = {"seed": seed, "rows": count, "options": options, "targets": y, "texts": texts,
                            "probe_texts": probe_texts, "report": report, "answers": answers}
    (target / "regression_family_oracle.json").write_text(json.dumps(oracle, indent=1), encoding="utf-8")


def verify(registry, case_file):
    payload = json.loads(Path(case_file).read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        judge = service(Path(registry), Path(tmp))
        for family in payload:
            entry = judge.families[family["name"]]
            vectors = np.array(family["states"], dtype=np.float32)
            judge.embed = lambda batch, prompt="Classification": vectors
            answers = judge.regression_answers(entry, vectors, family.get("texts"))
            for actual, expected in zip(answers, family["expected"], strict=True):
                assert abs(actual["score"] - expected["Score"]) < 1e-9, (actual, expected)
                assert abs(actual["interval"][0] - expected["Lower"]) < 1e-9, (actual, expected)
                assert abs(actual["interval"][1] - expected["Upper"]) < 1e-9, (actual, expected)
                assert actual["calibrated"] == expected["Calibrated"]
        print(f"Upstream Venn loaded {len(payload)} .NET regression families and matched their answers.")


if mode == "generate":
    generate()
elif mode == "verify" and len(extra) == 2:
    verify(*extra)
else:
    raise SystemExit(__doc__)
