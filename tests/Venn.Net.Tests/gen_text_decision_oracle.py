"""Generate an end-to-end text decision using the pinned ONNX export and upstream head.

Usage: python gen_text_decision_oracle.py <venn-checkout> <venn-1-directory> <onnx-model-directory>
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from tokenizers import Tokenizer

sys.path.insert(0, sys.argv[1])
from venn.server import DecisionService

torch.set_num_threads(2)
model = Path(sys.argv[3])
tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
options = ort.SessionOptions()
options.intra_op_num_threads = 4
session = ort.InferenceSession(str(model / "onnx" / "model.onnx"), options, providers=["CPUExecutionProvider"])
features = np.empty((0, 512), dtype=np.float32)


def encode(text):
    ids = tokenizer.encode("task: classification | query: " + text).ids
    vector = session.run(["sentence_embedding"], {"input_ids": np.array([ids], np.int64),
        "attention_mask": np.ones((1, len(ids)), np.int64), "image_features": features,
        "video_features": features, "audio_features": features})[0][0].astype(np.float64)
    return (vector / np.linalg.norm(vector)).astype(np.float32).tolist()


request = {"state": "I cannot sign in after changing my password.",
           "instructions": "Which team should handle this customer support request?",
           "options": [{"label": "account", "text": "Login, account access, and password issues"},
                       {"label": "billing", "text": "Payments, invoices, and refunds"}]}
with tempfile.TemporaryDirectory() as temporary:
    os.environ["VENN_HOME"] = temporary
    service = DecisionService(model_dir=sys.argv[2], cache_path=Path(temporary) / "cache.sqlite",
                              registry_path=Path(temporary) / "calibrations.json")
    question = {"type": "Choice", "instructions_vec": encode(request["instructions"]),
                "options": [{"label": item["label"], "vector": encode(item["text"])} for item in request["options"]]}
    answer = service.decide({"state": encode(request["state"]), "questions": {"q": question}})["answers"]["q"]
    Path(__file__).with_name("text_decision_oracle.json").write_text(json.dumps({"request": request, "answer": answer},
        separators=(",", ":")), encoding="utf-8")
