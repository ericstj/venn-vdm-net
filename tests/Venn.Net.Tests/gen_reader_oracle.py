"""Generate text tokenizer and ONNX embedding fixtures from the pinned reader export.

Usage: python gen_reader_oracle.py <onnx-model-directory>
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

model = Path(sys.argv[1])
tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
texts = ["I cannot sign in", "  spaces\nAnd ☃️𐍈", "hey<mask> there", "é e\u0301",
         "a\t b\n\n你好 👩‍💻", "مرحبا بالعالم", "<|image|> <bos> <eos>",
         "<mask><mask> tail", "word<|tool_call>text<tool_call|>word", "\u0000\u200b\u2060", " end   "]
prompts = {"Classification": "task: classification | query: ",
           "SentenceSimilarity": "task: sentence similarity | query: ",
           "Clustering": "task: clustering | query: "}
cases = [{"text": text, "prompt": name, "ids": tokenizer.encode(prefix + text).ids}
         for name, prefix in prompts.items() for text in texts]
session = ort.InferenceSession(str(model / "onnx" / "model.onnx"), providers=["CPUExecutionProvider"])
features = np.empty((0, 512), dtype=np.float32)
embeddings = []
for name in prompts:
    ids = next(case["ids"] for case in cases if case["prompt"] == name and case["text"] == texts[0])
    embedding = session.run(["sentence_embedding"], {"input_ids": np.array([ids], np.int64),
        "attention_mask": np.ones((1, len(ids)), np.int64), "image_features": features,
        "video_features": features, "audio_features": features})[0][0]
    embeddings.append({"prompt": name, "text": texts[0], "vector": embedding.tolist()})
Path(__file__).with_name("reader_oracle.json").write_text(json.dumps({"cases": cases,
    "embeddings": embeddings}, ensure_ascii=True, separators=(",", ":")), encoding="utf-8")
