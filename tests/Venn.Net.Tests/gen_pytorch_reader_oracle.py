"""Generate text and media vectors from the pinned PyTorch reader: python gen_pytorch_reader_oracle.py <model-snapshot>."""
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sentence_transformers import SentenceTransformer


MODEL_ID = "google/embeddinggemma-2"
REVISION = "f9972ac22e696a105c482202646979e33e4b5a1e"
TEXTS = [
    "I cannot sign in", "  spaces\nAnd ☃️𐍈", "hey<mask> there", "é e\u0301",
    "a\t b\n\n你好 👩‍💻", "مرحبا بالعالم", "<mask><mask> tail",
    "word<|tool_call>text<tool_call|>word", "\x00\u200b\u2060", " end   ",
]
PROMPTS = {
    "Classification": "task: classification | query: ",
    "SentenceSimilarity": "task: sentence similarity | query: ",
    "Clustering": "task: clustering | query: ",
}


def unit(values):
    values = np.asarray(values, dtype=np.float64)
    return (values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-12)).astype(np.float32)


def main(model_directory):
    torch.set_num_threads(4)
    model_path = Path(model_directory).resolve()
    if model_path.name != REVISION:
        raise SystemExit(f"Use the {MODEL_ID} snapshot at revision {REVISION}")
    model_directory = str(model_path)
    model = SentenceTransformer(model_directory, device="cpu",
                                config_kwargs={"vision_config": None, "audio_config": None},
                                model_kwargs={"dtype": torch.bfloat16}, local_files_only=True)
    texts = []
    for prompt in PROMPTS:
        vectors = model.encode(TEXTS, prompt_name=prompt, batch_size=4, normalize_embeddings=False,
                               show_progress_bar=False, convert_to_numpy=True)
        texts.extend({"prompt": prompt, "text": text, "vector": vector.tolist()}
                     for text, vector in zip(TEXTS, unit(vectors)))
    del model
    gc.collect()

    model = SentenceTransformer(model_directory, device="cpu", model_kwargs={"dtype": torch.float32},
                                local_files_only=True)
    y, x, c = np.indices((48, 96, 3))
    pixels = ((x * 37 + y * 17 + c * 53 + x * y % 251) % 256).astype(np.uint8)
    image = model.encode([{"text": "<|image|>", "image": [Image.fromarray(pixels)]}], batch_size=1,
                         normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)[0]
    pcm = np.asarray([int(np.sin(2 * np.pi * 440 * i / 16_000) * 32767) for i in range(16_000)], dtype=np.int16)
    audio = pcm.astype(np.float32) / 32768
    sound = model.encode([{"text": "<|audio|>", "audio": [audio]}], batch_size=1,
                         normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)[0]

    result = {"model": MODEL_ID, "revision": REVISION, "texts": texts,
              "image": {"height": 48, "width": 96, "vector": unit(image).tolist()},
              "audio": {"sample_rate": 16_000, "samples": len(audio), "tone_hz": 440,
                        "vector": unit(sound).tolist()}}
    output = Path(__file__).with_name("pytorch_reader_oracle.json")
    output.write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Wrote {len(texts)} text vectors and one image/audio vector to {output}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python gen_pytorch_reader_oracle.py <model-snapshot>")
    main(sys.argv[1])
