"""Time the upstream Python operations that match benchmarks\\Venn.Net.Benchmarks.

Usage: python bench.py <venn-checkout> [<venn-model-directory>] [<reader-model-directory>]

Synthetic data matches Synthetic.cs exactly. Each operation reports the median of several timed runs after warmup.
"""
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, sys.argv[1])
model_dir = sys.argv[2] if len(sys.argv) > 2 else None
reader_dir = sys.argv[3] if len(sys.argv) > 3 else None
SENTENCE = ("the customer reported that the invoice total did not match the quoted price after the "
            "upgrade and asked whether a refund or credit would apply to the next billing period")


def uniform(seed, index):
    x = (np.uint64(seed) * np.uint64(0x9E3779B9) + np.asarray(index, np.uint64) * np.uint64(0x85EBCA6B)) & np.uint64(0xFFFFFFFF)
    x ^= x >> np.uint64(16)
    x = (x * np.uint64(0x7FEB352D)) & np.uint64(0xFFFFFFFF)
    x ^= x >> np.uint64(15)
    x = (x * np.uint64(0x846CA68B)) & np.uint64(0xFFFFFFFF)
    x ^= x >> np.uint64(16)
    return (x.astype(np.float64) / 4294967296.0 * 2 - 1).astype(np.float32)


def matrix(seed, rows, columns):
    return uniform(seed, np.arange(rows * columns, dtype=np.uint64)).reshape(rows, columns)


def clusters(seed, rows, classes, dimensions, noise=np.float32(.8)):
    labels = np.arange(rows) % classes
    return matrix(seed, classes, dimensions)[labels] + noise * matrix(seed + 1, rows, dimensions), labels


def texts(count):
    words = " ".join([SENTENCE] * 20).split(" ")
    return [" ".join(words[:4 + i * i // 4]) for i in range(count)]


def unit(values):
    return values / np.linalg.norm(values, axis=-1, keepdims=True)


def measure(name, action, repeats=7, warmup=2, per=1):
    for _ in range(warmup):
        action()
    times = []
    for _ in range(repeats):
        started = time.perf_counter()
        action()
        times.append(time.perf_counter() - started)
    value = statistics.median(times) / per
    text = f"{value * 1e3:.3f} ms" if value >= 1e-3 else f"{value * 1e6:.2f} us"
    print(f"{name:<40} {text}" + (f" per item ({per} items)" if per > 1 else ""), flush=True)


torch.set_grad_enabled(True)
print(f"torch {torch.__version__}, threads {torch.get_num_threads()}, numpy {np.__version__}")

# Universal head (prepared question logits) and residual training.
if model_dir:
    from venn.heads.family import FamilyScorer
    from venn.server import DecisionService

    temporary = tempfile.mkdtemp()
    os.environ["VENN_HOME"] = temporary
    service = DecisionService(model_dir=model_dir, cache_path=Path(temporary) / "cache.sqlite",
                              registry_path=Path(temporary) / "calibrations.json")
    vectors = matrix(1, 4, 768)
    base = {"instructions_vec": vectors[0].tolist(),
            "options": [{"label": label, "vector": vectors[i + 1].tolist()} for i, label in enumerate(["account", "billing", "support"])]}
    prepared, *_ = service.prepared_question("bench", base, "Choice")
    for count in (1, 64, 10_000):
        states = torch.from_numpy(matrix(2, count, 768))
        with torch.inference_mode():
            measure(f"Head LogitsLoop N={count}", lambda: [prepared.logits(F.normalize(states[i:i + 1], dim=-1)) for i in range(count)],
                    repeats=5 if count > 64 else 25)
            measure(f"Head LogitsBatch N={count}", lambda: prepared.logits(F.normalize(states, dim=-1)), repeats=25)

    universal = service.head
    question = F.normalize(torch.from_numpy(matrix(30, 1, 768)), dim=-1)
    option_vectors = F.normalize(torch.from_numpy(matrix(31, 8, 768)), dim=-1)
    residual_states, residual_labels = clusters(32, 512, 8, 768)
    residual_states = F.normalize(torch.from_numpy(residual_states), dim=-1)
    residual_labels = torch.from_numpy(residual_labels)

    def residual_fit():
        torch.manual_seed(0)
        scorer = FamilyScorer(len(residual_states))
        optimizer = torch.optim.AdamW(scorer.parameters(), lr=.001, weight_decay=.01)
        generator = torch.Generator().manual_seed(0)

        def forward(rows):
            count = len(rows)
            return scorer(residual_states[rows], question.expand(count, -1), option_vectors.expand(count, -1, -1),
                          torch.ones(count, 8, dtype=torch.bool), universal)

        everything = torch.arange(len(residual_states))
        with torch.inference_mode():
            F.cross_entropy(forward(everything), residual_labels)
        for _ in range(4):
            order = torch.randperm(len(residual_states), generator=generator)
            for offset in range(0, len(order), 32):
                rows = order[offset:offset + 32]
                optimizer.zero_grad()
                loss = F.cross_entropy(forward(rows), residual_labels[rows])
                loss.backward()
                optimizer.step()
            with torch.inference_mode():
                F.cross_entropy(forward(everything), residual_labels)

    measure("ResidualFit (512 rows, 4 epochs)", residual_fit, repeats=3, warmup=1)

# EmbeddingGemma reader through ONNX Runtime.
if reader_dir:
    import onnxruntime as ort
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(Path(reader_dir) / "tokenizer.json"))
    options = ort.SessionOptions()
    options.intra_op_num_threads = min(max((os.cpu_count() or 1) // 2, 1), 8)
    session = ort.InferenceSession(str(Path(reader_dir) / "onnx" / "model.onnx"), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    print(f"ONNX Runtime {ort.__version__}, intra-op threads {options.intra_op_num_threads}", flush=True)
    empty = np.empty((0, 512), np.float32)
    prefix = "task: classification | query: "

    def run(ids, mask):
        return session.run(["sentence_embedding"], {"input_ids": ids, "attention_mask": mask, "image_features": empty,
                                                    "video_features": empty, "audio_features": empty})[0]

    def encode(text):
        ids = tokenizer.encode(prefix + text).ids
        return unit(run(np.array([ids], np.int64), np.ones((1, len(ids)), np.int64))[0])

    def encode_batch(batch, size=32):
        encoded = [tokenizer.encode(prefix + text).ids for text in batch]
        order = sorted(range(len(batch)), key=lambda i: len(encoded[i]), reverse=True)
        result = [None] * len(batch)
        start = 0
        while start < len(order):
            count = max(1, min(size, len(order) - start, 256 // len(encoded[order[start]])))
            indices = order[start:start + count]
            width = len(encoded[indices[0]])
            ids = np.zeros((len(indices), width), np.int64)
            mask = np.zeros((len(indices), width), np.int64)
            for row, index in enumerate(indices):
                ids[row, :len(encoded[index])] = encoded[index]
                mask[row, :len(encoded[index])] = 1
            for row, value in zip(indices, unit(run(ids, mask))):
                result[row] = value
            start += count
        return result

    corpus = texts(32)
    measure("Reader EncodeShort", lambda: encode("I cannot sign in"), repeats=20, warmup=3)
    measure("Reader Encode32Loop", lambda: [encode(text) for text in corpus], repeats=3, warmup=1)
    measure("Reader EncodeBatch32", lambda: encode_batch(corpus), repeats=3, warmup=1)

# Linear choice fit (float64 L-BFGS, C = 1).
from venn.heads.linear_choice import fit_multinomial

linear_states, linear_labels = clusters(10, 2000, 8, 768)
linear_states = unit(linear_states.astype(np.float64))
measure("LinearFit (2000 x 768, 8 classes)", lambda: fit_multinomial(linear_states, linear_labels, 8, 1.0), repeats=3, warmup=1)

# Bilinear outcome head (one-hot options, rank 16, 5 epochs of 4,096-row AdamW batches).
from venn.heads.optimizers import build_outcome_optimizers
from venn.heads.outcome import BilinearHead

bilinear_states, bilinear_labels = clusters(20, 20_000, 8, 768)
bilinear_states = torch.from_numpy(bilinear_states)
bilinear_labels = torch.from_numpy(bilinear_labels)
one_hot = torch.eye(8)


def bilinear_fit():
    torch.manual_seed(0)
    head = BilinearHead(768, 8, 16)
    optimizers = build_outcome_optimizers(head)
    generator = torch.Generator().manual_seed(0)

    def full_loss():
        with torch.inference_mode():
            return sum(float(F.cross_entropy(head(bilinear_states[i:i + 4096], one_hot), bilinear_labels[i:i + 4096], reduction="sum"))
                       for i in range(0, len(bilinear_states), 4096)) / len(bilinear_states)

    full_loss()
    for _ in range(5):
        order = torch.randperm(len(bilinear_states), generator=generator)
        for offset in range(0, len(order), 4096):
            rows = order[offset:offset + 4096]
            loss = F.cross_entropy(head(bilinear_states[rows], one_hot), bilinear_labels[rows])
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            loss.backward()
            for optimizer in optimizers:
                optimizer.step()
        full_loss()


measure("BilinearFit (20000 x 768, 5 epochs)", bilinear_fit, repeats=3, warmup=1)

# Outcome store k-NN through upstream's FAISS adapter.
import faiss
from venn.adapters import FaissOutcomeAdapter

tag = {"profile": "experimental:bench", "revision": "a" * 40, "representation": "bench", "dimensions": 768, "fields": []}
options = ["a", "b", "c", "d"]
for cases in (10_000, 100_000):
    case_vectors = matrix(40, cases, 768)
    outcomes = uniform(41, np.arange(cases, dtype=np.uint64))
    partitions = {}
    for index, option in enumerate(options):
        rows = np.arange(index, cases, len(options))
        flat = faiss.IndexFlatL2(768)
        flat.add(case_vectors[rows])
        partitions[option] = {"index": flat, "ids": [f"case-{i}" for i in rows], "outcomes": outcomes[rows].tolist()}
    adapter = FaissOutcomeAdapter(partitions, tag=tag)
    query = matrix(42, 1, 768)
    measure(f"Outcome search N={cases}", lambda: adapter.search(query, options, 11, filters={}), repeats=25)

# Geometric decisions as served by DecisionService (numpy; store vectors are normalized at registration).
from venn.index.decision import nearest_decision
from venn.index.density import knn_outlier_scores

references = matrix(50, 10_000, 768)
reference_labels = np.array([f"label-{i % 20}" for i in range(len(references))])
query = matrix(51, 1, 768)[0]


def nearest_reference(store):
    x = query / np.linalg.norm(query)
    scores = x[None] @ store.T
    nearest_decision(scores, reference_labels)
    return np.argsort(scores[0])[::-1][:5]


normalized_references = unit(references)
measure("NearestReference (pre-normalized store)", lambda: nearest_reference(normalized_references), repeats=25)
measure("NearestReference (normalize per call)", lambda: nearest_reference(unit(references)), repeats=25)

members = matrix(52, 1000, 768)


def set_membership():
    candidate = query / np.linalg.norm(query)
    normalized = members / np.linalg.norm(members, axis=1, keepdims=True)
    k = min(10, len(normalized) - 1)
    distances = np.maximum(0, 1 - normalized @ normalized.T)
    np.fill_diagonal(distances, np.inf)
    reference = np.partition(distances, k - 1, axis=1)[:, k - 1]
    distance = float(np.partition(1 - normalized @ candidate, k - 1)[k - 1])
    return distance <= float(np.quantile(reference, .95))


measure("SetMembership (1000 members)", set_membership, repeats=15)
measure("KnnOutliers (1000 rows, k = 5)", lambda: np.argsort(knn_outlier_scores(members))[-5:][::-1], repeats=15)
