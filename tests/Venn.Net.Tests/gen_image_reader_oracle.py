"""Generate CUDA bf16 image-reader fixtures: python gen_image_reader_oracle.py <venn-checkout>."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2 import functional as tvf
from transformers.models.gemma4.image_processing_gemma4 import get_aspect_ratio_preserving_size

sys.path.insert(0, sys.argv[1])
from venn.images import ImageBatchReader

reader = ImageBatchReader()
cases = []
for height, width, representation in [(48, 96, "image-70"), (48, 96, "image-280"),
                                       (48, 96, "image-thirds-70"), (32, 320, "image-thirds-70"),
                                       (3, 720, "image-70"), (720, 3, "image-70"),
                                       (480, 640, "image-70")]:
    y, x, c = np.indices((height, width, 3))
    image = ((x * 37 + y * 17 + c * 53 + x * y % 251) % 256).astype(np.uint8)
    vector = reader.encode_frames(image[None], representation)[0]
    budget = 280 if representation == "image-280" else 70
    right = width // 3 if representation == "image-thirds-70" else width
    h, w = get_aspect_ratio_preserving_size(height, right, 16, budget * 9, 3)
    screen = torch.from_numpy(image[:, :right]).to("cuda").permute(2, 0, 1)
    pixels = tvf.resize(screen, [h, w], interpolation=InterpolationMode.BICUBIC, antialias=True)
    pixels = pixels.permute(1, 2, 0).cpu().numpy().reshape(-1)
    indices = sorted(set([0, 1, 2, len(pixels) - 1] +
                         [int(i * (len(pixels) - 1) / 63) for i in range(64)]))
    cases.append({"height": height, "width": width, "representation": representation,
                  "vector": vector.tolist(), "resized_height": h, "resized_width": w,
                  "pixel_samples": [[i, int(pixels[i])] for i in indices]})
Path(__file__).with_name("image_reader_oracle.json").write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
