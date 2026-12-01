"""Extract frozen UNI2-h CLS and quadrant features from measured spot windows."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
import timm
import torch
from torchvision import transforms

from data import DATASETS, file_hash, load_features, read_slide, slide_names, text_digest

WEIGHTS_SHA256 = "6e077eda234bebc595868d918d3458d9dd32a050199b0ff04443b2f46a0a3b1e"
BATCH = 32


def center_window(image, x, y):
    w, h = image.size
    if min(w, h) < 256:
        raise ValueError("Image is smaller than the 256-pixel input window")
    cx = min(w - 128, max(128, int(x)))
    cy = min(h - 128, max(128, int(y)))
    return image.crop((cx - 128, cy - 128, cx + 128, cy + 128))


def quadrant_means(tokens):
    if tokens.ndim != 3 or tokens.shape[1:] != (256, 1536) or tokens.dtype != torch.float32:
        raise ValueError("Expected a native row-major FP32 16 by 16 patch grid")
    grid = tokens.reshape(len(tokens), 2, 8, 2, 8, 1536)
    return grid.mean(dim=(2, 4)).reshape(len(tokens), 4, 1536)


def encoder(weights, device):
    if not weights.is_file():
        raise FileNotFoundError(f"Provide the authorized local UNI2-h pytorch_model.bin file: {weights}")
    if file_hash(weights) != WEIGHTS_SHA256:
        raise ValueError("Local UNI2-h checkpoint SHA256 differs from the documented revision")
    model = timm.create_model("vit_giant_patch14_224", pretrained=False, img_size=224,
        patch_size=14, depth=24, num_heads=24, init_values=1e-5, embed_dim=1536,
        mlp_ratio=2.66667 * 2, num_classes=0, no_embed_class=True, reg_tokens=8,
        dynamic_img_size=True, mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    if model.num_prefix_tokens != 9:
        raise ValueError("Invalid encoder prefix")
    return model.to(device).eval().requires_grad_(False)


def transform():
    return transforms.Compose([
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(224), transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])


@torch.inference_mode()
def extract(slide, model, device, root):
    directory = root / slide.dataset
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / slide.name
    identity = dict(schema=1, dataset=slide.dataset, slide=slide.name, weights=WEIGHTS_SHA256,
                    image=file_hash(slide.image), xy_hash=text_digest(slide.pixel_xy.tolist()),
                    implementation=[file_hash(Path(__file__)), file_hash(Path(__file__).with_name("data.py"))],
                    batch=BATCH, dtype="float32", tokens=["top left", "top right", "bottom left", "bottom right"])
    with (directory / (slide.name + ".lock")).open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if destination.exists():
            manifest = json.loads((destination / "manifest.json").read_text())
            if any(manifest.get(k) != v for k, v in identity.items()):
                raise ValueError(f"Existing features have a different source: {destination}")
            load_features(root, slide)
            return
        rgb = transform()
        cls, r4 = [], []
        with Image.open(slide.image) as source:
            image = source.convert("RGB")
        try:
            for start in range(0, len(slide.ids), BATCH):
                batch = torch.stack([rgb(center_window(image, *xy)) for xy in slide.pixel_xy[start:start + BATCH]])
                z = model.forward_features(batch.to(device))
                if z.shape[1:] != (265, 1536) or z.dtype != torch.float32:
                    raise ValueError(f"Unexpected UNI2-h output: {z.shape} / {z.dtype}")
                cls.append(z[:, 0].cpu().numpy())
                r4.append(quadrant_means(z[:, 9:]).cpu().numpy())
        finally:
            image.close()
        staging = Path(tempfile.mkdtemp(prefix=f".{slide.name}-", dir=directory))
        arrays = dict(cls=np.concatenate(cls), regions=np.concatenate(r4),
                      coordinates=slide.array_rc, ids=slide.ids.astype("<U74"))
        if not all(np.isfinite(arrays[k]).all() for k in ("cls", "regions")):
            raise FloatingPointError("Encoder output contains nonfinite values")
        for key, val in arrays.items():
            np.save(staging / f"{key}.npy", val, allow_pickle=False)
        identity["outputs"] = {p.name: file_hash(p) for p in sorted(staging.glob("*.npy"))}
        (staging / "manifest.json").write_text(json.dumps(identity, indent=2))
        os.rename(staging, destination)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dataset", choices=DATASETS, required=True)
    p.add_argument("--slides", nargs="+", help="Optional subset of complete slides")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    slides = slide_names(args.data_root, args.dataset)
    if args.slides is not None:
        if not set(args.slides) <= set(slides) or len(set(args.slides)) != len(args.slides):
            p.error("Unknown or repeated slide")
        slides = args.slides
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = encoder(args.weights, args.device)
    Image.MAX_IMAGE_PIXELS = None  # trusted digitized slides commonly exceed the thumbnail limit
    for name in slides:
        extract(read_slide(args.data_root, args.dataset, name), model, args.device, args.out)
        print(f"{args.dataset}/{name} complete", flush=True)


if __name__ == "__main__":
    main()
