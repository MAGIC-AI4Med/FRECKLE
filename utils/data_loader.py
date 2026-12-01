"""Load a verified fold and construct its train and held-out slide iterators."""
import hashlib

import torch
from torch.utils.data import DataLoader

from data import SEED, file_hash, fold_split, load_features, read_slide, text_digest
from engine.objective import relation_target
from model import spatial_distances
from utils.provenance import source_identity


def load_bank(args, device, training):
    train, held = fold_split(args.data_root, args.dataset, args.fold)
    bank, slides, checks = {}, {}, {}
    panel = None
    for name in (train + held if training else held):
        slide = read_slide(args.data_root, args.dataset, name)
        if panel is not None and slide.genes != panel:
            raise ValueError("The ordered gene panel changed between slides")
        panel = slide.genes
        cls, regions = load_features(args.features, slide)
        expr = torch.from_numpy(slide.targets)
        target = None
        if training and name in train:
            target = tuple(v.to(device) for v in relation_target(expr))
        coordinates = torch.from_numpy(slide.array_rc).to(device)
        bank[name] = (torch.from_numpy(cls).to(device), torch.from_numpy(regions).to(device),
                      spatial_distances(coordinates), expr.to(device), target)
        slides[name] = slide
        checks[name] = [file_hash(args.features / args.dataset / name / "manifest.json"),
                        hashlib.sha256(slide.targets.tobytes()).hexdigest(), text_digest(slide.genes)]
    identity = dict(source=source_identity(), dataset=args.dataset, fold=args.fold, train=train, held=held,
                    held_inputs=text_digest([checks[n] for n in held]), seed=SEED)
    if training:
        identity["train_inputs"] = text_digest([checks[n] for n in train])
    return bank, slides, identity


def collate(names):
    return names[0]


def make_loaders(identity):
    return [DataLoader(identity[k], batch_size=1, shuffle=k == "train", collate_fn=collate)
            for k in ("train", "held")]


def loader_generators(loader):
    objects = [loader, loader.sampler, loader.batch_sampler, getattr(loader.batch_sampler, "sampler", None)]
    return [getattr(x, "generator", None) for x in objects] + [getattr(loader, "synchronized_generator", None)]
