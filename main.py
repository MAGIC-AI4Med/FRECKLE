"""Train a fold, replay its selected checkpoint, or summarize the benchmark."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile

from accelerate import Accelerator
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from data import DATASETS, SEED, file_hash, fold_split, load_features, read_slide, text_digest
from model import FRECKLE, spatial_distances
from objective import relation_target, training_step, weight_at


def atomic(path, writer):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix="." + path.name + "-", delete=False) as stream:
        writer(stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(stream.name, path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save_json(path, obj):
    atomic(path, lambda stream: stream.write((json.dumps(obj, indent=2, allow_nan=False) + "\n").encode()))


def benchmark(prediction, target):
    pred, truth = [np.ascontiguousarray(x, dtype=np.float32) for x in (prediction, target)]
    if pred.ndim != 2 or not len(pred) or pred.shape != truth.shape:
        raise ValueError("Prediction and target must be matching nonempty spot-by-gene matrices")
    if not np.isfinite(pred).all() or not np.isfinite(truth).all():
        raise ValueError("Benchmark inputs must be finite")
    x, y = torch.from_numpy(pred), torch.from_numpy(truth)
    a = pred - pred.mean(axis=0, keepdims=True)
    b = truth - truth.mean(axis=0, keepdims=True)
    denominator = np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0))
    numer = (a * b).sum(0)
    correlations = np.divide(numer, denominator, where=denominator != 0, out=np.zeros_like(numer))
    return {"MSE": F.mse_loss(x, y).item(), "MAE": F.l1_loss(x, y).item(),
            "GenePCC": float(correlations.mean())}, correlations


def source_identity():
    files = ("data.py", "extract_features.py", "initialization.json", "main.py", "model.py", "objective.py")
    return text_digest({name: file_hash(Path(__file__).with_name(name)) for name in files})


def setup():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if torch.get_default_dtype() != torch.float32 or torch.is_autocast_enabled():
        raise ValueError("This training recipe requires FP32")


def reset_randomness():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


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


def random_state(loaders, device):
    return dict(cpu=torch.get_rng_state(), gpu=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                numpy=np.random.get_state(), python=random.getstate(),
                loaders=[(dl.iteration, [g.get_state() if g is not None else None for g in loader_generators(dl)])
                         for dl in loaders])


def restore_random(state, loaders, device):
    for dl, (iteration, states) in zip(loaders, state["loaders"]):
        dl.iteration = iteration
        for generator, saved in zip(loader_generators(dl), states):
            if (generator is None) != (saved is None):
                raise ValueError("The data loader generator configuration has changed")
            if generator is not None:
                generator.set_state(saved)
    torch.set_rng_state(state["cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["gpu"], device)
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])


@torch.no_grad()
def evaluate_model(model, order, bank):
    model.eval()
    accum, count, predictions = 0.0, 0, []
    for name in order:
        c, r, distance, y, _ = bank[name]
        p, _ = model(c, r, distance)
        accum += F.mse_loss(p, y).item() * len(y)
        count += len(y)
        predictions.append(p.cpu().numpy())
    value = accum / count
    if not math.isfinite(value):
        raise FloatingPointError("Nonfinite full held-out MSE")
    return value, np.concatenate(predictions)


def cpu_model(model):
    return {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}


def save_selected(path, identity, epoch, best, weights):
    atomic(path, lambda f: torch.save(dict(identity=identity, selected_pass=epoch,
                                           selection_mse=best, model=weights), f))


def train(args):
    setup()
    acc = Accelerator(mixed_precision="no", gradient_accumulation_steps=1, cpu=args.device == "cpu")
    device = torch.device(args.device)
    if acc.num_processes != 1 or device.type != acc.device.type:
        raise ValueError("Launch a single process per fold, with one visible GPU or --device cpu")
    if device.type == "cuda" and device.index not in (None, 0):
        raise ValueError("Select the training GPU with CUDA_VISIBLE_DEVICES and use --device cuda:0")
    device = acc.device
    out = args.out / args.dataset / f"fold_{args.fold}"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank, slides, identity = load_bank(args, device, True)
        spec = out / "run.json"
        if spec.exists():
            if not args.resume or json.loads(spec.read_text()) != identity:
                raise ValueError("An existing run requires --resume with identical code and inputs")
        else:
            if args.resume or any(p.name != "run.lock" for p in out.iterdir()):
                raise ValueError("Cold start requires a new run directory")
            save_json(spec, identity)
        model = FRECKLE(args.dataset, args.fold).to(device)
        reset_randomness()
        loaders = make_loaders(identity)
        S = len(identity["train"])
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, betas=(0.9, 2 ** (-1 / (5 * S))),
                                     eps=1e-8, weight_decay=1e-5)
        clock = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100, eta_min=1e-6)
        model, wrapped, train_loader, held_loader = acc.prepare(model, optimizer, *loaders)
        loaders = (train_loader, held_loader)
        state_path = out / "resume.pt"
        start, updates, best_pass, best = 0, 0, 0, math.inf
        best_weights, history = None, []
        if args.resume and state_path.exists():
            state = torch.load(state_path, map_location="cpu", weights_only=False)
            if state["identity"] != identity:
                raise ValueError("Checkpoint identity mismatch")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            clock.load_state_dict(state["scheduler"])
            start, updates, best_pass, best = (state[k] for k in ("pass", "updates", "best_pass", "best"))
            best_weights, history = state["best_model"], state["history"]
            acc.step = state["accelerator_step"]
            restore_random(state["random"], loaders, device)
            del state
            if updates != S * start or clock.last_epoch != (S + 1) * start:
                raise ValueError("Checkpoint clock mismatch")
            save_selected(out / "selected.pt", identity, best_pass, best, best_weights)
        if (out / "complete.json").exists():
            if start != 1500:
                raise ValueError("Completion marker and resume state disagree")
            return
        for epoch in range(start + 1, args.stop_after + 1):
            model.train()
            order = []
            for name in train_loader:
                with acc.accumulate(model):
                    training_step(model, bank[name], weight_at(updates, S), wrapped, clock)
                order.append(name)
                updates += 1
            selection, prediction = evaluate_model(model, held_loader, bank)
            clock.step()
            if sorted(order) != sorted(identity["train"]) or updates != S * epoch or clock.last_epoch != (S + 1) * epoch:
                raise RuntimeError("Training population or clock mismatch")
            if selection < best:
                best, best_pass, best_weights = selection, epoch, cpu_model(model)
            truth = np.concatenate([slides[n].targets for n in identity["held"]])
            scores, _ = benchmark(prediction, truth)
            history.append(dict(completed_pass=epoch, updates=updates, scheduler_calls=clock.last_epoch,
                                order_sha256=hashlib.sha256("\n".join(order).encode()).hexdigest(),
                                selection_mse=selection, best_pass=best_pass, **scores))
            if epoch % 25 == 0 or epoch == args.stop_after or epoch == 1:
                state = {"identity": identity, "pass": epoch, "updates": updates, "model": model.state_dict(),
                         "optimizer": optimizer.state_dict(), "scheduler": clock.state_dict(), "best": best,
                         "best_pass": best_pass, "best_model": best_weights, "history": history,
                         "accelerator_step": acc.step, "random": random_state(loaders, device)}
                atomic(state_path, lambda f: torch.save(state, f))
                save_selected(out / "selected.pt", identity, best_pass, best, best_weights)
                save_json(out / "history.json", history)
                print(f"{args.dataset} fold {args.fold}: pass {epoch}, selected {best_pass}", flush=True)
        if args.stop_after == 1500:
            save_json(out / "complete.json", dict(passes=1500, updates=updates, scheduler_calls=clock.last_epoch,
                       selected_pass=best_pass, selection_mse=best, selected_sha256=file_hash(out / "selected.pt")))


def evaluate(args):
    setup()
    bank, slides, identity = load_bank(args, torch.device(args.device), False)
    selected = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if any(selected["identity"].get(k) != v for k, v in identity.items()):
        raise ValueError("Selected checkpoint and evaluation inputs differ")
    model = FRECKLE(args.dataset, args.fold).to(args.device)
    model.load_state_dict(selected["model"])
    held = identity["held"]
    selection, pred = evaluate_model(model, held, bank)
    truth = np.concatenate([slides[n].targets for n in held])
    scores, per_gene = benchmark(pred, truth)
    if selection != selected["selection_mse"] and torch.device(args.device).type == "cuda":
        raise ValueError("Selected checkpoint failed to replay its held-out selection MSE")
    destination = args.out / args.dataset / f"fold_{args.fold}"
    destination.mkdir(parents=True, exist_ok=True)
    ids = np.concatenate([slides[n].ids for n in held])
    atomic(destination / "predictions.npz", lambda stream: np.savez(stream, prediction=pred,
        ids=ids, slides=np.concatenate([np.repeat(n, len(slides[n].ids)) for n in held]),
        genes=np.asarray(slides[held[0]].genes), gene_pcc=per_gene))
    save_json(destination / "metrics.json", dict(dataset=args.dataset, fold=args.fold, source=identity["source"],
              selected_pass=selected["selected_pass"], selected_sha256=file_hash(args.checkpoint), **scores))
    print(json.dumps(scores))


def summarize(args):
    fields = ("MSE", "MAE", "GenePCC")
    for ds in DATASETS:
        rows = []
        for f in range(8):
            row = json.loads((args.runs / ds / f"fold_{f}" / "metrics.json").read_text())
            if row["dataset"] != ds or row["fold"] != f or not all(math.isfinite(row[k]) for k in fields):
                raise ValueError("Invalid fold result")
            rows.append(row)
        print(ds, " ".join(f"{k}={np.mean([r[k] for r in rows]):.4f}" for k in fields))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd in ("train", "evaluate", "summarize"):
        p = sub.add_parser(cmd)
        if cmd == "summarize":
            p.add_argument("--runs", type=Path, required=True, help="Directory of evaluated fold records")
            continue
        p.add_argument("--dataset", choices=DATASETS, required=True)
        p.add_argument("--fold", type=int, choices=range(8), required=True)
        p.add_argument("--data-root", type=Path, required=True)
        p.add_argument("--features", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--device", default="cuda:0")
        if cmd == "train":
            p.add_argument("--resume", action="store_true")
            p.add_argument("--stop-after", type=int, default=1500, help="Stop at a complete pass for an exact later resume")
        else:
            p.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "train" and not 1 <= args.stop_after <= 1500:
        parser.error("--stop-after must be between 1 and 1500")
    {"train": train, "evaluate": evaluate, "summarize": summarize}[args.command](args)


if __name__ == "__main__":
    main()
