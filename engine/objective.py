"""Slide-level relation targets and the restricted auxiliary gradient update."""
import torch
from torch.nn import functional as F


def relation_target(expression):
    # Evaluate this on CPU, once per training slide, before copying to CUDA.
    centered = expression.detach().double()
    centered = centered - centered.mean(1, keepdim=True)
    lengths = centered.norm(dim=1)
    if len(lengths) < 2 or not torch.isfinite(lengths).all() or (lengths <= 1e-12).any():
        raise ValueError("A training slide has an undefined ground-truth relation")
    unit = centered / lengths[:, None]
    relation = (unit @ unit.T).float()
    keep = ~torch.eye(len(lengths), dtype=torch.bool, device=lengths.device)
    logp = F.log_softmax((relation / 0.1).masked_fill(~keep, -torch.inf), dim=1)
    return logp.exp(), logp.masked_fill(~keep, 0), keep


def relation_loss(h0, target):
    p, logp, keep = target
    lengths = h0.norm(dim=1)
    if not torch.isfinite(lengths).all() or (lengths <= 0).any():
        raise FloatingPointError("Undefined cosine similarity in the spot embeddings")
    unit = h0 / lengths[:, None]
    dots = unit @ unit.T
    logq = F.log_softmax((dots / 0.1).masked_fill(~keep, -torch.inf), dim=1)
    rows = (len(h0), len(h0) - 1)
    kl = (p[keep].view(rows) * (logp[keep].view(rows) - logq[keep].view(rows))).sum(1).mean()
    if not torch.isfinite(kl) or kl.detach() < -2e-6:
        raise FloatingPointError("Invalid relational loss")
    return kl


def protected_gradients(primary, auxiliary, weight):
    if weight == 0:
        return list(primary)
    g = [x.detach().double() for x in primary]
    q = [x.detach().double() for x in auxiliary]
    norm_g2 = sum(x.square().sum() for x in g)
    norm_q2 = sum(x.square().sum() for x in q)
    dot = sum((x * y).sum() for x, y in zip(g, q))
    if not torch.isfinite(torch.stack((norm_g2, norm_q2, dot))).all():
        raise FloatingPointError("Nonfinite gradient in a protected projection")
    if norm_g2 <= 1e-24 or norm_q2 <= 1e-24:
        return list(primary)
    factor = torch.minimum(dot, dot.new_zeros(())) / norm_g2
    direction = [y - factor * x for x, y in zip(g, q)]
    length = sum(z.square().sum() for z in direction).sqrt()
    scale = min(1.0, float(norm_g2.sqrt() / length)) if float(length) > 0 else 1.0
    return [x + (weight * scale * z).to(x.dtype) for x, z in zip(primary, direction)]


def weight_at(update, slides):
    return 0.05 * min(1.0, update / (50 * slides))


def training_step(model, batch, weight, optimizer, scheduler):
    cls, regions, distance, expression, target = batch
    pred, h0 = model(cls, regions, distance)
    mse = F.mse_loss(pred, expression)
    parameters = (model.reader.cls.weight, model.reader.region.weight)
    if weight:
        aux = torch.autograd.grad(relation_loss(h0, target), parameters, retain_graph=True)
    mse.backward()
    if weight:
        mixed = protected_gradients([p.grad for p in parameters], aux, weight)
        for p, grad in zip(parameters, mixed):
            p.grad = grad
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad()
    return mse.detach()
