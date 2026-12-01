"""Regional spot embeddings and distance-biased whole-slide attention."""
from pathlib import Path
import json

import torch
from torch import nn
from torch.nn import functional as F


class Context(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(768, 768, bias=False)
        self.k = nn.Linear(768, 768, bias=False)
        self.v = nn.Linear(768, 768, bias=False)
        self.out = nn.Linear(768, 768)
        self.dropout = nn.Dropout(0.3)
        self.norm = nn.LayerNorm(768)
        self.ff = nn.Sequential(nn.Linear(768, 1152), nn.GELU(), nn.Dropout(0.3),
                                nn.Linear(1152, 768), nn.Dropout(0.3))
        self.ff_norm = nn.LayerNorm(768)

    def forward(self, x, distance):
        n = len(x)
        q, k, v = [layer(x).view(n, 8, 96) for layer in (self.q, self.k, self.v)]
        scores = torch.einsum("ihd,jhd->hij", q, k) / (96 ** 0.5)
        scale = x.new_tensor([2.0 ** -i for i in range(1, 9)]).view(8, 1, 1)
        weights = self.dropout((scores - distance.unsqueeze(0) * scale).softmax(-1))
        values = torch.einsum("hij,hjd->hid", weights, v.transpose(0, 1))
        h = self.norm(self.out(values.transpose(0, 1).contiguous().view(n, 768)) + x)
        return self.ff_norm(self.ff(h) + h)


class Regions(nn.Module):
    def __init__(self, seeds):
        super().__init__()
        # The two initialization substreams are independent of training dropout.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seeds[0])
            self.cls = nn.Linear(1536, 192)
            self.slot = nn.Parameter(torch.empty(4, 192))
            nn.init.normal_(self.slot, std=0.02)
            self.region = nn.Linear(1536, 192)
            torch.random.default_generator.manual_seed(seeds[1])
            self.cls.reset_parameters()
            nn.init.normal_(self.slot, std=0.02)

    def forward(self, cls, regions):
        blocks = []
        # Fixed 64-row projection geometry also applies to the last partial tile.
        for c, r in zip(cls.split(64), regions.split(64)):
            count = len(c)
            if count < 64:
                c = F.pad(c, (0, 0, 0, 64 - count))
                r = F.pad(r, (0, 0, 0, 0, 0, 64 - count))
            blocks.append((self.region(r) + self.cls(c)[:, None] + self.slot[None])[:count])
        return torch.cat(blocks, 0).flatten(1)


def spatial_distances(array_coordinates):
    delta = array_coordinates[:, None, :] - array_coordinates[None, :, :]
    return (delta ** 2).sum(dim=2).sqrt()


class FRECKLE(nn.Module):
    def __init__(self, dataset, fold):
        super().__init__()
        if not isinstance(fold, int) or fold not in range(8):
            raise ValueError("Fold must be in [0, 7]")
        config = Path(__file__).resolve().parents[1] / "configs" / "initialization.json"
        with config.open() as stream:
            seeds = json.load(stream)[dataset][fold]
        # Replay the initialization draw order. Only the retained context, head
        # and region reader are registered or evaluated in the trained model.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(3927)
            projection = nn.Sequential(nn.Linear(1536, 768), nn.Linear(768, 768))
            stages = [Context() for _ in range(6)]
            self.context = stages[1]
            self.head = nn.Sequential(nn.Linear(768, 1536), nn.ReLU(), nn.Dropout(0.3),
                                      nn.Linear(1536, 768), nn.ReLU(), nn.Dropout(0.3),
                                      nn.Linear(768, 250), nn.ReLU())
            self.final_norm = nn.LayerNorm(768)
            for module in (projection, *stages, self.head):
                for layer in module.modules():
                    if isinstance(layer, nn.Linear):
                        nn.init.xavier_uniform_(layer.weight)
                        if layer.bias is not None:
                            nn.init.zeros_(layer.bias)
        self.reader = Regions(seeds)

    def forward(self, cls, regions, distance):
        h0 = self.reader(cls, regions)
        prediction = self.head(self.final_norm(self.context(h0, distance)))
        return prediction, h0
