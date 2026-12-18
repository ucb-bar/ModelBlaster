"""k1-lightchain P2 command parser (all-MiniLM-L6-v2 encoder + action head + BIO object-span head, trained by
/scratch2/dima/hw_suite/wp1/k1_lightchain/cls/train_p2.py) as one fixed-shape graph for the K1 plan interpreter (fp16 build).
The driver does the tokenisation, the embedding lookup (word + position + type) and the embedding LayerNorm on the host,
and passes x [1, T, 384] plus the additive key mask bias [1, 1, 1, T] (0 / -1e4 for padding).
  outputs: action logits [1, 5] (mean pool over the unmasked rows: the driver passes pool weights w [1, T, 1] = mask / n) and
           tag logits [1, T, 3]
Checkpoint: MB_P2_CKPT (default /scratch/dima/hw_suite_k1lc/cls/p2/model.pt)."""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

CKPT = os.environ.get("MB_P2_CKPT", "/scratch/dima/hw_suite_k1lc/cls/p2/model.pt")
HAS_DIR = "dir.weight" in torch.load(CKPT, map_location="cpu")
T_ROWS = int(os.environ.get("MB_P2_T", 32))
D, H, FF, NL = 384, 12, 1536, 6


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(D, D); self.k = nn.Linear(D, D); self.v = nn.Linear(D, D); self.o = nn.Linear(D, D)
        self.ln1 = nn.LayerNorm(D, eps=1e-12); self.i = nn.Linear(D, FF); self.out = nn.Linear(FF, D); self.ln2 = nn.LayerNorm(D, eps=1e-12)

    def forward(self, x, bias):
        T = x.shape[1]; hd = D // H
        q = self.q(x).reshape(1, T, H, hd).permute(0, 2, 1, 3)
        k = self.k(x).reshape(1, T, H, hd).permute(0, 2, 3, 1)
        v = self.v(x).reshape(1, T, H, hd).permute(0, 2, 1, 3)
        s = torch.matmul(q * (hd ** -0.5), k) + bias
        a = torch.matmul(F.softmax(s, dim=-1), v).permute(0, 2, 1, 3).reshape(1, T, D)
        x = self.ln1(x + self.o(a))
        return self.ln2(x + self.out(F.gelu(self.i(x))))


class P2Graph(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(Layer() for _ in range(NL))
        self.act = nn.Linear(D, 5); self.tag = nn.Linear(D, 3)
        self.dirh = nn.Linear(D, 5) if HAS_DIR else None   # P2b direction head (none / left / right / other / back)

    def forward(self, x, bias, w):
        for L in self.layers:
            x = L(x, bias)
        pooled = (x * w).sum(1)
        if self.dirh is not None:
            return self.act(pooled), self.tag(x), self.dirh(pooled)
        return self.act(pooled), self.tag(x)


def _load():
    m = P2Graph().eval()
    sd = torch.load(CKPT, map_location="cpu")
    for i, L in enumerate(m.layers):
        p = f"enc.encoder.layer.{i}."
        for dst, src in (("q", "attention.self.query"), ("k", "attention.self.key"), ("v", "attention.self.value"),
                         ("o", "attention.output.dense"), ("ln1", "attention.output.LayerNorm"), ("i", "intermediate.dense"),
                         ("out", "output.dense"), ("ln2", "output.LayerNorm")):
            getattr(L, dst).weight.data.copy_(sd[p + src + ".weight"]); getattr(L, dst).bias.data.copy_(sd[p + src + ".bias"])
    for h, k in (("act", "act"), ("tag", "tag")) + ((("dirh", "dir"),) if HAS_DIR else ()):
        getattr(m, h).weight.data.copy_(sd[k + ".weight"]); getattr(m, h).bias.data.copy_(sd[k + ".bias"])
    return m, sd


_C = {}


def get_model():
    if "m" not in _C:
        _C["m"] = _load()
    return _C["m"][0]


def host_inputs(text):
    """tokenise + embed on the host exactly as the trained model (word + position + token-type, LayerNorm)"""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
    _, sd = _C["m"] if "m" in _C else _load()
    enc = tok([text], padding="max_length", truncation=True, max_length=T_ROWS, return_tensors="pt")
    ids, att = enc["input_ids"], enc["attention_mask"].float()
    e = sd["enc.embeddings.word_embeddings.weight"][ids] + sd["enc.embeddings.position_embeddings.weight"][:T_ROWS][None] \
        + sd["enc.embeddings.token_type_embeddings.weight"][0][None, None]
    x = F.layer_norm(e, (D,), sd["enc.embeddings.LayerNorm.weight"], sd["enc.embeddings.LayerNorm.bias"], eps=1e-12)
    bias = ((1.0 - att) * -1e4)[:, None, None, :]
    w = (att / att.sum())[:, :, None]
    return [x, bias, w]


def get_sample_input():
    return host_inputs("Walk to the orange sign and stop there.")


def get_calibration_samples(n):
    t = ["Go to the red tent.", "Stop.", "Take the left branch with the blue flag.", "What a nice day."]
    return [host_inputs(t[i % len(t)]) for i in range(n)]
