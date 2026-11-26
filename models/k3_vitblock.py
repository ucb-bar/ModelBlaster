"""k3-eval probe: one ViT-B-sized pre-norm encoder layer (single attention head), seq 256, d 768, d_ff 3072.

Used to measure, on the K3, the per-element cost of the transformer ops that the kernel-verify harness cannot time
(layernorm_s8, softmax_s8, gelu_s8, add_s8) at realistic sizes, and as an end-to-end check of the projection for a
transformer layer. Single head: the extractor supports unmasked single-head scaled_dot_product_attention.
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

SEQ = int(os.environ.get("K3_VITBLOCK_SEQ", 256))
D = int(os.environ.get("K3_VITBLOCK_D", 768))


class Block(nn.Module):
    def __init__(self, d=D):
        super().__init__()
        self.ln1 = nn.LayerNorm(d); self.q = nn.Linear(d, d); self.k = nn.Linear(d, d); self.v = nn.Linear(d, d); self.o = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d); self.fc1 = nn.Linear(d, 4 * d); self.act = nn.GELU(); self.fc2 = nn.Linear(4 * d, d)

    def forward(self, x):
        h = self.ln1(x)
        a = F.scaled_dot_product_attention(self.q(h), self.k(h), self.v(h))
        x = x + self.o(a)
        h = self.ln2(x)
        return x + self.fc2(self.act(self.fc1(h)))


def get_model():
    torch.manual_seed(0)
    m = Block(); m.eval()
    return m


def get_sample_input():
    torch.manual_seed(1)
    return torch.randn(SEQ, D)
