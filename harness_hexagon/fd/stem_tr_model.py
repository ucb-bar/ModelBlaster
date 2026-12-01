#!/usr/bin/env python3
"""Word model of the FastDepth stem im2col transpose (dsp/mbhtp_fd.c fdst_tr_blk vs the old register network).

Q6_W_vshuff_VVR(Vu, Vv, -4) on 32-word vectors: lo.w[2m] = Vv[m], lo.w[2m + 1] = Vu[m], hi the same for m + 16.
Input: slot k holds column vector k (word c = pixel pair c of tap k). Output wanted: slot c holds word k = (k, c).
Checks the old network (5 rounds pairing (i, i + 16), outputs to 2i, 2i + 1) and the in-place block network
(pairs (a, a + 2^p) for p = 4, 3, 2, 1, 0; lo -> a, hi -> a + 2^p). Prints 'old True new True'."""


def shuf(vu, vv):
    lo, hi = [None] * 32, [None] * 32
    for m in range(16):
        lo[2 * m], lo[2 * m + 1] = vv[m], vu[m]
        hi[2 * m], hi[2 * m + 1] = vv[m + 16], vu[m + 16]
    return lo, hi


v0 = [[(k, c) for c in range(32)] for k in range(32)]
v = list(v0)
for _ in range(5):
    n2 = [None] * 32
    for i in range(16):
        n2[2 * i], n2[2 * i + 1] = shuf(v[i + 16], v[i])
    v = n2
ok_old = all(v[c][k] == (k, c) for c in range(32) for k in range(32))
v = list(v0)
for p in (4, 3, 2, 1, 0):
    s = 1 << p
    for a in range(32):
        if not a & s:
            v[a], v[a + s] = shuf(v[a + s], v[a])
ok_new = all(v[c][k] == (k, c) for c in range(32) for k in range(32))
print("old", ok_old, "new", ok_new)
