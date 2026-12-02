"""export_dlm16.py ONNX OUT.w : pack the DiffuseLoco student (dlm.onnx: 6-layer pre-norm decoder, d 256, 8 heads, FFN 1024,
Mish MLP condition encoder) for harness_gpu16's OpenCL kernels.

Weights of the 256-wide GEMMs -> fp16 in one RGBA_UINT32 image (8 halves per texel), width 256 texels, bands of 128 rows:
  matrix W[N][K] at (x0, y0): texel (x0 + n/4 + (kp >> 7) * N/4, y0 + (kp & 127)), kp = k/2, lanes 0-3 = W[n..n+4][2kp],
  lanes 4-7 = W[n..n+4][2kp+1]  (coalesced: a wave's fibres read consecutive x).
  layer l (y = 512 l): band 0 qkv (x 0) + sa_o (x 192); band 1 ca_q (x 0) + ca_o (x 64) + ca_kv (x 128, [k | v]);
  band 2 linear1 (x 0); band 3 linear2 (K 1024: four k quarters at x 0, 64, 128, 192). enc1 at y 3072, enc2 at y 3200.
Everything else fp32 in a parameter array (biases, LayerNorm, positional embeddings, masks, the K = 42 / 3 / 12 input
GEMMs, the 12-wide head). Offsets go to the kernel as -D defines stored in the file.
File: "DLM16W01", u32 img_w, img_h, n_params, defs_len, defs (text), image (img_h * img_w * 16 B), params (fp32)."""
import sys, struct
import numpy as np, onnx
from onnx import numpy_helper

IW, BH = 256, 128


def load(path):
    m = onnx.load(path)
    return {t.name: numpy_helper.to_array(t).astype(np.float32) for t in m.graph.initializer}


def pack(w):
    IH = 6 * 512 + 2 * BH
    img = np.zeros((IH, IW, 8), np.float16)
    def put(W, x0, y0):
        N, K = W.shape
        Wh = W.astype(np.float16).reshape(N // 4, 4, K // 2, 2)       # [n4][c][kp][e]
        for kp in range(K // 2):
            x = x0 + np.arange(N // 4) + (kp >> 7) * (N // 4)
            img[y0 + (kp & 127), x, :] = Wh[:, :, kp, :].transpose(0, 2, 1).reshape(N // 4, 8)
    for l in range(6):
        p, y = f"layers.{l}.", 512 * l
        put(np.concatenate([w[p + "sa_q.weight"], w[p + "sa_k.weight"], w[p + "sa_v.weight"]]), 0, y)
        put(w[p + "sa_o.weight"], 192, y)
        put(w[p + "ca_q.weight"], 0, y + BH)
        put(w[p + "ca_o.weight"], 64, y + BH)
        put(np.concatenate([w[p + "ca_k.weight"], w[p + "ca_v.weight"]]), 128, y + BH)
        put(w[p + "linear1.weight"], 0, y + 2 * BH)
        put(w[p + "linear2.weight"], 0, y + 3 * BH)
    put(w["enc1.weight"], 0, 3072)
    put(w["enc2.weight"], 0, 3072 + BH)
    return img


def params(w):
    P, defs = [], {}
    def add(name, a):
        defs[name] = sum(x.size for x in P); P.append(np.ascontiguousarray(a, np.float32).reshape(-1))
    add("P_COND1W", w["cond_obs_emb.weight"]); add("P_COND1B", w["cond_obs_emb.bias"])
    add("P_COND2W", w["cond_obs_emb_2.weight"]); add("P_COND2B", w["cond_obs_emb_2.bias"])
    add("P_CPOS", w["cond_pos_emb"]); add("P_ENC1B", w["enc1.bias"]); add("P_ENC2B", w["enc2.bias"])
    add("P_INW", w["input_emb.weight"]); add("P_INB", w["input_emb.bias"]); add("P_POS", w["pos_emb"])
    add("P_TMASK", w["tmask"]); add("P_MMASK", w["mmask"])
    add("P_COND1WT", w["cond_obs_emb.weight"].T); add("P_COND2WT", w["cond_obs_emb_2.weight"].T)
    add("P_INWT", w["input_emb.weight"].T)                     # transposed copies: coalesced embedding loads
    add("P_LNFG", w["ln_f.weight"]); add("P_LNFB", w["ln_f.bias"]); add("P_HEADW", w["head.weight"]); add("P_HEADB", w["head.bias"])
    L0 = sum(x.size for x in P)
    for l in range(6):
        p = f"layers.{l}."
        for nm, a in [("N1G", w[p + "norm1.weight"]), ("N1B", w[p + "norm1.bias"]),
                      ("QKVB", np.concatenate([w[p + "sa_q.bias"], w[p + "sa_k.bias"], w[p + "sa_v.bias"]])),
                      ("SAOB", w[p + "sa_o.bias"]), ("N2G", w[p + "norm2.weight"]), ("N2B", w[p + "norm2.bias"]),
                      ("CAQB", w[p + "ca_q.bias"]), ("CAOB", w[p + "ca_o.bias"]),
                      ("KVB", np.concatenate([w[p + "ca_k.bias"], w[p + "ca_v.bias"]])),
                      ("N3G", w[p + "norm3.weight"]), ("N3B", w[p + "norm3.bias"]), ("F1B", w[p + "linear1.bias"]),
                      ("F2B", w[p + "linear2.bias"])]:
            if l == 0: defs["PL_" + nm] = sum(x.size for x in P) - L0
            P.append(a.reshape(-1).astype(np.float32))
            if l == 0 and nm == "F2B": defs["PL_STRIDE"] = sum(x.size for x in P) - L0
    defs["P_LAYERS"] = L0
    return np.concatenate(P), defs


if __name__ == "__main__":
    w = load(sys.argv[1])
    img = pack(w); P, defs = params(w)
    assert all(v % 4 == 0 for v in defs.values()), defs        # float4-aligned
    d = " ".join(f"-D{k}={v}" for k, v in sorted(defs.items())).encode()
    with open(sys.argv[2], "wb") as f:
        f.write(b"DLM16W01"); f.write(struct.pack("<4I", IW, img.shape[0], P.size, len(d))); f.write(d)
        f.write(img.tobytes()); f.write(P.tobytes())
    print("image", img.shape, "params", P.size, d.decode())
