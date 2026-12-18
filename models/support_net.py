"""Support-surface network: DINOv2 patch features + per-patch depth, lifted to a robot-centric forward grid, and a
small decoder that predicts the support height (the ground the robot can stand on: under grass, under water, through
thin branches), traversability and a confidence per cell. A ModelBlaster --model (phase-D architecture, pre-emptive
port; weights of the lift are geometric, the decoder is a fixed-seed initialisation until trained in sim).

Input:  x [1, 4, H, W]: RGB (ImageNet-normalised, channels 0-2) + metric depth in m (channel 3), H, W multiples of 14.
Output: y [1, 3, GX, GY] on the forward grid (GX cells ahead 0.45 .. 0.45 + GX * RES m from the base, GY cells across
        -GY/2 * RES .. +GY/2 * RES): channel 0 support height relative to the nominal ground (m), 1 traversability
        (sigmoid), 2 confidence (sigmoid).
Lift:   a fixed bilinear inverse-perspective map (camera pose nominal for the Go1 RGB-D mount: 0.27 m ahead of the base,
        trunk 0.30 m + 0.03 m up, pitched 20 deg down, 87 deg HFOV) as a constant [cells x patches] matrix, applied as one
        linear layer over the patch axis (NPU-friendly; no scatter). Depth enters as the per-patch mean depth and its
        deviation from the flat-ground depth of that patch (a geometric height cue), concatenated to the features.
Decoder: per-cell 1x1 conv (C + 2 -> 128) + 2 x [3x3 conv 128 -> 64 / 64 -> 64] + 1x1 -> 3.
Env: MB_SUP_DEC (trained decoder state dict), MB_SUP_REPO (dinov2 small / base snapshot), MB_SUP_H / MB_SUP_W (default 224 x 308), MB_SUP_GRID (GX,GY, default
26,21), MB_SUP_RES (0.10 m), MB_SUP_IMAGES (jpg/png frames; depth is synthesised as flat ground for samples)."""
import glob
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = os.environ.get("MB_SUP_REPO", "facebook/dinov2-small")
H, W = int(os.environ.get("MB_SUP_H", 224)), int(os.environ.get("MB_SUP_W", 308))
GX, GY = (int(v) for v in os.environ.get("MB_SUP_GRID", "26,21").split(","))
RES = float(os.environ.get("MB_SUP_RES", 0.10))
IMAGES = os.environ.get("MB_SUP_IMAGES", "")
CAM = dict(x=0.27, z=0.33, pitch=20.0, hfov=87.0)
_M = {}


SRC_H, SRC_W = (int(v) for v in os.environ.get("MB_SUP_SRC", "224,308").split(","))   # camera render size (hfov across SRC_W)


def _cam_k(h, w, hfov):
    """(fx, fy, cx, cy) of the camera image resized from SRC_H x SRC_W to h x w (square pixels at the source; fx == fy at
    the source size, so the default 224 x 308 is unchanged). Reduced-resolution rungs (support-rung 2026-12-04) resize
    anisotropically to multiples of 14, hence separate fx / fy."""
    f0 = (SRC_W / 2) / math.tan(math.radians(hfov) / 2)
    return f0 * w / SRC_W, f0 * h / SRC_H, w / 2, h / 2


def flat_depth(h, w, cam=CAM):
    """distance_to_image_plane of flat ground for every pixel (inf above the horizon)."""
    fx, f, cx, cy = _cam_k(h, w, cam["hfov"])
    v = np.arange(h) + 0.5
    a = np.arctan((v - cy) / f) + math.radians(cam["pitch"])        # ray angle below horizontal
    ray_len_z = np.where(a > 1e-3, cam["z"] / np.sin(np.maximum(a, 1e-3)), np.inf)
    z_opt = ray_len_z * np.cos(np.arctan((v - cy) / f))               # projection on the optical axis
    return np.repeat(z_opt[:, None], w, 1)


def lift_matrix(h, w, gx=GX, gy=GY, res=RES, cam=CAM, patch=14):
    """[gx*gy, (h/14)*(w/14)] bilinear weights sampling the patch grid at each ground cell's projection (flat ground)."""
    fx, fy, cx, cy = _cam_k(h, w, cam["hfov"])
    ph, pw = h // patch, w // patch
    M = np.zeros((gx * gy, ph * pw), np.float32)
    th = math.radians(cam["pitch"])
    for i in range(gx):
        X = 0.45 + (i + 0.5) * res - cam["x"]                           # ahead of the camera
        for j in range(gy):
            Y = (j + 0.5 - gy / 2) * res                                # left positive
            # camera frame (ROS optical): x right, y down, z forward; ground point at (X, Y, -z)
            zc = X * math.cos(th) + cam["z"] * math.sin(th)
            yc = -X * math.sin(th) + cam["z"] * math.cos(th)
            xc = -Y
            if zc <= 0.05:
                continue
            u = fx * xc / zc + cx; v = fy * yc / zc + cy
            pu, pv = u / patch - 0.5, v / patch - 0.5
            if not (0 <= pu <= pw - 1 and 0 <= pv <= ph - 1):
                continue
            u0, v0 = int(math.floor(pu)), int(math.floor(pv)); du, dv = pu - u0, pv - v0
            for (a, b, wgt) in ((v0, u0, (1 - du) * (1 - dv)), (v0, u0 + 1, du * (1 - dv)),
                                (v0 + 1, u0, (1 - du) * dv), (v0 + 1, u0 + 1, du * dv)):
                if 0 <= a < ph and 0 <= b < pw:
                    M[i * gy + j, a * pw + b] += wgt
    return M


class SupportNet(nn.Module):
    def __init__(self, backbone, h=H, w=W, n_out=3):
        super().__init__()
        self.b = backbone
        C = backbone.config.hidden_size
        self.ph, self.pw = h // 14, w // 14
        M = torch.from_numpy(lift_matrix(h, w))
        self.lift = nn.Linear(self.ph * self.pw, GX * GY, bias=False)
        self.lift.weight.data.copy_(M)
        fd = flat_depth(h, w)
        fd = np.where(np.isfinite(fd), np.minimum(fd, 20.0), 20.0).astype(np.float32)
        fdp = torch.from_numpy(fd).view(1, 1, h, w)
        self.register_buffer("flat_patch", F.avg_pool2d(fdp, 14, 14))       # [1, 1, ph, pw]
        self.pool = nn.Conv2d(1, 1, 14, stride=14, bias=False)                # per-patch mean depth as a plain conv
        self.pool.weight.data.fill_(1.0 / 196.0)                              # (avg_pool lowered to a CPU grouped conv)
        # per-pixel height above the nominal feet level of the depth point (nominal mount, level trunk):
        # h = cam_z - d * (sin(pitch) + cos(pitch) * (v - cy) / f); patch mean and patch minimum (ground seen through gaps)
        _fx, f_, cx_, cy_ = _cam_k(h, w, CAM["hfov"]); th_ = math.radians(CAM["pitch"])
        av = math.sin(th_) + math.cos(th_) * ((torch.arange(h).float() + 0.5) - cy_) / f_
        self.register_buffer("a_v", av.view(1, 1, h, 1).expand(1, 1, h, w).contiguous())
        torch.manual_seed(0)
        self.dec = nn.Sequential(nn.Conv2d(C + 4, 128, 1), nn.ReLU(), nn.Conv2d(128, 64, 3, padding=1), nn.ReLU(),
                                 nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.Conv2d(64, n_out, 1))
        # outputs: height, traversability, confidence [, cover = P(perceived surface is not the support: vegetation, water)]

    def forward(self, x):
        img, dep = x[:, :3], x[:, 3:4]
        tok = self.b(pixel_values=img).last_hidden_state[:, 1:, :]               # [1, P, C]
        dp = self.pool(dep)                                                       # [1, 1, ph, pw]
        dd = dp - self.flat_patch
        hp = (CAM["z"] - dep * self.a_v).clamp(-1.0, 1.5)                         # point height per pixel
        hmean = self.pool(hp); hmin = -F.max_pool2d(-hp, 14, 14)
        geo = torch.cat([dp, dd, hmean, hmin], 1).flatten(2).transpose(1, 2)     # [1, P, 4]
        f = torch.cat([tok, geo], 2).transpose(1, 2)                              # [1, C + 2, P]
        g = self.lift(f).reshape(1, f.shape[1], GX, GY)                           # [1, C + 2, GX, GY]
        y = self.dec(g)
        return torch.cat([y[:, :1], torch.sigmoid(y[:, 1:])], 1)


# ---- int8 rungs (support-rung 2026-12-04): emulation of an int8_mixed IR's int8 linears in the PyTorch net ----------
def _round_half_away(v):
    t = torch.trunc(v)
    return torch.where((v - t).abs() >= 0.5, t + torch.sign(v), t)


class QLinearDQ(nn.Module):
    """ModelBlaster int8_mixed ``quantize_rows_s8`` + ``linear_dq_s8`` (k1-envelope wt_i8num pipeline/int8_mixed.py
    reference rules): per-row dynamic int8 activation after the calibrated SmoothQuant column factor, int8 per-output-channel
    weight, exact integer accumulation (float64), one rounding of acc * row_scale * w_scale to fp32, + fp32 bias."""

    def __init__(self, col_inv, wq, ws, bias):
        super().__init__()
        self.register_buffer("col_inv", torch.as_tensor(col_inv, dtype=torch.float32))
        self.register_buffer("wq", torch.as_tensor(wq.astype(np.float64)))
        self.register_buffer("ws", torch.as_tensor(ws, dtype=torch.float32))
        self.register_buffer("bias", torch.as_tensor(bias, dtype=torch.float32) if bias is not None else None)

    def forward(self, x):
        shp = x.shape
        v = x.reshape(-1, shp[-1]).float() * self.col_inv
        a = torch.nan_to_num(v.abs(), nan=0.0).amax(1)
        sc = torch.where(a > 0, a / 127.0, torch.ones_like(a))
        q = _round_half_away(v * (1.0 / sc)[:, None]).clamp(-127.0, 127.0)
        acc = q.double() @ self.wq.T
        y = (acc * (sc.double()[:, None] * self.ws.double()[None, :])).float()
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*shp[:-1], y.shape[-1])


def apply_int8(net, ir_dir):
    """Replace every nn.Linear the int8_mixed IR at ir_dir runs in int8 (linear_dq_s8 / linear3_dq_s8, by module name) with
    QLinearDQ carrying that IR's col_inv / int8 weight / w_scale / bias. Linears the IR keeps fp32 stay. Returns the names."""
    import json as _json
    g = _json.load(open(f"{ir_dir}/graph.json")); W = np.load(f"{ir_dir}/weights.npz")
    T = g["tensors"]; qrows = {o["outputs"][0]: o for o in g["ops"] if o["op"] == "quantize_rows_s8"}
    mods = dict(net.named_modules()); done = []
    for o in g["ops"]:
        if o["op"] not in ("linear_dq_s8", "linear3_dq_s8"):
            continue
        ci = W[T[qrows[o["inputs"][0]]["inputs"][1]]["const"]]
        wq, ws = W[o["weight"]], W[o["w_scale"]]; b = W[o["bias"]] if o.get("bias") else None
        names = o.get("merged") or [o["name"]]
        sh = o["shape"]; ns = [sh["N0"], sh["N1"], sh["N2"]] if o["op"] == "linear3_dq_s8" else [sh["N"]]
        off = 0
        for nm, n in zip(names, ns):
            parent, _, leaf = nm.rpartition(".")
            assert isinstance(mods[nm], nn.Linear) and mods[nm].out_features == n, nm
            setattr(mods[parent] if parent else net, leaf, QLinearDQ(ci, wq[off:off + n], ws[off:off + n], None if b is None else b[off:off + n]))
            off += n; done.append(nm)
    return done


def splat_matrix(geo, ph, pw, dev, h=H, w=W):
    """Depth-splat lift (variant b, TerrainNet-style): [B, cells, P] row-normalised assignment of each patch, its mean
    depth (geo[..., 0]) back-projected with the nominal mount, to the grid cell it falls in."""
    fx_, fy_, cx_, cy_ = _cam_k(h, w, CAM["hfov"])
    pu = (torch.arange(pw, device=dev).float() + 0.5) * 14; pv = (torch.arange(ph, device=dev).float() + 0.5) * 14
    PV, PU = torch.meshgrid(pv, pu, indexing="ij")
    xo = ((PU - cx_) / fx_).reshape(-1); yo = ((PV - cy_) / fy_).reshape(-1); th = math.radians(CAM["pitch"])
    z = geo[..., 0].float()
    xc, yc = xo[None] * z, yo[None] * z
    X = CAM["x"] + z * math.cos(th) - yc * math.sin(th); Y = -xc
    i = torch.floor((X - 0.45) / RES).long(); j = torch.floor(Y / RES + GY / 2).long()
    ok = (i >= 0) & (i < GX) & (j >= 0) & (j < GY) & (z < 19.0)
    cell = (i * GY + j).clamp(0, GX * GY - 1)
    B, Pn = z.shape
    M = torch.zeros(B, GX * GY, Pn, device=dev)
    M.scatter_(1, cell[:, None, :], ok[:, None, :].float())
    return M / M.sum(2, keepdim=True).clamp(min=1.0)


GEO_KEYS = ("lift.weight", "flat_patch", "a_v", "pool.weight")   # fixed geometric constants (recomputed per input size)


def load_dec(net, sd):
    """Load a trained decoder state dict. The fixed geometric constants it carries (lift, flat_patch, a_v, pool) are
    recomputed for the net's input size; at the training size they are loaded as before (identical values)."""
    own = net.state_dict()
    sd = {k: v for k, v in sd.items() if not (k in GEO_KEYS and tuple(v.shape) != tuple(own[k].shape))}
    return net.load_state_dict(sd, strict=False)


def resize_input(img, dep, h=H, w=W):
    """Reduced-resolution rungs: camera frames (SRC_H x SRC_W) -> h x w; RGB bilinear with antialias, depth nearest
    (keeps real depth samples for the patch minimum height). Identity at the source size."""
    if tuple(img.shape[-2:]) == (h, w):
        return img, dep
    img = F.interpolate(img, size=(h, w), mode="bilinear", align_corners=False, antialias=True)
    dep = F.interpolate(dep, size=(h, w), mode="nearest-exact")
    return img, dep


class Predictor:
    """Batched inference for the closed loop: RGB uint8 [B, h, w, 3] + depth [B, h, w] (torch, any device) ->
    support height (m above the feet level), traversability, confidence [B, GX, GY] (numpy)."""
    MEAN = (0.485, 0.456, 0.406); STD = (0.229, 0.224, 0.225)

    def __init__(self, repo, dec, lift="ipm", device="cuda:0"):
        from transformers import Dinov2Model
        self.dev, self.lift = torch.device(device), lift
        self.net = SupportNet(Dinov2Model.from_pretrained(repo).eval()).eval()
        sd = torch.load(dec, map_location="cpu")
        n_out = int(sd["dec.6.weight"].shape[0])
        if n_out != 3:
            self.net.dec[6] = nn.Conv2d(64, n_out, 1)
        missing, unexpected = load_dec(self.net, sd)
        assert not unexpected and all(k.startswith("b.") or k in GEO_KEYS for k in missing), (missing, unexpected)
        self.int8 = apply_int8(self.net, os.environ["MB_SUP_INT8"]) if os.environ.get("MB_SUP_INT8") else []   # int8 rung (IR dir)
        self.net.to(self.dev)
        self.has_cover = n_out >= 4
        self.cover = None          # [B, GX, GY] cover probability of the last call (decoders with the 4th output only)
        self.m = torch.tensor(self.MEAN, device=self.dev).view(1, 3, 1, 1); self.s = torch.tensor(self.STD, device=self.dev).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, rgb, depth):
        n = self.net
        img = (rgb.to(self.dev).permute(0, 3, 1, 2).float() / 255.0 - self.m) / self.s
        dep = torch.nan_to_num(depth.to(self.dev).float(), nan=20.0, posinf=20.0).clamp(0, 20.0).unsqueeze(1)
        img, dep = resize_input(img, dep)
        tok = n.b(pixel_values=img).last_hidden_state[:, 1:, :]
        dp = n.pool(dep); dd = dp - n.flat_patch
        hp = (CAM["z"] - dep * n.a_v).clamp(-1.0, 1.5)
        geo = torch.cat([dp, dd, n.pool(hp), -F.max_pool2d(hp.neg(), 14, 14)], 1).flatten(2).transpose(1, 2)
        f = torch.cat([tok, geo], 2).transpose(1, 2)
        if self.lift == "splat":
            g = torch.bmm(f, splat_matrix(geo, n.ph, n.pw, self.dev).transpose(1, 2))
        else:
            g = n.lift(f)
        y = n.dec(g.reshape(f.shape[0], f.shape[1], GX, GY))
        self.cover = torch.sigmoid(y[:, 3]).cpu().numpy() if self.has_cover else None
        return y[:, 0].cpu().numpy(), torch.sigmoid(y[:, 1]).cpu().numpy(), torch.sigmoid(y[:, 2]).cpu().numpy()


def get_model():
    if "m" not in _M:
        from transformers import Dinov2Model
        net = SupportNet(Dinov2Model.from_pretrained(REPO).eval()).eval()
        if os.environ.get("MB_SUP_DEC"):                     # trained decoder (code/train_heads.py support_dec_*.pt)
            sd = torch.load(os.environ["MB_SUP_DEC"], map_location="cpu")
            if int(sd["dec.6.weight"].shape[0]) != 3:
                net.dec[6] = nn.Conv2d(64, int(sd["dec.6.weight"].shape[0]), 1)
            missing, unexpected = load_dec(net, sd)
            assert not unexpected and all(k.startswith("b.") or k in GEO_KEYS for k in missing), (missing, unexpected)
        _M["m"] = net
    return _M["m"]


def frames(n, offset=0):
    from PIL import Image
    fs = sorted(glob.glob(f"{IMAGES}/*.jpg") + glob.glob(f"{IMAGES}/*.png"))
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    fd = flat_depth(H, W); fd = np.where(np.isfinite(fd), np.minimum(fd, 20.0), 20.0).astype(np.float32)
    out = []
    for k, f in enumerate(fs[offset:offset + n]):
        a = np.asarray(Image.open(f).convert("RGB").resize((W, H), Image.BICUBIC), np.float32) / 255.0
        rgb = ((a - mean) / std).transpose(2, 0, 1).astype(np.float32)
        d = fd * (1.0 + 0.05 * np.sin(np.arange(W) / 17.0 + k))[None, :]        # flat ground with a mild ripple
        out.append(torch.from_numpy(np.concatenate([rgb, d[None].astype(np.float32)], 0)[None]))
    return out


def npz_frames(n, offset=0):
    """MB_SUP_NPZ=<shard.npz>[,<idx>,...]: recorded RGB-D frames (rgb uint8 [N,SRC_H,SRC_W,3], depth [N,SRC_H,SRC_W]) as
    model inputs [1, 4, H, W], resized as the Predictor does."""
    spec = os.environ["MB_SUP_NPZ"].split(",")
    z = np.load(spec[0])
    idx = [int(i) for i in spec[1:]] or list(range(offset, offset + n))
    mean = torch.tensor(Predictor.MEAN).view(1, 3, 1, 1); std = torch.tensor(Predictor.STD).view(1, 3, 1, 1)
    out = []
    for i in idx[:n]:
        img = (torch.from_numpy(z["rgb"][i]).permute(2, 0, 1)[None].float() / 255.0 - mean) / std
        dep = torch.nan_to_num(torch.from_numpy(z["depth"][i].astype(np.float32)), nan=20.0, posinf=20.0).clamp(0, 20.0)[None, None]
        img, dep = resize_input(img, dep)
        out.append(torch.cat([img, dep], 1).contiguous())
    return out


def get_sample_input():
    return npz_frames(1)[0] if os.environ.get("MB_SUP_NPZ") else frames(1)[0]


def get_calibration_samples(n):
    return npz_frames(n) if os.environ.get("MB_SUP_NPZ") else frames(n)
