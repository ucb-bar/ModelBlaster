#!/usr/bin/env python3
"""A17 YOLO bar at the forest_dog export's input size (192 x 320): the A11 pipeline (vsros_sweep/a11_yolo/scripts
prep_coco.py + coco_eval.py) with a rectangular letterbox and the export's output layout (boxes [64, 1260] | scores
[80, 1260], anchors 24x40 + 12x20 + 6x10, strides 8 / 16 / 32).

  fd_coco.py prep OUT.npz                      COCO val2017 first 500 ids (A11), long side -> fit into 192 x 320 (ceil,
                                               INTER_LINEAR, no upscale), centred pad 114, RGB / 255, CHW
  fd_coco.py fp32 X.npz OUT.npz                fp32 outputs of Kris's yolo.onnx (onnx_run, torch fp32)
  fd_coco.py sim QMDIR X.npz OUT.npz           bit-exact W8A8 integer sim (fd_yolo.py qm.pkl)
  fd_coco.py eval X.npz RAW.npz [RAW.npz ...]  decode + NMS (conf 0.001, IoU 0.7, max 300) + pycocotools mAP
"""
import contextlib, io, json, math, os, pickle, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

A11 = "/scratch2/dima/vsros_sweep/a11_yolo"
H, W = 192, 320
LEV = [(24, 40, 8), (12, 20, 16), (6, 10, 32)]


def prep(out):
    import cv2
    ids = [int(l) for l in open(f"{A11}/data/coco_val2017_500/ids.txt") if l.strip()] if os.path.exists(
        f"{A11}/data/coco_val2017_500/ids.txt") else sorted(int(f[:12]) for f in os.listdir(f"{A11}/data/coco_val2017_500/images"))[:500]
    X, meta = [], []
    for i in ids:
        im = cv2.imread(f"{A11}/data/coco_val2017_500/images/{i:012d}.jpg")
        h0, w0 = im.shape[:2]
        r = min(H / h0, W / w0, 1.0)
        if r != 1:
            w1, h1 = min(math.ceil(w0 * r), W), min(math.ceil(h0 * r), H)
            im = cv2.resize(im, (w1, h1), interpolation=cv2.INTER_LINEAR)
        h1, w1 = im.shape[:2]
        dw, dh = (W - w1) / 2, (H - h1) / 2
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        assert im.shape[:2] == (H, W), im.shape
        X.append(np.ascontiguousarray(im[:, :, ::-1].transpose(2, 0, 1)).astype(np.float32) / 255.0)
        meta.append((i, h0, w0, h1 / h0, w1 / w0, left, top))
    np.savez(out, x=np.stack(X), meta=np.array(meta, dtype=np.float64))
    print("prep", len(ids), "->", out)


def fp32(xp, out):
    from onnx_run import Graph
    G = Graph("/scratch2/kris/vq_loop/models/yolo/yolo.onnx")
    X = np.load(xp)["x"]
    ys = []
    for i in range(0, len(X), 16):
        T = G.run(X[i:i + 16])
        ys.append(np.concatenate([T[o].numpy().reshape(len(X[i:i + 16]), -1) for o in G.outputs], 1))
    np.savez(out, y=np.concatenate(ys).astype(np.float32))


def sim(qd, xp, out):
    import fd_yolo
    qm = pickle.load(open(f"{qd}/qm.pkl", "rb"))
    np.savez(out, y=fd_yolo.run_all(qm, np.load(xp)["x"]).astype(np.float32))


def evaluate(xp, raws):
    sys.path.insert(0, f"{A11}/pylib")
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from ultralytics.utils import nms
    from ultralytics.data.converter import coco80_to_coco91_class
    meta = np.load(xp)["meta"]
    ids = [int(m[0]) for m in meta]
    anchors, st = [], []
    for h, w, s in LEV:
        sy, sx = torch.meshgrid(torch.arange(h) + 0.5, torch.arange(w) + 0.5, indexing="ij")
        anchors.append(torch.stack((sx, sy), -1).reshape(-1, 2)); st.append(torch.full((h * w, 1), float(s)))
    anchors, st = torch.cat(anchors).T, torch.cat(st).T
    c91 = coco80_to_coco91_class()
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(f"{A11}/data/coco_val2017_500/annotations/instances_val2017.json")
    for raw in raws:
        Y = np.load(raw)["y"]
        dets = []
        for y, m in zip(Y, meta):
            p = torch.from_numpy(y.reshape(144, -1))
            box, cls = p[:64], p[64:]
            d = (box.reshape(4, 16, -1).softmax(1) * torch.arange(16.0).reshape(1, 16, 1)).sum(1)
            x1y1, x2y2 = anchors - d[:2], anchors + d[2:]
            pr = torch.cat((torch.cat(((x1y1 + x2y2) / 2, x2y2 - x1y1), 0) * st, cls.sigmoid()), 0)[None]
            iid, h0, w0, rh, rw, padx, pady = m
            o = nms.non_max_suppression(pr, 0.001, 0.7, multi_label=True, max_det=300, max_time_img=1e3)[0]
            if not len(o):
                continue
            b = o[:, :4].clone()
            b[:, [0, 2]] = ((b[:, [0, 2]] - padx) / rw).clamp(0, w0)
            b[:, [1, 3]] = ((b[:, [1, 3]] - pady) / rh).clamp(0, h0)
            for (x1, y1, x2, y2), c, s in zip(b.tolist(), o[:, 5].tolist(), o[:, 4].tolist()):
                dets.append({"image_id": int(iid), "category_id": int(c91[int(c)]),
                             "bbox": [round(x1, 3), round(y1, 3), round(x2 - x1, 3), round(y2 - y1, 3)], "score": round(s, 5)})
        with contextlib.redirect_stdout(io.StringIO()):
            E = COCOeval(gt, gt.loadRes(dets), "bbox")
            E.params.imgIds = ids
            E.evaluate(); E.accumulate(); E.summarize()
        print("FDMAP", json.dumps(dict(build=raw, mAP50_95=round(100 * float(E.stats[0]), 2), mAP50=round(100 * float(E.stats[1]), 2),
                                       n_det=len(dets), n_img=len(Y))), flush=True)


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "prep":
        prep(sys.argv[2])
    elif c == "fp32":
        fp32(sys.argv[2], sys.argv[3])
    elif c == "sim":
        sim(sys.argv[2], sys.argv[3], sys.argv[4])
    elif c == "eval":
        evaluate(sys.argv[2], sys.argv[3:])
