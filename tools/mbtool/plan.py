"""Reader of the packed plan format (harness_k3ir/pack_ir.py): tensors, IO, ops with their integer parameters."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MAGIC = 0x4D424B3349520001
NIN, NOUT, NW, NIP, NFP = 8, 4, 6, 40, 4
OPW = 3 + NIN + NOUT + NW + NIP + NFP
ESZ = {0: 4, 1: 1, 2: 4, 3: 2}
NPDT = {0: np.float32, 1: np.int8, 2: np.int32, 3: np.float16}
DTNAME = {0: "f32", 1: "i8", 2: "i32", 3: "f16"}


def kind_names() -> list[str]:
    """the runtime's kind names in enum order (harness_k3ir/src/k3ir.c k3_kind_names, the authority for every
    runtime that loads plans)"""
    import re  # noqa: PLC0415
    from .env import K3IR  # noqa: PLC0415
    src = (K3IR / "core" / "mb_interp.c").read_text()
    body = src[src.index("mbpi_kind_names[K_NKINDS]"):]
    body = body[body.index("{") + 1:body.index("};")]
    return re.findall(r'"([a-z0-9_]+)"', body)


def enum_to_kind() -> dict:
    """K_* enum name (without K_) -> kind string, from the k3ir.h enum order zipped with k3_kind_names"""
    import re  # noqa: PLC0415
    from .env import K3IR  # noqa: PLC0415
    h = (K3IR / "core" / "mb_interp.h").read_text()   # consolidated: the enum is in core/mb_interp.h (src/k3ir.h = compat)
    body = h[h.index("K_VIEW,"):h.index("K_NKINDS")]
    body = re.sub(r"/\*.*?\*/", " ", body, flags=re.S)
    enums = re.findall(r"\bK_([A-Z0-9_]+)\b", body)
    m = dict(zip(enums, kind_names()))
    m.update({"Q8": "q8", "FD": "fd_dw"})
    return m


SPECIAL_KINDS = {100: "q8", 156: "fd_dw"}       # harness_hexagon special-plan kinds (htp_q8.h, htp_fd.h)


@dataclass
class Op:
    i: int
    kind: int
    kname: str
    ins: list
    outs: list
    w: list
    ip: list
    fp: list
    name: str = ""


@dataclass
class Plan:
    prefix: str
    tensors: list            # [dtype, kind, nelem, a, b]
    inputs: list
    outputs: list
    ops: list
    names: dict = field(default_factory=dict)

    def io_bytes(self, ids) -> int:
        return sum(self.tensors[t][2] * ESZ[self.tensors[t][0]] for t in ids)

    def files(self) -> tuple[str, str, str]:
        return self.prefix + ".plan", self.prefix + ".wblob", self.prefix + ".cblob"

    def read_outputs(self, path: str) -> list[np.ndarray]:
        raw = Path(path).read_bytes()
        res, off = [], 0
        for t in self.outputs:
            dt, n = self.tensors[t][0], self.tensors[t][2]
            res.append(np.frombuffer(raw, NPDT[dt], count=n, offset=off).astype(np.float64))
            off += n * ESZ[dt]
        return res

    def op_shape(self, op: Op) -> dict:
        """the op's tensor shapes and dtypes (names.json), for reports"""
        if not self.names:
            return {}
        tn = self.names["tensors"]
        sh, dts = self.names.get("shapes", {}), self.names.get("dtypes", {})
        return {"in": [[tn[t], sh.get(tn[t]), dts.get(tn[t])] for t in op.ins],
                "out": [[tn[t], sh.get(tn[t]), dts.get(tn[t])] for t in op.outs]}


def load(prefix: str) -> Plan:
    w = np.fromfile(prefix + ".plan", dtype=np.int64)
    assert int(w[0]) == MAGIC, f"{prefix}.plan is not a plan"
    nt, no, ni, nout = (int(x) for x in w[1:5])
    p = 7
    T = w[p:p + 5 * nt].reshape(nt, 5).tolist()
    p += 5 * nt
    inputs = w[p:p + ni].tolist()
    p += ni
    outputs = w[p:p + nout].tolist()
    p += nout
    kn = kind_names()
    names = {}
    nj = Path(prefix + ".names.json")
    if nj.exists():
        names = json.loads(nj.read_text())
    ops = []
    for i in range(no):
        r = w[p:p + OPW]
        p += OPW
        k, a, b = int(r[0]), int(r[1]), int(r[2])
        q = 3
        ins = r[q:q + a].tolist()
        q += NIN
        outs = r[q:q + b].tolist()
        q += NOUT
        wv = r[q:q + NW].tolist()
        q += NW
        ip = r[q:q + NIP].tolist()
        q += NIP
        fp = r[q:q + NFP].view(np.float64).tolist()
        nm = names.get("ops", [""] * no)[i] if names else ""
        ops.append(Op(i, k, kn[k] if k < len(kn) else SPECIAL_KINDS.get(k, f"kind{k}"), ins, outs, wv, ip, fp, nm))
    return Plan(prefix, T, inputs, outputs, ops, names)


IP_WN, IP_WF16 = 32, 39


def op_cost(P: Plan, o: Op) -> dict:
    """MACs and minimum bytes moved (operands in + out + weights) of one op, from its plan parameters (the rules of
    harness_k3ir/tools/macs.py, plus grouped conv and unequal-length sdpa)"""
    ip, k = o.ip, o.kname
    macs = 0
    if k in ("linear_dq_s8", "linear_dq_add_s8", "linear", "matmul"):
        macs = ip[0] * ip[1] * ip[2]
    elif k == "linear3_dq_s8":
        macs = ip[0] * ip[1] * (ip[2] + ip[3] + ip[4])
    elif k == "bmm_strided":
        macs = ip[0] * ip[1] * ip[2] * ip[3] * ip[4]
    elif k == "sdpa":
        macs = 2 * ip[0] * ip[1] * (ip[3] or ip[1]) * ip[2]
    elif k in ("conv2d", "conv2d_grouped"):
        g = max(1, ip[15])
        macs = ip[0] * ip[4] * ip[5] * ip[6] * (ip[1] // g) * ip[7] * ip[8]
    elif k == "conv_transpose2d":
        macs = ip[0] * ip[1] * ip[2] * ip[3] * ip[4] * ip[7] * ip[8]
    byt = sum(P.tensors[t][2] * ESZ[P.tensors[t][0]] for t in list(o.ins) + list(o.outs) if t >= 0)
    for j in range(NW):
        if o.w[j] >= 0:
            n = ip[IP_WN + j]
            byt += n * (2 if (ip[IP_WF16] >> j) & 1 else (1 if (k.endswith("_s8") and j == 0) else 4))
    return {"macs": int(macs), "bytes": int(byt)}


def memory(P: Plan) -> dict:
    act = sum(t[2] * ESZ[t[0]] for t in P.tensors if t[1] == 0)
    from pathlib import Path as _P
    wb = _P(P.prefix + ".wblob").stat().st_size
    cb = _P(P.prefix + ".cblob").stat().st_size
    return {"weights_bytes": wb, "consts_bytes": cb, "activations_bytes_all_distinct": act,
            "io_bytes": P.io_bytes(P.inputs) + P.io_bytes(P.outputs)}
