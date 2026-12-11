"""Derive per-op codegen shard widths from an XPU-RT schedule.

XPU-RT expresses an intra-op implementation as a composite
``hardware_target`` such as ``CPU_P#0+CPU_P#1+CPU_P#2+CPU_P#3``.  For packed
RVV convolution weights, ModelBlaster must know that width while emitting the
skeleton so it can materialize one correctly packed weight array per shard.
This module makes that last schedule-to-codegen edge explicit.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any


_PACKED_WEIGHT_SHARD_OPS = {
    "conv2d_s8",
    "conv2d_batchnorm2d_s8",
    "conv2d_batchnorm2d_silu_s8",
    "conv2d_silu_s8",
}
# The per-channel conv's sharded pool entry (parallel_conv2d_s8_pc_sharded, A27: per-shard
# pre-packed IHWOC weights) is generated only for an op that carries a width. Without this the
# K1 walker ran every multi-core conv2d_s8_pc on its gang's first core at its one-core time,
# while the width-2/4 profiles (MB_SHARD_FACTOR) measured the sharded code (C611). K1 builds
# only: K3 builds keep their own conv2d_s8_pc rules.
_K1_PACKED_WEIGHT_SHARD_OPS = _PACKED_WEIGHT_SHARD_OPS | {"conv2d_s8_pc"}
_MARKER = "_xpurt_schedule_shard_factor"


def _simple_pool_ops() -> frozenset:
    try:
        from . import k3_pool_ops
    except ImportError:   # run as a script
        from modelblaster.pipeline import k3_pool_ops
    return k3_pool_ops.OPS


def _k3_pool_backend(backend: str) -> bool:
    try:
        from . import k3_pool_ops
    except ImportError:   # run as a script
        from modelblaster.pipeline import k3_pool_ops
    return k3_pool_ops.enabled(backend)


def _is_instance(job_name: str, network: str) -> bool:
    if job_name == network:
        return True
    suffix = job_name[len(network):] if job_name.startswith(network) else ""
    return bool(suffix) and suffix.isdigit()


def _output_channels(op: dict[str, Any]) -> int:
    shape = op.get("shape") or {}
    if "OC" in shape:
        return int(shape["OC"] or 0)
    for sub in op.get("sub_ops") or []:
        if str(sub.get("op", "")).startswith("conv2d"):
            return int((sub.get("shape") or {}).get("OC", 0) or 0)
    return 0


def _conv_shape(op: dict[str, Any]) -> dict[str, Any]:
    if "OC" in (op.get("shape") or {}):
        return op.get("shape") or {}
    for sub in op.get("sub_ops") or []:
        if str(sub.get("op", "")).startswith("conv2d"):
            return sub.get("shape") or {}
    return {}


def apply_schedule_shards(ir: dict[str, Any], schedule: dict[str, Any],
                          network: str, backends: tuple[str, ...] = ()
                          ) -> tuple[dict[str, Any], list[dict]]:
    """Return an IR whose packed-weight ops match scheduled core widths.

    All periodic instances of one dispatch must choose one width: generated
    weight layout is per dispatch, not per invocation.  Linear operations do
    not need annotations because their row-major weights can be sliced at
    runtime using the exact entry pool width.  The K3 simple layers
    (k3_pool_ops.OPS) get their width too: generate_skeleton routes them
    through their pool wrapper only when they carry one.

    Without a K3 backend in `backends` (a K1 build, or none given) the rules,
    the records and the errors are the pre-K3 ones: a simple layer on several
    cores is left alone (it runs on its first core) and a conv width must
    divide OC.
    """
    k3_build = any(_k3_pool_backend(b) for b in backends)
    packed = _PACKED_WEIGHT_SHARD_OPS if k3_build else _K1_PACKED_WEIGHT_SHARD_OPS
    out = copy.deepcopy(ir)
    widths: dict[int, set[int]] = {}
    for entry in (schedule.get("dispatches") or {}).values():
        if not _is_instance(str(entry.get("job_name", "")), network):
            continue
        did = int(entry["id"])
        width = len([x for x in str(entry["hardware_target"]).split("+")
                     if x.strip()])
        widths.setdefault(did, set()).add(width)

    # Only a width that is baked into the generated code must be the same for every periodic instance:
    # the packed-weight convs (one packed array per shard) on every backend, and on a K3 build the simple
    # layers (their mbp_ wrapper is emitted for one width). Everything else may vary per instance, as
    # cores/codegen_contract.json states (uniform_width_across_instances / runtime_sliceable_ops): linears
    # and the fp16 convs slice at runtime by the entry's own pool width, and an op with no pool path runs on
    # its group's first core whatever the width.
    kind_of = {int(op["dispatch_id"]): op.get("op") for op in out.get("ops", [])
               if op.get("dispatch_id") is not None}
    simple = _simple_pool_ops()

    def _baked(did: int) -> bool:
        kind = kind_of.get(did)
        return kind in packed or (k3_build and kind in simple)

    varying = {did: sorted(values) for did, values in widths.items()
               if len(values) != 1 and _baked(did)}
    if varying:
        raise ValueError(
            f"{network}: periodic instances choose different widths for the "
            f"same dispatch: {varying}; one generated model cannot encode "
            "invocation-dependent packed weight layouts")

    applied: list[dict] = []
    for op in out.get("ops", []):
        # Remove only annotations this bridge wrote on a prior run. Explicit
        # user/compiler shard hints remain authoritative.
        if op.pop(_MARKER, False):
            op.pop("shard_factor", None)
        did = op.get("dispatch_id")
        if did is None:
            continue
        if op.get("op") in _simple_pool_ops():
            if not k3_build:
                continue   # no pool path anywhere: it runs on one core, as before
            # k3-work TASK-017: a simple layer is split over its pool only where
            # its dispatch carries a width (generate_skeleton's mbp_ wrappers).
            width = next(iter(widths.get(int(did), {1})))
            if width <= 1:
                continue
            no_pool = [b for b in backends if not _k3_pool_backend(b)]
            if no_pool:
                raise ValueError(
                    f"{network} dispatch {did} ({op.get('op')}) is scheduled on "
                    f"{width} cores, but the backends {no_pool} have no pool path "
                    "for it (K3 backends only; not buildable)")
            op["shard_factor"] = width
            op[_MARKER] = True
            applied.append({"dispatch_id": int(did), "op": op["op"],
                            "oc": 0, "n_shards": width, "axis": "output bytes"})
            continue
        if op.get("op") not in packed:
            continue
        width = next(iter(widths.get(int(did), {1})))
        if width <= 1:
            continue
        oc = _output_channels(op)
        axis = None
        if not k3_build:
            if oc <= 0 or oc % width:
                raise ValueError(
                    f"{network} dispatch {did} ({op.get('op')}) has OC={oc}, "
                    f"not divisible by scheduled width {width}; codegen would "
                    "silently run a serial implementation")
        else:
            # A conv2d_s8 the width splits by output rows needs no OC slicing
            # (conv_split.py, k3-work TASK-016); a channel split needs width | OC.
            try:
                from . import conv_split
            except ImportError:   # run as a script
                from modelblaster.pipeline import conv_split
            shape = _conv_shape(op)
            axes = sorted({conv_split.split_axis(op.get("op"), shape, width, b)
                           for b in backends} or {"oc"})
            axis = "/".join(axes)
            if oc <= 0 or not conv_split.width_buildable(op.get("op"), shape, width, backends):
                raise ValueError(
                    f"{network} dispatch {did} ({op.get('op')}) has OC={oc}, "
                    f"not divisible by scheduled width {width}, and is not split "
                    "by rows at that width; codegen would silently run a serial "
                    "implementation (not buildable)")
        explicit = op.get("shard_factor")
        if explicit is not None and int(explicit) != width:
            raise ValueError(
                f"{network} dispatch {did} already requests shard_factor="
                f"{explicit}, but the schedule reserves width {width}")
        op["shard_factor"] = width
        op[_MARKER] = True
        rec = {"dispatch_id": int(did), "op": op["op"], "oc": oc, "n_shards": width}
        if axis is not None:   # K3 builds record which way the conv is split
            rec["axis"] = axis
        applied.append(rec)

    rewrite = out.setdefault("_rewrite", {})
    rewrite["xpurt_schedule_shards"] = {
        "network": network,
        "dispatches": applied,
    }
    return out, applied


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ir", required=True)
    ap.add_argument("--schedule", required=True)
    ap.add_argument("--network", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backends", default="",
                    help="comma list of the backends this IR is built for; a K3 "
                         "backend may split a conv by output rows (conv_split.py), "
                         "so its width need not divide OC")
    args = ap.parse_args()

    ir = json.loads(Path(args.ir).read_text())
    schedule = json.loads(Path(args.schedule).read_text())
    backends = tuple(b for b in (x.strip() for x in args.backends.split(",")) if b)
    out, applied = apply_schedule_shards(ir, schedule, args.network, backends)
    text = json.dumps(out, indent=1) + "\n"
    destination = Path(args.out)
    if not destination.exists() or destination.read_text() != text:
        destination.write_text(text)
        changed = "updated"
    else:
        changed = "unchanged"
    print(f"schedule shards [{args.network}]: {len(applied)} packed-weight "
          f"dispatch(es), {changed} {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
