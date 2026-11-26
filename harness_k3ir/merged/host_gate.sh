#!/bin/bash
# host_gate.sh NAME PLANPREFIX FEED OLDDUMP [REFNPZ]: merged host k3ir feed (reference kernels) on an existing
# isolation feed; byte comparison vs the parent branch's host dump; isolation gate vs the reference walk
source /scratch2/dima/k3_merged/env.sh
n=$1; p=$2; fd=$3; old=$4; ref=${5:-${fd%.feed}.ref.npz}
o=$W/gate/$n; mkdir -p $o
$R/build/k3ir_host feed $p.plan $p.wblob $p.cblob --feed $fd --dump $o/hostdump > $o/host.log 2>&1
same=$(cmp -s $o/hostdump $old && echo identical || echo DIFFERENT)
ir=$(python3 -c "import json;print(json.load(open('$p.names.json'))['ir'])"); [ "${ir:0:1}" = / ] || ir=$(dirname $p)/$ir
gate=-
if [ -f "$ref" ]; then
  $PY $R/ref_walk.py compare $ir $p.names.json $ref $o/hostdump --json $o/gate_host.json > /dev/null 2>&1
  gate=$(python3 -c "import json; d=json.load(open('$o/gate_host.json')); print('ok=%s over=%s worst=%.2e s8=%d'%(d['ok'],d['n_fp32_ops_over_slot_bound'],d['worst_fp32_rel_err'],sum(d['s8_mismatch_bytes_by_kind'].values())))" 2>&1 | tail -1)
fi
echo "$n $(tail -1 $o/host.log) vs_parent_hostdump=$same gate: $gate"
