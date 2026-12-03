#!/bin/bash
# submit.sh TAG CMDFILE FILE... : queue one k3-rocky board job (k3job.sh) on the arbiter and print its id.
# Env from rocky_env.sh (RD, K3_REMOTE, K3BIN, ARBITER). Arbiter jobs run as another user, so RD, the binary and these
# scripts must be world-readable (done here). Timeout: $K3_TIMEOUT s (default 1800).
set -e
H=$(cd "$(dirname "$0")" && pwd)
: ${RD:?source rocky_env.sh} ${K3_REMOTE:?} ${K3BIN:?}
TAG=$1 CMDF=$(readlink -f $2); shift 2
chmod -R a+rX $RD $H $(dirname $K3BIN) 2>/dev/null || true
mkdir -p $RD/jobs; J=$RD/jobs/${TAG}_$(date +%Y%m%d_%H%M%S).sh
{ echo '#!/bin/bash'
  for v in RD K3_REMOTE K3BIN; do printf 'export %s=%q\n' $v "${!v}"; done
  printf 'exec bash %q %q %q' "$H/k3job.sh" "$TAG" "$CMDF"; printf ' %q' "$@"; echo; } > $J
chmod a+r $J $CMDF
exec ${ARBITER:-arbiter} submit k3 -t ${K3_TIMEOUT:-1800} --title "k3rocky $TAG" -f $J
