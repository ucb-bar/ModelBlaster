"""mk_qm16.py OUT.pkl [hr] : the W8A16 DroNet integer model (cnn_q16.QModel16, calibration-range headroom hr, default 8 as
picked by cnn/cv_hr.py) from the A15 calibration bank, with the same ranges as cnn/sim_eval.py (cached in
$MBB_CNN_SIM/dronet_calrng.pkl). Input of cnn/cnn_plan16.py (plan dn16_v2) and cnn/cmp_board16.py.
Paths: MBB_CNN_DATA / MBB_CNN_ONNX / MBB_CNN_SIM as in cnn/sim_eval.py."""
import os, pickle, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "cnn"))
import sim_eval as S
from cnn_q16 import QModel16

out = sys.argv[1]; hr = float(sys.argv[2]) if len(sys.argv) > 2 else 8.0
G, ir, _ = S.setup("dronet", {})                       # IR + per-tensor / per-channel calibration ranges (cached)
rng, rngc = pickle.load(open(f"{S.OUT}/dronet_calrng.pkl", "rb"))
pickle.dump(QModel16(ir, rng, rngc, {"hr": hr}), open(out, "wb"))
print("wrote", out)
