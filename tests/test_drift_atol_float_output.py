"""MB_DRIFT_ATOL (int8-LSB drift allowance) must not loosen the verify gate on a
model whose golden output is floating point (A25/A27: it accepted the drifting
gemmini_tiled_conv on mixed FastDepth, max_abs_err 1.13 on an fp16 output)."""
import os
import sys
import tempfile
import unittest

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, REPO)


class DriftAtolFloatOutput(unittest.TestCase):
    def test_applies_only_to_integer_outputs(self):
        from modelblaster.pipeline.generate_kernels import _drift_atol_applies
        with tempfile.TemporaryDirectory() as d:
            for dt, want in ((np.int8, True), (np.uint8, True), (np.float16, False), (np.float32, False)):
                p = os.path.join(d, f"io_{np.dtype(dt).name}.npz")
                np.savez(p, input=np.zeros(4, np.int8), output=np.zeros(4, dt))
                self.assertEqual(_drift_atol_applies(p), want, dt)
        self.assertTrue(_drift_atol_applies(None))
        self.assertTrue(_drift_atol_applies("/nonexistent/io.npz"))


if __name__ == "__main__":
    unittest.main()
