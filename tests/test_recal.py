import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from recalibrate import thr_for_sens  # noqa: E402


def test_threshold_reaches_target_sensitivity():
    rng = np.random.default_rng(0)
    for n in (1, 2, 3, 7, 10, 41):
        s = rng.random(n)
        t = thr_for_sens(s, 0.9)
        assert (s >= t).mean() >= 0.9          # sensitivity reached on the calibration positives
        above = s[s > t]
        if len(above):                         # and it is the largest such threshold
            assert (s >= above.min()).mean() < 0.9
