"""Rejection limits for the three-bowl initial states."""

import os

MIN_PX, NEAR_OFF, DRIFT, MAX_TRY = 40, 0.05, 0.01, int(os.environ.get("MAX_TRY", "400"))
