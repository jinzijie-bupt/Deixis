"""Run libero cf episodes from a job manifest."""

from _entry import invoke
import sys

invoke("libero/rollout.py", ["libero_cf", *sys.argv[1:]])
