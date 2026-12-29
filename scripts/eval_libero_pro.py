"""Run libero pro episodes from a job manifest."""

from _entry import invoke
import sys

invoke("libero/rollout.py", ["libero_pro", *sys.argv[1:]])
