"""Run negation episodes from a job manifest."""

from _entry import invoke
import sys

invoke("libero/rollout.py", ["negation", *sys.argv[1:]])
