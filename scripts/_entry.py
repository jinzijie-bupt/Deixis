"""Run the worker from this checkout and keep each model stack separate."""

from pathlib import Path
import os
import subprocess
import sys

CODE = Path(__file__).resolve().parents[1] / "src"


def invoke(worker, args, paths=None):
    env = os.environ.copy()
    for key, path in (paths or {}).items():
        if path is not None:
            env["DEIXIS_" + key] = str(Path(path).resolve())
    paths = [str(CODE / name) for name in ("pointer", "pi05", "xvla", "vlabench", "libero")]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    raise SystemExit(subprocess.call([sys.executable, str(CODE / worker), *map(str, args)], env=env))
