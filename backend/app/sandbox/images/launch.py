"""Trusted isolated startup, then explicit local-module support for the script."""
import os
import runpy
import sys

path = os.path.abspath(os.path.join("/workspace", sys.argv[1]))
if not path.startswith("/workspace/") or not path.endswith(".py"):
    raise SystemExit(79)
# -I/-S prevent startup hooks before this trusted launcher. Local code imports
# are the intended candidate program and still run wholly inside the container.
sys.path.insert(0, os.path.dirname(path))
sys.argv = [path]
runpy.run_path(path, run_name="__main__")
