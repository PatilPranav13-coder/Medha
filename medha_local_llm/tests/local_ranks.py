"""Start the same CPU rank tests with a local rendezvous on both CI and Windows."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def run_ranks(world_size: int, args: list[str], *, timeout: int) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    with TemporaryDirectory(prefix="nivo-gloo-") as directory:
        rendezvous = ["--standalone"]
        if sys.platform == "win32":
            # This PyTorch CPU wheel lacks libuv. USE_LIBUV alone controls
            # the workers but does not affect the launcher's shared store.
            env.update(USE_LIBUV="0", TORCH_DISABLE_SHARE_RDZV_TCP_STORE="1")
            rendezvous = [
                "--rdzv-backend=c10d", "--rdzv-conf=store_type=file", "--local-addr=127.0.0.1",
                f"--rdzv-endpoint={Path(directory) / 'ranks.store'}",
            ]
        return subprocess.run(
            [sys.executable, "-m", "torch.distributed.run", *rendezvous,
             f"--nproc-per-node={world_size}", "--module", *args],
            cwd=Path(__file__).resolve().parents[2], env=env,
            capture_output=True, text=True, timeout=timeout,
        )
