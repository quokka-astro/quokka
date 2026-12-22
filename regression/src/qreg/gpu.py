"""Wait until the shared GPU is free enough to run tests."""
from __future__ import annotations

import subprocess
import time


class InfraError(RuntimeError):
    """Infrastructure failure (exit code 3)."""


def used_mb() -> int:
    try:
        p = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True)
    except OSError as e:
        raise InfraError(f"nvidia-smi: {e}") from e
    if p.returncode != 0:      # not "0 MB used": a broken driver would otherwise turn every test black
        raise InfraError(f"nvidia-smi exit {p.returncode}: {(p.stderr or p.stdout).strip()[:300]}")
    total = 0
    for line in p.stdout.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 2 and parts[0] != "0" and parts[1].isdigit():
            total += int(parts[1])
    return total


def wait_free(gpu_cfg: dict, log=print) -> None:
    limit, poll, max_wait = gpu_cfg["free_mem_mb"], gpu_cfg["poll_s"], gpu_cfg["max_wait_s"]
    waited = 0
    while True:
        mb = used_mb()
        if mb <= limit:
            return
        if waited >= max_wait:
            raise InfraError(f"GPU busy ({mb} MB used) for {waited}s")
        log(f"GPU busy: {mb} MB used (> {limit}); waiting {poll}s ({waited}s so far)")
        time.sleep(poll)
        waited += poll
