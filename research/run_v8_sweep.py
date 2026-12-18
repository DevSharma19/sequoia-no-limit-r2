"""Run matched-seed local tournament screens against calibrated proxy types."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time


# The tournament starter kit supplies the poker-agent CLI and local simulator.
KIT = Path(os.environ.get("STARTER_KIT", Path.home() / "work" / "starter-kit"))
ROOT = Path(__file__).resolve().parents[1]
CLI = KIT / ".venv" / "bin" / "poker-agent"
RESEARCH = ROOT / "research"
BASE = ROOT / "bots" / "R2-Loose-7"
OPPONENTS = [
    RESEARCH / "opponent_proxies" / "wide_aggressive",
    RESEARCH / "opponent_proxies" / "wide_aggressive",
    RESEARCH / "opponent_proxies" / "wide_aggressive",
    RESEARCH / "opponent_proxies" / "wide_aggressive",
    RESEARCH / "opponent_proxies" / "tight_passive",
    RESEARCH / "opponent_proxies" / "balanced_caller",
    RESEARCH / "opponent_proxies" / "balanced_caller",
]

tables = int(sys.argv[1]) if len(sys.argv) > 1 else 200
seed = sys.argv[2] if len(sys.argv) > 2 else "4422"
names = sys.argv[3:] or ["baseline", "position", "short", "combined"]
results = []
for name in names:
    hero = BASE if name == "baseline" else RESEARCH / "candidates" / "v8_candidates" / name
    check = subprocess.run([str(CLI), "check", str(hero / "agent.py")], cwd=KIT, text=True, capture_output=True)
    if check.returncode:
        raise RuntimeError(f"check failed for {name}: {check.stderr}")
    command = [
        str(CLI), "play", str(hero), *(str(path) for path in OPPONENTS),
        "--tables", str(tables), "--seed", seed, "--no-history",
    ]
    start = time.monotonic()
    run = subprocess.run(command, cwd=KIT, text=True, capture_output=True)
    if run.returncode:
        raise RuntimeError(f"play failed for {name}: {run.stderr}\n{run.stdout}")
    data = json.loads(run.stdout)
    hero_stats = next(value for key, value in data["bots"].items() if key.endswith("#0"))
    result = {"name": name, "seed": seed, "tables": tables, "seconds": round(time.monotonic() - start, 2), "hero": hero_stats}
    results.append(result)
    print(name, "avg_points", hero_stats["average_points"], "failures", hero_stats["failed_decisions"], "seconds", result["seconds"], flush=True)

target = RESEARCH / "results" / f"v8_sweep_{seed}_{tables}.json"
target.write_text(json.dumps(results, indent=2))
print("saved", target, flush=True)
