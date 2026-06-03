"""W&B logging wrapper (offline-by-default) with a robust local JSONL/CSV mirror.

We log every experiment to W&B (offline by default). Runs are written under
$WANDB_DIR (default: the current directory's wandb/) and can be synced later with
`wandb sync`. Every metric dict is ALSO appended to results/<run>.jsonl and
flushed to a flat CSV so analysis never depends on a later sync. If wandb is not
installed, logging falls back to the local mirror only.
"""
from __future__ import annotations
import os
import json
import csv
import time
from typing import Any

_state: dict[str, Any] = {"run": None, "jsonl": None, "rows": [], "name": None}


def wb_init(project: str, name: str, config: dict, results_dir: str = "results"):
    os.environ.setdefault("WANDB_MODE", "offline")
    os.environ.setdefault("WANDB_SILENT", "true")
    os.makedirs(results_dir, exist_ok=True)
    _state["name"] = name
    _state["jsonl"] = os.path.join(results_dir, f"{name}.jsonl")
    _state["csv"] = os.path.join(results_dir, f"{name}.csv")
    _state["rows"] = []
    # open jsonl fresh
    open(_state["jsonl"], "w").close()
    try:
        import wandb
        _state["run"] = wandb.init(project=project, name=name, config=config,
                                   dir=os.environ.get("WANDB_DIR", "."), reinit=True)
    except Exception as e:  # never let logging crash an experiment
        print(f"[wb] wandb.init failed ({e}); continuing with local mirror only")
        _state["run"] = None
    # always record config to jsonl header
    _append_jsonl({"_config": config, "_t": time.time()})
    return _state["run"]


def _append_jsonl(d: dict):
    with open(_state["jsonl"], "a") as f:
        f.write(json.dumps(d, default=float) + "\n")


def wb_log(metrics: dict, step: int | None = None):
    d = dict(metrics)
    if _state["run"] is not None:
        try:
            _state["run"].log(d, step=step)
        except Exception:
            pass
    _append_jsonl({**d, "_t": time.time(), **({"_step": step} if step is not None else {})})
    # accumulate flat rows for CSV (only scalar-friendly dicts)
    if all(not isinstance(v, (list, dict)) for v in d.values()):
        _state["rows"].append(d)


def wb_finish():
    # write CSV of accumulated scalar rows
    rows = _state["rows"]
    if rows and _state.get("csv"):
        keys = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with open(_state["csv"], "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow(r)
    if _state["run"] is not None:
        try:
            _state["run"].finish()
        except Exception:
            pass
    _state["run"] = None
