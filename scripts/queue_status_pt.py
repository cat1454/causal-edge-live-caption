"""Read-only status of the direction-A GPU queue (E5 -> E8 -> E6) for monitoring.

Reads logs and result files only: never starts, stops or edits anything.

  python -m scripts.queue_status_pt            # human-readable
  python -m scripts.queue_status_pt --json     # machine-readable
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
E5_LOG = ROOT / "output/pt_c1/e5.log"
E6_QUEUE_LOG = ROOT / "output/pt_e6_queue.log"
E8_LOG = ROOT / "output/pt_e8.log"
E8_REPORT = ROOT / "output/pt_e8/E8_DEV_REPORT.json"
E6_CACHE = ROOT / "output/pt_e6/cache.jsonl"
E6_SMOKE_REPORT = ROOT / "output/pt_e6_smoke/E6_REPORT.json"
E6_REPORT = ROOT / "output/pt_e6/E6_REPORT.json"
E5_RUNS = ("e5_prefix_d05", "e5_prefix_d03", "e5_prefix_d0")
E6_VIDEOS = 500
STALE_MIN = 25  # a training log silent this long is suspicious (epochs take ~12 min)
# dev reference for E5: mean of 3 seeds of the chosen C1 config (main), see output/pt_c1/SEEDS_SUMMARY.json
REF_LS_METEOR, REF_GAP_METEOR = 11.42, 5.04
ALERT_RE = re.compile(r"Traceback|FAILED|Error|CUDA out of memory|rc=[1-9]")


def _tail(path: Path, n: int = 4) -> list[str]:
    if not path.exists():
        return []
    return [ln for ln in path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()][-n:]


def _minutes_since_write(path: Path) -> float | None:
    return round((time.time() - path.stat().st_mtime) / 60, 1) if path.exists() else None


def _alerts(path: Path) -> list[str]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return [f"{path.name}: {ln.strip()[:160]}" for ln in lines if ALERT_RE.search(ln)][-5:]


def e5_runs() -> list[dict]:
    out = []
    for name in E5_RUNS:
        run = ROOT / "output/pt_c1" / name
        hist = run / "history.json"
        rows = json.loads(hist.read_text(encoding="utf-8")) if hist.exists() else []
        out.append({
            "run": name,
            "state": "done" if (run / "result.json").exists() else ("running" if (run / "train.log").exists() else "pending"),
            "epochs": [{"epoch": r["epoch"], "ls_meteor": r["ls_meteor"], "gap_meteor": r["gap_meteor"],
                        "noprefix_ls_meteor": r.get("noprefix_ls_meteor"),
                        "noprefix_gap_meteor": r.get("noprefix_gap_meteor"),
                        "prefix_copy": r.get("train_prefix_copy"), "eligible": r.get("eligible")} for r in rows],
            "log_minutes_since_write": _minutes_since_write(run / "train.log"),
            "alerts": _alerts(run / "train.log"),
        })
    return out


def e6_progress() -> dict:
    done = sum(1 for ln in E6_CACHE.read_text(encoding="utf-8").splitlines() if ln.strip()) if E6_CACHE.exists() else 0
    return {"smoke_done": E6_SMOKE_REPORT.exists(), "videos_done": done, "videos_total": E6_VIDEOS,
            "report_done": E6_REPORT.exists(), "cache_minutes_since_write": _minutes_since_write(E6_CACHE)}


def gpu() -> str:
    try:
        res = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=20, check=False)
        return res.stdout.strip() or res.stderr.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return f"nvidia-smi unavailable: {exc}"


def phase(e5_tail: list[str], e6_tail: list[str]) -> str:
    joined_e6 = "\n".join(e6_tail)
    if "e6 done" in joined_e6:
        return "all done"
    if "full run" in joined_e6:
        return "E6 full run (500 videos)"
    if "smoke" in joined_e6:
        return "E6 smoke (2 videos)"
    if "e8" in joined_e6:
        return "E8 dev eval"
    if any("e5 done" in ln for ln in e5_tail):
        return "between E5 and E8"
    return "E5 training"


def collect() -> dict:
    e5_tail, e6_tail = _tail(E5_LOG), _tail(E6_QUEUE_LOG)
    runs = e5_runs()
    alerts = _alerts(E5_LOG) + _alerts(E6_QUEUE_LOG) + _alerts(E8_LOG) + [a for r in runs for a in r["alerts"]]
    stale = [r["run"] for r in runs if r["state"] == "running" and (r["log_minutes_since_write"] or 0) > STALE_MIN]
    return {"time": time.strftime("%Y-%m-%d %H:%M"), "phase": phase(e5_tail, e6_tail), "gpu": gpu(),
            "e5_queue_tail": e5_tail, "e6_queue_tail": e6_tail, "e5_runs": runs,
            "e5_reference_dev": {"ls_meteor": REF_LS_METEOR, "gap_meteor": REF_GAP_METEOR},
            "e8_report_done": E8_REPORT.exists(), "e6": e6_progress(),
            "alerts": alerts, "stale_runs": stale}


def render(s: dict) -> str:
    lines = [f"[{s['time']}] phase: {s['phase']} | GPU {s['gpu']}"]
    lines.append(f"E5 dev reference (C1 main, 3 seeds): LS-METEOR {REF_LS_METEOR}, gap METEOR +{REF_GAP_METEOR}")
    for r in s["e5_runs"]:
        lines.append(f"  {r['run']}: {r['state']}")
        for e in r["epochs"]:
            lines.append(f"    ep{e['epoch']}: prefix METEOR {e['ls_meteor']} gap {e['gap_meteor']} | "
                         f"no-prefix METEOR {e['noprefix_ls_meteor']} gap {e['noprefix_gap_meteor']}")
    e6 = s["e6"]
    lines.append(f"E8 report: {'done' if s['e8_report_done'] else 'not yet'} | E6 smoke: "
                 f"{'done' if e6['smoke_done'] else 'not yet'} | E6 videos {e6['videos_done']}/{e6['videos_total']}")
    lines.append("queue tail: " + " / ".join(s["e5_queue_tail"][-2:] + s["e6_queue_tail"][-2:]))
    lines.append("ALERTS: " + ("; ".join(s["alerts"]) if s["alerts"] else "none"))
    if s["stale_runs"]:
        lines.append(f"STALE (log silent > {STALE_MIN} min): {', '.join(s['stale_runs'])}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    status = collect()
    print(json.dumps(status, indent=1) if args.json else render(status), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
