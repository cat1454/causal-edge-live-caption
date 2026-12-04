"""Optional Weights & Biases logging for the training scripts (stage 1, stage 2).

Enabled only on rank 0, with `WANDB_API_KEY` in the environment and the `wandb` package importable; otherwise
every call is a no-op and one `[WANDB] disabled: <reason>` line is printed. Any wandb error disables logging for
the rest of the run instead of interrupting training. The key is read by wandb from the environment only: it is
never printed, logged as config, or written to disk by this module.

A resumed Kaggle session continues the same wandb run through `<run_dir>/wandb_run_id.txt`, which lives in the
trainer's output dir and is carried to the next session with the rest of the training state.

Lives in `scripts/` on purpose: `online_lvc_v2/` stays free of third-party imports.
"""

from __future__ import annotations

import importlib
import math
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any

KEY_ENV = "WANDB_API_KEY"
RUN_ID_FILE = "wandb_run_id.txt"
COLLAPSE_UNIQ = 0.05  # unique-caption ratio below this on a dev split = one sentence for (almost) every clip
UNIQ_KEYS = ("val_char_uniq", "val_cctv_uniq")
NO_BEST_PATIENCE = 5  # epochs without a new best checkpoint
FALLING_EPOCHS = 3  # consecutive drops of the dev selection score
MAX_SAMPLES = 12
OK_STATUSES = ("finished", "paused")
_FRACTION = re.compile(r"(\d+)/(\d+)")


@dataclass(frozen=True)
class Alert:
    title: str
    text: str
    level: str = "WARN"


def _finite_or_none(v: Any) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def epoch_alerts(history: Sequence[dict[str, Any]]) -> list[Alert]:
    """Warnings worth a push notification, judged from the epoch history so far (last row = current epoch)."""
    if not history:
        return []
    row, ep = history[-1], history[-1].get("epoch")
    alerts: list[Alert] = []
    bad_loss = [k for k, v in row.items() if k.startswith("train_") and (x := _finite_or_none(v)) is not None
                and not math.isfinite(x)]
    if bad_loss:
        alerts.append(Alert("Non-finite loss", f"epoch {ep}: {', '.join(bad_loss)} not finite", "ERROR"))
    low = {k: row[k] for k in UNIQ_KEYS if (x := _finite_or_none(row.get(k))) is not None and 0 < x < COLLAPSE_UNIQ}
    if low:
        alerts.append(Alert("Mode collapse", f"epoch {ep}: unique-caption ratio {low} < {COLLAPSE_UNIQ}"))
    recent = history[-NO_BEST_PATIENCE:]
    if len(history) > NO_BEST_PATIENCE and not any(r.get("is_best") for r in recent):
        alerts.append(Alert("No new best", f"epoch {ep}: no new best checkpoint for {NO_BEST_PATIENCE} epochs"))
    scores = [_finite_or_none(r.get("score")) for r in history[-(FALLING_EPOCHS + 1):]]
    if len(scores) == FALLING_EPOCHS + 1 and None not in scores and all(b < a for a, b in pairwise(scores)):
        alerts.append(Alert("Dev score falling", f"epoch {ep}: dev score fell {FALLING_EPOCHS} epochs in a row"))
    return alerts


def _metrics(row: dict[str, Any]) -> dict[str, float]:
    """Numeric row fields; booleans as 0/1 and "a/b" counts (e.g. silence 18/24) as a ratio."""
    out: dict[str, float] = {}
    for k, v in row.items():
        if k == "epoch" or v is None:
            continue
        if isinstance(v, bool):
            out[k] = int(v)
        elif isinstance(v, (int, float)):
            out[k] = v
        elif isinstance(v, str) and (m := _FRACTION.fullmatch(v)) and int(m.group(2)) > 0:
            out[k] = int(m.group(1)) / int(m.group(2))
    return out


def safe_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run arguments as wandb-friendly values (paths and other objects become strings)."""
    def conv(v: Any) -> Any:
        if v is None or isinstance(v, (str, int, float, bool)):
            return v
        if isinstance(v, (list, tuple)):
            return [conv(x) for x in v]
        if isinstance(v, dict):
            return {str(k): conv(x) for k, x in v.items()}
        return str(v)
    return {str(k): conv(v) for k, v in cfg.items()}


@dataclass
class RunLogger:
    run: Any = None
    reason: str = ""
    wandb: Any = None
    _sent: set[str] = field(default_factory=set)

    @property
    def enabled(self) -> bool:
        return self.run is not None

    def _fail(self, exc: BaseException) -> None:
        print(f"[WANDB] logging error ({type(exc).__name__}); disabled for the rest of this run", flush=True)
        self.run, self.reason = None, f"error: {type(exc).__name__}"

    def log_epoch(self, row: dict[str, Any], *, history: Sequence[dict[str, Any]] | None = None,
                  extra: dict[str, float] | None = None, samples: Sequence[dict[str, Any]] | None = None) -> None:
        if not self.enabled:
            return
        data: dict[str, Any] = {**_metrics(row), **(extra or {}), "epoch": int(row["epoch"])}
        table = self._samples_table(samples)
        if table is not None:
            data["dev/samples"] = table
        try:
            # x-axis is the "epoch" metric (define_metric), not wandb's step: a session resumed from an older
            # saved state re-logs earlier epochs instead of having them silently dropped as non-monotonic steps
            self.run.log(data)
        except Exception as exc:  # noqa: BLE001 - logging must never stop training
            self._fail(exc)
            return
        for a in epoch_alerts(history or []):
            self.alert(a.title, a.text, a.level)

    def _samples_table(self, samples: Sequence[dict[str, Any]] | None) -> Any:
        if not samples or self.wandb is None:
            return None
        try:
            return self.wandb.Table(
                columns=["reference", "prediction"],
                data=[[str((s.get("refs") or [""])[0]), str(s.get("pred", ""))] for s in samples[:MAX_SAMPLES]])
        except Exception as exc:  # noqa: BLE001 - a bad sample table must not stop the metrics
            print(f"[WANDB] sample table skipped ({type(exc).__name__})", flush=True)
            return None

    def alert(self, title: str, text: str, level: str = "WARN") -> None:
        if not self.enabled or title in self._sent:
            return
        try:
            self.run.alert(title=title, text=text, level=level)
            self._sent.add(title)
        except Exception as exc:  # noqa: BLE001
            self._fail(exc)

    def finish(self, status: str, summary: dict[str, Any] | None = None) -> None:
        """Close the run; "finished"/"paused" end successfully, anything else is marked failed in wandb."""
        if not self.enabled:
            return
        try:
            self.run.summary.update({"status": status, **(summary or {})})
            self.run.finish(exit_code=0 if status in OK_STATUSES else 1)
        except Exception as exc:  # noqa: BLE001
            self._fail(exc)
        self.run = None

    def crashed(self, stage: str, exc: BaseException) -> None:
        """Training is about to re-raise: push an error alert (not for a manual Ctrl-C) and close the run."""
        if isinstance(exc, KeyboardInterrupt):
            self.finish("interrupted")
            return
        self.alert("Training crashed", f"{stage}: {type(exc).__name__}", "ERROR")
        self.finish("crashed")


def _disabled(reason: str) -> RunLogger:
    print(f"[WANDB] disabled: {reason}", flush=True)
    return RunLogger(run=None, reason=reason)


def _previous_run_id(id_path: Path, resume: bool) -> str | None:
    """The run to continue: only when the trainer itself resumes (a fresh start in a reused dir gets a new run)."""
    if not resume:
        return None
    try:
        return id_path.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def start_run(*, project: str, name: str, config: dict[str, Any], run_dir: Path, is_main: bool = True,
              resume: bool = False, group: str | None = None, tags: Sequence[str] = ()) -> RunLogger:
    """Start a wandb run, or continue the one in `run_dir/wandb_run_id.txt` when `resume`; a disabled no-op
    logger if wandb is unavailable. Never raises."""
    if not is_main:
        return RunLogger(run=None, reason="non-main rank")
    if not os.environ.get(KEY_ENV):
        return _disabled(f"no {KEY_ENV} set")
    try:
        wandb = importlib.import_module("wandb")
    except ImportError:
        return _disabled("wandb not installed")
    id_path = Path(run_dir) / RUN_ID_FILE
    prev_id = _previous_run_id(id_path, resume)
    try:
        run = wandb.init(project=project, name=name, id=prev_id, resume="allow", config=config,
                         group=group, tags=list(tags))
        run.define_metric("epoch")
        run.define_metric("*", step_metric="epoch")
    except Exception as exc:  # noqa: BLE001
        return _disabled(f"init failed: {type(exc).__name__}")
    try:
        id_path.parent.mkdir(parents=True, exist_ok=True)
        id_path.write_text(str(run.id), encoding="utf-8")
    except OSError as exc:
        print(f"[WANDB] could not save run id ({type(exc).__name__}): a resumed session will start a new run",
              flush=True)
    print(f"[WANDB] {'resumed' if prev_id else 'started'} run {run.id}: {run.url}", flush=True)
    return RunLogger(run=run, reason="", wandb=wandb)
