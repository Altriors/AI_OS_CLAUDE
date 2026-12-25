"""CSV metric logging with crash tolerance."""
from __future__ import annotations

import csv
import io
import os
from pathlib import Path
from typing import Any, Dict, List, Sequence

from .io_utils import replace_with_retry

EPISODE_FIELDS = ["episode", "global_step", "return", "length", "success", "landed", "epsilon", "wall_time_s"]
TRAIN_FIELDS = ["global_step", "updates", "loss", "mean_q", "td_abs", "priority_kl", "grad_norm", "epsilon", "beta", "buffer_size", "steps_per_s"]
EVAL_FIELDS = ["global_step", "n_episodes", "mean_return", "std_return", "success_rate", "mean_length", "landed_rate", "returns"]


class CsvLogger:
    """Append-only CSV writer (header written once; each row flushed so an interruption loses at most one row)."""

    def __init__(self, path: Path, fields: Sequence[str]):
        self.path, self.fields = Path(path), list(fields)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = (not self.path.exists()) or self.path.stat().st_size == 0
        self._f = open(self.path, "a", newline="", encoding="utf-8")
        self._w = csv.DictWriter(self._f, fieldnames=self.fields, extrasaction="raise")
        if new:
            self._w.writeheader()
            self._f.flush()

    def write(self, row: Dict[str, Any]) -> None:
        self._w.writerow({k: row.get(k, "") for k in self.fields})
        self._f.flush()

    def close(self) -> None:
        if not self._f.closed:
            self._f.close()


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    """Read rows tolerantly: a final line without a trailing newline (interrupted write) is dropped."""
    path = Path(path)
    if not path.exists():
        return []
    with open(path, "r", newline="", encoding="utf-8") as f:
        text = f.read()
    if text and not text.endswith("\n"):
        text = text[: text.rfind("\n") + 1]  # discard the partial last line
    reader = csv.DictReader(io.StringIO(text, newline=""))
    fields = reader.fieldnames or []
    rows = []
    for r in reader:
        if None in r or any(r.get(k) is None for k in fields):
            continue  # malformed row
        rows.append(r)
    return rows


def truncate_csv_after_step(path: Path, step: int, step_col: str = "global_step") -> int:
    """Drop rows with step > ``step`` (used on resume so replayed progress is not duplicated). Returns rows kept."""
    path = Path(path)
    if not path.exists():
        return 0
    rows = read_csv_rows(path)
    with open(path, "r", newline="", encoding="utf-8") as f:
        fields = csv.DictReader(f).fieldnames or []
    kept = [r for r in rows if int(float(r[step_col])) <= step]
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(kept)
        f.flush()
        os.fsync(f.fileno())
    replace_with_retry(tmp, path)  # a reader of the CSV (the monitor) must not make a resume fail
    return len(kept)
