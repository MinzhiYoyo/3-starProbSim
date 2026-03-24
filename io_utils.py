from __future__ import annotations

import csv
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable


def make_run_dir(output_root: Path) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    for idx in range(0, 1000):
        name = ts if idx == 0 else f"{ts}_{idx:02d}"
        run_dir = output_root / name
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
            return run_dir
        except FileExistsError:
            continue
    raise RuntimeError("Failed to create unique output directory")


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})


def write_metadata_csv(path: Path, metadata: dict[str, Any], notes_cn: dict[str, str]) -> None:
    rows = []
    for k in sorted(metadata.keys()):
        v = metadata[k]
        if isinstance(v, (dict, list, tuple)):
            v = json.dumps(v, ensure_ascii=False)
        rows.append({"key": k, "value": v, "note_cn": notes_cn.get(k, "")})
    write_csv(path, rows, fieldnames=["key", "value", "note_cn"])


def build_prob_vs_refresh_rows(refreshes: list[int], p_success: list[float]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for d, p in zip(refreshes, p_success, strict=True):
        rows.append({"refreshes": int(d), "p_success": float(p)})
    return rows


def build_prob_vs_cost_rows(
    refreshes: list[int],
    p_success: list[float],
    refresh_cost: int,
    buy_cost: int,
    m_need: int,
) -> list[dict[str, Any]]:
    min_budget = buy_cost * m_need
    rows: list[dict[str, Any]] = []
    for d, p in zip(refreshes, p_success, strict=True):
        budget = min_budget + refresh_cost * int(d)
        rows.append(
            {
                "budget": int(budget),
                "max_refreshes": int(d),
                "p_success": float(p),
            }
        )
    return rows


def build_results_rows(results: dict[str, Any], notes_cn: dict[str, str]) -> list[dict[str, Any]]:
    rows = []
    for k in sorted(results.keys()):
        v = results[k]
        if isinstance(v, (dict, list, tuple)):
            v = json.dumps(v, ensure_ascii=False)
        rows.append({"key": k, "value": v, "note_cn": notes_cn.get(k, "")})
    return rows


def get_env_metadata() -> dict[str, Any]:
    return {
        "python_version": os.sys.version.replace("\n", " "),
        "platform": os.name,
    }
