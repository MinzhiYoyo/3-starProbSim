from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt


MethodName = Literal["binom", "markov", "mc", "dp"]


@dataclass(frozen=True)
class RunData:
    run_dir: Path
    method: MethodName
    m_need: int
    runtime_ms: float
    refreshes: list[int]
    p_success: list[float]


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_prob_vs_refresh(path: Path) -> tuple[list[int], list[float]]:
    refreshes: list[int] = []
    p_success: list[float] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            refreshes.append(int(row["refreshes"]))
            p_success.append(float(row["p_success"]))
    if len(refreshes) == 0:
        raise ValueError(f"Empty prob_vs_refresh.csv: {path}")
    return refreshes, p_success


def _extract_method_m_runtime(run_json: dict[str, Any]) -> tuple[MethodName, int, float]:
    metadata = run_json.get("metadata", {})
    results = run_json.get("results", {})
    method = metadata.get("method")
    m_need = metadata.get("m_need")
    runtime_ms = results.get("runtime_ms")
    if method not in {"binom", "markov", "mc", "dp"}:
        raise ValueError(f"Invalid method in run.json: {method!r}")
    if not isinstance(m_need, int):
        raise ValueError(f"Invalid m_need in run.json: {m_need!r}")
    if not isinstance(runtime_ms, (int, float)):
        raise ValueError(f"Invalid runtime_ms in run.json: {runtime_ms!r}")
    return method, int(m_need), float(runtime_ms)


def _load_runs(output_root: Path) -> list[RunData]:
    if not output_root.exists():
        raise FileNotFoundError(f"output folder not found: {output_root}")
    run_dirs = [p for p in output_root.iterdir() if p.is_dir()]
    run_dirs.sort(key=lambda p: p.name)

    if len(run_dirs) != 8:
        raise ValueError(f"output must contain exactly 8 folders, got {len(run_dirs)}")

    runs: list[RunData] = []
    for d in run_dirs:
        run_json_path = d / "run.json"
        prob_path = d / "prob_vs_refresh.csv"
        if not run_json_path.exists():
            raise FileNotFoundError(f"Missing run.json: {run_json_path}")
        if not prob_path.exists():
            raise FileNotFoundError(f"Missing prob_vs_refresh.csv: {prob_path}")

        run_json = _read_json(run_json_path)
        method, m_need, runtime_ms = _extract_method_m_runtime(run_json)
        refreshes, p_success = _read_prob_vs_refresh(prob_path)
        runs.append(
            RunData(
                run_dir=d,
                method=method,
                m_need=m_need,
                runtime_ms=runtime_ms,
                refreshes=refreshes,
                p_success=p_success,
            )
        )

    return runs


def _group_runs(runs: list[RunData]) -> dict[int, dict[MethodName, RunData]]:
    grouped: dict[int, dict[MethodName, RunData]] = {}
    for r in runs:
        grouped.setdefault(r.m_need, {})
        if r.method in grouped[r.m_need]:
            raise ValueError(f"Duplicate method {r.method!r} for m={r.m_need} in {r.run_dir}")
        grouped[r.m_need][r.method] = r
    return grouped


def _method_sort_key(m: MethodName) -> int:
    order = {"binom": 0, "markov": 1, "dp": 2, "mc": 3}
    return order[m]


def _method_label(m: MethodName) -> str:
    return {"binom": "Binom", "markov": "Markov", "dp": "DP", "mc": "MC"}[m]


def _tab10_color_map() -> dict[MethodName, Any]:
    cmap = plt.get_cmap("tab10")
    return {"binom": cmap(0), "markov": cmap(1), "dp": cmap(2), "mc": cmap(3)}


def _configure_axis(ax: Any) -> None:
    ax.grid(True, linestyle="--", color="gray", alpha=0.3)
    ax.set_xlabel("Refreshes")
    ax.set_ylabel("Probability")
    ax.set_ylim(0.0, 1.0)


def _first_ge_point(xs: list[int], ys: list[float], threshold: float) -> tuple[int, float] | None:
    for x, y in zip(xs, ys, strict=True):
        if y >= threshold:
            return int(x), float(y)
    return None


def _plot_fig1(grouped: dict[int, dict[MethodName, RunData]], fig_dir: Path) -> None:
    colors = _tab10_color_map()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)

    for ax, m_need, title in [
        (axes[0], 6, "With One 2-star Card"),
        (axes[1], 3, "With Two 2-star Cards"),
    ]:
        if m_need not in grouped:
            raise ValueError(f"Missing m={m_need} runs")
        methods = sorted(grouped[m_need].keys(), key=_method_sort_key)
        if len(methods) != 4:
            raise ValueError(f"Expected 4 methods for m={m_need}, got {len(methods)}")
        for method in methods:
            r = grouped[m_need][method]
            ax.plot(r.refreshes, r.p_success, label=_method_label(method), color=colors[method], linewidth=1.0)
        ax.set_title(title)
        _configure_axis(ax)
        ax.legend()

    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "fig1.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def _plot_fig2(grouped: dict[int, dict[MethodName, RunData]], fig_dir: Path) -> None:
    colors = _tab10_color_map()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)

    for ax, m_need in [(axes[0], 6), (axes[1], 3)]:
        if m_need not in grouped or "dp" not in grouped[m_need]:
            raise ValueError(f"Missing dp runs for m={m_need}")
        r = grouped[m_need]["dp"]
        color = colors["dp"]
        ax.plot(r.refreshes, r.p_success, color=color, linewidth=1.0)

        for thr in [0.3, 0.5]:
            pt = _first_ge_point(r.refreshes, r.p_success, thr)
            if pt is None:
                continue
            x, y = pt
            ax.plot([x], [y], marker="*", color="red", markersize=10)
            ax.annotate(
                f"({x},{y*100:.2f}%)",
                xy=(x, y),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                ha="left",
                color="red",
                fontsize=9,
            )

        ax.set_title(f"DP curve ({'With Two 2-star Cards' if m_need == 3 else 'With One 2-star Card'})")
        _configure_axis(ax)
        # ax.legend()

    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "fig2.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def _write_runtime_txt(runs: list[RunData], fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for r in sorted(runs, key=lambda x: (x.m_need, _method_sort_key(x.method))):
        lines.append(f"method={r.method}\tm={r.m_need}\truntime_ms={r.runtime_ms:.6f}")
    (fig_dir / "runtime.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    output_root = Path("output")
    fig_dir = Path("figures")
    runs = _load_runs(output_root)
    grouped = _group_runs(runs)

    if set(grouped.keys()) != {3, 6}:
        raise ValueError(f"Expected m groups {{3,6}}, got {sorted(grouped.keys())}")

    _plot_fig1(grouped, fig_dir)
    _plot_fig2(grouped, fig_dir)
    _write_runtime_txt(runs, fig_dir)


if __name__ == "__main__":
    main()
