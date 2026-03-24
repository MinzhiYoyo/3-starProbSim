from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from io_utils import (
    build_prob_vs_cost_rows,
    build_prob_vs_refresh_rows,
    build_results_rows,
    get_env_metadata,
    make_run_dir,
    write_csv,
    write_metadata_csv,
)
from methods import Scenario, compute_q, run_method
from stats_utils import Measure


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="auto_chess_sim")
    p.add_argument("--rand", type=int, default=0)
    p.add_argument("--method", type=str, required=True, choices=["binom", "markov", "mc", "dp"])
    p.add_argument("-p", dest="p_fee", type=float, required=True)
    p.add_argument("-n", dest="n_target", type=int, required=True)
    p.add_argument("-N", dest="N_fee", type=int, required=True)
    p.add_argument("-m", dest="m_need", type=int, required=True)
    p.add_argument("-i", dest="i_cost", type=int, required=True, choices=[1, 2, 3])
    p.add_argument("--max", dest="max_refresh", type=int, default=100)
    p.add_argument("--trials", dest="trials", type=int, default=100000)
    p.add_argument("--GPU", dest="use_gpu", action="store_true")
    return p.parse_args()


def _p_maybe_percent(x: float) -> tuple[float, bool]:
    if x > 1.0:
        return x / 100.0, True
    return x, False


def _threshold_refresh(refreshes: list[int], p_success: list[float], threshold: float, default_value: int) -> tuple[int, bool]:
    for d, p in zip(refreshes, p_success, strict=True):
        if p >= threshold:
            return int(d), True
    return int(default_value), False


def _notes_cn() -> dict[str, str]:
    return {
        "method": "方案名称",
        "rand_seed": "随机数种子",
        "p_fee": "费用层刷新概率(0-1)",
        "p_fee_input_was_percent": "输入p是否为百分数并自动转换",
        "n_target": "目标棋子卡池剩余数量",
        "N_fee": "费用层卡池剩余总数量",
        "m_need": "还需要目标棋子数量",
        "i_cost": "棋子费用(1/2/3)",
        "max_refresh": "最大刷新次数",
        "trials": "蒙特卡罗试验次数",
        "slots": "商店格子数",
        "refresh_cost": "刷新费用",
        "buy_cost": "购买费用",
        "use_gpu": "是否启用GPU",
        "device": "实际计算设备",
        "q": "单格命中概率(近似)",
        "python_version": "Python版本",
        "platform": "平台标识",
        "runtime_ms": "核心算法运行时间(ms)",
        "cpu_peak_kb": "CPU峰值内存(KB)",
        "gpu_peak_bytes": "GPU峰值显存(bytes)",
        "D50": "达到50%成功率的最小刷新次数",
        "D80": "达到80%成功率的最小刷新次数",
        "D90": "达到90%成功率的最小刷新次数",
        "reach50": "是否在max内达到50%",
        "reach80": "是否在max内达到80%",
        "reach90": "是否在max内达到90%",
        "best_refresh": "最佳刷新次数(定义为D80)",
        "second_best_refresh": "次佳刷新次数(定义为D50)",
        "p_success_at_max": "最大刷新次数时成功概率",
    }


def main() -> None:
    args = _parse_args()
    p_fee, was_percent = _p_maybe_percent(float(args.p_fee))
    slots = 5
    refresh_cost = 2
    buy_cost = int(args.i_cost)

    if args.use_gpu:
        import torch

        assert torch.cuda.is_available()
        device = "cuda"
    else:
        device = "cpu"

    scenario = Scenario(
        method=args.method,
        rand_seed=int(args.rand),
        p_fee=float(p_fee),
        n_target=int(args.n_target),
        N_fee=int(args.N_fee),
        m_need=int(args.m_need),
        i_cost=int(args.i_cost),
        max_refresh=int(args.max_refresh),
        trials=int(args.trials),
        slots=int(slots),
        refresh_cost=int(refresh_cost),
        use_gpu=bool(args.use_gpu),
    )

    output_root = Path("output")
    run_dir = make_run_dir(output_root)

    with Measure(use_gpu=bool(args.use_gpu)) as m:
        curve = run_method(scenario)
    stats = m.finish()

    q = compute_q(scenario.p_fee, scenario.n_target, scenario.N_fee)

    d50, r50 = _threshold_refresh(curve.refreshes, curve.p_success, 0.5, scenario.max_refresh)
    d80, r80 = _threshold_refresh(curve.refreshes, curve.p_success, 0.8, scenario.max_refresh)
    d90, r90 = _threshold_refresh(curve.refreshes, curve.p_success, 0.9, scenario.max_refresh)

    prob_rows = build_prob_vs_refresh_rows(curve.refreshes, curve.p_success)
    cost_rows = build_prob_vs_cost_rows(curve.refreshes, curve.p_success, refresh_cost=refresh_cost, buy_cost=buy_cost, m_need=scenario.m_need)

    write_csv(run_dir / "prob_vs_refresh.csv", prob_rows, fieldnames=["refreshes", "p_success"])
    write_csv(run_dir / "prob_vs_cost.csv", cost_rows, fieldnames=["budget", "max_refreshes", "p_success"])

    metadata: dict[str, Any] = {}
    metadata.update(get_env_metadata())
    metadata.update(asdict(scenario))
    metadata["p_fee_input_was_percent"] = bool(was_percent)
    metadata["buy_cost"] = int(buy_cost)
    metadata["device"] = device
    metadata["q"] = float(q)
    write_metadata_csv(run_dir / "metadata.csv", metadata, notes_cn=_notes_cn())

    results: dict[str, Any] = {
        "runtime_ms": float(stats.runtime_ms),
        "cpu_peak_kb": int(stats.cpu_peak_kb),
        "gpu_peak_bytes": stats.gpu_peak_bytes if stats.gpu_peak_bytes is not None else "",
        "D50": int(d50),
        "D80": int(d80),
        "D90": int(d90),
        "reach50": bool(r50),
        "reach80": bool(r80),
        "reach90": bool(r90),
        "best_refresh": int(d80),
        "second_best_refresh": int(d50),
        "p_success_at_max": float(curve.p_success[-1] if curve.p_success else 0.0),
    }
    write_csv(run_dir / "results.csv", build_results_rows(results, notes_cn=_notes_cn()), fieldnames=["key", "value", "note_cn"])

    (run_dir / "run.json").write_text(json.dumps({"metadata": metadata, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

