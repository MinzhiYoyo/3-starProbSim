from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal


MethodName = Literal["binom", "markov", "mc", "dp"]


@dataclass(frozen=True)
class Scenario:
    method: MethodName
    rand_seed: int
    p_fee: float
    n_target: int
    N_fee: int
    m_need: int
    i_cost: int
    max_refresh: int
    trials: int
    slots: int
    refresh_cost: int
    use_gpu: bool


@dataclass(frozen=True)
class Curve:
    refreshes: list[int]
    p_success: list[float]


def compute_q(p_fee: float, n_target: int, N_fee: int) -> float:
    if p_fee <= 0.0:
        return 0.0
    if n_target <= 0:
        return 0.0
    if N_fee <= 0:
        return 0.0
    q = p_fee * (n_target / N_fee)
    if q <= 0.0:
        return 0.0
    return min(1.0, q)


def _validate_scenario(s: Scenario) -> None:
    if s.method not in {"binom", "markov", "mc", "dp"}:
        raise ValueError(f"Unknown method: {s.method}")
    if not (0.0 <= s.p_fee <= 1.0):
        raise ValueError("p_fee must be in [0, 1]")
    if s.n_target < 0:
        raise ValueError("n_target must be >= 0")
    if s.N_fee < 0:
        raise ValueError("N_fee must be >= 0")
    if s.N_fee > 0 and s.n_target > s.N_fee:
        raise ValueError("n_target must be <= N_fee")
    if s.m_need < 0:
        raise ValueError("m_need must be >= 0")
    if s.i_cost not in {1, 2, 3}:
        raise ValueError("i_cost must be one of 1, 2, 3")
    if s.max_refresh < 0:
        raise ValueError("max_refresh must be >= 0")
    if s.trials <= 0:
        raise ValueError("trials must be > 0")
    if s.slots <= 0:
        raise ValueError("slots must be > 0")
    if s.refresh_cost <= 0:
        raise ValueError("refresh_cost must be > 0")


def run_method(s: Scenario) -> Curve:
    _validate_scenario(s)
    if s.m_need == 0:
        return Curve(refreshes=list(range(s.max_refresh + 1)), p_success=[1.0] * (s.max_refresh + 1))

    if s.method == "binom":
        return curve_binom_slots(s)
    if s.method == "markov":
        return curve_markov(s)
    if s.method == "dp":
        return curve_dp(s)
    if s.method == "mc":
        return curve_mc(s)
    raise ValueError(f"Unsupported method: {s.method}")


def curve_binom_slots(s: Scenario) -> Curve:
    q = compute_q(s.p_fee, s.n_target, s.N_fee)
    refreshes = list(range(s.max_refresh + 1))
    if q == 0.0:
        return Curve(refreshes=refreshes, p_success=[0.0] * len(refreshes))

    if s.use_gpu:
        return _curve_binom_slots_torch(s, q)
    return _curve_binom_slots_math(s, q)


def _curve_binom_slots_math(s: Scenario, q: float) -> Curve:
    refreshes = list(range(s.max_refresh + 1))
    p_success: list[float] = []
    for d in refreshes:
        t = s.slots * d
        if t < s.m_need:
            p_success.append(0.0)
            continue
        cdf = 0.0
        for k in range(0, s.m_need):
            cdf += math.comb(t, k) * (q**k) * ((1.0 - q) ** (t - k))
        p_success.append(max(0.0, min(1.0, 1.0 - cdf)))
    return Curve(refreshes=refreshes, p_success=p_success)


def _curve_binom_slots_torch(s: Scenario, q: float) -> Curve:
    import torch

    device = torch.device("cuda")
    q_t = torch.tensor(float(q), device=device, dtype=torch.float64)
    one_minus_q = 1.0 - q_t

    refreshes = list(range(s.max_refresh + 1))
    p_success: list[float] = []

    for d in refreshes:
        t = s.slots * d
        if t < s.m_need:
            p_success.append(0.0)
            continue
        if q == 1.0:
            p_success.append(1.0)
            continue

        t_t = torch.tensor(float(t), device=device, dtype=torch.float64)
        cdf = torch.zeros((), device=device, dtype=torch.float64)
        for k in range(0, s.m_need):
            k_t = torch.tensor(float(k), device=device, dtype=torch.float64)
            log_choose = torch.lgamma(t_t + 1.0) - torch.lgamma(k_t + 1.0) - torch.lgamma(t_t - k_t + 1.0)
            log_p = log_choose + k_t * torch.log(q_t) + (t_t - k_t) * torch.log(one_minus_q)
            cdf = cdf + torch.exp(log_p)
        p = (1.0 - cdf).clamp(0.0, 1.0).item()
        p_success.append(float(p))

    return Curve(refreshes=refreshes, p_success=p_success)


def curve_markov(s: Scenario) -> Curve:
    q = compute_q(s.p_fee, s.n_target, s.N_fee)
    refreshes = list(range(s.max_refresh + 1))
    if q == 0.0:
        return Curve(refreshes=refreshes, p_success=[0.0] * len(refreshes))

    if s.use_gpu:
        return _curve_markov_torch(s, q)
    return _curve_markov_python(s, q)


def _p_hits_binom(slots: int, q: float) -> list[float]:
    p_hits: list[float] = []
    if q <= 0.0:
        return [1.0] + [0.0] * slots
    if q >= 1.0:
        return [0.0] * slots + [1.0]
    for h in range(slots + 1):
        p_hits.append(math.comb(slots, h) * (q**h) * ((1.0 - q) ** (slots - h)))
    ssum = sum(p_hits)
    if ssum > 0:
        p_hits = [v / ssum for v in p_hits]
    return p_hits


def _curve_markov_python(s: Scenario, q: float) -> Curve:
    p_hits = _p_hits_binom(s.slots, q)
    vec = [0.0] * (s.m_need + 1)
    vec[s.m_need] = 1.0
    refreshes = list(range(s.max_refresh + 1))
    p_success: list[float] = [0.0]

    for _ in range(1, s.max_refresh + 1):
        new_vec = [0.0] * (s.m_need + 1)
        for need in range(0, s.m_need + 1):
            prob = vec[need]
            if prob == 0.0:
                continue
            if need == 0:
                new_vec[0] += prob
                continue
            for h, ph in enumerate(p_hits):
                new_need = need - h
                if new_need <= 0:
                    new_vec[0] += prob * ph
                else:
                    new_vec[new_need] += prob * ph
        vec = new_vec
        p_success.append(max(0.0, min(1.0, vec[0])))

    return Curve(refreshes=refreshes, p_success=p_success)


def _curve_markov_torch(s: Scenario, q: float) -> Curve:
    import torch

    device = torch.device("cuda")
    q_t = torch.tensor(float(q), device=device, dtype=torch.float64)
    slots = int(s.slots)
    hs = torch.arange(0, slots + 1, device=device, dtype=torch.float64)
    log_choose = torch.lgamma(torch.tensor(float(slots + 1), device=device, dtype=torch.float64)) - torch.lgamma(hs + 1.0) - torch.lgamma(
        torch.tensor(float(slots + 1), device=device, dtype=torch.float64) - hs
    )
    log_p = log_choose + hs * torch.log(q_t) + (torch.tensor(float(slots), device=device, dtype=torch.float64) - hs) * torch.log(1.0 - q_t)
    p_hits = torch.exp(log_p)
    p_hits = p_hits / p_hits.sum()

    vec = torch.zeros((s.m_need + 1,), device=device, dtype=torch.float64)
    vec[s.m_need] = 1.0
    p_success: list[float] = [0.0]

    for _ in range(1, s.max_refresh + 1):
        new_vec = torch.zeros_like(vec)
        new_vec[0] = vec[0]
        for need in range(1, s.m_need + 1):
            prob = vec[need]
            if prob.item() == 0.0:
                continue
            hs_int = torch.arange(0, slots + 1, device=device, dtype=torch.int64)
            new_need = need - hs_int
            to_zero_mask = new_need <= 0
            if to_zero_mask.any():
                new_vec[0] = new_vec[0] + prob * p_hits[to_zero_mask].sum()
            keep_mask = ~to_zero_mask
            if keep_mask.any():
                idx = new_need[keep_mask].to(torch.int64)
                new_vec.index_add_(0, idx, prob * p_hits[keep_mask])
        vec = new_vec
        p_success.append(float(vec[0].clamp(0.0, 1.0).item()))

    return Curve(refreshes=list(range(s.max_refresh + 1)), p_success=p_success)


def curve_dp(s: Scenario) -> Curve:
    q = compute_q(s.p_fee, s.n_target, s.N_fee)
    refreshes = list(range(s.max_refresh + 1))
    if q == 0.0:
        return Curve(refreshes=refreshes, p_success=[0.0] * len(refreshes))

    if s.use_gpu:
        return _curve_dp_torch(s, q)
    return _curve_dp_python(s, q)


def _curve_dp_python(s: Scenario, q: float) -> Curve:
    p_hits = _p_hits_binom(s.slots, q)
    dp = [0.0] * (s.m_need + 1)
    dp[0] = 1.0
    p_success: list[float] = [0.0]

    for _ in range(1, s.max_refresh + 1):
        new_dp = [0.0] * (s.m_need + 1)
        for got in range(0, s.m_need + 1):
            prob = dp[got]
            if prob == 0.0:
                continue
            for h, ph in enumerate(p_hits):
                new_got = got + h
                if new_got >= s.m_need:
                    new_dp[s.m_need] += prob * ph
                else:
                    new_dp[new_got] += prob * ph
        dp = new_dp
        p_success.append(max(0.0, min(1.0, dp[s.m_need])))

    return Curve(refreshes=list(range(s.max_refresh + 1)), p_success=p_success)


def _curve_dp_torch(s: Scenario, q: float) -> Curve:
    import torch

    device = torch.device("cuda")
    q_t = torch.tensor(float(q), device=device, dtype=torch.float64)
    slots = int(s.slots)
    hs = torch.arange(0, slots + 1, device=device, dtype=torch.float64)
    log_choose = torch.lgamma(torch.tensor(float(slots + 1), device=device, dtype=torch.float64)) - torch.lgamma(hs + 1.0) - torch.lgamma(
        torch.tensor(float(slots + 1), device=device, dtype=torch.float64) - hs
    )
    log_p = log_choose + hs * torch.log(q_t) + (torch.tensor(float(slots), device=device, dtype=torch.float64) - hs) * torch.log(1.0 - q_t)
    p_hits = torch.exp(log_p)
    p_hits = p_hits / p_hits.sum()

    dp = torch.zeros((s.m_need + 1,), device=device, dtype=torch.float64)
    dp[0] = 1.0
    p_success: list[float] = [0.0]

    for _ in range(1, s.max_refresh + 1):
        new_dp = torch.zeros_like(dp)
        for got in range(0, s.m_need + 1):
            prob = dp[got]
            if prob.item() == 0.0:
                continue
            for h in range(0, slots + 1):
                new_got = got + h
                if new_got >= s.m_need:
                    new_dp[s.m_need] = new_dp[s.m_need] + prob * p_hits[h]
                else:
                    new_dp[new_got] = new_dp[new_got] + prob * p_hits[h]
        dp = new_dp
        p_success.append(float(dp[s.m_need].clamp(0.0, 1.0).item()))

    return Curve(refreshes=list(range(s.max_refresh + 1)), p_success=p_success)


def curve_mc(s: Scenario) -> Curve:
    if s.use_gpu:
        return _curve_mc_torch(s)
    return _curve_mc_numpy(s)


def _curve_mc_numpy(s: Scenario) -> Curve:
    import numpy as np

    rng = np.random.default_rng(int(s.rand_seed))
    n = np.full((s.trials,), int(s.n_target), dtype=np.int64)
    N = np.full((s.trials,), int(s.N_fee), dtype=np.int64)
    need = np.full((s.trials,), int(s.m_need), dtype=np.int64)
    success_refresh = np.full((s.trials,), int(s.max_refresh), dtype=np.int64)
    active = need > 0

    for d in range(1, s.max_refresh + 1):
        if not active.any():
            break
        for _ in range(s.slots):
            active = need > 0
            if not active.any():
                break

            fee_hit = rng.random(size=s.trials) < s.p_fee
            fee_hit = fee_hit & active & (N > 0)
            if not fee_hit.any():
                continue

            prob_target = np.zeros((s.trials,), dtype=np.float64)
            valid = fee_hit & (N > 0) & (n > 0)
            prob_target[valid] = n[valid] / N[valid]

            target_hit = rng.random(size=s.trials) < prob_target
            target_hit = target_hit & fee_hit & (n > 0)

            N[fee_hit] -= 1
            n[target_hit] -= 1
            need[target_hit] -= 1

        newly_done = (need <= 0) & (success_refresh == s.max_refresh)
        success_refresh[newly_done] = d

    refreshes = list(range(s.max_refresh + 1))
    p_success = [0.0]
    for d in range(1, s.max_refresh + 1):
        p_success.append(float(np.mean(success_refresh <= d)))
    return Curve(refreshes=refreshes, p_success=p_success)


def _curve_mc_torch(s: Scenario) -> Curve:
    import torch

    assert torch.cuda.is_available()
    device = torch.device("cuda")
    torch.manual_seed(int(s.rand_seed))

    n = torch.full((s.trials,), int(s.n_target), device=device, dtype=torch.int64)
    N = torch.full((s.trials,), int(s.N_fee), device=device, dtype=torch.int64)
    need = torch.full((s.trials,), int(s.m_need), device=device, dtype=torch.int64)
    success_refresh = torch.full((s.trials,), int(s.max_refresh), device=device, dtype=torch.int64)

    p_fee = torch.tensor(float(s.p_fee), device=device, dtype=torch.float32)

    for d in range(1, s.max_refresh + 1):
        if (need > 0).sum().item() == 0:
            break
        for _ in range(s.slots):
            active = need > 0
            if active.sum().item() == 0:
                break

            fee_rand = torch.rand((s.trials,), device=device)
            fee_hit = (fee_rand < p_fee) & active & (N > 0)
            if fee_hit.sum().item() == 0:
                continue

            prob_target = torch.zeros((s.trials,), device=device, dtype=torch.float32)
            valid = fee_hit & (n > 0) & (N > 0)
            if valid.sum().item() > 0:
                prob_target[valid] = (n[valid].to(torch.float32) / N[valid].to(torch.float32)).clamp(0.0, 1.0)

            target_rand = torch.rand((s.trials,), device=device)
            target_hit = (target_rand < prob_target) & fee_hit & (n > 0)

            N = N - fee_hit.to(torch.int64)
            n = n - target_hit.to(torch.int64)
            need = need - target_hit.to(torch.int64)

        newly_done = (need <= 0) & (success_refresh == s.max_refresh)
        if newly_done.sum().item() > 0:
            success_refresh[newly_done] = int(d)

    refreshes = list(range(s.max_refresh + 1))
    p_success: list[float] = [0.0]
    for d in range(1, s.max_refresh + 1):
        p = (success_refresh <= d).to(torch.float32).mean().item()
        p_success.append(float(p))
    return Curve(refreshes=refreshes, p_success=p_success)

