# heuristics.py

import numpy as np
from typing import Callable

PolicyFn = Callable[[np.ndarray], int]

# obs layout reminder:
# 0: price_a_norm
# 1: price_b_norm
# 2: spread_norm
# 3: frac_in_a
# 4: frac_in_b
# 5: yield_a
# 6: yield_b
# 7: volatility


def make_hold_policy() -> PolicyFn:
    """
    Heuristic 0: Never rebalance, just hold current allocation.
    """
    def _policy(obs: np.ndarray) -> int:
        return 0
    return _policy


def make_equal_split_policy(threshold: float = 0.6) -> PolicyFn:
    """
    Heuristic 1: Aim for ~50/50 split between A and B.
    If A has > threshold (e.g. 60%), move 10% A -> B.
    If A has < 1-threshold (e.g. 40%), move 10% B -> A.
    """
    def _policy(obs: np.ndarray) -> int:
        frac_a = float(obs[3])
        if frac_a > threshold:
            return 1  # A -> B
        elif frac_a < 1.0 - threshold:
            return 2  # B -> A
        return 0
    return _policy


def make_yield_chasing_policy(spread_tolerance: float = 0.01) -> PolicyFn:
    """
    Heuristic 2: Move towards the higher-yield venue if price spread is small.
    """
    def _policy(obs: np.ndarray) -> int:
        spread_norm = float(obs[2])
        y_a = float(obs[5])
        y_b = float(obs[6])

        if abs(spread_norm) < spread_tolerance:
            if y_b > y_a:
                return 1  # A -> B
            elif y_a > y_b:
                return 2  # B -> A
        return 0
    return _policy


def make_naive_a_only_policy() -> PolicyFn:
    """
    Heuristic 3 (weak baseline): Keep ~100% on A, never allocate to B.
    RL *should* beat this in most regimes.
    """
    def _policy(obs: np.ndarray) -> int:
        frac_a = float(obs[3])
        if frac_a < 0.99:
            return 2  # move B -> A
        return 0
    return _policy