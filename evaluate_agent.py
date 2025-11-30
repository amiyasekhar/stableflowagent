# evaluate_agent.py

import numpy as np
import torch
from typing import Callable

from env_stable_liquidity import StableLiquidityEnv
from models import ActorCriticNet
from heuristics import (
    make_hold_policy,
    make_equal_split_policy,
    make_yield_chasing_policy,
    make_naive_a_only_policy,
)

PolicyFn = Callable[[np.ndarray], int]


def load_rl_policy(model_path: str = "custom_ac_policy.pt") -> PolicyFn:
    """
    Load trained ActorCriticNet and wrap as policy_fn(obs)->action.
    """
    dummy_env = StableLiquidityEnv()
    obs_dim = dummy_env.observation_space.shape[0]
    n_actions = dummy_env.action_space.n

    net = ActorCriticNet(obs_dim, n_actions, hidden_dim=64)
    state_dict = torch.load(model_path, map_location="cpu")
    net.load_state_dict(state_dict)
    net.eval()

    def _policy(obs: np.ndarray) -> int:
        if not isinstance(obs, torch.Tensor):
            obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
        else:
            obs_t = obs.unsqueeze(0).to(torch.float32)
        with torch.no_grad():
            logits, _ = net.forward(obs_t)
            probs = torch.softmax(logits, dim=-1)
            if (not torch.isfinite(probs).all()) or (probs.sum() <= 0):
                n_act = probs.shape[-1]
                probs = torch.ones_like(probs) / n_act
            action = torch.argmax(probs, dim=-1)
        return int(action.item())

    return _policy


def run_policy(env: StableLiquidityEnv, policy_fn: PolicyFn, episodes: int = 20):
    episode_returns = []
    episode_drawdowns = []

    for _ in range(episodes):
        obs, _ = env.reset()
        done = False

        start_total = env.inv_a + env.inv_b
        max_total = start_total

        while not done:
            action = int(policy_fn(obs))
            obs, reward, terminated, truncated, info = env.step(action)
            total_val = info["total_value"]
            max_total = max(max_total, total_val)
            done = terminated or truncated

        final_total = env.inv_a + env.inv_b
        ep_ret = final_total - start_total
        dd = (max_total - final_total) / max_total if max_total > 0 else 0.0

        episode_returns.append(ep_ret)
        episode_drawdowns.append(dd)

    return np.array(episode_returns), np.array(episode_drawdowns)


def summarize(label, rets, dds):
    print(
        f"{label:12s} | "
        f"mean_ret={rets.mean():9.2f}  std_ret={rets.std():7.2f}  "
        f"mean_maxDD={dds.mean():5.3f}"
    )


def evaluate_in_regime(name: str, env_kwargs: dict, episodes: int = 30):
    print(f"\n=== Regime: {name} | env_kwargs={env_kwargs} ===")

    # RL policy
    env_rl = StableLiquidityEnv(**env_kwargs)
    rl_pol = load_rl_policy("custom_ac_policy.pt")
    rl_rets, rl_dds = run_policy(env_rl, rl_pol, episodes=episodes)

    # Heuristics
    env_hold = StableLiquidityEnv(**env_kwargs)
    hold_pol = make_hold_policy()
    hold_rets, hold_dds = run_policy(env_hold, hold_pol, episodes=episodes)

    env_eq = StableLiquidityEnv(**env_kwargs)
    eq_pol = make_equal_split_policy(threshold=0.6)
    eq_rets, eq_dds = run_policy(env_eq, eq_pol, episodes=episodes)

    env_yc = StableLiquidityEnv(**env_kwargs)
    yc_pol = make_yield_chasing_policy(spread_tolerance=0.01)
    yc_rets, yc_dds = run_policy(env_yc, yc_pol, episodes=episodes)

    env_naive = StableLiquidityEnv(**env_kwargs)
    naive_pol = make_naive_a_only_policy()
    naive_rets, naive_dds = run_policy(env_naive, naive_pol, episodes=episodes)

    print("Results over", episodes, "episodes:")
    summarize("RL agent", rl_rets, rl_dds)
    summarize("Hold", hold_rets, hold_dds)
    summarize("EqualSplit", eq_rets, eq_dds)
    summarize("YieldChase", yc_rets, yc_dds)
    summarize("NaiveAOnly", naive_rets, naive_dds)


def main():
    evaluate_in_regime("base", env_kwargs={}, episodes=30)
    evaluate_in_regime("high_fee", env_kwargs={"transfer_fee": 0.005}, episodes=30)
    evaluate_in_regime("short_episodes", env_kwargs={"episode_len": 90}, episodes=30)


if __name__ == "__main__":
    main()