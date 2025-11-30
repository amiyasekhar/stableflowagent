# env_stable_liquidity.py

import gymnasium as gym
from gymnasium import spaces
import numpy as np


class StableLiquidityEnv(gym.Env):
    """
    Simulated stablecoin treasury allocator across two venues (A, B).

    State (8-dim):
      0: price_a_norm      ~ price_a / 100_000
      1: price_b_norm      ~ price_b / 100_000
      2: spread_norm       ~ (price_b - price_a) / 1_000
      3: frac_in_a         ~ inv_a / (inv_a + inv_b)
      4: frac_in_b         ~ inv_b / (inv_a + inv_b)
      5: yield_a           ~ APY on A in [0, 0.20]
      6: yield_b           ~ APY on B in [0, 0.20]
      7: volatility proxy  ~ |eps| from price dynamics

    Action space (Discrete(3)):
      0: hold (no rebalance)
      1: move 10% of total inventory A -> B
      2: move 10% of total inventory B -> A
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, episode_len: int = 365, transfer_fee: float = 0.001, base_capital: float = 1_000_000.0):
        super().__init__()
        self.episode_len = episode_len
        self.transfer_fee = transfer_fee
        self.base_capital = base_capital

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(8,),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(3)

        self.reset(seed=None)

    # ---------------- Core helpers ----------------

    def _get_obs(self):
        total = self.inv_a + self.inv_b

        # Numerical safety
        if not np.isfinite(total) or total <= 0.0:
            self.inv_a = max(self.inv_a, 0.0)
            self.inv_b = max(self.inv_b, 0.0)
            total = self.inv_a + self.inv_b
            if total <= 0.0:
                total = 1.0

        frac_a = float(np.clip(self.inv_a / total, 0.0, 1.0))
        frac_b = float(np.clip(self.inv_b / total, 0.0, 1.0))

        spread = self.price_b - self.price_a

        return np.array(
            [
                float(self.price_a) / 100_000.0,
                float(self.price_b) / 100_000.0,
                float(spread) / 1_000.0,
                frac_a,
                frac_b,
                float(self.yield_a),
                float(self.yield_b),
                float(self.vol),
            ],
            dtype=np.float32,
        )

    def _gen_market_step(self):
        # ---- Price dynamics (simple GBM-ish) ----
        mu, sigma = 0.0, 0.02
        eps = np.random.randn()
        self.price_a *= float(np.exp(mu + sigma * eps))
        self.price_b = self.price_a * (1 + 0.001 * np.random.randn())
        self.vol = abs(eps)

        # ---- Regime switching for yields ----
        # Occasionally switch which venue is "good"
        if np.random.rand() < 0.01:  # 1% chance per step
            self.regime = np.random.choice(["A_good", "B_good", "both_ok"])

        if self.regime == "A_good":
            mean_a, mean_b = 0.10, 0.03   # A has higher APY
        elif self.regime == "B_good":
            mean_a, mean_b = 0.03, 0.10   # B has higher APY
        else:  # both_ok
            mean_a, mean_b = 0.06, 0.06

        # Small random walk
        self.yield_a += 0.001 * np.random.randn()
        self.yield_b += 0.001 * np.random.randn()

        # Pull back towards regime-specific means
        self.yield_a += 0.1 * (mean_a - self.yield_a)
        self.yield_b += 0.1 * (mean_b - self.yield_b)

        # Clip to realistic non-negative yields
        self.yield_a = float(np.clip(self.yield_a, 0.0, 0.20))
        self.yield_b = float(np.clip(self.yield_b, 0.0, 0.20))

    # ---------------- Gym API ----------------

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0

        # Prices
        self.price_a = 50_000.0
        self.price_b = 50_050.0

        # Initial regime
        self.regime = np.random.choice(["A_good", "B_good", "both_ok"])
        if self.regime == "A_good":
            self.yield_a = 0.10
            self.yield_b = 0.03
        elif self.regime == "B_good":
            self.yield_a = 0.03
            self.yield_b = 0.10
        else:
            self.yield_a = 0.06
            self.yield_b = 0.06

        self.vol = 0.0

        # Start imbalanced so rebalancing can clearly add value
        self.inv_a = 900_000.0
        self.inv_b = 100_000.0
        self.max_total = self.inv_a + self.inv_b

        obs = self._get_obs()
        return obs, {}

    def step(self, action: int):
        total_before = self.inv_a + self.inv_b

        # Apply yields for one day
        dt = 1.0 / 365.0
        self.inv_a *= (1.0 + self.yield_a * dt)
        self.inv_b *= (1.0 + self.yield_b * dt)

        # Rebalance according to action
        transfer_fraction = 0.0
        if action == 1:
            transfer_fraction = 0.10  # A -> B
        elif action == 2:
            transfer_fraction = -0.10  # B -> A

        total = self.inv_a + self.inv_b
        transfer_amount = transfer_fraction * total
        fee = abs(transfer_amount) * self.transfer_fee

        # Execute transfer with safety
        if transfer_amount > 0:
            # A -> B
            transfer_amount = min(transfer_amount, self.inv_a)
            self.inv_a -= transfer_amount
            self.inv_b += transfer_amount - fee
        elif transfer_amount < 0:
            # B -> A
            amt = -transfer_amount
            amt = min(amt, self.inv_b)
            self.inv_b -= amt
            self.inv_a += amt
            self.inv_a -= fee

        # Market step (prices & yields)
        self._gen_market_step()

        total_after = self.inv_a + self.inv_b
        pnl = total_after - total_before

        # Reward: normalized PnL minus churn penalty
        reward_pnl = pnl / self.base_capital
        transfer_penalty = 0.02 * abs(transfer_fraction)  # 2% penalty per 10% move
        reward = reward_pnl - transfer_penalty

        # Track drawdown for info (and optional penalty)
        self.max_total = max(self.max_total, total_after)
        dd = (self.max_total - total_after) / self.max_total if self.max_total > 0 else 0.0

        self.t += 1
        terminated = self.t >= self.episode_len
        truncated = False

        obs = self._get_obs()
        info = {
            "total_value": float(total_after),
            "drawdown": float(dd),
            "pnl_step": float(pnl),
        }
        return obs, float(reward), terminated, truncated, info

    def render(self):
        print(
            f"t={self.t}, "
            f"inv_a={self.inv_a:.2f}, inv_b={self.inv_b:.2f}, "
            f"y_a={self.yield_a:.3f}, y_b={self.yield_b:.3f}, "
            f"regime={self.regime}"
        )