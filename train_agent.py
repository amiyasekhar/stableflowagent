# train_agent.py

import numpy as np
import torch
import torch.optim as optim

from env_stable_liquidity import StableLiquidityEnv
from models import ActorCriticNet


def train(
    total_steps: int = 100_000,
    gamma: float = 0.99,
    value_coef: float = 0.5,
    entropy_coef: float = 0.005,
    lr: float = 1e-4,
    print_interval: int = 2000,
):
    device = torch.device("cpu")  # simple & stable on your Mac

    env = StableLiquidityEnv()
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    net = ActorCriticNet(obs_dim, n_actions, hidden_dim=64).to(device)
    optimizer = optim.Adam(net.parameters(), lr=lr)

    obs, _ = env.reset()
    episode_return = 0.0
    episode_returns = []
    recent_advs = []

    for step in range(1, total_steps + 1):
        # Sanity-check obs
        if not np.isfinite(obs).all():
            print("[WARN] Non-finite obs in train loop, resetting env. obs =", obs)
            obs, _ = env.reset()
            episode_return = 0.0
            continue

        # 1. Act in env
        action, log_prob, value = net.act(obs)
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        episode_return += reward

        # 2. TD target and advantage
        if done:
            next_value = torch.tensor(0.0)
        else:
            with torch.no_grad():
                nv_logits, nv_val = net.forward(
                    torch.tensor(next_obs, dtype=torch.float32).unsqueeze(0).to(device)
                )
                next_value = nv_val.squeeze(0)

        value = value.to(device)
        td_target = torch.tensor(reward, dtype=torch.float32) + gamma * next_value
        advantage = td_target - value

        # Track advantages for normalization
        recent_advs.append(advantage.item())
        if len(recent_advs) > 1000:
            recent_advs.pop(0)

        adv_norm = advantage
        if len(recent_advs) > 30:
            mean_adv = np.mean(recent_advs)
            std_adv = np.std(recent_advs) + 1e-8
            adv_norm = (advantage - mean_adv) / std_adv

        policy_loss = -log_prob.to(device) * adv_norm.detach()
        value_loss = advantage.pow(2) * value_coef

        # Entropy bonus for exploration
        obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(device)
        logits, _ = net.forward(obs_t)
        probs = torch.softmax(logits, dim=-1)
        if not torch.isfinite(probs).all() or probs.sum() <= 0:
            entropy = torch.tensor(0.0, device=device)
        else:
            entropy = -(probs * probs.clamp(min=1e-8).log()).sum()
        entropy_loss = -entropy_coef * entropy

        loss = policy_loss + value_loss + entropy_loss

        # 3. Optimizer step
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
        optimizer.step()

        obs = next_obs

        if done:
            episode_returns.append(episode_return)
            obs, _ = env.reset()
            episode_return = 0.0

        if step % print_interval == 0 and episode_returns:
            mean_ret = np.mean(episode_returns[-20:])
            print(f"Step {step}/{total_steps} | mean last 20 ep return: {mean_ret:.2f}")

    torch.save(net.state_dict(), "custom_ac_policy.pt")
    print("Saved trained actor-critic policy to custom_ac_policy.pt")


def main():
    print("Starting custom A2C-style training...")
    train(
        total_steps=100_000,
        gamma=0.99,
        value_coef=0.5,
        entropy_coef=0.005,
        lr=1e-4,
        print_interval=2000,
    )


if __name__ == "__main__":
    main()