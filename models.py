# models.py

import torch
import torch.nn as nn
import torch.nn.functional as F


class ActorCriticNet(nn.Module):
    """
    Simple MLP-based actor-critic network.
    - Input: observation (obs_dim)
    - Output: logits over actions (n_actions) + state value
    """

    def __init__(self, obs_dim: int, n_actions: int, hidden_dim: int = 64):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.policy_head = nn.Linear(hidden_dim, n_actions)
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        logits = self.policy_head(x)
        value = self.value_head(x)
        return logits, value

    def act(self, obs):
        """
        obs: np.ndarray or torch.Tensor, shape (obs_dim,)
        Returns: action (int), log_prob (tensor), value (tensor)
        """
        if not isinstance(obs, torch.Tensor):
            obs = torch.tensor(obs, dtype=torch.float32)
        else:
            obs = obs.to(torch.float32)

        # Sanitize obs
        if not torch.isfinite(obs).all():
            print("[WARN] Non-finite obs in act(), sanitizing:", obs)
            obs = torch.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)

        obs = obs.unsqueeze(0)  # [1, obs_dim]

        logits, value = self.forward(obs)

        if not torch.isfinite(logits).all():
            print("[WARN] Non-finite logits in act(), replacing with zeros:", logits)
            logits = torch.zeros_like(logits)

        probs = torch.softmax(logits, dim=-1)

        if (not torch.isfinite(probs).all()) or (probs.sum() <= 0):
            print("[WARN] Non-finite or zero-sum probs in act(), "
                  "falling back to uniform. probs =", probs)
            n_actions = logits.shape[-1]
            probs = torch.ones_like(probs) / n_actions
        else:
            probs = probs / probs.sum(dim=-1, keepdim=True)

        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return int(action.item()), log_prob, value.squeeze(0)