"""
Proximal Policy Optimization (PPO) on CartPole-v1
===================================================
A from-scratch implementation showing exactly how PPO works:
  1. Actor-Critic network (shared trunk, two heads)
  2. Rollout collection (run current policy in the environment)
  3. Generalized Advantage Estimation (GAE)
  4. Clipped surrogate objective (the core PPO trick)
  5. Multiple epochs of minibatch updates per rollout

Dependencies: gymnasium, torch, matplotlib, numpy
Run:  python ppo_cartpole.py
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import gymnasium as gym
import matplotlib.pyplot as plt

# -------------------------------------------------------------------
# 1. Hyperparameters
# -------------------------------------------------------------------
ENV_NAME          = "CartPole-v1"
GAMMA             = 0.99      # discount factor
GAE_LAMBDA        = 0.95      # GAE smoothing factor
CLIP_EPS          = 0.2       # PPO clipping range
LR                = 3e-4
EPOCHS_PER_UPDATE = 4         # how many passes over each rollout
MINIBATCH_SIZE    = 64
ROLLOUT_STEPS     = 2048      # steps collected before each update
TOTAL_STEPS       = 150_000   # total environment steps to train for
ENTROPY_COEF      = 0.01      # encourages exploration
VALUE_COEF        = 0.5
MAX_GRAD_NORM     = 0.5
SEED              = 42

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -------------------------------------------------------------------
# 2. Actor-Critic network
# -------------------------------------------------------------------
class ActorCritic(nn.Module):
    """Shared feature trunk, then a policy head (actor) and a value head (critic)."""

    def __init__(self, obs_dim, n_actions, hidden=64):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.policy_head = nn.Linear(hidden, n_actions)   # outputs action logits
        self.value_head  = nn.Linear(hidden, 1)           # outputs state value V(s)

    def forward(self, x):
        z = self.shared(x)
        return self.policy_head(z), self.value_head(z)

    def get_action(self, obs):
        """Sample an action, return action, log-prob, and value estimate."""
        logits, value = self.forward(obs)
        dist = Categorical(logits=logits)
        action = dist.sample()
        return action, dist.log_prob(action), value.squeeze(-1)

    def evaluate_actions(self, obs, actions):
        """Recompute log-probs, entropy, and values for a batch (used during update)."""
        logits, value = self.forward(obs)
        dist = Categorical(logits=logits)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_probs, entropy, value.squeeze(-1)


# -------------------------------------------------------------------
# 3. GAE: turns raw rewards into advantage estimates
# -------------------------------------------------------------------
def compute_gae(rewards, values, dones, next_value, gamma=GAMMA, lam=GAE_LAMBDA):
    """
    Advantage tells us: "was this action better or worse than expected?"
    GAE blends short-term TD-errors with long-horizon Monte-Carlo returns.
    """
    advantages = np.zeros_like(rewards, dtype=np.float32)
    last_gae = 0.0
    values = np.append(values, next_value)

    for t in reversed(range(len(rewards))):
        mask = 1.0 - dones[t]  # zero out bootstrap across episode boundaries
        delta = rewards[t] + gamma * values[t + 1] * mask - values[t]
        last_gae = delta + gamma * lam * mask * last_gae
        advantages[t] = last_gae

    returns = advantages + values[:-1]
    return advantages, returns


# -------------------------------------------------------------------
# 4. Rollout collection: run the current policy for ROLLOUT_STEPS steps
# -------------------------------------------------------------------
def collect_rollout(env, model, obs, steps):
    obs_buf, act_buf, logp_buf, val_buf = [], [], [], []
    rew_buf, done_buf = [], []
    episode_rewards = []
    ep_reward = 0.0

    for _ in range(steps):
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            action, log_prob, value = model.get_action(obs_t)

        next_obs, reward, terminated, truncated, _ = env.step(action.item())
        done = terminated or truncated

        obs_buf.append(obs)
        act_buf.append(action.item())
        logp_buf.append(log_prob.item())
        val_buf.append(value.item())
        rew_buf.append(reward)
        done_buf.append(float(done))

        ep_reward += reward
        obs = next_obs

        if done:
            episode_rewards.append(ep_reward)
            ep_reward = 0.0
            obs, _ = env.reset()

    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        _, _, next_value = model.get_action(obs_t)

    data = dict(
        obs=np.array(obs_buf, dtype=np.float32),
        actions=np.array(act_buf, dtype=np.int64),
        log_probs=np.array(logp_buf, dtype=np.float32),
        values=np.array(val_buf, dtype=np.float32),
        rewards=np.array(rew_buf, dtype=np.float32),
        dones=np.array(done_buf, dtype=np.float32),
    )
    return data, obs, next_value.item(), episode_rewards


# -------------------------------------------------------------------
# 5. PPO update: the clipped surrogate objective
# -------------------------------------------------------------------
def ppo_update(model, optimizer, data, advantages, returns):
    obs        = torch.as_tensor(data["obs"], device=device)
    actions    = torch.as_tensor(data["actions"], device=device)
    old_logp   = torch.as_tensor(data["log_probs"], device=device)
    advantages = torch.as_tensor(advantages, device=device)
    returns    = torch.as_tensor(returns, device=device)

    # normalize advantages -> stabilizes training
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    n = len(obs)
    idxs = np.arange(n)

    for _ in range(EPOCHS_PER_UPDATE):
        np.random.shuffle(idxs)
        for start in range(0, n, MINIBATCH_SIZE):
            mb_idx = idxs[start:start + MINIBATCH_SIZE]

            new_logp, entropy, values = model.evaluate_actions(obs[mb_idx], actions[mb_idx])

            # ratio = pi_new(a|s) / pi_old(a|s), done in log-space for stability
            ratio = torch.exp(new_logp - old_logp[mb_idx])

            # --- the core PPO clipping trick ---
            surr1 = ratio * advantages[mb_idx]
            surr2 = torch.clamp(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS) * advantages[mb_idx]
            policy_loss = -torch.min(surr1, surr2).mean()

            value_loss = nn.functional.mse_loss(values, returns[mb_idx])
            entropy_bonus = entropy.mean()

            loss = policy_loss + VALUE_COEF * value_loss - ENTROPY_COEF * entropy_bonus

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            optimizer.step()


# -------------------------------------------------------------------
# 6. Training loop
# -------------------------------------------------------------------
def train():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    env = gym.make(ENV_NAME)
    obs, _ = env.reset(seed=SEED)

    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    model = ActorCritic(obs_dim, n_actions).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR)

    all_episode_rewards = []
    steps_done = 0
    update_num = 0

    while steps_done < TOTAL_STEPS:
        data, obs, next_value, ep_rewards = collect_rollout(env, model, obs, ROLLOUT_STEPS)
        advantages, returns = compute_gae(data["rewards"], data["values"], data["dones"], next_value)
        ppo_update(model, optimizer, data, advantages, returns)

        steps_done += ROLLOUT_STEPS
        update_num += 1
        all_episode_rewards.extend(ep_rewards)

        avg_recent = np.mean(all_episode_rewards[-20:]) if all_episode_rewards else 0.0
        print(f"Update {update_num:3d} | Steps {steps_done:7d} | "
              f"Episodes so far {len(all_episode_rewards):4d} | "
              f"Avg reward (last 20 eps): {avg_recent:6.1f}")

    env.close()
    return model, all_episode_rewards


# -------------------------------------------------------------------
# 7. Evaluate the trained policy (greedy, no exploration noise)
# -------------------------------------------------------------------
def evaluate(model, episodes=10):
    env = gym.make(ENV_NAME)
    scores = []
    for _ in range(episodes):
        obs, _ = env.reset()
        done = False
        total = 0.0
        while not done:
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                logits, _ = model(obs_t)
                action = torch.argmax(logits, dim=-1).item()  # greedy action
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total += reward
        scores.append(total)
    env.close()
    return scores


# -------------------------------------------------------------------
# 8. Plot training curve
# -------------------------------------------------------------------
def plot_rewards(rewards, filename="training_curve.png"):
    plt.figure(figsize=(9, 5))
    plt.plot(rewards, alpha=0.3, label="Episode reward")
    if len(rewards) >= 20:
        moving_avg = np.convolve(rewards, np.ones(20) / 20, mode="valid")
        plt.plot(range(19, len(rewards)), moving_avg, linewidth=2, label="20-episode moving avg")
    plt.axhline(500, color="green", linestyle="--", alpha=0.5, label="Max possible (500)")
    plt.xlabel("Episode")
    plt.ylabel("Total reward")
    plt.title("PPO on CartPole-v1: Training Progress")
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    print(f"\nSaved training curve to {filename}")


if __name__ == "__main__":
    print(f"Training PPO on {ENV_NAME} using device: {device}\n")
    trained_model, episode_rewards = train()

    print("\nEvaluating trained policy (greedy actions, 10 episodes)...")
    eval_scores = evaluate(trained_model, episodes=10)
    print(f"Evaluation scores: {eval_scores}")
    print(f"Average evaluation score: {np.mean(eval_scores):.1f} / 500")

    plot_rewards(episode_rewards)

    torch.save(trained_model.state_dict(), "ppo_cartpole_model.pt")
    print("Saved trained model weights to ppo_cartpole_model.pt")
