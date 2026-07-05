# PPO on CartPole-v1

A from-scratch implementation of Proximal Policy Optimization (PPO) trained on
OpenAI Gym's `CartPole-v1` environment, using PyTorch and Gymnasium.

Unlike calling `model.learn()` from a library like Stable-Baselines3, this
repo implements every core piece of PPO manually:

- An Actor-Critic network (shared trunk, policy head + value head)
- Rollout collection from the live environment
- Generalized Advantage Estimation (GAE)
- The clipped surrogate objective (PPO's core stabilizing trick)
- Multi-epoch minibatch updates per rollout

## Results

After ~150,000 environment steps, the trained policy balances the pole for
an average of ~330/500 steps in evaluation (up from ~20 steps at random
initialization).

![Training curve](training_curve.png)

## Files

| File | Purpose |
|---|---|
| `ppo_cartpole.py` | Full PPO implementation, training loop, evaluation, and plotting |
| `requirements.txt` | Python dependencies |
| `training_curve.png` | Reward-per-episode plot from a completed training run |
| `ppo_cartpole_model.pt` | Saved weights from a trained policy (optional, for reuse) |

## Setup

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
pip install -r requirements.txt
```

## Run

Train from scratch:

```bash
python ppo_cartpole.py
```

This will print training progress, save `training_curve.png`, and save
trained weights to `ppo_cartpole_model.pt`.

To load the saved weights instead of retraining, in Python:

```python
import torch
from ppo_cartpole import ActorCritic

model = ActorCritic(obs_dim=4, n_actions=2)
model.load_state_dict(torch.load("ppo_cartpole_model.pt"))
model.eval()
```

## Hyperparameters

All hyperparameters (learning rate, clip range, GAE lambda, rollout length,
etc.) are defined as constants at the top of `ppo_cartpole.py` for easy
tuning.

## Requirements

- Python 3.9+
- torch, gymnasium, matplotlib, numpy (see `requirements.txt`)
