"""
PPO Continuous (Proximal Policy Optimization with Gaussian Actor)
(minimalRL style, Pendulum-v1)

Networks (input -> output) — 1 shared trunk with 2 heads:
  - Actor head  pi(s) : state s [3] -> Gaussian (mean mu in [-2, 2], std sigma > 0)
                        (replaces discrete PPO's softmax "tray of sand" with a bell curve!)
  - Critic head V(s)  : state s [3] ONLY -> 1 scalar expected return V(s)
  - Snapshot pi_old   : frozen rollout-time log_prob(a | s) stored as plain floats ("the photo")

Analogy ("Walking in fog with a map drawn from one viewpoint"):
  Phase 1 (Score, FROZEN): compute GAE advantages A_t and return targets R_t once under
      torch.no_grad() using the critic as it was at collection time.
  Phase 2 (Learn, K epochs): reuse the batch for K epochs over minibatches, clipping
      the probability ratio r = exp(log_prob - old_log_prob) to [1 - eps, 1 + eps]
      so the bell curve never drifts too far from the photo.
"""
try:
    import gymnasium as gym
except ImportError:
    import gym

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Normal

# Hyperparameters
learning_rate  = 0.0003
gamma          = 0.9
lmbda          = 0.9
eps_clip       = 0.2
K_epoch        = 10
rollout_len    = 3
buffer_size    = 10
minibatch_size = 32


class ContinuousPPO(nn.Module):
    """Shared trunk with Gaussian Actor head (mu, std) and state-only Critic head V(s)."""

    def __init__(self):
        super().__init__()
        self.data = []

        self.fc1    = nn.Linear(3, 128)
        self.fc_mu  = nn.Linear(128, 1)  # Gaussian mean (center of bell curve)
        self.fc_std = nn.Linear(128, 1)  # Gaussian std  (width of bell curve)
        self.fc_v   = nn.Linear(128, 1)  # State-only critic V(s)
        self.optimizer = optim.Adam(self.parameters(), lr=learning_rate)
        self.optimization_step = 0

    def pi(self, s):
        """Input: state s -> Output: Gaussian (mu, std) for continuous torque."""
        x = F.relu(self.fc1(s))
        mu = 2.0 * torch.tanh(self.fc_mu(x))       # Pendulum torque range [-2, 2]
        std = F.softplus(self.fc_std(x)) + 1e-5    # strictly positive std
        return mu, std

    def v(self, s):
        """Input: state s ONLY -> Output: 1 scalar V(s)."""
        x = F.relu(self.fc1(s))
        return self.fc_v(x)

    def put_data(self, rollout):
        self.data.append(rollout)

    def make_batch(self):
        """Split stored rollouts into `buffer_size` disjoint minibatches of shape [B, T, dim]."""
        data = []
        for _ in range(buffer_size):
            s_batch, a_batch, r_batch = [], [], []
            s_prime_batch, old_logp_batch, done_batch = [], [], []

            for _ in range(minibatch_size):
                rollout = self.data.pop()
                s_lst, a_lst, r_lst = [], [], []
                s_prime_lst, old_logp_lst, done_lst = [], [], []

                for s, a, r, s_prime, old_logp, terminated in rollout:
                    s_lst.append(s)
                    a_lst.append([a])
                    r_lst.append([r])
                    s_prime_lst.append(s_prime)
                    old_logp_lst.append([old_logp])
                    # Only true termination zeros future value; time-limit truncation bootstraps
                    done_lst.append([0.0 if terminated else 1.0])

                s_batch.append(s_lst)
                a_batch.append(a_lst)
                r_batch.append(r_lst)
                s_prime_batch.append(s_prime_lst)
                old_logp_batch.append(old_logp_lst)
                done_batch.append(done_lst)

            mini_batch = (
                torch.as_tensor(np.asarray(s_batch), dtype=torch.float32),
                torch.as_tensor(np.asarray(a_batch), dtype=torch.float32),
                torch.as_tensor(np.asarray(r_batch), dtype=torch.float32),
                torch.as_tensor(np.asarray(s_prime_batch), dtype=torch.float32),
                torch.as_tensor(np.asarray(done_batch), dtype=torch.float32),
                torch.as_tensor(np.asarray(old_logp_batch), dtype=torch.float32),
            )
            data.append(mini_batch)

        return data

    def calc_advantage(self, data):
        """Phase 1 (FROZEN): compute GAE advantages A_t and return targets R_t = A_t + V(s_t)."""
        data_with_adv = []
        for s, a, r, s_prime, done_mask, old_log_prob in data:
            with torch.no_grad():
                v_s = self.v(s)
                td_target_1step = r + gamma * self.v(s_prime) * done_mask
                delta = td_target_1step - v_s  # shape [B, T, 1]

                # Backward GAE recursion along the TIME axis (dim=1): A_t = delta_t + gamma*lambda*A_{t+1}
                advantage = torch.zeros_like(delta)
                running_adv = torch.zeros_like(delta[:, 0, :])
                for t in reversed(range(delta.shape[1])):
                    running_adv = delta[:, t, :] + gamma * lmbda * done_mask[:, t, :] * running_adv
                    advantage[:, t, :] = running_adv

                # Critic target is unnormalized TD(lambda) return R_t = A_t + V(s_t)
                returns = advantage + v_s

            data_with_adv.append((s, a, old_log_prob, returns, advantage))

        return data_with_adv

    def train_net(self):
        if len(self.data) < minibatch_size * buffer_size:
            return

        # Phase 1: score ONCE with frozen critic & frozen photo old_log_prob
        data = self.make_batch()
        data = self.calc_advantage(data)

        # Phase 2: learn for K epochs with PPO clipped ratio
        for _ in range(K_epoch):
            for s, a, old_log_prob, returns, advantage in data:
                # Fresh forward pass on live Actor & Critic
                mu, std = self.pi(s)
                dist = Normal(mu, std)
                log_prob = dist.log_prob(a)

                # Probability ratio r(theta) = pi_new(a|s) / pi_old(a|s)
                ratio = torch.exp(log_prob - old_log_prob)

                # Normalize advantages per minibatch (AFTER computing critic returns!)
                adv_norm = (advantage - advantage.mean()) / (advantage.std() + 1e-8)

                surr1 = ratio * adv_norm
                surr2 = torch.clamp(ratio, 1.0 - eps_clip, 1.0 + eps_clip) * adv_norm
                actor_loss = -torch.min(surr1, surr2)
                critic_loss = F.smooth_l1_loss(self.v(s), returns)
                loss = actor_loss + critic_loss

                self.optimizer.zero_grad()
                loss.mean().backward()
                nn.utils.clip_grad_norm_(self.parameters(), 1.0)
                self.optimizer.step()
                self.optimization_step += 1


def main():
    env = gym.make("Pendulum-v1", max_episode_steps=200)
    model = ContinuousPPO()
    score = 0.0
    print_interval = 20
    rollout = []

    for n_epi in range(10000):
        s, _ = env.reset()
        done = False

        while not done:
            for _ in range(rollout_len):
                with torch.no_grad():
                    mu, std = model.pi(torch.from_numpy(s).float())
                    dist = Normal(mu, std)
                    a = dist.sample()
                    old_log_prob = dist.log_prob(a)  # snapshot "photo" pi_old

                s_prime, r, terminated, truncated, _ = env.step([a.item()])
                done = terminated or truncated

                rollout.append((s, a.item(), r / 10.0, s_prime, old_log_prob.item(), terminated))
                if len(rollout) == rollout_len:
                    model.put_data(rollout)
                    rollout = []

                s = s_prime
                score += r
                if done:
                    break

            model.train_net()

        if n_epi % print_interval == 0 and n_epi != 0:
            print(
                f"# of episode: {n_epi}, avg score: {score / print_interval:.1f}, "
                f"optimization step: {model.optimization_step}"
            )
            score = 0.0

    env.close()


if __name__ == "__main__":
    main()
