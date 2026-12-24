"""
SAC (Soft Actor-Critic) — Curious Athlete + Two Skeptical Fathers + Auto-Thermostat
(minimalRL style, Pendulum-v1)

Networks (input -> output) — 5 networks total (NO Father Actor!):
  - Curious Athlete Actor (actor_son):
      state s [3] -> (mean mu, std sigma) -> rsample() -> tanh squashed action + log_prob
  - Twin Soft Son Critics (critic_son_1, critic_son_2) + Twin Fathers (critic_father_1, critic_father_2):
      (state s [3], action a [1]) concatenated -> 1 scalar soft Q-value each
  - Auto-Thermostat (log_alpha):
      1 learnable scalar temperature alpha = exp(log_alpha) balancing reward vs. curiosity
"""
try:
    import gymnasium as gym
except ImportError:
    import gym

import collections
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Normal

# Hyperparameters
lr_actor       = 0.0005
lr_critic      = 0.001
init_alpha     = 0.01
gamma          = 0.98
batch_size     = 32
buffer_limit   = 50000
tau            = 0.01   # Polyak soft-aging rate for Twin Father Critics
target_entropy = -1.0   # Auto-Thermostat setpoint = -dim(action_space)
lr_alpha       = 0.001  # Auto-Thermostat learning rate


class ReplayBuffer:
    def __init__(self):
        self.buffer = collections.deque(maxlen=buffer_limit)

    def put(self, transition):
        self.buffer.append(transition)

    def sample(self, n):
        mini_batch = random.sample(self.buffer, n)
        s_lst, a_lst, r_lst, s_prime_lst, done_mask_lst = [], [], [], [], []

        for transition in mini_batch:
            s, a, r, s_prime, done_mask = transition
            s_lst.append(s)
            a_lst.append([a])
            r_lst.append([r])
            s_prime_lst.append(s_prime)
            done_mask_lst.append([done_mask])

        return (
            torch.as_tensor(np.asarray(s_lst), dtype=torch.float32),
            torch.as_tensor(np.asarray(a_lst), dtype=torch.float32),
            torch.as_tensor(np.asarray(r_lst), dtype=torch.float32),
            torch.as_tensor(np.asarray(s_prime_lst), dtype=torch.float32),
            torch.as_tensor(np.asarray(done_mask_lst), dtype=torch.float32),
        )

    def size(self):
        return len(self.buffer)


class CuriousAthleteActor(nn.Module):
    """Input: state s [3] -> Output: squashed action in (-1, 1) and its exact log_prob."""

    def __init__(self, learning_rate):
        super().__init__()
        self.fc1 = nn.Linear(3, 128)
        self.fc_mu = nn.Linear(128, 1)
        self.fc_std = nn.Linear(128, 1)
        self.optimizer = optim.Adam(self.parameters(), lr=learning_rate)

        # Auto-Thermostat: learnable temperature alpha = exp(log_alpha)
        self.log_alpha = torch.tensor(np.log(init_alpha), dtype=torch.float32, requires_grad=True)
        self.thermostat_optimizer = optim.Adam([self.log_alpha], lr=lr_alpha)

    def forward(self, s):
        x = F.relu(self.fc1(s))
        mu = self.fc_mu(x)
        std = F.softplus(self.fc_std(x)) + 1e-5
        dist = Normal(mu, std)

        # Reparameterization trick: external noise eps lets gradients flow through action
        raw_action = dist.rsample()
        log_prob = dist.log_prob(raw_action)

        # Squash to (-1, 1) with tanh and apply change-of-variables Jacobian correction
        squashed_action = torch.tanh(raw_action)
        squashed_log_prob = log_prob - torch.log(1.0 - squashed_action.pow(2) + 1e-7)
        return squashed_action, squashed_log_prob

    def train_actor_and_thermostat(self, critic_son_1, critic_son_2, mini_batch):
        s, _, _, _, _ = mini_batch
        a, log_prob = self.forward(s)

        # Freeze Twin Son Critics' weights & alpha so Actor step updates ONLY theta
        for p in critic_son_1.parameters():
            p.requires_grad_(False)
        for p in critic_son_2.parameters():
            p.requires_grad_(False)

        alpha = self.log_alpha.exp().detach()
        entropy_bonus = -alpha * log_prob
        min_q = torch.min(critic_son_1(s, a), critic_son_2(s, a))

        # Maximise (skeptical Q + curiosity bonus) <=> minimise -(min_q + entropy_bonus)
        actor_loss = -(min_q + entropy_bonus).mean()
        self.optimizer.zero_grad()
        actor_loss.backward()
        self.optimizer.step()

        for p in critic_son_1.parameters():
            p.requires_grad_(True)
        for p in critic_son_2.parameters():
            p.requires_grad_(True)

        # Auto-Thermostat update: nudge alpha up if entropy < target, down if too random
        self.thermostat_optimizer.zero_grad()
        alpha_loss = -(self.log_alpha.exp() * (log_prob + target_entropy).detach()).mean()
        alpha_loss.backward()
        self.thermostat_optimizer.step()


class SoftCriticNet(nn.Module):
    """Input: (state s [3], action a [1]) concatenated -> Output: 1 scalar soft Q(s, a)."""

    def __init__(self, learning_rate):
        super().__init__()
        self.fc_s = nn.Linear(3, 64)
        self.fc_a = nn.Linear(1, 64)
        self.fc_cat = nn.Linear(128, 32)
        self.fc_out = nn.Linear(32, 1)
        self.optimizer = optim.Adam(self.parameters(), lr=learning_rate)

    def forward(self, s, a):
        h1 = F.relu(self.fc_s(s))
        h2 = F.relu(self.fc_a(a))
        cat = torch.cat([h1, h2], dim=1)
        q = F.relu(self.fc_cat(cat))
        return self.fc_out(q)

    def train_critic(self, soft_td_target, mini_batch):
        s, a, _, _, _ = mini_batch
        loss = F.smooth_l1_loss(self.forward(s, a), soft_td_target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def age_father_toward_son(self, critic_father):
        """Polyak soft update: Father Critic gently absorbs tau of Son Critic's weights."""
        for p_father, p_son in zip(critic_father.parameters(), self.parameters()):
            p_father.data.copy_(p_father.data * (1.0 - tau) + p_son.data * tau)


def calc_soft_target(actor_son, critic_father_1, critic_father_2, mini_batch):
    """Frozen Soft TD Target: stochastic Son picks a', Two Skeptical Fathers score it."""
    _, _, r, s_prime, done_mask = mini_batch

    with torch.no_grad():
        # No Father Actor needed — sample fresh a' from the Curious Athlete Son
        a_prime, log_prob_prime = actor_son(s_prime)
        entropy_bonus = -actor_son.log_alpha.exp() * log_prob_prime

        # Two Skeptical Fathers take the more pessimistic soft Q-value
        min_q_father = torch.min(
            critic_father_1(s_prime, a_prime),
            critic_father_2(s_prime, a_prime),
        )
        soft_target = r + gamma * done_mask * (min_q_father + entropy_bonus)

    return soft_target


def main():
    env = gym.make("Pendulum-v1", max_episode_steps=200)
    memory = ReplayBuffer()

    # 1 Curious Athlete Actor (Son only) + 2 Skeptical Critic pairs = 5 networks total
    actor_son = CuriousAthleteActor(lr_actor)
    critic_son_1, critic_father_1 = SoftCriticNet(lr_critic), SoftCriticNet(lr_critic)
    critic_son_2, critic_father_2 = SoftCriticNet(lr_critic), SoftCriticNet(lr_critic)
    critic_father_1.load_state_dict(critic_son_1.state_dict())
    critic_father_2.load_state_dict(critic_son_2.state_dict())

    score = 0.0
    print_interval = 20

    for n_epi in range(10000):
        s, _ = env.reset()
        done = False

        while not done:
            with torch.no_grad():
                a, _ = actor_son(torch.from_numpy(s).float())
            s_prime, r, terminated, truncated, _ = env.step([2.0 * a.item()])
            done = terminated or truncated
            done_mask = 0.0 if terminated else 1.0
            memory.put((s, a.item(), r / 10.0, s_prime, done_mask))
            score += r
            s = s_prime

        if memory.size() > 1000:
            for _ in range(20):
                mini_batch = memory.sample(batch_size)
                soft_target = calc_soft_target(
                    actor_son, critic_father_1, critic_father_2, mini_batch
                )
                critic_son_1.train_critic(soft_target, mini_batch)
                critic_son_2.train_critic(soft_target, mini_batch)
                actor_son.train_actor_and_thermostat(critic_son_1, critic_son_2, mini_batch)
                critic_son_1.age_father_toward_son(critic_father_1)
                critic_son_2.age_father_toward_son(critic_father_2)

        if n_epi % print_interval == 0 and n_epi != 0:
            print(
                f"# of episode: {n_epi}, avg score: {score / print_interval:.1f}, "
                f"alpha: {actor_son.log_alpha.exp().item():.4f}"
            )
            score = 0.0

    env.close()


if __name__ == "__main__":
    main()
