"""
DDPG (Deep Deterministic Policy Gradient) — Two Father-Son Pairs + Polyak Aging
(minimalRL style, Pendulum-v1)

Networks (input -> output):
  - Son & Father Actors  (actor_son, actor_father)  : state s [3] -> 1 continuous torque [-2, 2]
  - Son & Father Critics (critic_son, critic_father): (state s [3], action a [1]) -> 1 scalar Q(s, a)

DDPG in 4 plain questions (+ Step 5 Polyak aging):
  1. What would the Father Actor have done in the next state s'?
  2. What value does the Father Critic assign to (s', a')?
  3. Train the Son Critic Q_son(s, a) on the error against the Father TD target.
  4. Train the Son Actor mu_son(s) to pick the action that maximises the FROZEN Son Critic.
  5. Gently age both Fathers toward their Sons every update (Polyak tau = 0.005).
"""
try:
    import gymnasium as gym
except ImportError:
    import gym

import random
import collections
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

# Hyperparameters
lr_actor     = 0.0005
lr_critic    = 0.001
gamma        = 0.99
batch_size   = 32
buffer_limit = 50000
tau          = 0.005  # Polyak soft-aging rate (Father absorbs 0.5% of Son each step)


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


class ActorNet(nn.Module):
    """Input: state s [3] -> Output: 1 continuous torque in [-2, 2]."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(3, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc_mu = nn.Linear(64, 1)

    def forward(self, s):
        x = F.relu(self.fc1(s))
        x = F.relu(self.fc2(x))
        return torch.tanh(self.fc_mu(x)) * 2.0  # Pendulum-v1 torque range is [-2, 2]


class CriticNet(nn.Module):
    """Input: (state s [3], action a [1]) concatenated -> Output: 1 scalar Q(s, a)."""

    def __init__(self):
        super().__init__()
        self.fc_s = nn.Linear(3, 64)
        self.fc_a = nn.Linear(1, 64)
        self.fc_q = nn.Linear(128, 32)
        self.fc_out = nn.Linear(32, 1)

    def forward(self, s, a):
        h1 = F.relu(self.fc_s(s))
        h2 = F.relu(self.fc_a(a))
        cat = torch.cat([h1, h2], dim=1)
        q = F.relu(self.fc_q(cat))
        return self.fc_out(q)


class OrnsteinUhlenbeckNoise:
    def __init__(self, mu):
        self.theta, self.dt, self.sigma = 0.1, 0.01, 0.1
        self.mu = mu
        self.x_prev = np.zeros_like(self.mu)

    def __call__(self):
        x = (
            self.x_prev
            + self.theta * (self.mu - self.x_prev) * self.dt
            + self.sigma * np.sqrt(self.dt) * np.random.normal(size=self.mu.shape)
        )
        self.x_prev = x
        return x


def age_father_toward_son(son, father):
    """Step 5 · Polyak soft update: Father gently absorbs tau of Son's weights."""
    for p_father, p_son in zip(father.parameters(), son.parameters()):
        p_father.data.copy_(p_father.data * (1.0 - tau) + p_son.data * tau)


def train(actor_son, actor_father, critic_son, critic_father, memory, critic_opt, actor_opt):
    s, a, r, s_prime, done_mask = memory.sample(batch_size)

    # 1 & 2. Ask the FROZEN Father pair about the next state s'
    with torch.no_grad():
        # Q1: What would the Father Actor have done in s'?
        a_prime_father = actor_father(s_prime)
        # Q2: What value does the Father Critic assign to (s', a')?
        q_prime_father = critic_father(s_prime, a_prime_father)
        father_td_target = r + gamma * q_prime_father * done_mask

    # 3. Train Son Critic Q_son(s, a) toward the frozen Father TD target
    critic_loss = F.smooth_l1_loss(critic_son(s, a), father_td_target)
    critic_opt.zero_grad()
    critic_loss.backward()
    critic_opt.step()

    # 4. Train Son Actor mu_son(s) to climb the FROZEN Son Critic landscape
    #    Freeze critic_son weights so gradients flow THROUGH Q_son into actor_son only
    for p in critic_son.parameters():
        p.requires_grad_(False)

    actor_loss = -critic_son(s, actor_son(s)).mean()
    actor_opt.zero_grad()
    actor_loss.backward()
    actor_opt.step()

    for p in critic_son.parameters():
        p.requires_grad_(True)


def main():
    env = gym.make("Pendulum-v1", max_episode_steps=200)
    memory = ReplayBuffer()

    # Two Father-Son pairs: one Critic pair + one Actor pair
    critic_son, critic_father = CriticNet(), CriticNet()
    critic_father.load_state_dict(critic_son.state_dict())
    actor_son, actor_father = ActorNet(), ActorNet()
    actor_father.load_state_dict(actor_son.state_dict())

    actor_opt = optim.Adam(actor_son.parameters(), lr=lr_actor)
    critic_opt = optim.Adam(critic_son.parameters(), lr=lr_critic)
    ou_noise = OrnsteinUhlenbeckNoise(mu=np.zeros(1))

    score = 0.0
    print_interval = 20

    for n_epi in range(10000):
        s, _ = env.reset()
        done = False

        while not done:
            with torch.no_grad():
                a = actor_son(torch.from_numpy(s).float()).item()
            a = float(np.clip(a + ou_noise()[0], -2.0, 2.0))
            s_prime, r, terminated, truncated, _ = env.step([a])
            done = terminated or truncated
            done_mask = 0.0 if terminated else 1.0
            memory.put((s, a, r / 100.0, s_prime, done_mask))
            score += r
            s = s_prime

        if memory.size() > 2000:
            for _ in range(10):
                train(
                    actor_son, actor_father,
                    critic_son, critic_father,
                    memory, critic_opt, actor_opt,
                )
                # 5. Gently age both Fathers toward their Sons
                age_father_toward_son(actor_son, actor_father)
                age_father_toward_son(critic_son, critic_father)

        if n_epi % print_interval == 0 and n_epi != 0:
            print(f"# of episode: {n_epi}, avg score: {score / print_interval:.1f}")
            score = 0.0

    env.close()


if __name__ == "__main__":
    main()
