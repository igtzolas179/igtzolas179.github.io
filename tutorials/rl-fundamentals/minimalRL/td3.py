"""
TD3 (Twin Delayed DDPG) — Two Skeptical Fathers + Patient Son + Fuzzy Target
(minimalRL style, Pendulum-v1)

Networks (input -> output) — 6 networks total (2 Actors + 4 Critics):
  - Son & Father Actors (actor_son, actor_father):
      state s [3] -> 1 continuous torque in [-2, 2]
  - Twin Son Critics (critic_son_1, critic_son_2) + Twin Fathers (critic_father_1, critic_father_2):
      (state s [3], action a [1]) concatenated -> 1 scalar Q(s, a) each

How TD3 fixes DDPG's 3 failure modes:
  Fix 1 (Two Skeptical Fathers): take min(Q_father_1, Q_father_2) so the Son cannot
      exploit one Father's optimistic blind spot.
  Fix 2 (Fuzzy Target / Target Policy Smoothing): add small clipped Gaussian noise to
      the Father Actor's next action a' so narrow false Q-peaks get blurred out.
  Fix 3 (Patient Son / Delayed Updates): update both Critics every step, but update
      the Son Actor and age all Fathers only every `policy_delay = 2` steps.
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
lr_actor      = 0.0005
lr_critic     = 0.001
gamma         = 0.99
batch_size    = 32
buffer_limit  = 50000
tau           = 0.005  # Polyak soft-aging rate
policy_delay  = 2      # Fix 3 (Patient Son): Actor & Fathers update every 2 Critic steps
target_noise  = 0.2    # Fix 2 (Fuzzy Target): std of target smoothing noise
noise_clip    = 0.5    # Fix 2 (Fuzzy Target): clip range [-c, +c]
expl_noise    = 0.2    # exploration noise std during rollouts
max_action    = 2.0    # Pendulum-v1 torque range [-2, 2]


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
        return torch.tanh(self.fc_mu(x)) * max_action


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


def age_father_toward_son(son, father):
    """Polyak soft update: Father gently absorbs tau of Son's weights."""
    for p_father, p_son in zip(father.parameters(), son.parameters()):
        p_father.data.copy_(p_father.data * (1.0 - tau) + p_son.data * tau)


def train_step(
    step_idx,
    actor_son, actor_father,
    critic_son_1, critic_son_2,
    critic_father_1, critic_father_2,
    memory, critic_1_opt, critic_2_opt, actor_opt,
):
    s, a, r, s_prime, done_mask = memory.sample(batch_size)

    # 1 & 2. Ask the FROZEN Father Actor + TWO SKEPTICAL Father Critics
    with torch.no_grad():
        # Fix 2 (Fuzzy Target): wiggle Father Actor's next action with clipped noise
        noise = (torch.randn_like(a) * target_noise).clamp(-noise_clip, noise_clip)
        a_prime_fuzzy = (actor_father(s_prime) + noise).clamp(-max_action, max_action)

        # Fix 1 (Two Skeptical Fathers): trust the MORE PESSIMISTIC of the two scores
        q1_father = critic_father_1(s_prime, a_prime_fuzzy)
        q2_father = critic_father_2(s_prime, a_prime_fuzzy)
        min_q_father = torch.min(q1_father, q2_father)

        skeptical_td_target = r + gamma * min_q_father * done_mask

    # 3. Train BOTH Son Critics every step toward that shared pessimistic target
    loss_q1 = F.smooth_l1_loss(critic_son_1(s, a), skeptical_td_target)
    critic_1_opt.zero_grad()
    loss_q1.backward()
    critic_1_opt.step()

    loss_q2 = F.smooth_l1_loss(critic_son_2(s, a), skeptical_td_target)
    critic_2_opt.zero_grad()
    loss_q2.backward()
    critic_2_opt.step()

    # 4 & 5. Fix 3 (Patient Son): update Actor & age all Fathers only every d=2 steps
    if step_idx % policy_delay == 0:
        for p in critic_son_1.parameters():
            p.requires_grad_(False)

        actor_loss = -critic_son_1(s, actor_son(s)).mean()
        actor_opt.zero_grad()
        actor_loss.backward()
        actor_opt.step()

        for p in critic_son_1.parameters():
            p.requires_grad_(True)

        age_father_toward_son(actor_son, actor_father)
        age_father_toward_son(critic_son_1, critic_father_1)
        age_father_toward_son(critic_son_2, critic_father_2)


def main():
    env = gym.make("Pendulum-v1", max_episode_steps=200)
    memory = ReplayBuffer()

    # 1 Actor pair + 2 Skeptical Critic pairs = 6 networks total
    actor_son, actor_father = ActorNet(), ActorNet()
    actor_father.load_state_dict(actor_son.state_dict())

    critic_son_1, critic_father_1 = CriticNet(), CriticNet()
    critic_son_2, critic_father_2 = CriticNet(), CriticNet()
    critic_father_1.load_state_dict(critic_son_1.state_dict())
    critic_father_2.load_state_dict(critic_son_2.state_dict())

    actor_opt = optim.Adam(actor_son.parameters(), lr=lr_actor)
    critic_1_opt = optim.Adam(critic_son_1.parameters(), lr=lr_critic)
    critic_2_opt = optim.Adam(critic_son_2.parameters(), lr=lr_critic)

    score = 0.0
    print_interval = 20
    update_count = 0

    for n_epi in range(10000):
        s, _ = env.reset()
        done = False

        while not done:
            with torch.no_grad():
                a = actor_son(torch.from_numpy(s).float()).item()
            a = float(np.clip(a + np.random.normal(0.0, expl_noise), -max_action, max_action))
            s_prime, r, terminated, truncated, _ = env.step([a])
            done = terminated or truncated
            done_mask = 0.0 if terminated else 1.0
            memory.put((s, a, r / 100.0, s_prime, done_mask))
            score += r
            s = s_prime

        if memory.size() > 2000:
            for _ in range(10):
                update_count += 1
                train_step(
                    update_count,
                    actor_son, actor_father,
                    critic_son_1, critic_son_2,
                    critic_father_1, critic_father_2,
                    memory, critic_1_opt, critic_2_opt, actor_opt,
                )

        if n_epi % print_interval == 0 and n_epi != 0:
            print(f"# of episode: {n_epi}, avg score: {score / print_interval:.1f}")
            score = 0.0

    env.close()


if __name__ == "__main__":
    main()
