"""
DQN (Deep Q-Network) — Father & Son Analogy (minimalRL style, CartPole-v1)

Networks (input -> output):
  - Son    (q_son)    : state s [4] -> K=2 action Q-values [Q(s, left), Q(s, right)]
  - Father (q_father) : identical frozen copy of the Son from the start of the generation
  - No Actor network  : policy is implicit via epsilon-greedy argmax_a Q_son(s, a)

Analogy:
  The Son actively plays the game and updates his weights every training step.
  The Father stays FROZEN for a whole generation (print_interval episodes), giving
  the Son steady TD target advice so the Son does not chase a moving goalpost.
  Every generation, the smarter Son becomes the new Father.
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

# Hyperparameters
learning_rate = 0.0005
gamma         = 0.98
buffer_limit  = 50000
batch_size    = 32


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
            torch.as_tensor(np.asarray(a_lst), dtype=torch.long),
            torch.as_tensor(np.asarray(r_lst), dtype=torch.float32),
            torch.as_tensor(np.asarray(s_prime_lst), dtype=torch.float32),
            torch.as_tensor(np.asarray(done_mask_lst), dtype=torch.float32),
        )

    def size(self):
        return len(self.buffer)


class QNet(nn.Module):
    """Input: state s [4] -> Output: all K=2 action Q-values [Q(s, 0), Q(s, 1)]."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, 2)

    def forward(self, s):
        x = F.relu(self.fc1(s))
        x = F.relu(self.fc2(x))
        return self.fc3(x)  # one quality score per discrete action

    def sample_action(self, obs, epsilon):
        if random.random() < epsilon:
            return random.randint(0, 1)
        with torch.no_grad():
            return self.forward(obs).argmax().item()


def sync_father_from_son(q_son, q_father):
    """Generational handover: the smarter Son becomes the new frozen Father."""
    q_father.load_state_dict(q_son.state_dict())


def train(q_son, q_father, memory, optimizer, double_dqn=False):
    for _ in range(10):
        s, a, r, s_prime, done_mask = memory.sample(batch_size)

        # 1. Son's LIVE prediction Q_son(s, a) for the action actually taken
        q_son_chosen = q_son(s).gather(1, a)

        # 2. Father's FROZEN advice (TD target) — Rule 2: never backprop into Father
        with torch.no_grad():
            if double_dqn:
                # Double DQN: Son picks best action in s', Father evaluates it
                best_next_a = q_son(s_prime).argmax(dim=1, keepdim=True)
                next_q = q_father(s_prime).gather(1, best_next_a)
            else:
                # Vanilla DQN: Father both picks and evaluates the best action in s'
                next_q = q_father(s_prime).max(dim=1, keepdim=True)[0]

            father_advice = r + gamma * next_q * done_mask

        # 3. Update ONLY the Son toward the Father's fixed advice
        loss = F.smooth_l1_loss(q_son_chosen, father_advice)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def main():
    env = gym.make("CartPole-v1")
    q_son = QNet()
    q_father = QNet()
    sync_father_from_son(q_son, q_father)
    memory = ReplayBuffer()

    print_interval = 20
    score = 0.0
    optimizer = optim.Adam(q_son.parameters(), lr=learning_rate)

    for n_epi in range(10000):
        epsilon = max(0.05, 1.0 - 0.95 * (n_epi / 500))  # linear decay 1.0 -> 0.05
        s, _ = env.reset()
        done = False

        while not done:
            a = q_son.sample_action(torch.from_numpy(s).float(), epsilon)
            s_prime, r, terminated, truncated, _ = env.step(a)
            done = terminated or truncated
            # Boundary condition: only true failures zero out future value!
            done_mask = 0.0 if terminated else 1.0
            memory.put((s, a, r / 100.0, s_prime, done_mask))
            s = s_prime
            score += r

        if memory.size() > 2000:
            train(q_son, q_father, memory, optimizer, double_dqn=False)

        if n_epi % print_interval == 0 and n_epi != 0:
            sync_father_from_son(q_son, q_father)
            print(
                f"n_episode: {n_epi}, score: {score / print_interval:.1f}, "
                f"n_buffer: {memory.size()}, eps: {epsilon * 100:.1f}%"
            )
            score = 0.0
    env.close()


if __name__ == "__main__":
    main()
