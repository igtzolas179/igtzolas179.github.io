'''
Implementation of the Double DQN Algorithm (Father-Son Analogy)
===============================================================

Key Concepts
------------
- What QNet does:
    Takes a single state s as input (for CartPole-v1: cart position, cart velocity,
    pole angle, pole angular velocity) and outputs one quality score (Q-value) per
    possible action in that state (e.g. [Q(s, left), Q(s, right)]). Each Q-value
    estimates the total discounted future reward expected from taking that action
    in state s and acting well afterward.

- Father & Son networks (two copies of QNet):
    * Son (nn_son): Actively plays the game and updates its weights during training.
    * Father (nn_parent): A frozen copy of the son from the start of the generation.
      Staying frozen gives the son a steady target to aim for instead of chasing a
      moving goalpost.

- What is_done_mask is:
    A 1.0 / 0.0 switch controlling whether future rewards exist after next_state:
      * 1.0 -> The game continues (or only hit the 500-step time limit), so future
               discounted value counts: r + gamma * Q_next.
      * 0.0 -> The game truly terminated (pole fell), so there is no future after
               next_state; multiplying by 0.0 leaves only the immediate reward r.

How the Algorithm Evolves
-------------------------
1. Initialize:
   Create the son (nn_son), the father (nn_parent), and an empty experience buffer
   holding up to 50,000 recent memories.
2. Start a generation (sync father <- son):
   Copy the son's weights into the father. The father stays frozen for the next
   20 episodes.
3. Set exploration (epsilon):
   At each episode, linearly decay epsilon from 1.0 down to 0.05 over the first
   500 episodes — early sons mostly explore randomly, later sons mostly exploit
   learned Q-values.
4. Play one episode (up to 500 steps):
   - Feed the current state s to the son.
   - With probability epsilon pick a random action; otherwise pick the action with
     the son's highest Q-value.
   - Step CartPole-v1 to get (next_state, reward, is_done, info).
   - Compute is_done_mask (0.0 only on true termination, 1.0 otherwise) and store
     (state, action, reward, next_state, is_done_mask) in the experience buffer.
5. Wait for enough memories:
   Skip training until the buffer holds at least 2,000 experiences.
6. Train the son using Double DQN father-son advice (10 times after each episode):
   - Sample 32 random past memories from the buffer.
   - Son's prediction: Q_son(s, a) for the action actually taken.
   - Father's advice (frozen, under torch.no_grad()), decoupling selection from
     evaluation to reduce Q-value overestimation bias:
       a* = argmax_a' Q_son(s', a')          # Son picks the best next action
       y  = r + gamma * Q_parent(s', a*) * is_done_mask  # Father evaluates it
   - Update only nn_son using Smooth L1 (Huber) loss and Adam.
7. Advance to the next generation:
   After 20 episodes, log the average generation score and return to Step 2 — the
   smarter son becomes the new father, providing better advice next generation.
'''
import gym
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

import random
from collections import namedtuple
from collections import deque
import numpy as np
import visdom # Facebook visualization library

################################################################################################################################
# Handling device availability (CPU vs CUDA)
# Both models and all tensors must live on the same device to avoid CPU/GPU mismatch errors.
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

################################################################################################################################
# Hyper-parameters of the program
learning_rate = lr = 0.0005

# Capacity of experience buffer
buffer_size = 50000
# Only when the experience buffer has this many experiences will we proceed with training
minimum_number_of_experiences_in_buffer = 2000
# Number of experiences to pick up in each training step
batch_size = 32

gamma = 0.99 # When you don't know what value of gamma to have, set it to 0.99

# Epsilon-greedy exploration schedule: start with high exploration while Q-values are random,
# then linearly decay down to epsilon_end so the agent increasingly exploits learned Q-values.
epsilon_start = 1.0
epsilon_end = 0.05
epsilon_decay_episodes = 500

# Think generations - parent -son metaphor
n_generations = 500
n_episodes_per_generation = 20 #
max_episode_steps = max_episode_duration = 500

# Creation of the environment
env = gym.make("CartPole-v1")
n_actions = env.action_space.n
# Read state dimensionality directly from the space shape rather than sampling the RNG
n_state_variables = env.observation_space.shape[0]

# Visdom options
episode_line_options = {
    "width": 700,
    "height": 400,
    "title": "Double DQN - Episode Score",
    "xlabel": "# Episodes",
    "ylabel": "Episode Score",
}
generation_line_options = {
    "width": 700,
    "height": 400,
    "title": "Double DQN - Average Generation Score",
    "xlabel": "# Generations",
    "ylabel": "Average Generation Score",
}
vis = visdom.Visdom()

################################################################################################################################
# Buffer in which experiences accumulated over generations will be held
# Only most recent experiences are held - implicit forget mechanism
Experience = namedtuple("Experience", ["state", "action", "reward", "next_state", "is_done_mask"])
class ExperienceBuffer():    
    def __init__(self, buffer_size):
         self.experiences_over_generations = deque(maxlen=buffer_size)

    def add_experience_to_buffer(self, experience):
        self.experiences_over_generations.append(experience)
    
    def sample_from_buffer(self, n_experiences):
        experiences = random.sample(self.experiences_over_generations, n_experiences)
        return experiences
    
    def __len__(self):
        return len(self.experiences_over_generations)

experience_buffer = ExperienceBuffer(buffer_size)

################################################################################################################################
# Define the architecture of the Neural Network
class QNet(nn.Module):   
    
    def __init__(self):
        super(QNet, self).__init__()
        self.fc1 = nn.Linear(n_state_variables, 256)
        self.fc2 = nn.Linear(256, n_actions)
    
    def forward(self, input):
        x = self.fc1(input)
        x = F.relu(x)
        x = self.fc2(x)
        return x

################################################################################################################################
# Define the policy that will be followed - Here an epsilon-greedy policy is defined
def epsilon_greedy_policy(q_network, n_actions):
    def policy_action(state, epsilon):
        # Pick a random point between 0 and 1
        if random.random() < epsilon: # If the point is less than epsilon act by choosing an action at random (Exploration of state action space)
            action = random.choice(range(n_actions))
        else: # Act by choosing the action with the highest action value
            # Action selection is inference only — disable autograd to avoid building an unused computation graph
            with torch.no_grad():
                state_tensor = torch.as_tensor(state, dtype=torch.float32, device=device)
                action = q_network(state_tensor).argmax().item() # Get the item from a torch single value tensor
        return action
    return policy_action

################################################################################################################################
# Define how training takes place
# It is the son that is being trained 
# The parent only provides advice on the value of the actions taken by the son

def train(nn_son, nn_parent, training_loops_per_episode = 10):
    for _ in range(training_loops_per_episode):
        # Sample experiences from the experience buffer and turn them into Tensors.
        # Convert lists of numpy arrays via np.asarray first to avoid PyTorch's slow list-of-ndarrays conversion.
        training_experiences = experience_buffer.sample_from_buffer(batch_size)
        states = torch.as_tensor(np.asarray([e.state for e in training_experiences]), dtype=torch.float32, device=device)
        actions = torch.as_tensor(np.asarray([e.action for e in training_experiences]), dtype=torch.long, device=device)
        rewards = torch.as_tensor(np.asarray([e.reward for e in training_experiences]), dtype=torch.float32, device=device)
        next_states = torch.as_tensor(np.asarray([e.next_state for e in training_experiences]), dtype=torch.float32, device=device)
        is_done_mask = torch.as_tensor(np.asarray([e.is_done_mask for e in training_experiences]), dtype=torch.float32, device=device)

        # Forward pass of the son network to get Q(s, a) for all actions in the current state
        q_values_son = nn_son(states)
        # Based on the actions having been chosen, keep respective Q-values
        q_values_son_chosen = q_values_son.gather(1, actions.reshape(-1, 1))

        # What is the father's advice (Double DQN TD target)?
        # In Double DQN, next-action selection and evaluation are decoupled to reduce overestimation bias:
        #   1. The son chooses the best action in next_states (NOT current states).
        #   2. The father evaluates that chosen action in next_states.
        # Wrapped in torch.no_grad() because the TD target must be treated as a constant —
        # otherwise loss.backward() accumulates gradients in nn_parent and flows through the target branch.
        with torch.no_grad():
            best_next_actions_son = nn_son(next_states).argmax(dim=1, keepdim=True)
            next_q_values_parent = nn_parent(next_states).gather(1, best_next_actions_son)
            q_values_parent_advice = (
                rewards.reshape(-1, 1)
                + gamma * next_q_values_parent * is_done_mask.reshape(-1, 1)
            )
        loss = F.smooth_l1_loss(q_values_son_chosen, q_values_parent_advice)

        # Performing the optimization 
        optimizer.zero_grad() # Zero-ing out partial derivatives from previous steps (pytorch idiosyncracy)
        loss.backward() # Perform backward pass calculating partial derivatives
        optimizer.step() # Update the parameters controlled by the optimizer based on partial derivatives calculated from previous step


################################################################################################################################
# Instantiating the Neural Networks and moving them to the target device before constructing the optimizer
nn_parent = QNet().to(device)
nn_son = QNet().to(device)
# We will be optimizing the son's parameters
optimizer = optim.Adam(nn_son.parameters(), lr=learning_rate)
# epsilon_greedy_policy : Closure with the son neural network
policy = epsilon_greedy_policy(nn_son, n_actions)

##################################################################################################
# Start the training
for generation_id in range(n_generations):
    # Previous son becomes a parent
    # Parent has son which inherits current knowledge
    # This is the point in which synchronization between father and son takes place
    nn_parent.load_state_dict(nn_son.state_dict())

    # Keep track of the total reward in this generation
    generation_score = 0.0

    # The son will have n_episodes_per_generation experiences in his lifetime
    for episode_id in range(n_episodes_per_generation):
        running_episode = generation_id * n_episodes_per_generation + episode_id
        # Linearly decay epsilon from epsilon_start down to epsilon_end so early episodes explore
        # broadly while Q-values are still random, and later episodes exploit learned Q-values.
        decay_fraction = min(1.0, running_episode / epsilon_decay_episodes)
        epsilon = epsilon_start - decay_fraction * (epsilon_start - epsilon_end)

        episode_score = 0.0
        # Sample an initial state
        start_state = env.reset()
        current_state = start_state
        # Play episode / game
        # We will play the game for at most max_episode_steps 
        # (a game might take too much time to end and we would like to be learning something along the way)
        for _ in range(max_episode_steps):
            # Son performs a forward pass to select an action
            action_in_current_state = policy(current_state, epsilon)
            next_state, reward, is_done, info = env.step(action_in_current_state)
            # Only mask out future Q-value on true terminal states (e.g. pole fell), NOT on time-limit
            # truncations (surviving all 500 steps), otherwise Q-values near the horizon are biased toward 0.
            is_truncated = info.get("TimeLimit.truncated", False)
            is_terminal = is_done and not is_truncated
            is_done_mask = 0.0 if is_terminal else 1.0
            experience = Experience(current_state, action_in_current_state, reward, next_state, is_done_mask)
            episode_score += reward
            experience_buffer.add_experience_to_buffer(experience)
            # In case the episode/game is complete (terminal or time-limit truncation) break out of the loop
            if is_done:
                break
            current_state = next_state        
        
        generation_score += episode_score

        vis.line(X=np.array(running_episode).reshape(-1, 1), Y=np.array(episode_score).reshape(-1, 1), env="main", win="Double DQN - Episode Score", opts=episode_line_options, update="append")

        # Now that the episode is finished proceed to training
        # Training should take place only if the experience buffer contains a predefined number of experiences
        if len(experience_buffer) >= minimum_number_of_experiences_in_buffer:
            train(nn_son, nn_parent)


    # Print statistics of what we have gained in this generation after it having been trained
    print("Generation : {}, Average Generation Score : {}, Epsilon : {:.3f}, Experience Buffer Size = {}".format(generation_id + 1, generation_score / n_episodes_per_generation, epsilon, len(experience_buffer)))
    # Visualization of training results
    average_generation_score = generation_score / n_episodes_per_generation
    vis.line(X=np.array(generation_id).reshape(-1, 1), Y=np.array(average_generation_score).reshape(-1, 1), env="main", win="Double DQN - Average Generation Score", opts=generation_line_options, update="append")

# # Saving the model parameters
# PATH = "./double_dqn_weights.pytorch"
# torch.save(nn_son.state_dict(), PATH)

