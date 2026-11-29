import os
import random
import time
from collections import deque

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

class OptimizationEnv(gym.Env):
    """
    A 2D optimisation environment based on the Rosenbrock function family.

    The objective is to find the global minimum of:
        f(x, y) = (a - x)^2 + b*(y - x^2)^2
    whose minimum is located at (a, a^2) with f = 0.
    """

    def __init__(self, a: float, b: float):
        super(OptimizationEnv, self).__init__()
        self.a = a
        self.b = b

        # Objective function and its partial derivatives
        self.func   = lambda x, y: (self.a - x)**2 + self.b * (y - x**2)**2
        self.grad_x = lambda x, y: -2 * (self.a - x) + 2 * self.b * (y - x**2) * (-2 * x)
        self.grad_y = lambda x, y:  2 * self.b * (y - x**2)

        # Observation: (x, y, f(x,y), df/dx, df/dy)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(5,), dtype=np.float32
        )

        # Discrete action components
        self.step_sizes = np.linspace(0.001, 0.999, 20)
        self.directions = np.array([-1, 1])

        # Joint action space: (x-axis action, y-axis action)
        n_actions = len(self.step_sizes) * len(self.directions)
        self.action_space = spaces.Tuple([
            spaces.Discrete(n_actions),
            spaces.Discrete(n_actions),
        ])

        # Convergence tolerance and known global optimum
        self.epsilon = 0.2
        self.target = (self.a, self.a**2)

        # Initial position
        self.x = np.random.uniform(-15, 15)
        self.y = np.random.uniform(-15, 15)
        self._update_state()

    def step(self, action):
        """
        Apply an action to the environment.

        Parameters
        ----------
        action : tuple of int
            (action_x, action_y), each encoding a (direction, step_size) pair.

        Returns
        -------
        state   : np.ndarray
        reward  : float
        done    : bool
        info    : dict
        """
        action_x, action_y = action

        # Decode x-axis action
        step_size_idx_x = action_x // len(self.directions)
        direction_idx_x = action_x % len(self.directions)
        dx = self.directions[direction_idx_x] * self.step_sizes[step_size_idx_x]

        # Decode y-axis action
        step_size_idx_y = action_y // len(self.directions)
        direction_idx_y = action_y % len(self.directions)
        dy = self.directions[direction_idx_y] * self.step_sizes[step_size_idx_y]

        # Candidate new position
        new_x = self.x + dx
        new_y = self.y + dy
        prev_value = self.func(self.x, self.y)

        # Boundary check 
        if abs(new_x) > 20 or abs(new_y) > 20:
            reward = -100
            done = True
        else:
            self.x, self.y = new_x, new_y
            done = (
                abs(self.x - self.a) < self.epsilon
                and abs(self.y - self.a**2) < self.epsilon
            )
            reward = (
                100 if done
                else -1 + 0.3 * (prev_value - self.func(self.x, self.y))
            )

        self._update_state()
        return self.state, reward, done, {"target_reached": done}

    def _update_state(self):
        """Recompute the observation vector from the current (x, y) position."""
        self.state = np.array([
            self.x,
            self.y,
            self.func(self.x, self.y),
            self.grad_x(self.x, self.y),
            self.grad_y(self.x, self.y),
        ], dtype=np.float32)

    def reset(self):
        """Reset the environment to a new random starting position."""
        self.x = np.random.uniform(-15, 15)
        self.y = np.random.uniform(-15, 15)
        self._update_state()
        return self.state

    def render(self, mode='human'):
        """Print a summary of the current state."""
        print(
            f"Position: ({self.x:.4f}, {self.y:.4f}) | "
            f"Target: ({self.a:.2f}, {self.a**2:.2f})"
        )
        print(
            f"Function value: {self.func(self.x, self.y):.4f} | "
            f"Gradients: ({self.grad_x(self.x, self.y):.2f}, "
            f"{self.grad_y(self.x, self.y):.2f})"
        )


# ---------------------------------------------------------------------------
# Neural Network (Policy + Value)
# ---------------------------------------------------------------------------

class OptimizationPolicy2D(nn.Module):
    """
    Neural network that jointly outputs:
      - Policy probabilities over x-axis actions.
      - Policy probabilities over y-axis actions.
      - A scalar value estimate of the current state.
    """

    def __init__(self, state_dim: int = 5, action_dim: int = 40, hidden_dim: int = 128):
        super(OptimizationPolicy2D, self).__init__()

        # Shared feature-extraction trunk
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # Policy head: x-axis action probabilities
        self.policy_head_x = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, action_dim),
        )

        # Policy head: y-axis action probabilities
        self.policy_head_y = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, action_dim),
        )

        # Value head: scalar state-value estimate
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x):
        """
        Forward pass through the network.

        Parameters
        ----------
        x : torch.Tensor or array-like
            Shape (batch, state_dim) or (state_dim,).

        Returns
        -------
        (policy_probs_x, policy_probs_y) : tuple of torch.Tensor
        value : torch.Tensor
        """
        if not isinstance(x, torch.Tensor):
            x = torch.FloatTensor(x)
        if x.dim() == 1:
            x = x.unsqueeze(0)

        features = self.shared(x)
        policy_probs_x = F.softmax(self.policy_head_x(features), dim=1)
        policy_probs_y = F.softmax(self.policy_head_y(features), dim=1)
        value = self.value_head(features)

        return (policy_probs_x, policy_probs_y), value

    def get_policy_probs(self, state):
        """Return policy probabilities for a single state (no gradient)."""
        with torch.no_grad():
            x = torch.FloatTensor(state).unsqueeze(0)
            (policy_x, policy_y), _ = self(x)
            return policy_x.squeeze().cpu().numpy(), policy_y.squeeze().cpu().numpy()

    def get_value(self, state) -> float:
        """Return scalar value estimate for a single state (no gradient)."""
        with torch.no_grad():
            x = torch.FloatTensor(state).unsqueeze(0)
            _, value = self(x)
            return value.item()


# ---------------------------------------------------------------------------
# MCTS Node
# ---------------------------------------------------------------------------

class MCTSNode:
    """
    A node in the MCTS tree representing a single environment state.

    Attributes
    ----------
    state     : np.ndarray  — observation at this node.
    parent    : MCTSNode or None
    action    : tuple or None — (action_x, action_y) that led here.
    children  : list of MCTSNode
    visits    : int
    value_sum : float
    prior_p   : float — prior probability from the policy network.
    """

    def __init__(self, state, prior_p: float = 0.0, parent=None, action=None):
        self.state = state.copy()
        self.parent = parent
        self.action = action
        self.children = []

        self.visits = 0
        self.value_sum = 0.0
        self.prior_p = prior_p

    def expand(self, action, next_state, prior_p):
        """Create and attach a new child node; return it."""
        child = MCTSNode(
            state=next_state,
            prior_p=prior_p,
            parent=self,
            action=action,
        )
        self.children.append(child)
        return child

    def update(self, value: float):
        """Accumulate a simulation result into this node's statistics."""
        self.visits += 1
        self.value_sum += value

    def get_value(self) -> float:
        """Mean value estimate Q(s, a)."""
        return self.value_sum / max(1, self.visits)

    def is_leaf(self) -> bool:
        """Return True if the node has no children."""
        return len(self.children) == 0

    def is_fully_expanded(self) -> bool:
        """
        Return True if further expansion should be suppressed.

        Uses progressive widening: the target child count scales as
        sqrt(N) with a minimum of 3.
        """
        target_children = max(3, int(np.sqrt(self.visits + 1)))
        return len(self.children) >= target_children

    def get_best_child(self, c_puct: float):
        """
        Select the child maximising the PUCT score:

            Q(s, a) + c_puct * P(s, a) * sqrt(N(s)) / (1 + N(s, a))
        """
        ucb_scores = [
            child.get_value()
            + c_puct * child.prior_p * np.sqrt(self.visits) / (1 + child.visits)
            for child in self.children
        ]
        return self.children[np.argmax(ucb_scores)]


# ---------------------------------------------------------------------------
# Neural MCTS
# ---------------------------------------------------------------------------

class NeuralMCTS2D:
    """Monte Carlo Tree Search guided by a neural network policy/value function."""

    def __init__(
        self,
        policy_net,
        env,
        num_simulations: int = 500,
        c_puct: float = 1.0,
        temperature: float = 0.2,
    ):
        self.policy_net = policy_net
        self.env = env
        # Separate simulation environment with matching parameters
        self.sim_env = OptimizationEnv(env.a, env.b)
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self.temperature = temperature
        self.root = None
        self.training_iteration = 0

        # Dirichlet exploration noise parameters
        self.dirichlet_alpha = 0.3
        self.dirichlet_epsilon = 0.25

        # Policy cache to reduce redundant network calls
        self.policy_cache: dict = {}
        self.max_cache_size = 1000

    def safe_sample(self, probs) -> int:
        """
        Sample an index from a probability array, handling edge cases.

        Negative values are clipped to zero; a zero-sum array is treated
        as uniform.
        """
        probs = np.maximum(probs, 0.0)
        total = probs.sum()
        probs = np.ones_like(probs) / len(probs) if total <= 0 else probs / total
        return np.random.choice(len(probs), p=probs)

    def search(self, state, timeout=None):
        """
        Run MCTS from the given state and return the selected action.

        Parameters
        ----------
        state   : np.ndarray
        timeout : float or None — optional wall-clock limit in seconds.

        Returns
        -------
        action : tuple of int
        """
        start_time = time.time()

        if self.root is None or not np.array_equal(self.root.state, state):
            self.root = MCTSNode(state=state)

            policy_x, policy_y, _ = self._get_policy_value(state)

            # Add Dirichlet noise to the root policy for exploration
            noise_x = np.random.dirichlet([self.dirichlet_alpha] * len(policy_x))
            noise_y = np.random.dirichlet([self.dirichlet_alpha] * len(policy_y))
            policy_x = (1 - self.dirichlet_epsilon) * policy_x + self.dirichlet_epsilon * noise_x
            policy_y = (1 - self.dirichlet_epsilon) * policy_y + self.dirichlet_epsilon * noise_y
            policy_x /= policy_x.sum()
            policy_y /= policy_y.sum()

            self.root.policy_x = policy_x
            self.root.policy_y = policy_y

        for _ in range(self.num_simulations):
            if timeout and time.time() - start_time > timeout:
                break
            self._simulate()

        return self._select_action()

    def _get_policy_value(self, state):
        """
        Retrieve policy and value from cache, or compute via the network.

        Returns
        -------
        policy_x, policy_y : np.ndarray
        value              : float
        """
        state_key = tuple(state.flatten()) if hasattr(state, 'flatten') else tuple(state)

        if state_key in self.policy_cache:
            return self.policy_cache[state_key]

        if len(self.policy_cache) >= self.max_cache_size:
            self.policy_cache.pop(next(iter(self.policy_cache)))

        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            (policy_x, policy_y), _ = self.policy_net(state_tensor)
            policy_x = policy_x.squeeze().cpu().numpy()
            policy_y = policy_y.squeeze().cpu().numpy()

        value = self.policy_net.get_value(state)
        self.policy_cache[state_key] = (policy_x, policy_y, value)
        return policy_x, policy_y, value

    def _simulate(self):
        """Run one MCTS simulation: selection → expansion → evaluation → backup."""
        node = self.root
        done = False
        depth = 0
        path = [node]

        # Track position incrementally to avoid full environment resets
        x, y = node.state[0], node.state[1]

        # --- Selection ---
        while not node.is_leaf() and not done and depth < 10:
            if not node.is_fully_expanded():
                break

            node = node.get_best_child(self.c_puct)
            path.append(node)

            if node.action is not None:
                action_x, action_y = node.action

                step_size_idx_x = action_x // len(self.sim_env.directions)
                direction_idx_x = action_x % len(self.sim_env.directions)
                dx = (self.sim_env.directions[direction_idx_x]
                      * self.sim_env.step_sizes[step_size_idx_x])

                step_size_idx_y = action_y // len(self.sim_env.directions)
                direction_idx_y = action_y % len(self.sim_env.directions)
                dy = (self.sim_env.directions[direction_idx_y]
                      * self.sim_env.step_sizes[step_size_idx_y])

                x += dx
                y += dy

                if abs(x) > 20 or abs(y) > 20:
                    done = True

            depth += 1

        # --- Expansion ---
        if not done and depth < 10:
            if hasattr(node, 'policy_x') and hasattr(node, 'policy_y'):
                policy_x, policy_y = node.policy_x, node.policy_y
            else:
                policy_x, policy_y, _ = self._get_policy_value(node.state)

            explored_actions = {child.action for child in node.children}

            for _ in range(8):
                action_x = self.safe_sample(policy_x)
                action_y = self.safe_sample(policy_y)
                action = (action_x, action_y)

                if action in explored_actions:
                    continue

                step_size_idx_x = action_x // len(self.sim_env.directions)
                direction_idx_x = action_x % len(self.sim_env.directions)
                dx = (self.sim_env.directions[direction_idx_x]
                      * self.sim_env.step_sizes[step_size_idx_x])

                step_size_idx_y = action_y // len(self.sim_env.directions)
                direction_idx_y = action_y % len(self.sim_env.directions)
                dy = (self.sim_env.directions[direction_idx_y]
                      * self.sim_env.step_sizes[step_size_idx_y])

                new_x = x + dx
                new_y = y + dy

                next_state = np.array([
                    new_x, new_y,
                    self.sim_env.func(new_x, new_y),
                    self.sim_env.grad_x(new_x, new_y),
                    self.sim_env.grad_y(new_x, new_y),
                ], dtype=np.float32)

                boundary_violation = abs(new_x) > 20 or abs(new_y) > 20
                target_reached = (
                    abs(new_x - self.sim_env.a) < self.sim_env.epsilon
                    and abs(new_y - self.sim_env.a**2) < self.sim_env.epsilon
                )
                new_done = boundary_violation or target_reached

                prior_p = policy_x[action_x] * policy_y[action_y]
                child = node.expand(action, next_state, prior_p)
                child.terminal = new_done
                child.target_reached = target_reached
                path.append(child)
                break

        # --- Evaluation ---
        leaf_node = path[-1]

        if getattr(leaf_node, 'terminal', False):
            leaf_x, leaf_y = leaf_node.state[0], leaf_node.state[1]
            if abs(leaf_x) > 20 or abs(leaf_y) > 20:
                value = -100.0
            elif getattr(leaf_node, 'target_reached', False):
                value = 100.0
            else:
                value = 0.0
        else:
            leaf_x, leaf_y = leaf_node.state[0], leaf_node.state[1]
            if leaf_node.parent is not None:
                prev_x, prev_y = leaf_node.parent.state[0], leaf_node.parent.state[1]
                prev_value = self.sim_env.func(prev_x, prev_y)
                curr_value = self.sim_env.func(leaf_x, leaf_y)
                value = -1.0 + 0.3 * (prev_value - curr_value)
            else:
                value = 0.0

        # --- Backpropagation ---
        for node in reversed(path):
            node.update(value)

    def _select_action(self):
        """
        Select the final action based on visit-count statistics.

        Falls back to a uniform random action if the root has no children.
        """
        if not self.root.children:
            n_actions = len(self.sim_env.step_sizes) * len(self.sim_env.directions)
            return (np.random.randint(0, n_actions), np.random.randint(0, n_actions))

        visit_counts = np.array(
            [child.visits for child in self.root.children], dtype=np.float64
        )

        if self.temperature > 0:
            visit_counts = visit_counts ** (1.0 / max(1e-10, self.temperature))
            visit_probs = visit_counts / visit_counts.sum()
            child_idx = np.random.choice(len(self.root.children), p=visit_probs)
        else:
            child_idx = int(np.argmax(visit_counts))

        return self.root.children[child_idx].action

    def update_with_move(self, action):
        """
        Advance the tree root to the child corresponding to *action*.

        If the action is not found among the root's children the tree is
        discarded and the next call to ``search`` will start afresh.
        """
        for child in self.root.children:
            if child.action == action:
                self.root = child
                self.root.parent = None  # Detach to allow garbage collection
                return

        self.root = None

        # Evict cache to avoid stale entries after a tree reset
        if len(self.policy_cache) > 100:
            self.policy_cache.clear()


# ---------------------------------------------------------------------------
# Plotting Helpers
# ---------------------------------------------------------------------------

os.makedirs("training_plots", exist_ok=True)


def create_episode_plots(episode_data: dict, episode_number: int):
    """
    Save a three-panel diagnostic plot for a single training episode.

    Parameters
    ----------
    episode_data   : dict with keys a, b, x_positions, y_positions,
                     x_actions, y_actions, step_numbers, rewards.
    episode_number : int
    """
    a = episode_data['a']
    b = episode_data['b']

    fig, axes = plt.subplots(3, 1, figsize=(15, 12))
    fig.suptitle(f"Episode {episode_number} (a={a:.2f}, b={b:.2f})", y=1.02)

    # Panel 1: X position vs X action
    sc1 = axes[0].scatter(
        episode_data['x_positions'][:-1],
        episode_data['x_actions'],
        c=episode_data['step_numbers'],
        cmap='viridis',
    )
    fig.colorbar(sc1, ax=axes[0], label='Step Number')
    axes[0].set_title('X Position vs X Action')
    axes[0].set_xlabel('X Position')
    axes[0].set_ylabel('X Action (Step Size × Direction)')
    axes[0].grid(True)

    # Panel 2: Y position vs Y action
    sc2 = axes[1].scatter(
        episode_data['y_positions'][:-1],
        episode_data['y_actions'],
        c=episode_data['step_numbers'],
        cmap='viridis',
    )
    fig.colorbar(sc2, ax=axes[1], label='Step Number')
    axes[1].set_title('Y Position vs Y Action')
    axes[1].set_xlabel('Y Position')
    axes[1].set_ylabel('Y Action (Step Size × Direction)')
    axes[1].grid(True)

    # Panel 3: Actions over time
    axes[2].plot(episode_data['step_numbers'], episode_data['x_actions'], 'b-', label='X Actions')
    axes[2].plot(episode_data['step_numbers'], episode_data['y_actions'], 'r-', label='Y Actions')
    axes[2].set_title('Actions vs Step Number')
    axes[2].set_xlabel('Step Number')
    axes[2].set_ylabel('Action (Step Size × Direction)')
    axes[2].legend()
    axes[2].grid(True)

    plt.tight_layout()
    plt.savefig(f'training_plots/episode_{episode_number}_plots.png')
    plt.close()


# ---------------------------------------------------------------------------
# Training Loop
# ---------------------------------------------------------------------------

def train(
    iterations: int = 1000,
    episodes_per_iteration: int = 10,
    mcts_simulations: int = 500,
    learning_rate: float = 0.001,
    batch_size: int = 1000,
    replay_buffer_size: int = 10000,
):
    """
    AlphaZero-style training loop.

    Alternates between self-play (experience collection via MCTS) and
    supervised updates of the policy/value network from a replay buffer.

    Parameters
    ----------
    iterations              : int   — number of training iterations.
    episodes_per_iteration  : int   — self-play episodes per iteration.
    mcts_simulations        : int   — MCTS simulations per move.
    learning_rate           : float
    batch_size              : int   — minibatch size for network updates.
    replay_buffer_size      : int   — maximum replay buffer capacity.

    Returns
    -------
    policy_net      : OptimizationPolicy2D
    mcts            : NeuralMCTS2D   (last episode of the final iteration)
    rewards_history : list of float
    """
    policy_net = OptimizationPolicy2D()
    optimizer = optim.Adam(policy_net.parameters(), lr=learning_rate)
    replay_buffer = deque(maxlen=replay_buffer_size)

    rewards_history = []
    value_losses = []
    policy_losses = []
    episode_data: dict = {}

    print("Starting AlphaZero-style training for parameterised 2D optimisation...")

    total_episodes = 0
    for iteration in range(iterations):

        # ------------------------------------------------------------------ #
        # Self-play phase
        # ------------------------------------------------------------------ #
        for episode in range(episodes_per_iteration):
            a = np.random.uniform(-1.5, 1.5)
            b = np.random.uniform(0.1, 1.5)
            env = OptimizationEnv(a, b)
            mcts = NeuralMCTS2D(
                policy_net,
                env,
                num_simulations=mcts_simulations,
                c_puct=1.0,
                temperature=0.2,
            )

            state = env.reset()
            done = False
            episode_reward = 0
            steps = 0
            episode_experiences = []

            current_episode = total_episodes + episode + 1
            track_episode = (current_episode == 1 or current_episode % 100 == 0)

            if track_episode:
                episode_data[current_episode] = {
                    'a': a,
                    'b': b,
                    'x_positions': [state[0]],
                    'y_positions': [state[1]],
                    'x_actions': [],
                    'y_actions': [],
                    'step_numbers': [],
                    'rewards': [],
                }

            print(
                f"Episode {current_episode}: a={a:.2f}, b={b:.2f} | "
                f"Start ({state[0]:.4f}, {state[1]:.4f})"
            )

            while not done and steps < 200:
                action = mcts.search(state)

                # Build policy targets from MCTS visit counts
                target_policy_x = np.zeros(40)
                target_policy_y = np.zeros(40)
                if mcts.root and mcts.root.children:
                    total_visits = sum(child.visits for child in mcts.root.children)
                    for child in mcts.root.children:
                        if child.action is not None:
                            ax, ay = child.action
                            target_policy_x[ax] += child.visits / total_visits
                            target_policy_y[ay] += child.visits / total_visits

                next_state, reward, done, info = env.step(action)
                episode_reward += reward

                # Decode action for plotting
                action_x, action_y = action
                actual_action_x = (
                    env.step_sizes[action_x // len(env.directions)]
                    * env.directions[action_x % len(env.directions)]
                )
                actual_action_y = (
                    env.step_sizes[action_y // len(env.directions)]
                    * env.directions[action_y % len(env.directions)]
                )

                if track_episode:
                    episode_data[current_episode]['x_positions'].append(next_state[0])
                    episode_data[current_episode]['y_positions'].append(next_state[1])
                    episode_data[current_episode]['x_actions'].append(actual_action_x)
                    episode_data[current_episode]['y_actions'].append(actual_action_y)
                    episode_data[current_episode]['step_numbers'].append(steps)
                    episode_data[current_episode]['rewards'].append(reward)

                episode_experiences.append({
                    'state': state.copy(),
                    'action': action,
                    'reward': reward,
                    'next_state': next_state.copy(),
                    'done': done,
                    'target_policy_x': target_policy_x,
                    'target_policy_y': target_policy_y,
                })

                state = next_state
                steps += 1
                mcts.update_with_move(action)

            final_distance = [abs(state[0] - a), abs(state[1] - a**2)]
            rewards_history.append(episode_reward)

            # Compute discounted value targets and add to replay buffer
            value_target = 0.0
            for t in reversed(range(len(episode_experiences))):
                exp = episode_experiences[t]
                scaled_reward = exp['reward'] / 100.0
                value_target = scaled_reward + 0.99 * value_target * (1 - exp['done'])
                exp['value_target'] = value_target
                replay_buffer.append(exp)

            print(
                f"  Episode finished: Reward={episode_reward:.2f}, "
                f"Final position=({state[0]:.4f}, {state[1]:.4f}), "
                f"Distance to optimum=({final_distance[0]:.4f}, {final_distance[1]:.4f})"
            )

            if track_episode and current_episode > 1:
                create_episode_plots(episode_data[current_episode], current_episode)

        total_episodes += episodes_per_iteration
        mcts.training_iteration += 1

        # ------------------------------------------------------------------ #
        # Learning phase
        # ------------------------------------------------------------------ #
        if len(replay_buffer) >= batch_size:
            batch = random.sample(replay_buffer, batch_size)

            states = torch.FloatTensor([exp['state'] for exp in batch])
            value_targets = torch.FloatTensor(
                [exp['value_target'] for exp in batch]
            ).unsqueeze(1)
            target_policy_x = torch.FloatTensor(
                [exp['target_policy_x'] for exp in batch]
            )
            target_policy_y = torch.FloatTensor(
                [exp['target_policy_y'] for exp in batch]
            )

            (policy_x, policy_y), value_pred = policy_net(states)

            value_loss = F.mse_loss(value_pred, value_targets)
            policy_loss_x = -torch.mean(
                torch.sum(target_policy_x * torch.log(policy_x + 1e-10), dim=1)
            )
            policy_loss_y = -torch.mean(
                torch.sum(target_policy_y * torch.log(policy_y + 1e-10), dim=1)
            )
            policy_loss = policy_loss_x + policy_loss_y
            total_loss = value_loss + policy_loss

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            value_losses.append(value_loss.item())
            policy_losses.append(policy_loss.item())

            print(
                f"Iteration {iteration + 1}: "
                f"Value Loss={value_loss.item():.4f}, "
                f"Policy Loss={policy_loss.item():.4f}"
            )

        if (iteration + 1) % 100 == 0:
            torch.save(
                policy_net.state_dict(),
                f"optimization_model_iter_{iteration + 1}.pt",
            )

    # Final reward curve
    plt.figure(figsize=(10, 6))
    plt.plot(rewards_history)
    plt.title('Episode Rewards Over Training')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.grid(True)
    plt.savefig('training_plots/rewards_history.png')
    plt.close()

    torch.save(policy_net.state_dict(), "optimization_model_final.pt")
    return policy_net, mcts, rewards_history


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    np.random.seed(42)
    torch.manual_seed(42)
    random.seed(42)

    os.makedirs("logs", exist_ok=True)

    print("Starting training on Rosenbrock-like optimisation problem...")
    print("\n===== PHASE 1: Initial Exploration =====")

    policy_net, mcts, rewards_phase1 = train(
        iterations=400,
        episodes_per_iteration=5,
        mcts_simulations=50,
        batch_size=1000,
        learning_rate=0.001,
    )

    torch.save(policy_net.state_dict(), "rosenbrock_model_phase1.pt")