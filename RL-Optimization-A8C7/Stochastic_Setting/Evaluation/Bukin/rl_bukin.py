import os
import csv
import math
import time
import random
from collections import deque
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt
from tqdm import tqdm
from typing import Tuple

class BukinOptimizationEnv(gym.Env):
    """
    Custom Gym environment for the Bukin Function N. 6 optimization problem.
    This function is known for its sharp ridge, making it a difficult 
    test case for gradient-based and heuristic optimizers.

    Global Minimum: f(-10, 1) = 0
    Search Domain: x in [-15, -5], y in [-3, 3]
    """
    def __init__(self):
        super().__init__()

        # Observation space: [x, y, f(x,y), grad_x, grad_y]
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(5,),
            dtype=np.float32
        )

        # Action space: Discrete step sizes and directions for x and y
        self.step_sizes = np.linspace(0.001, 0.999, 20)
        self.directions = np.array([-1, 1])
        n_actions = len(self.step_sizes) * len(self.directions)
        
        self.action_space = spaces.Tuple((
            spaces.Discrete(n_actions),
            spaces.Discrete(n_actions)
        ))

        # Optimization Parameters
        self.epsilon = 0.2
        self.boundary = 20.0
        self.target = np.array([-10.0, 1.0], dtype=np.float32)
        self.reward_factor = 0.3

        # State initialization
        self.x = 0.0
        self.y = 0.0
        self.reset()

    def func(self, x: float, y: float) -> float:
        """Bukin Function N. 6 evaluation."""
        term1 = 100.0 * math.sqrt(abs(y - 0.01 * x**2))
        term2 = 0.01 * abs(x + 10.0)
        return term1 + term2

    def gradient(self, x: float, y: float) -> tuple:
        """
        Subgradient calculation for Bukin N. 6.
        Handles non-differentiable points by applying a small offset.
        """
        # Handling the sqrt(|y - 0.01x^2|) singularity
        diff_inner = y - 0.01 * x**2
        if abs(diff_inner) < 1e-6:
            diff_inner = 1e-6
            
        common = 50.0 / math.sqrt(abs(diff_inner))
        
        # Gradient of term 1 w.r.t x and y
        if diff_inner > 0:
            t1x = -0.02 * x
            t1y = 1.0
        else:
            t1x = 0.02 * x
            t1y = -1.0
            
        # Handling the |x + 10| singularity
        if abs(x + 10.0) < 1e-6:
            t2x = 0.0  # At the cusp
        else:
            t2x = 1.0 if (x + 10.0) > 0 else -1.0
            
        grad_x = common * t1x + 0.01 * t2x
        grad_y = common * t1y
        
        return grad_x, grad_y

    def step(self, action: tuple):
        action_x, action_y = action
        
        # Decode actions
        sx_idx = action_x // len(self.directions)
        dx = self.step_sizes[sx_idx] * self.directions[action_x % len(self.directions)]
        
        sy_idx = action_y // len(self.directions)
        dy = self.step_sizes[sy_idx] * self.directions[action_y % len(self.directions)]

        prev_val = self.func(self.x, self.y)
        self.x += dx
        self.y += dy

        # Boundary and Terminal Logic
        out_of_bounds = abs(self.x) > self.boundary or abs(self.y) > self.boundary
        
        if out_of_bounds:
            reward = -100.0
            done = True
        else:
            success = (abs(self.x - self.target[0]) < self.epsilon and
                       abs(self.y - self.target[1]) < self.epsilon)
            
            if success:
                reward = 100.0
                done = True
            else:
                # Continuous guidance reward
                current_val = self.func(self.x, self.y)
                reward = -1.0 + self.reward_factor * (prev_val - current_val)
                done = False

        self._update_state()
        return self.state, reward, done, {"target_reached": done and not out_of_bounds}

    def _update_state(self):
        """Recompute the observation vector from the current (x, y) position."""
        self.grad_x, self.grad_y = self.gradient(self.x, self.y)
        clean_state = np.array([
            self.x,
            self.y,
            self.func(self.x, self.y),
            self.grad_x,
            self.grad_y,
        ], dtype=np.float32)

        noise = np.random.normal(
            loc=0.0,
            scale=0.01,
            size=clean_state.shape,
        ).astype(np.float32)

        self.state = clean_state + noise

    def reset(self, x: float = None, y: float = None):
        """Reset to the standard Bukin domain or a specific point."""
        if x is not None and y is not None:
            self.x, self.y = x, y
        else:
            self.x = np.random.uniform(-15.0, -5.0)
            self.y = np.random.uniform(-3.0, 3.0)

        self._update_state()
        return self.state

    def render(self, mode='human'):
        val = self.func(self.x, self.y)
        gx, gy = self.gradient(self.x, self.y)
        print(f"Position: ({self.x:.4f}, {self.y:.4f}) | Global Min: {self.target}")
        print(f"Value: {val:.6f} | Gradients: ({gx:.4f}, {gy:.4f})")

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
    """

    def __init__(self, state, prior_p: float = 0.0, parent=None, action=None):
        self.state = state.copy()
        self.parent = parent
        self.action = action  # (action_x, action_y) that led here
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
        return len(self.children) == 0

    def is_fully_expanded(self) -> bool:
        """
        Uses progressive widening to control branching factor.
        Target child count scales as sqrt(N).
        """
        target_children = max(3, int(np.sqrt(self.visits + 1)))
        return len(self.children) >= target_children

    def get_best_child(self, c_puct: float):
        """Select child using the PUCT (Predictor Upper Confidence Bound) score."""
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
        
        # It uses a separate instance for simulations to avoid disturbing main env state.
        self.sim_env = BukinOptimizationEnv() 
        
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self.temperature = temperature
        self.root = None

        # Dirichlet exploration noise
        self.dirichlet_alpha = 0.3
        self.dirichlet_epsilon = 0.25

        # Cache management
        self.policy_cache: dict = {}
        self.max_cache_size = 1000

    def safe_sample(self, probs) -> int:
        """Sample an index from a probability array with safety clips."""
        probs = np.maximum(probs, 0.0)
        total = probs.sum()
        probs = np.ones_like(probs) / len(probs) if total <= 0 else probs / total
        return np.random.choice(len(probs), p=probs)

    def search(self, state, timeout=None):
        """Perform simulations and return the action based on visit counts."""
        start_time = time.time()

        if self.root is None or not np.array_equal(self.root.state, state):
            self.root = MCTSNode(state=state)

            policy_x, policy_y, _ = self._get_policy_value(state)

            # Inject Dirichlet noise at the root for enhanced exploration
            noise_x = np.random.dirichlet([self.dirichlet_alpha] * len(policy_x))
            noise_y = np.random.dirichlet([self.dirichlet_alpha] * len(policy_y))
            policy_x = (1 - self.dirichlet_epsilon) * policy_x + self.dirichlet_epsilon * noise_x
            policy_y = (1 - self.dirichlet_epsilon) * policy_y + self.dirichlet_epsilon * noise_y
            
            self.root.policy_x = policy_x / policy_x.sum()
            self.root.policy_y = policy_y / policy_y.sum()

        for _ in range(self.num_simulations):
            if timeout and time.time() - start_time > timeout:
                break
            self._simulate()

        return self._select_action()

    def _get_policy_value(self, state):
        """Retrieve policy and value from cache or network."""
        state_key = tuple(state.flatten())

        if state_key in self.policy_cache:
            return self.policy_cache[state_key]

        if len(self.policy_cache) >= self.max_cache_size:
            self.policy_cache.clear()

        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            (policy_x, policy_y), _ = self.policy_net(state_tensor)
            policy_x = policy_x.squeeze().cpu().numpy()
            policy_y = policy_y.squeeze().cpu().numpy()

        value = self.policy_net.get_value(state)
        self.policy_cache[state_key] = (policy_x, policy_y, value)
        return policy_x, policy_y, value

    def _simulate(self):
        """
        Perform a single MCTS simulation: Selection, Expansion, Evaluation, and Backpropagation.
    
        This implementation uses continuous intermediate rewards to guide the tree
        search, rather than discrete terminal outcomes.
        """
        node = self.root
        depth = 0
        path = [node]
    
        x, y = node.state[0], node.state[1]
    
        # --- Phase 1: Selection ---
        while not node.is_leaf() and depth < 10:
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
    
            depth += 1
    
        # --- Phase 2: Expansion ---
        if depth < 10:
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
    
                new_x, new_y = x + dx, y + dy
    
                true_func_value = self.sim_env.func(new_x, new_y)
    
                self.sim_env.x = new_x
                self.sim_env.y = new_y
                self.sim_env._update_state()
                next_state = self.sim_env.state.copy()
    
                prior_p = policy_x[action_x] * policy_y[action_y]
                child = node.expand(action, next_state, prior_p)
                child.true_func_value = float(true_func_value)
    
                path.append(child)
                break
    
        # --- Phase 3: Evaluation ---
        leaf_node = path[-1]
    
        if leaf_node.parent is not None:
            prev_value = (
                leaf_node.parent.true_func_value
                if hasattr(leaf_node.parent, 'true_func_value')
                else float(leaf_node.parent.state[2])
            )
            curr_value = (
                leaf_node.true_func_value
                if hasattr(leaf_node, 'true_func_value')
                else float(leaf_node.state[2])
            )
            value = -1.0 + 0.3 * (prev_value - curr_value)
        else:
            value = 0.0
    
        # --- Phase 4: Backpropagation ---
        for node in reversed(path):
            node.update(value)

    def _select_action(self):
        """Final action selection based on visit counts."""
        if not self.root.children:
            n_actions = len(self.sim_env.step_sizes) * 2
            return (np.random.randint(0, n_actions), np.random.randint(0, n_actions))

        visit_counts = np.array([child.visits for child in self.root.children], dtype=np.float64)

        if self.temperature > 0:
            visit_probs = visit_counts ** (1.0 / self.temperature)
            visit_probs /= visit_probs.sum()
            child_idx = np.random.choice(len(self.root.children), p=visit_probs)
        else:
            child_idx = np.argmax(visit_counts)

        return self.root.children[child_idx].action

    def update_with_move(self, action):
        """Reuse existing tree nodes when possible to preserve statistics."""
        for child in self.root.children:
            if child.action == action:
                self.root = child
                self.root.parent = None
                return
        self.root = None
        if len(self.policy_cache) > 500:
            self.policy_cache.clear()


def evaluate_model(
    policy_net: torch.nn.Module, 
    num_episodes: int = 10, 
    visualize: bool = True, 
    seed: int = 42
) -> Tuple[float, float, float, float]:
    """
    Evaluate trained model performance on the Bukin Optimization Environment.
    
    Returns:
        success_rate (float)
        avg_distance (float)
        avg_steps (float)
        avg_success_steps (float)
    """
    # Setup directories
    output_dir = "evaluation_plots"
    if visualize:
        os.makedirs(output_dir, exist_ok=True)
    
    traj_csv_path = os.path.join(output_dir, "trajectories.csv")
    init_csv_path = os.path.join(output_dir, "initial_states.csv")

    # Metrics containers
    success_count = 0
    success_steps = []
    distances = []
    steps_taken = []
    
    # Controlled randomness for reproducibility
    rng = np.random.RandomState(seed)

    # Open files using context managers for safety
    with open(traj_csv_path, 'w', newline='') as traj_file, \
         open(init_csv_path, 'w', newline='') as init_file:
        
        traj_writer = csv.writer(traj_file)
        init_writer = csv.writer(init_file)

        # Write Headers
        traj_writer.writerow([
            'episode', 'x', 'y', 'f(x,y)', 'grad_x', 'grad_y',
            'step_x', 'step_y', 'dist_x', 'dist_y'
        ])
        init_writer.writerow(['episode', 'initial_x', 'initial_y'])

        for ep in range(num_episodes):
            env = BukinOptimizationEnv()
            opt_x, opt_y = env.target
            mcts = NeuralMCTS2D(policy_net, env, num_simulations=50)

            # Reset environment and record initial state immediately
            state = env.reset()
            init_writer.writerow([ep, state[0], state[1]])

            done, steps = False, 0
            traj_data = {
                'x_pos': [state[0]],
                'y_pos': [state[1]],
                'x_act': [],
                'y_act': []
            }

            print(f"[Episode {ep+1}/{num_episodes}] Start: ({state[0]:.4f}, {state[1]:.4f})")

            while not done and steps < 200:
                mcts.temperature = 0.1
                action = mcts.search(state)

                # Decode actions for logging
                ax, ay = action
                sx = env.step_sizes[ax // 2] * env.directions[ax % 2]
                sy = env.step_sizes[ay // 2] * env.directions[ay % 2]

                state, reward, done, _ = env.step(action)
                steps += 1

                # Record trajectory
                traj_data['x_pos'].append(state[0])
                traj_data['y_pos'].append(state[1])
                traj_data['x_act'].append(sx)
                traj_data['y_act'].append(sy)

                if steps % 10 == 0:
                    print(f"  Step {steps}: Pos=({state[0]:.4f}, {state[1]:.4f}), Reward={reward:.2f}")

                mcts.update_with_move(action)

            # Post-episode metrics
            final_x, final_y = state[0], state[1]
            dx, dy = abs(final_x - opt_x), abs(final_y - opt_y)
            distances.append(math.hypot(final_x - opt_x, final_y - opt_y))
            steps_taken.append(steps)

            success = (dx < env.epsilon and dy < env.epsilon)
            if success:
                success_count += 1
                success_steps.append(steps)

            # Log trajectory data to CSV and generate plots every 100 episodes
            if visualize and (ep % 100 == 0):
                create_episode_eval_plots(traj_data, ep, opt_x, opt_y)

                for i in range(len(traj_data['x_act'])):
                    curr_x = traj_data['x_pos'][i+1]
                    curr_y = traj_data['y_pos'][i+1]
                    fval = env.func(curr_x, curr_y)
                    gx, gy = env.gradient(curr_x, curr_y)
                    
                    traj_writer.writerow([
                        ep, curr_x, curr_y, fval, gx, gy, 
                        traj_data['x_act'][i], traj_data['y_act'][i],
                        abs(curr_x - opt_x), abs(curr_y - opt_y)
                    ])
                traj_file.flush()

    # Calculate final summary metrics
    success_rate = success_count / num_episodes
    avg_distance = np.mean(distances)
    avg_steps = np.mean(steps_taken)
    avg_success_steps = np.mean(success_steps) if success_steps else 0.0

    print("\n--- Final Evaluation Summary ---")
    print(f"Success Rate: {success_rate:.2%}")
    print(f"Average Final Distance: {avg_distance:.4f}")
    print(f"Average Steps Taken: {avg_steps:.2f} ± {np.std(steps_taken):.2f}")
    
    return success_rate, avg_distance, avg_steps, avg_success_steps


def create_episode_eval_plots(traj, ep_num, opt_x, opt_y):
    """Generate diagnostic plots for x/y trajectory and control effort."""
    xs, ys = traj['x_pos'], traj['y_pos']
    sx, sy = traj['x_act'], traj['y_act']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Trajectory Subplot
    steps = range(len(xs))
    ax1.plot(steps, xs, label='State x', color='tab:blue')
    ax1.plot(steps, ys, label='State y', color='tab:red')
    ax1.axhline(opt_x, color='tab:blue', linestyle='--', alpha=0.5, label='Target x')
    ax1.axhline(opt_y, color='tab:red', linestyle='--', alpha=0.5, label='Target y')
    ax1.set_xlabel('Step')
    ax1.set_ylabel('Coordinate Value')
    ax1.set_title(f'Episode {ep_num}: Trajectory')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Action Subplot
    acts = range(len(sx))
    ax2.plot(acts, sx, label=r'$\Delta x$', color='tab:green')
    ax2.plot(acts, sy, label=r'$\Delta y$', color='tab:purple')
    ax2.set_xlabel('Step')
    ax2.set_ylabel('Step Magnitude')
    ax2.set_title(f'Episode {ep_num}: Control Actions')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'evaluation_plots/episode_{ep_num}_diagnostics.png', dpi=150)
    plt.close()


if __name__ == "__main__":
    print("Initializing Bukin Function comprehensive evaluation...")
    
    # Path Configuration
    MODEL_WEIGHTS = "../../Training/rosenbrock_model_stoch.pt" 
    
    device = torch.device("cpu")
    
    # Initialize Model
    policy_net = OptimizationPolicy2D().to(device)
    
    if os.path.exists(MODEL_WEIGHTS):
        policy_net.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=device))
        policy_net.eval()
        
        print(f"Model successfully loaded from {MODEL_WEIGHTS}")
        
        # Run Evaluation
        results = evaluate_model(
            policy_net,
            num_episodes=1000,
            visualize=True
        )
    else:
        print(f"Critical Error: Weights file '{MODEL_WEIGHTS}' not found.")