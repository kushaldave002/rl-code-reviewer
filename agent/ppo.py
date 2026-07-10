"""
PPO: Proximal Policy Optimization for discrete action spaces.

Implements clipped surrogate objective with entropy regularization.

Algorithm overview:
    1. Collect trajectories using current policy
    2. Compute advantages using GAE (Generalized Advantage Estimation)
    3. Update policy for multiple epochs with minibatch gradient descent
    4. Clip ratio of new/old policy to prevent too large updates
    5. Add value loss and entropy bonus to objective

Usage:
    >>> from agent.ppo import PPOAgent
    >>> import numpy as np
    >>>
    >>> agent = PPOAgent(device='cpu')
    >>>
    >>> # Rollout phase
    >>> for _ in range(32):  # collect 32 transitions
    ...     state = np.random.randn(784)
    ...     action, log_prob, value = agent.select_action(state)
    ...     # ... interact with env ...
    ...     reward = np.random.rand()
    ...     done = False
    ...     agent.store_transition(state, action, reward, log_prob, value, done)
    >>>
    >>> # Update phase
    >>> metrics = agent.update()
    >>> print(f"Policy loss: {metrics['policy_loss']:.4f}")
    >>> print(f"Value loss: {metrics['value_loss']:.4f}")
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from agent.policy_net import PolicyNetwork


class PPOAgent:
    """
    PPO Agent for training with Proximal Policy Optimization.

    Uses a rollout buffer to collect experiences, then performs multiple
    epochs of updates using clipped surrogate objective.

    Args:
        state_dim: Dimension of input state (default 784).
        action_dim: Number of discrete actions (default 8).
        lr: Learning rate for optimizer (default 3e-4).
        gamma: Discount factor (default 0.99).
        gae_lambda: GAE lambda parameter (default 0.95).
        clip_epsilon: PPO clipping parameter (default 0.2).
        value_coef: Coefficient for value loss (default 0.5).
        entropy_coef: Coefficient for entropy bonus (default 0.01).
        max_grad_norm: Max gradient norm for clipping (default 0.5).
        update_epochs: Number of epochs per update (default 4).
        minibatch_size: Size of minibatches for updates (default 64).
        device: Device to run on ('cpu' or 'cuda').
    """

    def __init__(
        self,
        state_dim: int = 784,
        action_dim: int = 8,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        max_grad_norm: float = 0.5,
        update_epochs: int = 4,
        minibatch_size: int = 64,
        device: str = 'cpu',
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.update_epochs = update_epochs
        self.minibatch_size = minibatch_size
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')

        # Policy network
        self.policy = PolicyNetwork(state_dim, action_dim).to(self.device)

        # Optimizer
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr, eps=1e-5)

        # Rollout buffer
        self.buffer: Dict[str, List[Any]] = {
            'states': [],
            'actions': [],
            'rewards': [],
            'log_probs': [],
            'values': [],
            'dones': [],
        }
        self.buffer_size = 0

    def select_action(
        self,
        state: np.ndarray,
        deterministic: bool = False,
    ) -> Tuple[int, float, float]:
        """
        Select action using current policy.

        Args:
            state: Current state as numpy array of shape (state_dim,).
            deterministic: If True, select argmax action.

        Returns:
            action: Integer action index.
            log_prob: Log probability of the action.
            value: Value estimate for the state.
        """
        state_tensor = torch.FloatTensor(state).to(self.device)
        action, log_prob, value = self.policy.get_action(state_tensor, deterministic)
        return action, log_prob, value

    def action_probs(self, state: np.ndarray) -> np.ndarray:
        """
        Full softmax distribution over all 8 actions for a given state.

        Used by the demo to show which review strategies the policy
        considered and how confident it was, not just the argmax pick.

        Args:
            state: Current state as numpy array of shape (state_dim,).

        Returns:
            8-element numpy array of probabilities summing to 1.
        """
        state_tensor = torch.FloatTensor(state).to(self.device)
        with torch.no_grad():
            logits, _ = self.policy(state_tensor.unsqueeze(0))
            probs = F.softmax(logits, dim=-1)
        return probs.squeeze(0).cpu().numpy()

    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        log_prob: float,
        value: float,
        done: bool,
    ) -> None:
        """
        Store a transition in the rollout buffer.

        Args:
            state: State before action.
            action: Action taken.
            reward: Reward received.
            log_prob: Log probability of action.
            value: Value estimate for state.
            done: Whether episode terminated.
        """
        self.buffer['states'].append(state)
        self.buffer['actions'].append(action)
        self.buffer['rewards'].append(reward)
        self.buffer['log_probs'].append(log_prob)
        self.buffer['values'].append(value)
        self.buffer['dones'].append(done)
        self.buffer_size += 1

    def compute_gae(
        self,
        next_value: float,
        next_done: bool,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute Generalized Advantage Estimation (GAE).

        GAE computes advantage estimates that balance bias and variance.
        A_t = δ_t + (γλ)δ_{t+1} + (γλ)²δ_{t+2} + ...
        where δ_t = r_t + γV(s_{t+1}) - V(s_t)

        Args:
            next_value: Value estimate for next state.
            next_done: Whether next state is terminal.

        Returns:
            advantages: Advantage estimates of shape (buffer_size,).
            returns: Target returns (advantages + values) of shape (buffer_size,).
        """
        rewards = np.array(self.buffer['rewards'])
        values = np.array(self.buffer['values'])
        dones = np.array(self.buffer['dones'])

        advantages = np.zeros_like(rewards, dtype=np.float32)
        last_gae = 0.0

        for t in reversed(range(self.buffer_size)):
            if t == self.buffer_size - 1:
                next_non_terminal = 1.0 - float(next_done)
                next_val = next_value
            else:
                next_non_terminal = 1.0 - dones[t + 1]
                next_val = values[t + 1]

            # TD error: δ_t = r_t + γV(s_{t+1}) - V(s_t)
            delta = rewards[t] + self.gamma * next_val * next_non_terminal - values[t]

            # GAE: A_t = δ_t + (γλ)(1 - done_{t+1})A_{t+1}
            last_gae = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae
            advantages[t] = last_gae

        # Returns = advantages + values
        returns = advantages + values

        return advantages, returns

    def update(
        self,
        next_value: float = 0.0,
        next_done: bool = True,
    ) -> Dict[str, float]:
        """
        Perform PPO update on collected rollout data.

        Args:
            next_value: Value estimate for state after last transition.
            next_done: Whether episode is done after last transition.

        Returns:
            Dictionary of training metrics including losses and KL divergence.
        """
        if self.buffer_size == 0:
            return {}

        # Compute advantages and returns
        advantages, returns = self.compute_gae(next_value, next_done)

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Convert to tensors
        states = torch.FloatTensor(np.array(self.buffer['states'])).to(self.device)
        actions = torch.LongTensor(self.buffer['actions']).to(self.device)
        old_log_probs = torch.FloatTensor(self.buffer['log_probs']).to(self.device)
        returns = torch.FloatTensor(returns).to(self.device)
        advantages = torch.FloatTensor(advantages).to(self.device)

        # Training metrics
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy_loss = 0.0
        total_loss = 0.0
        approx_kl = 0.0
        clip_fraction = 0.0

        num_updates = 0

        # PPO update for multiple epochs
        for epoch in range(self.update_epochs):
            # Create random minibatches
            indices = np.arange(self.buffer_size)
            np.random.shuffle(indices)

            for start_idx in range(0, self.buffer_size, self.minibatch_size):
                end_idx = min(start_idx + self.minibatch_size, self.buffer_size)
                batch_indices = indices[start_idx:end_idx]

                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_returns = returns[batch_indices]
                batch_advantages = advantages[batch_indices]

                # Evaluate actions with current policy
                new_log_probs, values, entropy = self.policy.evaluate_actions(
                    batch_states, batch_actions
                )

                # Policy loss (clipped surrogate objective)
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(
                    ratio,
                    1 - self.clip_epsilon,
                    1 + self.clip_epsilon,
                ) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss (clipped)
                value_pred_clipped = batch_old_log_probs + torch.clamp(
                    values - batch_old_log_probs,
                    -self.clip_epsilon,
                    self.clip_epsilon,
                )
                value_loss1 = F.mse_loss(values, batch_returns, reduction='mean')
                value_loss2 = F.mse_loss(value_pred_clipped, batch_returns, reduction='mean')
                value_loss = torch.max(value_loss1, value_loss2)

                # Entropy bonus
                entropy_loss = -entropy.mean()

                # Total loss
                loss = (
                    policy_loss
                    + self.value_coef * value_loss
                    + self.entropy_coef * entropy_loss
                )

                # Optimization step
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()

                # Compute KL divergence
                with torch.no_grad():
                    log_ratio = new_log_probs - batch_old_log_probs
                    approx_kl_batch = ((torch.exp(log_ratio) - 1) - log_ratio).mean()
                    approx_kl += approx_kl_batch.item()

                    # Clip fraction
                    clip_fraction_batch = ((ratio - 1.0).abs() > self.clip_epsilon).float().mean()
                    clip_fraction += clip_fraction_batch.item()

                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy_loss += entropy_loss.item()
                total_loss += loss.item()
                num_updates += 1

            # Early stopping if KL divergence is too high
            if approx_kl / num_updates > 0.02:
                break

        # Clear buffer after update
        self.clear_buffer()

        # Average metrics
        if num_updates > 0:
            metrics = {
                'policy_loss': total_policy_loss / num_updates,
                'value_loss': total_value_loss / num_updates,
                'entropy_loss': total_entropy_loss / num_updates,
                'total_loss': total_loss / num_updates,
                'approx_kl': approx_kl / num_updates,
                'clip_fraction': clip_fraction / num_updates,
                'num_updates': num_updates,
                'epochs_completed': epoch + 1,
            }
        else:
            metrics = {}

        return metrics

    def clear_buffer(self) -> None:
        """Clear the rollout buffer."""
        for key in self.buffer:
            self.buffer[key].clear()
        self.buffer_size = 0

    def save(self, path: str) -> None:
        """Save model weights."""
        torch.save({
            'policy_state_dict': self.policy.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, path)

    def load(self, path: str) -> None:
        """Load model weights."""
        checkpoint = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(checkpoint['policy_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])


if __name__ == "__main__":
    # Sanity check with 10-step random environment
    print("=" * 60)
    print("PPO Agent Sanity Check")
    print("=" * 60)

    torch.manual_seed(42)
    np.random.seed(42)

    # Create agent
    agent = PPOAgent(
        state_dim=784,
        action_dim=8,
        lr=3e-4,
        minibatch_size=32,
        update_epochs=4,
        device='cpu',
    )
    print(f"Created PPOAgent with state_dim={agent.state_dim}, action_dim={agent.action_dim}")

    # Collect 10 transitions
    print("\nCollecting 10 random transitions...")
    for step in range(10):
        state = np.random.randn(784)
        action, log_prob, value = agent.select_action(state)
        reward = np.random.randn()  # Random reward
        done = step == 9  # Episode ends after 10 steps

        agent.store_transition(state, action, reward, log_prob, value, done)
        print(f"  Step {step + 1}: action={action}, reward={reward:.3f}, value={value:.3f}")

    # Update
    print("\nRunning PPO update...")
    metrics = agent.update(next_value=0.0, next_done=True)

    print("\nUpdate metrics:")
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.6f}")
        else:
            print(f"  {key}: {value}")

    # Test save/load
    print("\n" + "-" * 60)
    print("Testing save/load...")
    import tempfile
    import os

    with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
        temp_path = f.name

    agent.save(temp_path)
    print(f"Saved to {temp_path}")

    agent2 = PPOAgent(state_dim=784, action_dim=8)
    agent2.load(temp_path)
    print("Loaded successfully")

    # Verify same outputs
    test_state = np.random.randn(784)
    a1, lp1, v1 = agent.select_action(test_state, deterministic=True)
    a2, lp2, v2 = agent2.select_action(test_state, deterministic=True)

    assert a1 == a2, "Actions don't match after loading"
    assert abs(lp1 - lp2) < 1e-6, "Log probs don't match after loading"
    assert abs(v1 - v2) < 1e-6, "Values don't match after loading"
    print(f"✓ Outputs match: action={a1}, log_prob={lp1:.6f}, value={v1:.6f}")

    os.unlink(temp_path)

    print("\n✓ All sanity checks passed!")
