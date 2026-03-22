"""
PolicyNetwork: Neural network for PPO with shared trunk and separate policy/value heads.

Architecture:
    - Shared trunk: Linear(784, 256) -> LayerNorm(256) -> ReLU -> Linear(256, 128) -> ReLU
    - Policy head: Linear(128, 8) -> logits for Categorical distribution
    - Value head: Linear(128, 1) -> scalar value estimate

Usage:
    >>> import torch
    >>> from agent.policy_net import PolicyNetwork
    >>>
    >>> policy = PolicyNetwork(state_dim=784, action_dim=8)
    >>> state = torch.randn(4, 784)  # batch of 4 states
    >>> logits, value = policy(state)
    >>> print(f"Logits shape: {logits.shape}")  # (4, 8)
    >>> print(f"Value shape: {value.shape}")    # (4, 1)
    >>>
    >>> # Get action
    >>> action, log_prob, value = policy.get_action(state[0])
    >>> print(f"Action: {action}, Log prob: {log_prob:.3f}, Value: {value:.3f}")
"""

from typing import Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


class PolicyNetwork(nn.Module):
    """
    Policy network with shared trunk for PPO.

    Outputs both action logits (for policy) and value estimates (for critic).
    Uses layer normalization for training stability.

    Args:
        state_dim: Dimension of input state (default 784).
        action_dim: Number of discrete actions (default 8).
        hidden_dim: Hidden layer size for shared trunk (default 256).
    """

    def __init__(
        self,
        state_dim: int = 784,
        action_dim: int = 8,
        hidden_dim: int = 256,
    ):
        super().__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim

        # Shared trunk
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)  # 128

        # Policy head (outputs logits for Categorical)
        self.policy_head = nn.Linear(hidden_dim // 2, action_dim)

        # Value head (outputs scalar)
        self.value_head = nn.Linear(hidden_dim // 2, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights with orthogonal initialization."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=nn.init.calculate_gain('relu'))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        state: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through the network.

        Args:
            state: Input state tensor of shape (batch, state_dim).

        Returns:
            logits: Action logits of shape (batch, action_dim).
            value: Value estimates of shape (batch, 1).
        """
        x = self.fc1(state)
        x = self.ln1(x)
        x = F.relu(x)
        x = self.fc2(x)
        x = F.relu(x)

        logits = self.policy_head(x)
        value = self.value_head(x)

        return logits, value

    def get_action(
        self,
        state: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[int, float, float]:
        """
        Sample an action from the policy given a state.

        Args:
            state: Input state tensor of shape (state_dim,) or (1, state_dim).
            deterministic: If True, return argmax action (no sampling).

        Returns:
            action: Integer action index.
            log_prob: Log probability of the action.
            value: Value estimate for the state.
        """
        if state.dim() == 1:
            state = state.unsqueeze(0)

        with torch.no_grad():
            logits, value = self.forward(state)

        if deterministic:
            action = torch.argmax(logits, dim=-1)
            log_prob = torch.zeros(1)  # No sampling, log prob is 0
        else:
            dist = Categorical(logits=logits)
            action = dist.sample()
            log_prob = dist.log_prob(action)

        return (
            action.item(),
            log_prob.item(),
            value.squeeze().item(),
        )

    def evaluate_actions(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluate log probabilities, values, and entropy for given states and actions.

        Used during PPO update to re-evaluate actions taken during rollout.

        Args:
            states: Batch of states, shape (batch, state_dim).
            actions: Batch of actions taken, shape (batch,).

        Returns:
            log_probs: Log probabilities of actions, shape (batch,).
            values: Value estimates, shape (batch,).
            entropy: Entropy of policy distribution, shape (batch,).
        """
        logits, values = self.forward(states)
        dist = Categorical(logits=logits)

        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()

        return log_probs, values.squeeze(-1), entropy


if __name__ == "__main__":
    # Sanity check
    print("=" * 60)
    print("PolicyNetwork Sanity Check")
    print("=" * 60)

    torch.manual_seed(42)

    # Create network
    policy = PolicyNetwork(state_dim=784, action_dim=8)
    print(f"Created PolicyNetwork: state_dim={policy.state_dim}, action_dim={policy.action_dim}")

    # Test forward pass
    batch_size = 4
    states = torch.randn(batch_size, 784)
    logits, values = policy(states)

    print(f"\nForward pass:")
    print(f"  Input shape: {states.shape}")
    print(f"  Logits shape: {logits.shape}")
    print(f"  Values shape: {values.shape}")
    print(f"  Logits range: [{logits.min():.3f}, {logits.max():.3f}]")
    print(f"  Values range: [{values.min():.3f}, {values.max():.3f}]")

    # Test get_action
    print(f"\nSampling actions:")
    for i in range(3):
        state = torch.randn(784)
        action, log_prob, value = policy.get_action(state)
        print(f"  Sample {i+1}: action={action}, log_prob={log_prob:.3f}, value={value:.3f}")

    # Test evaluate_actions
    actions = torch.randint(0, 8, (batch_size,))
    log_probs, values, entropy = policy.evaluate_actions(states, actions)
    print(f"\nEvaluate actions:")
    print(f"  Actions: {actions.tolist()}")
    print(f"  Log probs shape: {log_probs.shape}")
    print(f"  Values shape: {values.shape}")
    print(f"  Entropy shape: {entropy.shape}, mean: {entropy.mean():.3f}")

    # Count parameters
    total_params = sum(p.numel() for p in policy.parameters())
    print(f"\nTotal parameters: {total_params:,}")

    print("\n✓ All sanity checks passed!")
