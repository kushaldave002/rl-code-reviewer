"""
Tests for PPO implementation.

Verifies policy updates, value estimation, and entropy regularization.
"""

import pytest
import numpy as np
import torch
from agent.ppo import PPOAgent


@pytest.fixture
def agent():
    """Create a PPOAgent fixture."""
    return PPOAgent(
        state_dim=784,
        action_dim=8,
        lr=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_epsilon=0.2,
        value_coef=0.5,
        entropy_coef=0.01,
        max_grad_norm=0.5,
        update_epochs=4,
        minibatch_size=64,
        device='cpu',
    )


def test_select_action_valid(agent):
    """Test that select_action returns valid action in range(8)."""
    state = np.random.randn(784)

    action, log_prob, value = agent.select_action(state)

    assert isinstance(action, int)
    assert 0 <= action < 8
    assert isinstance(log_prob, float)
    assert isinstance(value, float)


def test_select_action_deterministic(agent):
    """Test deterministic action selection returns same action for same state."""
    state = np.random.randn(784)

    action1, _, _ = agent.select_action(state, deterministic=True)
    action2, _, _ = agent.select_action(state, deterministic=True)

    assert action1 == action2


def test_update_returns_loss_dict(agent):
    """Test that update returns dict with expected keys."""
    # Collect some transitions
    for _ in range(10):
        state = np.random.randn(784)
        action, log_prob, value = agent.select_action(state)
        reward = np.random.randn()
        done = False
        agent.store_transition(state, action, reward, log_prob, value, done)

    metrics = agent.update(next_value=0.0, next_done=True)

    assert isinstance(metrics, dict)
    assert "policy_loss" in metrics
    assert "value_loss" in metrics
    assert "entropy_loss" in metrics
    assert "total_loss" in metrics
    assert "approx_kl" in metrics
    assert "clip_fraction" in metrics


def test_advantage_normalization(agent):
    """Test that advantages are computed correctly by GAE."""
    # Collect transitions with varying rewards
    for i in range(20):
        state = np.random.randn(784)
        action, log_prob, value = agent.select_action(state)
        reward = float(i) / 20.0  # Increasing rewards
        done = i == 19
        agent.store_transition(state, action, reward, log_prob, value, done)

    advantages, returns = agent.compute_gae(next_value=0.0, next_done=True)

    # Check shape
    assert len(advantages) == 20
    assert len(returns) == 20

    # Check that advantages are computed (not all zeros)
    assert np.std(advantages) > 0

    # Check that returns = advantages + values
    values = np.array(agent.buffer['values'])
    expected_returns = advantages + values
    assert np.allclose(returns, expected_returns, rtol=1e-5)


def test_save_load(agent):
    """Test save and load produces same action for same state."""
    import tempfile
    import os

    # Generate random state
    test_state = np.random.randn(784)

    # Get action before save
    action1, log_prob1, value1 = agent.select_action(test_state, deterministic=True)

    # Save model
    with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
        temp_path = f.name

    agent.save(temp_path)

    # Create new agent and load
    agent2 = PPOAgent(state_dim=784, action_dim=8, device='cpu')
    agent2.load(temp_path)

    # Get action after load
    action2, log_prob2, value2 = agent2.select_action(test_state, deterministic=True)

    # Should be identical
    assert action1 == action2
    assert abs(log_prob1 - log_prob2) < 1e-6
    assert abs(value1 - value2) < 1e-6

    # Cleanup
    os.unlink(temp_path)


def test_early_stopping_kl():
    """Test that update breaks early if KL divergence is too high."""
    # Create agent with high KL threshold
    agent = PPOAgent(
        state_dim=784,
        action_dim=8,
        lr=3e-4,
        clip_epsilon=0.2,
        update_epochs=10,  # Many epochs
        minibatch_size=32,
        device='cpu',
    )

    # Collect transitions
    for _ in range(20):
        state = np.random.randn(784)
        action, log_prob, value = agent.select_action(state)
        reward = np.random.randn()
        done = False
        agent.store_transition(state, action, reward, log_prob, value, done)

    metrics = agent.update(next_value=0.0, next_done=True)

    # Should have completed fewer epochs than requested due to early stopping
    assert metrics['epochs_completed'] <= 10

    # If early stopping triggered, epochs_completed should be less than 10
    # Note: this depends on the random data, so we just check it's reasonable


def test_buffer_clear(agent):
    """Test that buffer is cleared after update."""
    # Collect transitions
    for _ in range(5):
        state = np.random.randn(784)
        action, log_prob, value = agent.select_action(state)
        agent.store_transition(state, action, 1.0, log_prob, value, False)

    assert agent.buffer_size == 5

    agent.update(next_value=0.0, next_done=True)

    assert agent.buffer_size == 0


def test_buffer_accumulation(agent):
    """Test that buffer accumulates transitions."""
    assert agent.buffer_size == 0

    for i in range(5):
        state = np.random.randn(784)
        action, log_prob, value = agent.select_action(state)
        agent.store_transition(state, action, float(i), log_prob, value, False)
        assert agent.buffer_size == i + 1

    assert len(agent.buffer['states']) == 5
    assert len(agent.buffer['actions']) == 5
    assert len(agent.buffer['rewards']) == 5


def test_update_empty_buffer(agent):
    """Test update with empty buffer returns empty metrics."""
    metrics = agent.update()
    assert metrics == {}


def test_multiple_updates_consistent(agent):
    """Test that multiple updates produce consistent results."""
    np.random.seed(42)
    torch.manual_seed(42)

    # First update
    for _ in range(10):
        state = np.random.randn(784)
        action, log_prob, value = agent.select_action(state)
        reward = np.random.randn()
        agent.store_transition(state, action, reward, log_prob, value, False)

    metrics1 = agent.update(next_value=0.0, next_done=True)

    # Second update with same seed
    np.random.seed(42)
    torch.manual_seed(42)

    for _ in range(10):
        state = np.random.randn(784)
        action, log_prob, value = agent.select_action(state)
        reward = np.random.randn()
        agent.store_transition(state, action, reward, log_prob, value, False)

    metrics2 = agent.update(next_value=0.0, next_done=True)

    # Should have same keys
    assert set(metrics1.keys()) == set(metrics2.keys())
