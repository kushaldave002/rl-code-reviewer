"""
Tests for CodeReviewEnv.

Verifies state encoding, step transitions, and reward calculation.
"""

import pytest
import numpy as np
from env.code_review_env import CodeReviewEnv, MockEncoder


@pytest.fixture
def sample_snippets():
    """Create sample code snippets for testing."""
    return [
        {
            "code": "def factorial(n):\n    if n == 0:\n        return 1\n    return n * factorial(n-1)",
            "bug_type": "logic",
            "severity": 0.7,
            "num_lines": 4,
            "has_tests": 0,
            "is_function_level": 1,
            "language": "python",
            "complexity_score": 0.5,
            "revision_number": 0,
        },
        {
            "code": "def insecure_eval(user_input):\n    return eval(user_input)",
            "bug_type": "security",
            "severity": 0.9,
            "num_lines": 2,
            "has_tests": 0,
            "is_function_level": 1,
            "language": "python",
            "complexity_score": 0.2,
            "revision_number": 1,
        },
        {
            "code": "for i in range(len(items)):\n    print(items[i])",
            "bug_type": "style",
            "severity": 0.3,
            "num_lines": 2,
            "has_tests": 1,
            "is_function_level": 0,
            "language": "python",
            "complexity_score": 0.1,
            "revision_number": 0,
        },
    ]


@pytest.fixture
def mock_reward_fn():
    """Create a simple mock reward function."""
    def reward_fn(state, action, feedback):
        return float(action) / 8.0  # Simple deterministic reward
    return reward_fn


@pytest.fixture
def env(sample_snippets, mock_reward_fn):
    """Create a CodeReviewEnv fixture with MockEncoder."""
    encoder = MockEncoder(seed=42)
    return CodeReviewEnv(
        code_snippets=sample_snippets,
        reward_fn=mock_reward_fn,
        encoder=encoder,
    )


def test_reset_returns_correct_shape(env):
    """Test that reset returns observation with correct shape (784,)."""
    obs, info = env.reset(seed=42)

    assert isinstance(obs, np.ndarray)
    assert obs.shape == (784,)
    assert obs.dtype == np.float32


def test_step_terminates(env):
    """Test that step returns terminated=True after single step."""
    obs, info = env.reset(seed=42)

    # Take any action
    action = 3
    obs, reward, terminated, truncated, info = env.step(action)

    assert terminated is True
    assert truncated is False


def test_action_space(env):
    """Test that action space is Discrete(8) and all actions are valid."""
    assert env.action_space.n == 8

    obs, info = env.reset(seed=42)

    # Test all actions are valid
    for action in range(8):
        obs, info = env.reset(seed=42 + action)
        obs, reward, terminated, truncated, info = env.step(action)

        assert isinstance(reward, float)
        assert terminated is True


def test_info_contains_required_keys(env):
    """Test that info dict contains required keys."""
    obs, reset_info = env.reset(seed=42)

    # Check reset info
    assert "episode_id" in reset_info
    assert "code_snippet" in reset_info
    assert "bug_type" in reset_info
    assert "language" in reset_info

    # Take step and check step info
    action = 3
    obs, reward, terminated, truncated, info = env.step(action)

    assert "action_name" in info
    assert "feedback_type" in info
    assert "detail_level" in info
    assert "code_snippet" in info
    assert "episode_id" in info
    assert "generated_feedback" in info

    # Verify action_name matches action
    assert info["action_name"] == CodeReviewEnv.ACTION_NAMES[action]


def test_multiple_episodes(env):
    """Test 10 consecutive reset/step cycles without error."""
    for episode in range(10):
        obs, info = env.reset(seed=100 + episode)
        assert obs.shape == (784,)

        # Random action
        action = episode % 8
        obs, reward, terminated, truncated, info = env.step(action)

        assert terminated is True
        assert isinstance(reward, float)
        assert 0.0 <= reward <= 1.0
        assert info["episode_id"] == episode


def test_different_actions_produce_different_rewards(env):
    """Test that different actions produce different rewards."""
    rewards = []

    for action in range(8):
        obs, info = env.reset(seed=42)
        obs, reward, terminated, truncated, info = env.step(action)
        rewards.append(reward)

    # All rewards should be different (since our mock_reward_fn uses action)
    assert len(set(rewards)) == len(rewards)


def test_invalid_action_raises_error(env):
    """Test that invalid action raises ValueError."""
    obs, info = env.reset(seed=42)

    with pytest.raises(ValueError):
        env.step(8)  # Invalid action

    with pytest.raises(ValueError):
        env.step(-1)  # Invalid action
