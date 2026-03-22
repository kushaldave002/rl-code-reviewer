"""
Tests for RewardModel.

Verifies preference learning and score consistency.
"""

import pytest
import numpy as np
import torch
from env.reward_model import MockRewardModel


@pytest.fixture
def mock_model():
    """Create a MockRewardModel fixture."""
    return MockRewardModel(seed=42)


def test_score_returns_float_in_range(mock_model):
    """Test that score returns float in [0.0, 1.0]."""
    code = "def hello():\n    pass"
    feedback = "Add docstring"

    score = mock_model.score(code, feedback)

    assert isinstance(score, float)
    assert 0.0 <= score <= 1.0


def test_score_batch_length(mock_model):
    """Test that score_batch returns list with same length as input."""
    codes = [
        "def a(): pass",
        "def b():\n    return 1",
        "class C:\n    pass",
    ]
    feedbacks = [
        "Good.",
        "Add docstring.",
        "Consider inheritance.",
    ]

    scores = mock_model.score_batch(codes, feedbacks)

    assert isinstance(scores, list)
    assert len(scores) == len(codes)
    assert all(isinstance(s, float) for s in scores)
    assert all(0.0 <= s <= 1.0 for s in scores)


def test_score_detinistic_with_same_seed():
    """Test that same seed produces same scores."""
    model1 = MockRewardModel(seed=42)
    model2 = MockRewardModel(seed=42)

    code = "def test(): pass"
    feedback = "Test feedback"

    score1 = model1.score(code, feedback)
    score2 = model2.score(code, feedback)

    assert score1 == score2


def test_score_batch_empty(mock_model):
    """Test score_batch with empty lists."""
    scores = mock_model.score_batch([], [])
    assert scores == []


def test_bradley_terry_loss_direction():
    """
    Test that after training on synthetic pairs, preferred feedback scores higher.

    This test simulates the Bradley-Terry training by creating a simple neural network
    and training it on preference pairs.
    """
    # Create synthetic preference data (10 pairs)
    np.random.seed(42)
    torch.manual_seed(42)

    # Simple neural network to learn preferences
    class SimplePreferenceNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(10, 1)
            self.sigmoid = torch.nn.Sigmoid()

        def forward(self, x):
            return self.sigmoid(self.fc(x))

    net = SimplePreferenceNet()
    optimizer = torch.optim.Adam(net.parameters(), lr=0.01)

    # Generate 10 synthetic pairs
    # Each pair: preferred has higher feature values than rejected
    preference_pairs = []
    for i in range(10):
        preferred = torch.randn(1, 10) + 0.5  # Higher values
        rejected = torch.randn(1, 10) - 0.5   # Lower values
        preference_pairs.append((preferred, rejected))

    # Train for 50 steps
    for step in range(50):
        total_loss = 0.0
        for preferred, rejected in preference_pairs:
            optimizer.zero_grad()

            score_preferred = net(preferred)
            score_rejected = net(rejected)

            # Bradley-Terry loss: encourage score(preferred) > score(rejected)
            diff = score_preferred - score_rejected
            loss = -torch.log(torch.sigmoid(diff) + 1e-8)

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

    # Test: preferred should score higher than rejected on average
    preferred_scores = []
    rejected_scores = []

    net.eval()
    with torch.no_grad():
        for preferred, rejected in preference_pairs:
            pref_score = net(preferred).item()
            rej_score = net(rejected).item()
            preferred_scores.append(pref_score)
            rejected_scores.append(rej_score)

    avg_preferred = np.mean(preferred_scores)
    avg_rejected = np.mean(rejected_scores)

    # Preferred should score higher
    assert avg_preferred > avg_rejected

    # On most pairs, preferred should be higher
    correct_count = sum(p > r for p, r in zip(preferred_scores, rejected_scores))
    assert correct_count >= 7  # At least 7/10 should be correct


def test_mock_train_on_preferences_returns_history(mock_model):
    """Test that train_on_preferences returns proper history dict."""
    import tempfile
    import json

    # Create minimal preference data
    preference_data = [
        {
            "code": "def test(): pass",
            "feedback_a": "Good.",
            "feedback_b": "Add docstring.",
            "preferred": "a",
        },
        {
            "code": "class Test: pass",
            "feedback_a": "Fine.",
            "feedback_b": "Good class.",
            "preferred": "b",
        },
    ]

    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump(preference_data, f)
        temp_path = f.name

    history = mock_model.train_on_preferences(temp_path, epochs=3)

    assert "train_loss" in history
    assert "val_loss" in history
    assert len(history["train_loss"]) == 3
    assert len(history["val_loss"]) == 3

    import os
    os.unlink(temp_path)


def test_save_load_noop(mock_model, capsys):
    """Test that save/load are no-ops for MockRewardModel."""
    mock_model.save("/tmp/test_model.pt")
    captured = capsys.readouterr()
    assert "MockRewardModel" in captured.out
    assert "Pretending to save" in captured.out

    mock_model.load("/tmp/test_model.pt")
    captured = capsys.readouterr()
    assert "MockRewardModel" in captured.out
    assert "Pretending to load" in captured.out
