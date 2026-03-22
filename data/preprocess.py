"""
Preprocess: Code cleaning and tokenization utilities.

Prepares raw code for CodeBERT encoding.
"""

import re
import random
from typing import List, Tuple
from datasets import load_dataset


def infer_bug_type(feedback: str) -> str:
    """
    Infer bug type from feedback text keywords.

    Args:
        feedback: The feedback text to analyze.

    Returns:
        One of: "security", "performance", "style", "logic"
    """
    feedback_lower = feedback.lower()

    security_keywords = ["security", "vulnerability", "injection", "sql", "xss",
                         "authentication", "authorization", "sanitize", "escape"]
    performance_keywords = ["performance", "slow", "o(n", "complexity", "efficient",
                              "optimize", "memory", "cpu", "bottleneck", "cache"]
    style_keywords = ["style", "naming", "format", "indentation", "whitespace",
                      "convention", "pep8", "lint", "readability", "comment"]

    if any(kw in feedback_lower for kw in security_keywords):
        return "security"
    elif any(kw in feedback_lower for kw in performance_keywords):
        return "performance"
    elif any(kw in feedback_lower for kw in style_keywords):
        return "style"
    else:
        return "logic"


def calculate_complexity(code: str) -> float:
    """
    Calculate a simple complexity score based on code metrics.

    Args:
        code: The code snippet.

    Returns:
        A complexity score between 0.0 and 1.0.
    """
    num_lines = len(code.split("\n"))
    # Complexity score: lines / 50 capped at 1.0
    score = min(num_lines / 50.0, 1.0)
    return round(score, 2)


def has_tests(code: str) -> bool:
    """
    Check if the code contains test patterns.

    Args:
        code: The code snippet.

    Returns:
        True if tests are detected, False otherwise.
    """
    test_patterns = [
        r"def test_",
        r"def Test",
        r"unittest",
        r"pytest",
        r"assert",
        r"mock",
    ]
    return any(re.search(pattern, code, re.IGNORECASE) for pattern in test_patterns)


def load_codereviewer_dataset(split: str = "train", max_samples: int = 10000) -> List[dict]:
    """
    Load the Microsoft CodeReviewer dataset from HuggingFace.

    Args:
        split: The dataset split to load ("train" or "test").
        max_samples: Maximum number of samples to load.

    Returns:
        List of normalized dicts with keys:
        - code: str
        - feedback: str
        - language: str
        - bug_type: str (inferred)
        - severity: float (default 0.5)
        - num_lines: int
        - has_tests: bool
        - complexity_score: float
        - revision_number: int (default 0)
    """
    try:
        ds = load_dataset("microsoft/codereview", split=split, streaming=True)
    except Exception as e:
        raise RuntimeError(f"Failed to load dataset 'microsoft/codereview': {e}")

    normalized = []
    for i, sample in enumerate(ds):
        if i >= max_samples:
            break

        code = sample.get("old", "") or sample.get("code", "")
        feedback = sample.get("new", "") or sample.get("feedback", "")

        # Skip empty samples
        if not code or not feedback:
            continue

        num_lines = len(code.split("\n"))

        normalized_sample = {
            "code": code,
            "feedback": feedback,
            "language": sample.get("language", "python").lower(),
            "bug_type": infer_bug_type(feedback),
            "severity": 0.5,  # Default severity
            "num_lines": num_lines,
            "has_tests": has_tests(code),
            "complexity_score": calculate_complexity(code),
            "revision_number": 0,  # Default revision
        }

        normalized.append(normalized_sample)

    return normalized


def split_dataset(
    data: List[dict],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
) -> Tuple[List[dict], List[dict], List[dict]]:
    """
    Split dataset into train, validation, and test sets.

    Args:
        data: The full dataset as a list of dicts.
        train_ratio: Fraction of data for training.
        val_ratio: Fraction of data for validation.

    Returns:
        Tuple of (train_list, val_list, test_list).
    """
    if not data:
        return [], [], []

    # Shuffle data for random split
    shuffled = data.copy()
    random.shuffle(shuffled)

    n = len(shuffled)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)

    train_data = shuffled[:train_end]
    val_data = shuffled[train_end:val_end]
    test_data = shuffled[val_end:]

    return train_data, val_data, test_data
