"""
Heuristic context-feature extraction from raw code, for the "full state"
policy variant at inference time.

The curated training snippets (data/curated_snippets.py) have hand-labeled
bug_type/severity/etc. Real user-submitted code at inference time has none
of that -- these are simple, explainable heuristics that approximate the
same fields, not ground truth. The demo surfaces exactly these inferred
values so the guess is visible, not hidden.
"""

import re
from typing import Any, Dict

SECURITY_KEYWORDS = [
    "exec", "eval", "input(", "pickle", "yaml.load", "shell", "subprocess",
    "sql", "password", "secret", "auth", "token", "hashlib", "md5", "jwt",
]
PERFORMANCE_KEYWORDS = [
    "for ", "while ", "recursive", "fibonacci", "sort", "search", ".append(",
    "range(len(",
]
STYLE_KEYWORDS = [
    "todo", "fixme", "  ", "\t",  # loose indentation / leftover markers
]


def infer_bug_type(code: str) -> str:
    """Infer the dominant issue category from code content via keyword scoring."""
    code_lower = code.lower()

    security_score = sum(1 for kw in SECURITY_KEYWORDS if kw in code_lower) * 2
    performance_score = sum(1 for kw in PERFORMANCE_KEYWORDS if kw in code_lower)
    style_score = sum(1 for kw in STYLE_KEYWORDS if kw in code_lower)

    scores = [("security", security_score), ("performance", performance_score), ("style", style_score)]
    scores.sort(key=lambda x: x[1], reverse=True)

    return scores[0][0] if scores[0][1] > 0 else "logic"


def infer_severity(code: str, bug_type: str) -> float:
    """Rough severity heuristic: more matching keywords / bare eval-like calls -> higher."""
    code_lower = code.lower()
    if bug_type == "security":
        hits = sum(1 for kw in SECURITY_KEYWORDS if kw in code_lower)
        return min(0.5 + 0.15 * hits, 0.95)
    return 0.5


def has_tests(code: str) -> bool:
    test_patterns = [r"def test_", r"unittest", r"pytest", r"assert\b"]
    return any(re.search(p, code, re.IGNORECASE) for p in test_patterns)


def is_function_level(code: str) -> bool:
    return bool(re.search(r"^\s*def\s+\w+\(", code, re.MULTILINE))


def infer_context_features(code: str, language: str = "python") -> Dict[str, Any]:
    """
    Build the same feature dict shape used by data/curated_snippets.py,
    inferred from code alone. Passed straight into
    CodeReviewEnv._encode_bug_context()-equivalent logic.
    """
    bug_type = infer_bug_type(code)
    num_lines = len(code.strip().split("\n"))

    return {
        "bug_type": bug_type,
        "severity": infer_severity(code, bug_type),
        "num_lines": num_lines,
        "has_tests": int(has_tests(code)),
        "is_function_level": int(is_function_level(code)),
        "language": language,
        "complexity_score": min(num_lines / 50.0, 1.0),
        "revision_number": 0,
    }
