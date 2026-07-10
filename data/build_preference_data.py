"""
BuildPreferenceData: Construct preference pairs from CodeReviewer dataset.

Creates (preferred, rejected) pairs for reward model training.
"""

import json
import re
from typing import List, Optional

try:
    from tqdm import tqdm
except ImportError:
    # Fallback if tqdm is not installed
    def tqdm(iterable, *args, **kwargs):
        return iterable

# Action mapping from prompt_templates
BUG_TYPE_TO_ACTION = {
    "security": {"brief": 0, "detailed": 1},
    "logic": {"brief": 2, "detailed": 3},
    "style": {"brief": 4, "detailed": 5},
    "performance": {"brief": 6, "detailed": 7},
}

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "must", "shall",
    "can", "need", "dare", "ought", "used", "to", "of", "in",
    "for", "on", "with", "at", "by", "from", "as", "into",
    "through", "during", "before", "after", "above", "below",
    "between", "under", "again", "further", "then", "once",
    "here", "there", "when", "where", "why", "how", "all",
    "each", "few", "more", "most", "other", "some", "such",
    "no", "nor", "not", "only", "own", "same", "so", "than",
    "too", "very", "just", "and", "but", "if", "or", "because",
    "until", "while", "this", "that", "these", "those", "i",
    "me", "my", "myself", "we", "our", "you", "your", "he",
    "him", "his", "she", "her", "it", "its", "they", "them",
}


def tokenize(text: str) -> set:
    """
    Tokenize text and return set of content words (excluding stopwords).

    Args:
        text: The text to tokenize.

    Returns:
        Set of lowercase content words.
    """
    # Remove code blocks and normalize
    text = re.sub(r"```[\s\S]*?```", "", text)
    text = re.sub(r"`[^`]+`", "", text)

    # Split on non-alphanumeric and filter
    tokens = re.findall(r"\b[a-zA-Z]+\b", text.lower())
    return set(t for t in tokens if t not in STOPWORDS and len(t) > 2)


def keyword_overlap_score(generated: str, reference: str) -> float:
    """
    Compute Jaccard similarity on content words between generated and reference.

    Args:
        generated: The generated feedback text.
        reference: The reference feedback text.

    Returns:
        Jaccard similarity score between 0.0 and 1.0.
    """
    gen_tokens = tokenize(generated)
    ref_tokens = tokenize(reference)

    if not gen_tokens and not ref_tokens:
        return 1.0
    if not gen_tokens or not ref_tokens:
        return 0.0

    intersection = len(gen_tokens & ref_tokens)
    union = len(gen_tokens | ref_tokens)

    return intersection / union if union > 0 else 0.0


def bertscore_similarity(generated: str, reference: str) -> float:
    """
    Compute BERTScore similarity (requires bertscore package).

    Args:
        generated: The generated feedback text.
        reference: The reference feedback text.

    Returns:
        F1 score from BERTScore, or falls back to keyword_overlap_score.
    """
    try:
        from bertscore import score as bert_score

        # BERTScore expects lists
        preds = [generated]
        refs = [reference]
        _, _, f1 = bert_score(preds, refs, lang="en", verbose=False)
        return float(f1[0])
    except ImportError:
        # Fall back to keyword overlap if BERTScore not available
        return keyword_overlap_score(generated, reference)


def score_feedback(
    generated: str,
    reference: str,
    use_bertscore: bool = False,
) -> float:
    """
    Score generated feedback against reference.

    Args:
        generated: The generated feedback.
        reference: The reference feedback.
        use_bertscore: Whether to use BERTScore (default: keyword overlap).

    Returns:
        Similarity score between 0.0 and 1.0.
    """
    if use_bertscore:
        return bertscore_similarity(generated, reference)
    return keyword_overlap_score(generated, reference)


def get_action_for_bug_type(bug_type: str, detailed: bool = True) -> int:
    """
    Get the action ID for a given bug type and detail level.

    Args:
        bug_type: One of "security", "logic", "style", "performance".
        detailed: Whether to use detailed (True) or brief (False) action.

    Returns:
        Action ID (0-7).
    """
    if bug_type not in BUG_TYPE_TO_ACTION:
        bug_type = "logic"

    detail_key = "detailed" if detailed else "brief"
    return BUG_TYPE_TO_ACTION[bug_type][detail_key]


def build_preference_pairs(
    data: List[dict],
    generator,
    n_pairs: int = 5000,
    use_bertscore: bool = False,
) -> List[dict]:
    """
    Build preference pairs for reward model training.

    For each code snippet, generates two feedback candidates:
    - "good" action: matching bug_type + detailed
    - "bad" action: mismatched bug_type + brief

    Args:
        data: List of normalized dataset samples.
        generator: A generator with generate() method (FeedbackGenerator or MockGenerator).
        n_pairs: Number of preference pairs to generate.
        use_bertscore: Whether to use BERTScore (default: keyword overlap).

    Returns:
        List of preference pairs with keys:
        - code: The code snippet
        - feedback_a: First feedback candidate
        - feedback_b: Second feedback candidate
        - preferred: "A" or "B" indicating which is preferred
        - score_a: Score for feedback_a
        - score_b: Score for feedback_b
    """
    pairs = []
    all_bug_types = ["security", "logic", "style", "performance"]

    for i, sample in enumerate(tqdm(data[:n_pairs], desc="Building preference pairs")):
        code = sample["code"]
        reference = sample["feedback"]
        bug_type = sample.get("bug_type", "logic")

        # Good action: matching bug_type + detailed
        good_action = get_action_for_bug_type(bug_type, detailed=True)

        # Bad action: mismatched bug_type + brief
        mismatched = [bt for bt in all_bug_types if bt != bug_type]
        bad_bug_type = mismatched[i % len(mismatched)]
        bad_action = get_action_for_bug_type(bad_bug_type, detailed=False)

        try:
            feedback_a = generator.generate(code, good_action)
            feedback_b = generator.generate(code, bad_action)
        except Exception as e:
            # Skip failed generations
            continue

        # Score both against reference
        score_a = score_feedback(feedback_a, reference, use_bertscore=use_bertscore)
        score_b = score_feedback(feedback_b, reference, use_bertscore=use_bertscore)

        # Determine preference
        preferred = "A" if score_a >= score_b else "B"

        pair = {
            "code": code,
            "feedback_a": feedback_a,
            "feedback_b": feedback_b,
            "preferred": preferred,
            "score_a": round(score_a, 4),
            "score_b": round(score_b, 4),
        }
        pairs.append(pair)

    return pairs


def save_preference_pairs(pairs: List[dict], filepath: str) -> None:
    """
    Save preference pairs to JSON file.

    Args:
        pairs: List of preference pair dicts.
        filepath: Path to save the JSON file.
    """
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(pairs, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    # NOTE: this demo path uses MockGenerator, which returns fixed
    # placeholder strings per action rather than real generated text -- it's
    # only useful for exercising build_preference_pairs()'s plumbing, not
    # for producing training data. The pipeline actually used to build this
    # repo's shipped preference_pairs.json is
    # data/generate_feedback_cache.py -> data/build_preference_pairs_from_cache.py,
    # which score real Groq-generated feedback instead.
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    from llm.generator import MockGenerator

    print("Building 100 sample preference pairs using MockGenerator (demo only, see note above)...")

    # Try to load dataset, fallback to synthetic data
    data = []
    try:
        from data.preprocess import load_codereviewer_dataset
        data = load_codereviewer_dataset(split="train", max_samples=100)
    except Exception as e:
        print(f"Could not load dataset: {e}")

    if not data:
        print("Creating synthetic test data...")
        data = [
            {
                "code": f"def example_{i}():\n    return i * 2",
                "feedback": f"This is example feedback for function {i}",
                "language": "python",
                "bug_type": ["security", "logic", "style", "performance"][i % 4],
                "severity": 0.5,
                "num_lines": 2,
                "has_tests": False,
                "complexity_score": 0.04,
                "revision_number": 0,
            }
            for i in range(100)
        ]

    # Use MockGenerator for testing
    generator = MockGenerator()

    # Build preference pairs
    pairs = build_preference_pairs(data, generator, n_pairs=100)

    # Save to file (separate name so this never clobbers the real dataset)
    output_path = os.path.join(os.path.dirname(__file__), "preference_pairs_mock_demo.json")
    save_preference_pairs(pairs, output_path)

    print(f"Saved {len(pairs)} preference pairs to {output_path}")
    print("\nSample pair:")
    if pairs:
        print(json.dumps(pairs[0], indent=2))
