"""
Generate a real feedback cache: for every curated code snippet, call Groq
once per action (0-7) and store the resulting review text.

This cache is the backbone of the honest training pipeline:
  - preference pairs for reward-model training are built directly from it
    (matching-action feedback vs mismatched-action feedback for the same
    real code, both real LLM output)
  - the RL environment's reward function looks feedback up from this cache
    at rollout time instead of calling an LLM live on every step (which
    would be far too slow for a few thousand episodes) or using a fixed
    placeholder string (the bug this replaces -- see agent/train.py).

Run once: python -m data.generate_feedback_cache
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.curated_snippets import load_curated_snippets
from llm.generator import GroqGenerator
from llm.prompt_templates import ACTION_PROMPTS

CACHE_PATH = os.path.join(os.path.dirname(__file__), "feedback_cache.json")


def build_cache(snippets, generator) -> dict:
    """Call the generator once per (snippet, action) pair. Returns a dict
    keyed by "{idx}_{action}" -> generated feedback text."""
    cache = {}
    total = len(snippets) * len(ACTION_PROMPTS)
    done = 0

    for idx, snippet in enumerate(snippets):
        for action in range(len(ACTION_PROMPTS)):
            key = f"{idx}_{action}"
            feedback = generator.generate(snippet["code"], action)
            cache[key] = feedback
            done += 1
            if done % 20 == 0 or done == total:
                print(f"  [{done}/{total}] generated")

    return cache


if __name__ == "__main__":
    snippets = load_curated_snippets()
    print(f"Loaded {len(snippets)} curated snippets")

    generator = GroqGenerator()
    print(f"Using Groq model: {generator.model_name}")

    cache = build_cache(snippets, generator)

    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2, ensure_ascii=False)

    print(f"\nSaved {len(cache)} real generated feedback entries to {CACHE_PATH}")
