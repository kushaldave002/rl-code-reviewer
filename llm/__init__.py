"""
LLM module for feedback generation.

Interfaces with Mistral 7B for generating code review feedback.
"""

from llm.generator import FeedbackGenerator, MockGenerator
from llm.prompt_templates import build_prompt, ACTION_PROMPTS

__all__ = [
    "FeedbackGenerator",
    "MockGenerator",
    "build_prompt",
    "ACTION_PROMPTS",
]
