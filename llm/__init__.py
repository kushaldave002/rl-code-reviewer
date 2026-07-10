"""
LLM module for feedback generation.

Interfaces with Mistral 7B (local, GPU) or Groq (hosted API) for
generating code review feedback.
"""

from llm.generator import FeedbackGenerator, GroqGenerator, MockGenerator
from llm.prompt_templates import build_prompt, ACTION_PROMPTS

__all__ = [
    "FeedbackGenerator",
    "GroqGenerator",
    "MockGenerator",
    "build_prompt",
    "ACTION_PROMPTS",
]
