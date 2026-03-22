"""
Prompt templates for different feedback types and detail levels.

Templates are selected by the RL policy's discrete actions.
"""

ACTION_PROMPTS: dict[int, dict] = {
    0: {
        "name": "security_brief",
        "system": "You are a security-focused code reviewer. Be concise.",
        "instruction": "Identify the single most critical security vulnerability in this code in 2-3 sentences. Be specific about the line and fix.",
        "max_tokens": 150,
    },
    1: {
        "name": "security_detailed",
        "system": "You are a senior security engineer conducting a thorough code review.",
        "instruction": "Provide a detailed security review covering: (1) vulnerabilities found with line references, (2) attack vectors, (3) specific remediation code.",
        "max_tokens": 400,
    },
    2: {
        "name": "logic_brief",
        "system": "You are a code reviewer focused on logic and correctness. Be concise.",
        "instruction": "Identify the single most critical logic error or bug in this code in 2-3 sentences. Be specific about the line and fix.",
        "max_tokens": 150,
    },
    3: {
        "name": "logic_detailed",
        "system": "You are a senior software engineer conducting a thorough logic review.",
        "instruction": "Provide a detailed logic review covering: (1) bugs or errors found with line references, (2) edge cases not handled, (3) correctness issues, (4) specific fixes.",
        "max_tokens": 400,
    },
    4: {
        "name": "style_brief",
        "system": "You are a code reviewer focused on code style and readability. Be concise.",
        "instruction": "Identify the single most important style or readability issue in this code in 2-3 sentences. Be specific about the line and suggested improvement.",
        "max_tokens": 150,
    },
    5: {
        "name": "style_detailed",
        "system": "You are a senior engineer conducting a thorough style and readability review.",
        "instruction": "Provide a detailed style review covering: (1) naming conventions, (2) code organization, (3) documentation/comments, (4) readability issues, (5) specific improvements with examples.",
        "max_tokens": 400,
    },
    6: {
        "name": "performance_brief",
        "system": "You are a code reviewer focused on performance optimization. Be concise.",
        "instruction": "Identify the single most critical performance issue in this code in 2-3 sentences. Be specific about the line and optimization.",
        "max_tokens": 150,
    },
    7: {
        "name": "performance_detailed",
        "system": "You are a senior performance engineer conducting a thorough optimization review.",
        "instruction": "Provide a detailed performance review covering: (1) algorithmic complexity, (2) resource usage, (3) bottlenecks with line references, (4) optimization suggestions with code examples.",
        "max_tokens": 400,
    },
}


def build_prompt(code: str, action: int) -> dict:
    """
    Build a prompt dictionary for the given code and action.

    Args:
        code: The code snippet to review.
        action: The action ID (0-7) determining the review type.

    Returns:
        A dictionary with keys "system_prompt" and "user_prompt".

    Raises:
        ValueError: If the action is not in the valid range 0-7.
    """
    if action not in ACTION_PROMPTS:
        raise ValueError(f"Invalid action {action}. Must be in range 0-7.")

    config = ACTION_PROMPTS[action]
    system_prompt = config["system"]
    instruction = config["instruction"]

    user_prompt = f"{instruction}\n\n```\n{code}\n```"

    return {
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
    }
