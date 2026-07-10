"""
FeedbackGenerator: Wrapper for Mistral 7B inference.

Handles model loading, quantization, and prompt-based generation.

GroqGenerator: Wrapper for Groq's hosted inference API. Used in place of
FeedbackGenerator wherever no GPU is available (data generation, the
deployed demo) -- Mistral 7B 4-bit still needs a CUDA device to run.
"""

import os
import time
from typing import List


class MockGenerator:
    """
    Mock generator for testing without GPU.

    Returns template strings instead of actual model inference.
    """

    def __init__(
        self,
        model_name: str = "mistralai/Mistral-7B-Instruct-v0.2",
        device: str = "cuda",
        load_in_4bit: bool = True,
    ):
        """
        Initialize the MockGenerator.

        Args match FeedbackGenerator for API compatibility but are ignored.
        """
        self.model_name = model_name
        self.device = device
        self.load_in_4bit = load_in_4bit

    def generate(self, code: str, action: int) -> str:
        """
        Return mock feedback for a single code snippet and action.

        Args:
            code: The code snippet (ignored).
            action: The action ID (0-7) determining the review type.

        Returns:
            A template string like "Mock [action_name] feedback for code snippet".
        """
        from llm.prompt_templates import ACTION_PROMPTS

        if action not in ACTION_PROMPTS:
            raise ValueError(f"Invalid action {action}. Must be in range 0-7.")

        action_name = ACTION_PROMPTS[action]["name"]
        return f"Mock {action_name} feedback for code snippet"

    def generate_batch(self, codes: List[str], actions: List[int]) -> List[str]:
        """
        Return mock feedback for a batch of code snippets and actions.

        Args:
            codes: List of code snippets (ignored).
            actions: List of action IDs (0-7) determining the review types.

        Returns:
            List of template strings.
        """
        if len(codes) != len(actions):
            raise ValueError("codes and actions must have the same length")

        return [self.generate(code, action) for code, action in zip(codes, actions)]


class FeedbackGenerator:
    """
    Generator for code review feedback using a causal language model.

    Supports 4-bit quantization via bitsandbytes and lazy loading.
    """

    def __init__(
        self,
        model_name: str = "mistralai/Mistral-7B-Instruct-v0.2",
        device: str = "cuda",
        load_in_4bit: bool = True,
    ):
        """
        Initialize the FeedbackGenerator.

        Args:
            model_name: Hugging Face model identifier.
            device: Device to run inference on ("cuda" or "cpu").
            load_in_4bit: Whether to use 4-bit quantization.
        """
        self.model_name = model_name
        self.device = device
        self.load_in_4bit = load_in_4bit
        self._tokenizer = None
        self._model = None

    def _load_model(self) -> None:
        """Lazy load the model and tokenizer on first generate call."""
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

        if self._model is not None and self._tokenizer is not None:
            return

        quantization_config = None
        if self.load_in_4bit and self.device == "cuda":
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )

        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            token=os.getenv("HUGGINGFACE_TOKEN"),
        )
        self._tokenizer.pad_token = self._tokenizer.eos_token

        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            quantization_config=quantization_config,
            device_map="auto" if self.device == "cuda" else None,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            token=os.getenv("HUGGINGFACE_TOKEN"),
        )

        if self.device == "cpu":
            self._model = self._model.to(self.device)

        self._model.eval()

    def generate(self, code: str, action: int) -> str:
        """
        Generate feedback for a single code snippet and action.

        Args:
            code: The code snippet to review.
            action: The action ID (0-7) determining the review type.

        Returns:
            The generated feedback text (prompt stripped).

        Handles OOM errors gracefully by falling back to half the max tokens.
        """
        import torch
        from llm.prompt_templates import build_prompt, ACTION_PROMPTS

        self._load_model()

        prompt_data = build_prompt(code, action)
        system_prompt = prompt_data["system_prompt"]
        user_prompt = prompt_data["user_prompt"]

        max_new_tokens = ACTION_PROMPTS[action]["max_tokens"]

        # Build chat template for instruction models
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        try:
            input_ids = self._tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                return_tensors="pt",
                add_generation_prompt=True,
            ).to(self.device)

            with torch.no_grad():
                outputs = self._model.generate(
                    input_ids,
                    max_new_tokens=max_new_tokens,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=self._tokenizer.eos_token_id,
                )

            generated_text = self._tokenizer.decode(
                outputs[0][input_ids.shape[1]:],
                skip_special_tokens=True,
            )

            return generated_text.strip()

        except torch.cuda.OutOfMemoryError:
            # Fallback: retry with half the max tokens
            fallback_tokens = max_new_tokens // 2
            input_ids = self._tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                return_tensors="pt",
                add_generation_prompt=True,
            ).to(self.device)

            with torch.no_grad():
                outputs = self._model.generate(
                    input_ids,
                    max_new_tokens=fallback_tokens,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=self._tokenizer.eos_token_id,
                )

            generated_text = self._tokenizer.decode(
                outputs[0][input_ids.shape[1]:],
                skip_special_tokens=True,
            )

            return generated_text.strip()

    def generate_batch(self, codes: List[str], actions: List[int]) -> List[str]:
        """
        Generate feedback for a batch of code snippets and actions.

        Args:
            codes: List of code snippets to review.
            actions: List of action IDs (0-7) determining the review types.

        Returns:
            List of generated feedback texts.
        """
        if len(codes) != len(actions):
            raise ValueError("codes and actions must have the same length")

        results = []
        for code, action in zip(codes, actions):
            result = self.generate(code, action)
            results.append(result)

        return results


class GroqGenerator:
    """
    Generator backed by Groq's hosted inference API.

    Same interface as FeedbackGenerator, no GPU required. Used for
    preference-data generation and for the deployed demo, where a
    4-bit Mistral 7B is not an option (no CUDA device on Render/Vercel).
    """

    def __init__(
        self,
        model_name: str = None,
        max_retries: int = 3,
    ):
        """
        Initialize the GroqGenerator.

        Args:
            model_name: Groq model id. Defaults to $GROQ_MODEL or
                "meta-llama/llama-4-scout-17b-16e-instruct" (fast, not a
                reasoning model -- reasoning models on Groq spend part of
                max_tokens on a hidden reasoning trace before any visible
                content, which starves short review prompts).
            max_retries: Retries on transient API errors (rate limits, etc).
        """
        from groq import Groq

        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY environment variable is not set")

        self.model_name = model_name or os.getenv("GROQ_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct")
        self.max_retries = max_retries
        self._client = Groq(api_key=api_key)

    def generate(self, code: str, action: int) -> str:
        """
        Generate feedback for a single code snippet and action.

        Args:
            code: The code snippet to review.
            action: The action ID (0-7) determining the review type.

        Returns:
            The generated feedback text.
        """
        from llm.prompt_templates import build_prompt, ACTION_PROMPTS

        if action not in ACTION_PROMPTS:
            raise ValueError(f"Invalid action {action}. Must be in range 0-7.")

        prompt_data = build_prompt(code, action)
        max_tokens = ACTION_PROMPTS[action]["max_tokens"]

        last_error = None
        for attempt in range(self.max_retries):
            try:
                completion = self._client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": prompt_data["system_prompt"]},
                        {"role": "user", "content": prompt_data["user_prompt"]},
                    ],
                    max_tokens=max_tokens,
                    temperature=0.7,
                )
                return completion.choices[0].message.content.strip()
            except Exception as e:
                last_error = e
                time.sleep(2 ** attempt)

        raise RuntimeError(f"Groq generation failed after {self.max_retries} attempts: {last_error}")

    def generate_batch(self, codes: List[str], actions: List[int]) -> List[str]:
        """
        Generate feedback for a batch of code snippets and actions.

        Args:
            codes: List of code snippets to review.
            actions: List of action IDs (0-7) determining the review types.

        Returns:
            List of generated feedback texts.
        """
        if len(codes) != len(actions):
            raise ValueError("codes and actions must have the same length")

        return [self.generate(code, action) for code, action in zip(codes, actions)]
