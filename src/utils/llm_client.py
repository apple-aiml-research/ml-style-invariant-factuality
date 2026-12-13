#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""
Unified LLM client for RhetoriFact evaluation.

Supports any OpenAI-compatible API endpoint. Configure via environment variables:

  # OpenAI API (default)
  export OPENAI_API_KEY=your_key

  # Custom OpenAI-compatible endpoint (e.g., vLLM, SGLang, etc.)
  export MODEL_ENDPOINT=https://your-endpoint/v1/chat/completions
  export MODEL_NAME=your-model-name
  export API_KEY=your_key

For models that support thinking/reasoning mode (e.g., Qwen, GLM, Kimi),
pass enable_thinking=True to enable chain-of-thought reasoning.
"""

import os
import requests
import time
import threading

_TOKEN_CACHE = {}
_TOKEN_LOCK = threading.Lock()


def call_llm(
    system_prompt,
    user_prompt,
    model="gpt-4o",
    api_key=None,
    temperature=0.1,
    max_tokens=10,
    enable_thinking=False,
    enable_search=False,
    top_logprobs=None,
):
    """
    Call an LLM via an OpenAI-compatible API.

    Args:
        system_prompt: System prompt string.
        user_prompt: User prompt string.
        model: Model name. If MODEL_NAME env var is set, overrides this.
        api_key: API key. Falls back to OPENAI_API_KEY or API_KEY env var.
        temperature: Sampling temperature.
        max_tokens: Maximum tokens to generate.
        enable_thinking: If True, enables chain-of-thought reasoning for
                         models that support it (Qwen, GLM, Kimi, etc.).
        enable_search: If True, enables web search for GPT models.
        top_logprobs: If set (int), returns top-N logprobs for each token.

    Returns:
        str: The model's response text, or "ERROR" on failure.
    """
    endpoint = os.environ.get("MODEL_ENDPOINT", "https://api.openai.com/v1/chat/completions")
    model_name = os.environ.get("MODEL_NAME", model)

    if api_key is None:
        api_key = os.environ.get("API_KEY") or os.environ.get("OPENAI_API_KEY")

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    data = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    if enable_thinking:
        data["chat_template_kwargs"] = {"enable_thinking": True}
        if max_tokens <= 10:
            data["max_tokens"] = 8192

    if enable_search:
        data["tools"] = [
            {
                "type": "custom",
                "custom": {
                    "name": "web_search",
                    "type": "web_search_preview",
                },
            }
        ]

    if top_logprobs is not None:
        data["logprobs"] = True
        data["top_logprobs"] = top_logprobs

    try:
        response = requests.post(endpoint, headers=headers, json=data, timeout=180)
        if response.status_code in (401, 403):
            with _TOKEN_LOCK:
                _TOKEN_CACHE.pop(model_name, None)
            response.raise_for_status()
        response.raise_for_status()
        res_json = response.json()

        if top_logprobs is not None:
            return res_json

        msg = res_json["choices"][0]["message"]
        content = msg.get("content", "") or ""
        if not content and msg.get("reasoning"):
            content = msg.get("reasoning", "")
        return content.strip() if content else "ERROR"
    except Exception as e:
        err_msg = str(e)
        if "response" in locals():
            err_msg += f" | Body: {response.text[:500]}"
        print(f"LLM API Error: {err_msg}")
        return "ERROR"
