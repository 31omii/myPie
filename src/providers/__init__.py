import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import anthropic as anthropic_sdk
import httpx
import openai

from ..types import Provider
from .anthropic import AnthropicProvider
from .openai_compat import OpenAICompatProvider


@dataclass(frozen=True)
class Route:
    default_model: str
    key_variable: str
    compat_url: str | None = None


NEMOTRON_ULTRA_FREE = "nvidia/nemotron-3-ultra-550b-a55b:free"

ROUTES = {
    "openrouter": Route(NEMOTRON_ULTRA_FREE, "OPENROUTER_API_KEY", "https://openrouter.ai/api/v1"),
    "anthropic": Route("claude-haiku-4-5", "ANTHROPIC_API_KEY"),
    "anthropic-openai": Route("claude-haiku-4-5", "ANTHROPIC_API_KEY", "https://api.anthropic.com/v1/"),
    "groq": Route("qwen/qwen3.8-27b", "GROQ_API_KEY", "https://api.groq.com/openai/v1"),
}


@contextmanager
def open_provider(name: str) -> Iterator[Provider]:
    route = ROUTES[name]
    key = os.getenv(route.key_variable)
    if not key:
        raise ValueError(f"Set {route.key_variable} in the environment or project .env file.")
    try:
        if route.compat_url:
            with openai.OpenAI(base_url=route.compat_url, api_key=key) as client:
                yield OpenAICompatProvider(client)
        else:
            with anthropic_sdk.Anthropic(api_key=key) as native_client:
                yield AnthropicProvider(native_client)
    except (anthropic_sdk.APIStatusError, openai.APIStatusError) as error:
        raise ValueError(f"{name} returned HTTP {error.status_code}: {error.message}") from error
    except (anthropic_sdk.APIError, openai.APIError, httpx.TransportError) as error:
        raise ValueError(f"{name} request failed: {error}") from error
