"""LLM client factory; returns a configured LangChain ChatOpenAI instance."""

import functools

from langchain_openai import ChatOpenAI

from backend.core.config import MODEL_NAME, OPENAI_API_KEY


@functools.lru_cache(maxsize=None)
def get_llm(model: str = MODEL_NAME, temperature: float = 0) -> ChatOpenAI:
    """Return a cached ChatOpenAI instance configured with the project API key.

    Results are cached per (model, temperature) pair so repeated calls with the
    same arguments return the same instance without re-constructing the client.
    """
    return ChatOpenAI(model=model, temperature=temperature, api_key=OPENAI_API_KEY)
