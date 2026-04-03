"""OpenAI LLM wrapper for agent communication."""

from openai import OpenAI
from app.config import OPENAI_MODEL, OPENAI_API_KEY, MAX_TOKENS


def get_client():
    return OpenAI(api_key=OPENAI_API_KEY)


def call_llm(system_prompt: str, user_prompt: str, temperature: float = 0.3) -> str:
    """Call GPT-4o-mini with a system and user prompt."""
    client = get_client()
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        max_tokens=MAX_TOKENS,
    )
    return response.choices[0].message.content


def call_llm_with_history(system_prompt: str, messages: list, temperature: float = 0.3) -> str:
    """Call GPT-4o-mini with full conversation history."""
    client = get_client()
    full_messages = [{"role": "system", "content": system_prompt}] + messages
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=full_messages,
        temperature=temperature,
        max_tokens=MAX_TOKENS,
    )
    return response.choices[0].message.content
