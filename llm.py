"""Pick the language model: GPT (or any OpenAI-compatible service) if a key is set, else Ollama."""
import os


def make_llm():
    if os.getenv("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI

        model = os.getenv("OPENAI_MODEL")
        if not model:
            raise SystemExit("Set OPENAI_MODEL to the model your key can use.")
        return ChatOpenAI(model=model, base_url=os.getenv("OPENAI_BASE_URL") or None, timeout=60)
    from langchain_ollama import ChatOllama

    return ChatOllama(model=os.getenv("OLLAMA_MODEL", "qwen2.5:3b"), temperature=0)
