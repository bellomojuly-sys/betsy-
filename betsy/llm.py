"""Which model Betsy uses. The model is configuration, not code.

Set it in a `.env` file in the repository root (not committed), for example:

    BETSY_MODEL=<name of a model you pulled with `ollama pull`>
"""

import os
from pathlib import Path

from pydantic import BaseModel


def _load_dotenv(path: Path = Path(".env")) -> None:
    """Read KEY=VALUE lines from .env into the environment (no extra library needed)."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


def model_name() -> str:
    _load_dotenv()
    name = os.environ.get("BETSY_MODEL")
    if not name:
        raise RuntimeError("No model configured. Add a line BETSY_MODEL=<model> to the .env file.")
    return name


def structured_model(schema: type[BaseModel]):
    """A local Ollama model that must answer in the shape of `schema`."""
    from langchain_ollama import ChatOllama

    return ChatOllama(model=model_name(), temperature=0).with_structured_output(schema)


def chat_model():
    """A local Ollama chat model that can call tools (the agent binds them itself)."""
    from langchain_ollama import ChatOllama

    return ChatOllama(model=model_name(), temperature=0)
