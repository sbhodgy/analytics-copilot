"""YAML loader for the semantic layer; provides helpers to read individual and combined files."""

from functools import lru_cache
from pathlib import Path

import yaml

SEMANTIC_LAYER = Path(__file__).resolve().parents[2] / "semantic_layer"


def load_yaml(name: str):
    """Load and parse a YAML file from the semantic layer directory by filename."""
    path = SEMANTIC_LAYER / name
    try:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Semantic layer file not found: {path}") from exc
    except yaml.YAMLError as exc:
        raise ValueError(f"Failed to parse {name}: {exc}") from exc


@lru_cache(maxsize=1)
def load_all_semantics() -> dict:
    """Load and return all semantic layer definitions (metrics, glossary, examples, joins).

    Result is cached for the lifetime of the process.  Call
    ``load_all_semantics.cache_clear()`` to reload after editing the YAML files.
    """
    return {
        "metrics": load_yaml("metrics.yaml"),
        "glossary": load_yaml("glossary.yaml"),
        "examples": load_yaml("examples.yaml"),
        "joins": load_yaml("joins.yaml"),
    }
