import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def golden():
    path = ROOT / "data" / "golden_set.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.fixture(scope="session")
def golden_by_id(golden):
    return {c["case_id"]: c for c in golden}


@pytest.fixture(scope="session")
def registry():
    from registry import PromptRegistry

    return PromptRegistry()
