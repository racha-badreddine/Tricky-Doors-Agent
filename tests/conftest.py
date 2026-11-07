from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def cfg_path():
    return lambda name="default": str(ROOT / "configs" / f"{name}.yaml")
