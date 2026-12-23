import shutil
from pathlib import Path

import pytest

from policylens.generate import write_run


@pytest.fixture(scope="session")
def pilot_dir(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("pilot")
    write_run(out, seed=42, blocks=16)
    return out


@pytest.fixture
def run_copy(pilot_dir, tmp_path) -> Path:
    """A private copy of the pilot run that a test may corrupt."""
    dest = tmp_path / "run"
    shutil.copytree(pilot_dir, dest)
    return dest
