import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def tiny_dataset(tmp_path_factory):
    """64 synthetic frames at 128 px (fast), generated once per test session."""
    from synth.generate import GenConfig, generate_dataset

    out = tmp_path_factory.mktemp("synth64")
    cfg = GenConfig(n=64, seed=123, size=128, split=(0.75, 0.125, 0.125))
    meta = generate_dataset(out, cfg, log_every=0)
    return out, meta
