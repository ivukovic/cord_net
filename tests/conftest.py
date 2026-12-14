from pathlib import Path

import pytest
import torch

from chordnet import load_config

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "small.yaml"


@pytest.fixture
def full_cfg():
    torch.manual_seed(0)
    return load_config(CONFIG)


@pytest.fixture
def cfg(full_cfg):
    return full_cfg.model
