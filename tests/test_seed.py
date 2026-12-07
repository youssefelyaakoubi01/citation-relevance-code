import random

import numpy as np
import torch

from citation_relevance.utils.config import load_config
from citation_relevance.utils.seed import set_seed


def draw():
    return random.random(), float(np.random.rand()), torch.rand(3).tolist()


def test_same_seed_same_draws():
    for seed in load_config()["seeds"]:
        set_seed(seed)
        first = draw()
        set_seed(seed)
        assert draw() == first


def test_different_seeds_differ():
    set_seed(0)
    a = draw()
    set_seed(1)
    assert draw() != a


def test_cudnn_is_deterministic():
    set_seed(0)
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False
