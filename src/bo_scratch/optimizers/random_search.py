"""Pure random search — the mandatory baseline."""

from __future__ import annotations

import numpy as np

from bo_scratch.optimizers.base import Optimizer
from bo_scratch.space.search_space import Config, SearchSpace


class RandomSearch(Optimizer):
    """Sample configurations uniformly at random from the space."""

    def __init__(self, space: SearchSpace, seed: int) -> None:
        """Create the RNG from the seed."""
        super().__init__(space, seed, name="random_search")
        self.rng = np.random.default_rng(seed)

    def ask(self) -> Config:
        """Return a uniform random configuration."""
        return self.space.sample(self.rng)
