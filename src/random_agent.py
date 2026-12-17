import random
from typing import Optional


class RandomAgent:
    """Agent bazowy wybierający akcje losowo z rozkładu jednostajnego."""

    def __init__(self, num_actions: int = 5, seed: Optional[int] = None) -> None:
        if num_actions < 1:
            raise ValueError("num_actions musi być >= 1")
        self.num_actions = int(num_actions)
        self.rng = random.Random(seed)

    def act(self, _obs=None) -> int:
        return self.rng.randrange(self.num_actions)

