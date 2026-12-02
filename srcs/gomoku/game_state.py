from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class GameState:
    board: np.ndarray
    captures: tuple[int, int]
    current_turn: int = 1
    last_move: tuple[int, int] | None = None
    pending_winner: int | None = None
    winner: int | None = None

    @classmethod
    def initial(cls) -> "GameState":
        """Create an initial game state."""
        return cls(
            board=np.zeros(
                (19, 19),
                dtype=int,
            ),
            captures=(0, 0),
        )
