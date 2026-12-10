from abc import ABC, abstractmethod
from srcs.game.base_state import GameStateT
from typing import Generic


class Player(Generic[GameStateT], ABC):
    @abstractmethod
    def get_move(self, game_state: GameStateT) -> tuple[int, int]:
        """
        Select a position for the player's next move.

        Args:
            game_state: the state Gomoku Game required.

        Returns:
            A tuple (row, col) representing the selected position.

        Note:
            This method does not validate or update the board.
            Gomoku is responsible for validating and applying moves.
        """
        pass
