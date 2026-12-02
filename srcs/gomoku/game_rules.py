import numpy as np

from srcs.gomoku.game_state import GameState
from srcs.check_line import check_line
from srcs.check_three_double import check_three_double
from srcs.update_board import update_board
from dataclasses import replace
from srcs.board_renderer import (
    STONE_ME,
    STONE_OPPONENT,
)

CAPTURE_GOAL = 10
EMPTY_CELL = 0


class GameRules:
    """Manage move validation, captures and winning conditions."""


    def is_legal_move(
        self,
        state: GameState,
        move: tuple[int, int],
        stone: int,
    ) -> bool:
        """Check whether a move satisfies the game rules."""
        row, col = move
        rows, cols = state.board.shape

        if not (
            stone in (1, STONE_OPPONENT)
            and 0 <= row < rows
            and 0 <= col < cols
            and state.board[row, col] == EMPTY_CELL
        ):
            return False

        board, _ = update_board(
            state.board,
            move,
            current_player=stone,
        )

        return not check_three_double(board, move, stone)

    def apply_move(
        self,
        state: GameState,
        move: tuple[int, int],
        stone: int,
    ) -> GameState:
        """Return a new game state after applying a legal move."""
        if state.winner is not None:
            raise ValueError("The game has already ended")

        if stone != state.current_turn:
            raise ValueError("Invalid turn")

        board, captured = update_board(
            state.board,
            move,
            current_player=stone,
        )

        if not self.is_legal_move(state, move, stone):
            return replace(state, board=board, winner=-stone)
            # raise ValueError(f"Illegal move: {move}")

        black_captured, white_captured = state.captures

        if stone == 1:
            black_captured += captured
        else:
            white_captured += captured

        next_state = GameState(
            board=board,
            captures=(black_captured, white_captured),
            current_turn=-stone,
            pending_winner=state.pending_winner,
        )

        return self._resolve_game_state(next_state, stone)

    def get_winner(
        self,
        state: GameState,
    ) -> int | None:
        """Return the winning stone, or None if no winner exists."""
        black_captured, white_captured = state.captures

        if black_captured >= CAPTURE_GOAL:
            return STONE_ME

        if white_captured >= CAPTURE_GOAL:
            return STONE_OPPONENT

        if check_line(state.board, STONE_ME):
            return STONE_ME

        if check_line(state.board, STONE_OPPONENT):
            return STONE_OPPONENT

        return None

    def is_terminal(
        self,
        state: GameState,
    ) -> bool:
        """Check whether the game has ended."""
        return (
            self.get_winner(state) is not None
            or not np.any(state.board == EMPTY_CELL)
        )

    def _resolve_game_state(
        self,
        state: GameState,
        stone: int,
    ) -> GameState:
        """Resolve capture and alignment winning conditions."""
        black_captured, white_captured = state.captures

        if black_captured >= CAPTURE_GOAL:
            return replace(
                state,
                winner=1,
                pending_winner=None,
            )

        if white_captured >= CAPTURE_GOAL:
            return replace(
                state,
                winner=-1,
                pending_winner=None,
            )

        if state.pending_winner is not None:
            if check_line(state.board, state.pending_winner):
                return replace(
                    state,
                    winner=state.pending_winner,
                    pending_winner=None,
                )

        if check_line(state.board, stone):
            return replace(
                state,
                pending_winner=stone,
            )

        return replace(
            state,
            pending_winner=None,
        )