import sys
import numpy as np
import pygame

from srcs.constants import (
    GRID_SIZE,
    BLACK,
    WHITE,
    EMPTY_CELL,
    CAPTURE_GOAL,
)
from srcs.board_renderer import (
    FPS,
    BoardRenderer,
)
from srcs.check_line import check_line
from srcs.check_three_double import check_three_double
from srcs.update_board import update_board
from srcs.player.ai import AIPlayer
from srcs.game.array_board.state import ArrayBoardGameState
from srcs.game.array_board.rule import ArrayBoardGameRule


class Gomoku:
    def __init__(self) -> None:
        self.renderer = BoardRenderer()
        self.clock = pygame.time.Clock()
        self.rules = ArrayBoardGameRule()
        self.ai = AIPlayer(stone=WHITE, depth=2, rules=self.rules, debug=True)

    def _reset_game(self) -> None:
        """Reset all game state fields to their initial values."""
        self.game_state = ArrayBoardGameState.initial()

    @property
    def is_game_over(self) -> bool:
        return self.game_state.winner is not None

    @property
    def is_my_turn(self) -> bool:
        return (not self.is_game_over) and (self.game_state.current_turn == BLACK)

    @property
    def is_ai_turn(self) -> bool:
        return (not self.is_game_over) and (self.game_state.current_turn == WHITE)

    def can_place_at(self, row: int, col: int) -> bool:
        """Check bounds and whether the target cell is empty."""
        return (
            0 <= row < GRID_SIZE
            and 0 <= col < GRID_SIZE
            and self.game_state.board[row, col] == EMPTY_CELL
        )

    def _get_hover_pos(self) -> tuple[int, int] | None:
        """Return the hovered grid cell only during the player's turn on an empty cell."""
        if not self.is_my_turn:
            return None
        candidate = self.renderer.pixel_to_grid(*pygame.mouse.get_pos())
        if candidate is not None and self.can_place_at(*candidate):
            return candidate
        return None

    def _handle_events(self) -> bool:
        """Process Pygame events and return False if the loop should exit."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN and event.key in (
                pygame.K_ESCAPE,
                pygame.K_q,
            ):
                return False
            if (
                event.type == pygame.MOUSEBUTTONDOWN
                and event.button == 1
                and self.is_my_turn
            ):
                clicked = self.renderer.pixel_to_grid(*event.pos)
                if clicked is not None and self.can_place_at(*clicked):
                    self.game_state = self.rules.apply_move(
                        self.game_state, clicked, BLACK
                    )
        return True

    def _get_status_text(self) -> str | None:
        """Return the banner text corresponding to the current winner, if any."""
        if self.game_state.winner == BLACK:
            return "You Win!"
        if self.game_state.winner == WHITE:
            return "AI Wins!"
        return None

    def _render_frame(self, hover_pos: tuple[int, int] | None) -> None:
        """Render the current board, scores, hover preview, and status banner."""
        self.renderer.render(
            board=self.game_state.board,
            my_captured=self.game_state.captures[0],
            opponent_captured=self.game_state.captures[1],
            hover_pos=hover_pos,
            hover_stone=BLACK,
            last_move=self.game_state.last_move,
            status_text=self._get_status_text(),
        )

    def _process_ai_turn(self) -> None:
        """Compute and apply the AI move if it is currently the AI's turn."""
        if not self.is_ai_turn:
            return

        ai_move = self.ai.get_move(self.game_state)
        if ai_move is not None:
            self.game_state = self.rules.apply_move(self.game_state, ai_move, WHITE)
        else:
            self.game_state = self.game_state._replace(winner=BLACK)

    def main(self) -> None:
        running = True
        self._reset_game()
        while running:
            hover_pos = self._get_hover_pos()
            running = self._handle_events()
            if not running:
                break

            self._render_frame(hover_pos)
            self._process_ai_turn()
            self.clock.tick(FPS)

        pygame.quit()
        sys.exit()
