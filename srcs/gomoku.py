import sys
import pygame
from dataclasses import replace
from srcs.constants import (
    GRID_SIZE,
    BLACK,
    WHITE,
    EMPTY_CELL,
)
from srcs.board_renderer import (
    FPS,
    BoardRenderer,
)
from srcs.player.ai import AIPlayer
from srcs.game.array_board.state import ArrayBoardGameState
from srcs.game.array_board.rule import ArrayBoardGameRule
from srcs.game.bit_wise.state import BitBoardGameState
from srcs.game.bit_wise.rule import BitBoardGameRule
from srcs.game.base_generator import CandidateGenerator
from srcs.game.bit_wise.generator import BitBoardCandidateGenerator
from srcs.game.bit_wise.tactical_candidate_generator import TacticalCandidateGenerator
from srcs.evaluation.numba_evaluator import NumbaBatchEvaluator

class Gomoku:
    def __init__(self) -> None:
        self.renderer = BoardRenderer()
        self.clock = pygame.time.Clock()
        self.rules = BitBoardGameRule()
        self.generator = TacticalCandidateGenerator()
        print(f"Initializing AI player... {self.generator=}, {self.rules=}")
        self.ai = AIPlayer(stone=WHITE, depth=4, evaluator=NumbaBatchEvaluator(), candidate_generator=self.generator, rules=self.rules, debug=True)

    def _reset_game(self) -> None:
        """Reset all game state fields to their initial values."""
        self.game_state = BitBoardGameState.initial()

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
            and self.game_state.stone_at(row, col) == EMPTY_CELL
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
                and self.game_state.winner is None
            ):
                clicked = self.renderer.pixel_to_grid(*event.pos)

                if clicked is None:
                    continue

                if not self.can_place_at(*clicked):
                    continue

                result = self.rules.try_apply_move(
                    self.game_state, clicked, BLACK
                )

                if result is not None:
                    next_state, _ = result
                else:
                    next_state = None

                if next_state is None:
                    self.game_state = replace(
                        self.game_state,
                        winner=-self.game_state.current_turn,
                        last_move=clicked,
                        pending_winner=None,
                    )
                else:
                    self.game_state = next_state

        return True

    def _get_status_text(self) -> str | None:
        """Return the banner text corresponding to the current winner, if any."""
        if self.game_state.winner == BLACK:
            return "You Win!"
        if self.game_state.winner == WHITE:
            return "AI Wins!"
        return None

    def _render_frame(self, hover_pos: tuple[int, int] | None) -> None:
        """Render the current game state and status banner."""
        self.renderer.render(
            state=self.game_state,
            hover_pos=hover_pos,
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
