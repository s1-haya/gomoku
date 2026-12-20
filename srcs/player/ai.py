
from __future__ import annotations

from math import inf
from time import perf_counter

import numpy as np

from srcs.player.basic import Player
from srcs.game.base_rule import GameRule
from srcs.game.base_generator import CandidateGenerator
from srcs.game.base_state import GameStateT
from srcs.evaluation.base import Evaluator
from srcs.evaluation.heuristic import HeuristicEvaluator
from srcs.search_debugger import SearchDebugger
from srcs.constants import (
    BLACK,
    WHITE,
    EMPTY_CELL,
)
from srcs.candidate_analyzer import CandidateAnalyzer
from time import perf_counter



class AIPlayer(Player[GameStateT]):
    """Select Gomoku moves using Minimax with alpha-beta pruning.

    The AI searches possible future game states by alternating
    between its own moves (maximizing) and the opponent's moves
    (minimizing).

    Candidate moves are generated near existing stones and ordered
    using an interchangeable Evaluator. Game rules are provided
    externally, keeping the AI independent of rule implementations.

    The current board evaluation is a simple heuristic intended
    for initial testing and benchmarking, not competitive play.
    """
    def __init__(
        self,
        evaluator: Evaluator = None,
        candidate_generator: CandidateGenerator[GameStateT] = None,
        rules: GameRule = None,
        stone: int = BLACK,
        depth: int = 2,
        debug: bool = False,
    ):
        super().__init__()

        if stone not in (BLACK, WHITE):
            raise ValueError("stone must be BLACK or WHITE")
        if depth < 1:
            raise ValueError("depth must be at least 1")

        self._evaluator = (
            evaluator if evaluator is not None
            else HeuristicEvaluator()
        )
        self._candidate_generator = candidate_generator
        self._rules = rules
        self._stone = stone
        self._depth = depth
        self._debugger = SearchDebugger() if debug else None
        self._candidate_analyzer = CandidateAnalyzer()
        self._candidate_limit = 15

    def get_move(self, game_state: GameStateT) -> tuple[int, int]:
        """Select the highest-scoring legal move using Minimax.

        Generate nearby candidate moves, filter out illegal moves,
        and order the remaining moves using the evaluator.

        Each candidate is simulated and searched to the configured
        depth. The move with the highest Minimax score is selected,
        assuming the opponent also plays optimally.

        The search uses alpha-beta pruning to skip branches that
        cannot improve the result.

        Args:
            game_state: Current board and capture counts.

        Returns:
            The selected move as (row, column).

        Raises:
            ValueError: If no rules object was provided or no legal
                candidate moves are available.
        """
        if self._rules is None:
            raise ValueError("GameRules must be provided")

        if self._debugger is not None:
            self._debugger.start()

        try:
            self._evaluator.initialize(game_state)
            self._candidate_analyzer.reset()

            best_move = None
            best_score = -inf
            alpha = -inf
            beta = inf

            for candidates, stats in self._prepare_candidates(
                game_state, self._stone
            ):
                for move in candidates:
                    stats.attempted += 1

                    result = self._rules.try_apply_move(
                        game_state, move, self._stone
                    )

                    if result is None:
                        stats.illegal += 1
                        continue

                    next_state, captured_positions = result

                    self._evaluator.make(
                        next_state,
                        move,
                        captured_positions,
                    )
                    stats.explored += 1

                    try:
                        score = self._minimax(
                            next_state,
                            self._depth - 1,
                            maximizing=False,
                            alpha=alpha,
                            beta=beta,
                        )

                    finally:
                        self._evaluator.unmake()

                    if best_move is None or score > best_score:
                        best_score = score
                        best_move = move

                    alpha = max(alpha, best_score)

            if best_move is None:
                raise ValueError("No legal candidate moves")

            if self._debugger is not None:
                self._debugger.record_result(
                    best_score, self._depth
                )

            return best_move

        finally:
            self._candidate_analyzer.print_stats()
            if self._debugger is not None:
                self._debugger.finish()
                self._debugger.print_stats()

    def _order_candidates(
        self,
        game_state: GameStateT,
        candidates: list[tuple[int, int]],
        stone: int,
    ) -> list[tuple[int, int]]:
        """Sort candidate moves by their heuristic scores.

        Evaluate each candidate from the specified player's perspective
        and return moves in descending score order.

        Promising moves are searched first to improve the effectiveness
        of alpha-beta pruning.

        Args:
            game_state: Current game state.
            candidates: Candidate positions to order.
            stone: Player whose moves are being evaluated (1 or -1).

        Returns:
            A new list of candidate moves sorted from highest to
            lowest heuristic score.

        Note:
            Move ordering affects search efficiency but does not
            change the Minimax objective.
        """
        scores = self._evaluator.score_moves(
            game_state,
            candidates,
            stone,
        )

        return [
            move
            for move, _ in sorted(
                zip(candidates, scores, strict=True),
                key=lambda item: item[1],
                reverse=True,
            )
        ]

    def _evaluate(self, game_state: GameStateT) -> float:
        """Estimate the board's advantage from the AI's perspective.

        Generate nearby candidate moves and find the highest heuristic
        move score for both the AI and its opponent.

        The board score is calculated as:

            best_ai_move_score - best_opponent_move_score

        Positive values favor the AI, while negative values favor
        the opponent.

        Args:
            game_state: Game state to evaluate.

        Returns:
            The difference between the best available move scores.
            Returns 0.0 if no candidates are generated.

        Note:
            This is a temporary board evaluation heuristic.
            It does not directly evaluate winning patterns, captures,
            or immediate threats.
        """
        return self._evaluator.score_board(
            game_state, self._stone
        )

    def _minimax(
        self,
        game_state: GameStateT,
        depth: int,
        maximizing: bool,
        alpha: float,
        beta: float,
    ) -> float:
        """Evaluate future game states using Minimax with alpha-beta pruning.

        Recursively simulate legal moves while alternating between
        maximizing (AI) and minimizing (opponent) turns.

        Incrementally update the evaluation cache before exploring
        a child node and restore it after returning to the parent.

        Minimax formulas:
            MAX: V(s) = max(V(child))
            MIN: V(s) = min(V(child))

        Alpha-beta formulas:
            MAX: alpha = max(alpha, best_score)
            MIN: beta = min(beta, best_score)
            Prune when alpha >= beta.

        Args:
            game_state: Current game state at this search node.
            depth: Number of remaining plies to explore.
            maximizing: True for MAX, False for MIN.
            alpha: Lower bound for the maximizing player.
            beta: Upper bound for the minimizing player.

        Returns:
            The Minimax score from the AI's perspective.

        Preconditions:
            The evaluation cache must be synchronized with
            the current game state.

        Note:
            Terminal scores favor faster wins and slower losses.
            Every successful make() must be paired with unmake().
            If no legal candidate exists, fall back to the
            heuristic evaluation.
        """
        if self._debugger is not None:
            self._debugger.record_node()

        winner = self._rules.get_winner(game_state)
        win_score = 1_000_000_000

        if winner == self._stone:
            return win_score + depth

        if winner == -self._stone:
            return -win_score - depth

        if self._rules.is_terminal(game_state):
            return 0.0

        if depth == 0:
            return self._evaluate(game_state)

        stone = self._stone if maximizing else -self._stone

        has_legal_move = False
        best_score = -inf if maximizing else inf
        explored_count = 0

        for candidates, stats in self._prepare_candidates(game_state, stone):
            for index, move in enumerate(candidates):
                if self._candidate_limit is not None and explored_count >= self._candidate_limit:
                    stats.limited += len(candidates) - index
                    break

                stats.attempted += 1

                result = self._rules.try_apply_move(
                    game_state, move, stone
                )

                if result is None:
                    stats.illegal += 1
                    continue

                next_state, captured_positions = result

                has_legal_move = True

                self._evaluator.make(
                    next_state,
                    move,
                    captured_positions,
                )

                explored_count += 1
                stats.explored += 1

                try:
                    score = self._minimax(
                        next_state,
                        depth - 1,
                        maximizing=not maximizing,
                        alpha=alpha,
                        beta=beta,
                    )

                finally:
                    self._evaluator.unmake()

                if maximizing:
                    best_score = max(best_score, score)
                    alpha = max(alpha, best_score)

                else:
                    best_score = min(best_score, score)
                    beta = min(beta, best_score)

                if alpha >= beta:
                    stats.pruned += len(candidates) - index - 1
                    if self._debugger is not None:
                        self._debugger.record_pruning()
                    return best_score

                if (
                    self._candidate_limit is not None
                    and explored_count >= self._candidate_limit
                ):
                    stats.limited += len(candidates) - index - 1
                    return best_score

        if not has_legal_move:
            return self._evaluate(game_state)

        return best_score

    def _prepare_candidates(
        self,
        game_state: GameStateT,
        stone: int,
    ):
        """Lazily generate and order each candidate stage."""
        stages = self._candidate_generator.generate(game_state)

        while True:
            start = perf_counter()

            try:
                candidates = next(stages)
            except StopIteration:
                break

            generated_at = perf_counter()

            if not candidates:
                continue
            if len(candidates) > 1:
                candidates = self._order_candidates(
                    game_state,
                    candidates,
                    stone,
                )

            ordered_at = perf_counter()

            stats = self._candidate_analyzer.record_generation(
                count=len(candidates),
                generation_time=generated_at - start,
                ordering_time=ordered_at - generated_at,
            )

            yield candidates, stats
