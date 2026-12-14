import numpy as np


class EvaluationState ():
    def __init__(
        self,
        board_lines: np.ndarray,
        total_score: int,
        undo_stack: list["EvaluationUndo"] | None = None,
    ) -> None:
        self.board_lines = board_lines
        self.total_score = total_score
        self.undo_stack = undo_stack or []


class EvaluationUndo ():
    def __init__(
        self,
        affected_lines: np.ndarray,
        previous_score: int,
        previous_total_score: int,
    ) -> None:
        self.affected_lines = affected_lines
        self.previous_score = previous_score
        self.previous_total_score = previous_total_score
