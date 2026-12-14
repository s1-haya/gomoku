
"""Bitwise pattern detection for directional Gomoku bitboards.

Each detector returns a bitmask representing the starting
positions of matching patterns.

Pattern notation:
     1: Current player's stone.
    -1: Opponent's stone or blocked boundary.
     0: Empty intersection.
"""


def prepare_line(
    own: int,
    opponent: int,
    length: int,
) -> tuple[int, int, int]:
    """Prepare directional bitmasks for pattern detection.

    Args:
        own: Bitmask representing the current player's stones.
        opponent: Bitmask representing the opponent's stones.
        length: Number of valid intersections in the line.

    Returns:
        A tuple containing own, blocked, and empty bitmasks,
        with blocked boundaries at both ends.
    """
    mask = (1 << length) - 1

    empty = mask & ~(own | opponent)

    own <<= 1
    empty <<= 1

    blocked = (
        (opponent << 1)
        | 1
        | (1 << (length + 1))
    )

    return own, blocked, empty


def detect_five(own: int) -> int:
    """Detect five consecutive stones.

    Pattern:
        11111
    """
    return (
        own
        & (own >> 1)
        & (own >> 2)
        & (own >> 3)
        & (own >> 4)
    )


def detect_free_four(own: int, empty: int) -> int:
    """Detect four consecutive stones with two open ends.

    Pattern:
        011110
    """
    return (
        empty
        & (own >> 1)
        & (own >> 2)
        & (own >> 3)
        & (own >> 4)
        & (empty >> 5)
    )


def detect_closed_four(
    own: int,
    blocked: int,
    empty: int,
) -> int:
    """Detect four consecutive stones with one blocked end.

    Patterns:
        -1 1 1 1 1 0
         0 1 1 1 1 -1
    """
    four = (
        (own >> 1)
        & (own >> 2)
        & (own >> 3)
        & (own >> 4)
    )

    return four & (
        (blocked & (empty >> 5))
        | (empty & (blocked >> 5))
    )


def detect_broken_four(own: int, empty: int) -> int:
    """Detect four stones separated by one empty intersection.

    Patterns:
        10111
        11011
        11101
    """
    return (
        own
        & (own >> 4)
        & (
            (
                (empty >> 1)
                & (own >> 2)
                & (own >> 3)
            )
            | (
                (own >> 1)
                & (empty >> 2)
                & (own >> 3)
            )
            | (
                (own >> 1)
                & (own >> 2)
                & (empty >> 3)
            )
        )
    )


def detect_free_three(own: int, empty: int) -> int:
    """Detect three consecutive stones with open ends.

    Patterns:
        001110
        011100
    """
    return (
        empty
        & (empty >> 5)
        & (own >> 2)
        & (own >> 3)
        & (
            ((empty >> 1) & (own >> 4))
            | ((own >> 1) & (empty >> 4))
        )
    )


def detect_broken_free_three(
    own: int,
    empty: int,
) -> int:
    """Detect three stones with an internal gap and open ends.

    Patterns:
        010110
        011010
    """
    return (
        empty
        & (empty >> 5)
        & (own >> 1)
        & (own >> 4)
        & (
            ((empty >> 2) & (own >> 3))
            | ((own >> 2) & (empty >> 3))
        )
    )


def detect_closed_three(
    own: int,
    blocked: int,
    empty: int,
) -> int:
    """Detect three consecutive stones with one blocked end.

    Patterns:
        -1 1 1 1 0 0
         0 0 1 1 1 -1
    """
    return (
        (own >> 2)
        & (own >> 3)
        & (
            (
                blocked
                & (own >> 1)
                & (empty >> 4)
                & (empty >> 5)
            )
            | (
                empty
                & (empty >> 1)
                & (own >> 4)
                & (blocked >> 5)
            )
        )
    )


def detect_free_two(own: int, empty: int) -> int:
    """Detect two consecutive stones with open space.

    Pattern:
        001100
    """
    return (
        empty
        & (empty >> 1)
        & (own >> 2)
        & (own >> 3)
        & (empty >> 4)
        & (empty >> 5)
    )


def detect_closed_two(
    own: int,
    blocked: int,
    empty: int,
) -> int:
    """Detect two consecutive stones with one blocked end.

    Patterns:
        -1 1 1 0 0 0
         0 0 0 1 1 -1
    """
    return (
        (
            blocked
            & (own >> 1)
            & (own >> 2)
            & (empty >> 3)
            & (empty >> 4)
            & (empty >> 5)
        )
        | (
            empty
            & (empty >> 1)
            & (empty >> 2)
            & (own >> 3)
            & (own >> 4)
            & (blocked >> 5)
        )
    )
