
from srcs.constants import GRID_SIZE


# Precomputed masks for every possible directional line length.
LINE_MASKS = tuple(
    (1 << length) - 1
    for length in range(GRID_SIZE + 1)
)

BOUNDARY_MASKS = tuple(
    1 | (1 << (length + 1))
    for length in range(GRID_SIZE + 1)
)


def detect_patterns(
    own: int,
    opponent: int,
    length: int,
) -> tuple[int, ...]:
    """Detect all stone patterns using shared bitwise operations.

    Args:
        own: Bitmask representing the current player's stones.
        opponent: Bitmask representing the opponent's stones.
        length: Number of valid intersections in the line.

    Returns:
        Nine bitmasks representing matching pattern positions.

        The returned positions include boundary padding.
    """

    # Prepare the line.
    empty = (LINE_MASKS[length] & ~(own | opponent)) << 1
    blocked = (opponent << 1) | BOUNDARY_MASKS[length]
    own <<= 1

    # Precompute shifted own-stone masks.
    o1 = own >> 1
    o2 = own >> 2
    o3 = own >> 3
    o4 = own >> 4

    # Precompute shifted empty-intersection masks.
    e1 = empty >> 1
    e2 = empty >> 2
    e3 = empty >> 3
    e4 = empty >> 4
    e5 = empty >> 5

    # Precompute shifted blocked mask.
    b5 = blocked >> 5

    # Common subexpressions.
    pair_12 = o1 & o2
    pair_23 = o2 & o3
    pair_34 = o3 & o4
    pair_14 = o1 & o4

    four = pair_12 & pair_34
    open_ends = empty & e5

    # Five: 11111
    five = own & four

    # Free Four: 011110
    free_four = open_ends & four

    # Closed Four: -111110 / 01111-1
    closed_four = four & (
        (blocked & e5) | (empty & b5)
    )

    # Broken Four: 10111 / 11011 / 11101
    broken_four = own & o4 & (
        (e1 & pair_23)
        | (e2 & o1 & o3)
        | (e3 & pair_12)
    )

    # Free Three: 001110 / 011100
    free_three = open_ends & pair_23 & (
        (e1 & o4) | (o1 & e4)
    )

    # Broken Free Three: 010110 / 011010
    broken_free_three = open_ends & pair_14 & (
        (e2 & o3) | (o2 & e3)
    )

    # Closed Three: -111100 / 00111-1
    closed_three = pair_23 & (
        (blocked & o1 & e4 & e5)
        | (empty & e1 & o4 & b5)
    )

    # Free Two: 001100
    free_two = open_ends & e1 & pair_23 & e4

    # Closed Two: -111000 / 00011-1
    closed_two = (
        (blocked & pair_12 & e3 & e4 & e5)
        | (empty & e1 & e2 & pair_34 & b5)
    )

    return (
        five,
        free_four,
        closed_four,
        broken_four,
        free_three,
        broken_free_three,
        closed_three,
        free_two,
        closed_two,
    )
