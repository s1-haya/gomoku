from srcs.constants import GRID_SIZE


LAST_INDEX = GRID_SIZE - 1
BOARD_MASK = (1 << GRID_SIZE) - 1
LINE_MASKS = tuple(
    (1 << length) - 1
    for length in range(GRID_SIZE + 1)
)

LINE_LENGTHS = (
    (GRID_SIZE,) * GRID_SIZE,
    (GRID_SIZE,) * GRID_SIZE,
    tuple(
        GRID_SIZE - abs(LAST_INDEX - i)
        for i in range(2 * GRID_SIZE - 1)
    ),
    tuple(
        GRID_SIZE - abs(LAST_INDEX - i)
        for i in range(2 * GRID_SIZE - 1)
    ),
)

POSITION_TABLE = tuple(
    tuple(
        (
            (row, 1 << col),
            (col, 1 << row),
            (
                row - col + LAST_INDEX,
                1 << min(row, col),
            ),
            (
                row + col,
                1 << min(row, LAST_INDEX - col),
            ),
        )
        for col in range(GRID_SIZE)
    )
    for row in range(GRID_SIZE)
)
