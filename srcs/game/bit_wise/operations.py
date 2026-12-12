from numba import np

from srcs.constants import BLACK, WHITE, GRID_SIZE, DIRECTIONS
from srcs.game.bit_wise.constants import (
    LAST_INDEX,
    BOARD_MASK,
    LINE_MASKS,
    LINE_LENGTHS,
    POSITION_TABLE,
)
from srcs.game.bit_wise.bit_board import BitBoard, DirectionBits


def get_stone(board: BitBoard, move: tuple[int, int]) -> int:
    """Return the stone at the specified intersection."""

    row, col = move

    if not (
        0 <= row < GRID_SIZE
        and 0 <= col < GRID_SIZE
    ):
        raise ValueError(f"Invalid position: {move}")

    mask = 1 << col

    if board.horizontal.black[row] & mask:
        return BLACK

    if board.horizontal.white[row] & mask:
        return WHITE

    return 0


def is_empty(board: BitBoard, move: tuple[int, int]) -> bool:
    """Check whether the specified intersection is empty."""

    row, col = move

    return (
        0 <= row < GRID_SIZE
        and 0 <= col < GRID_SIZE
        and not (
            (
                board.horizontal.black[row]
                | board.horizontal.white[row]
            )
            & (1 << col)
        )
    )


def update_bit_board(
    board: BitBoard,
    move: tuple[int, int],
    stone: int,
) -> tuple[BitBoard, tuple[tuple[int, int], ...]] | None:
    """Validate and apply a move using a single board construction.

    Returns:
        A new BitBoard and a tuple of captured stone positions.
        None if the move is illegal.
    """

    row, col = move

    if stone not in (BLACK, WHITE):
        return None

    if not (
        0 <= row < GRID_SIZE
        and 0 <= col < GRID_SIZE
    ):
        return None

    if (
        board.horizontal.black[row]
        | board.horizontal.white[row]
    ) & (1 << col):
        return None

    directions = (
        board.horizontal,
        board.vertical,
        board.diagonal,
        board.anti_diagonal,
    )

    positions = POSITION_TABLE[row][col]
    is_black = stone == BLACK

    captured = []
    free_three_count = 0

    # Detect double-threes and captures without
    # constructing an intermediate BitBoard.
    for d, (index, mask) in enumerate(positions):

        direction = directions[d]

        if is_black:
            own = direction.black[index]
            opponent = direction.white[index]
        else:
            own = direction.white[index]
            opponent = direction.black[index]

        # Simulate placement using a local integer.
        own |= mask

        # Detect free-threes before capture removal.
        length = LINE_LENGTHS[d][index]

        empty = LINE_MASKS[length] & ~(own | opponent)

        o1 = own >> 1
        o2 = own >> 2
        o3 = own >> 3
        o4 = own >> 4

        e1 = empty >> 1
        e2 = empty >> 2
        e3 = empty >> 3
        e4 = empty >> 4
        e5 = empty >> 5

        open_ends = empty & e5

        # 001110 or 011100
        free_three = (
            open_ends
            & o2
            & o3
            & ((e1 & o4) | (o1 & e4))
        )

        # 010110 or 011010
        broken_free_three = (
            open_ends
            & o1
            & o4
            & ((e2 & o3) | (o2 & e3))
        )

        matches = free_three | broken_free_three

        # Count distinct free-three alignments.
        if matches:
            groups = set()

            while matches:
                lowest_bit = matches & -matches
                stones = own & (lowest_bit * 0b111111)

                if stones & mask:
                    groups.add(stones)

                matches &= matches - 1

            free_three_count += len(groups)

            if free_three_count >= 2:
                return None

        # Capture detection.
        dr, dc = DIRECTIONS[d]

        if (
            opponent & (mask << 1)
            and opponent & (mask << 2)
            and own & (mask << 3)
        ):
            captured.append((row + dr, col + dc))
            captured.append((row + 2 * dr, col + 2 * dc))

        if (
            opponent & (mask >> 1)
            and opponent & (mask >> 2)
            and own & (mask >> 3)
        ):
            captured.append((row - dr, col - dc))
            captured.append((row - 2 * dr, col - 2 * dc))

    # Prepare the directional positions of captured stones.
    captured_line_positions = tuple(
        POSITION_TABLE[r][c]
        for r, c in captured
    )

    updated_directions = []

    # Apply placement and all removals in a single pass.
    for d, (index, mask) in enumerate(positions):

        direction = directions[d]

        if is_black:
            own_lines = direction.black
            opponent_lines = direction.white
        else:
            own_lines = direction.white
            opponent_lines = direction.black

        # Update the current player's line.
        updated_own = (
            own_lines[:index]
            + (own_lines[index] | mask,)
            + own_lines[index + 1:]
        )

        # Copy opponent lines only when captures exist.
        if captured_line_positions:
            updated_opponent = list(opponent_lines)

            for captured_position in captured_line_positions:
                captured_index, captured_mask = (
                    captured_position[d]
                )

                updated_opponent[captured_index] &= (
                    ~captured_mask
                )

            opponent_lines = tuple(updated_opponent)

        if is_black:
            updated_directions.append(
                DirectionBits(
                    black=updated_own,
                    white=opponent_lines,
                )
            )
        else:
            updated_directions.append(
                DirectionBits(
                    black=opponent_lines,
                    white=updated_own,
                )
            )

    # Construct the final BitBoard only once.
    return (
        BitBoard(
            horizontal=updated_directions[0],
            vertical=updated_directions[1],
            diagonal=updated_directions[2],
            anti_diagonal=updated_directions[3],
        ),
        tuple(captured),
    )


def check_bit_board_line(
    board: BitBoard,
    stone: int,
) -> bool:
    """Check whether the player has five consecutive stones."""

    directions = (
        board.horizontal,
        board.vertical,
        board.diagonal,
        board.anti_diagonal,
    )

    is_black = stone == BLACK

    for direction in directions:

        lines = (
            direction.black
            if is_black
            else direction.white
        )

        for bits in lines:
            pairs = bits & (bits >> 1)
            fours = pairs & (pairs >> 2)

            if fours & (bits >> 4):
                return True

    return False


def is_full(board: BitBoard) -> bool:
    """Check whether every intersection is occupied."""

    return all(
        (black | white) == BOARD_MASK
        for black, white in zip(
            board.horizontal.black,
            board.horizontal.white,
        )
    )


def generate_capture_candidates(
    board: BitBoard,
    stone: int,
) -> tuple[tuple[int, int], ...]:
    """Generate positions that may capture opponent stones."""

    directions = (
        board.horizontal,
        board.vertical,
        board.diagonal,
        board.anti_diagonal,
    )

    candidates = set()
    is_black = stone == BLACK

    for d, direction in enumerate(directions):

        if is_black:
            own_lines = direction.black
            opponent_lines = direction.white
        else:
            own_lines = direction.white
            opponent_lines = direction.black

        for index, (own, opponent) in enumerate(
            zip(own_lines, opponent_lines)
        ):
            length = LINE_LENGTHS[d][index]
            empty = LINE_MASKS[length] & ~(own | opponent)

            pairs = opponent & (opponent >> 1)

            # E O O X
            forward = (
                empty
                & (pairs >> 1)
                & (own >> 3)
            )

            # X O O E
            backward = (
                empty
                & (pairs << 2)
                & (own << 3)
            )

            matches = forward | backward

            while matches:
                lowest_bit = matches & -matches
                offset = lowest_bit.bit_length() - 1

                if d == 0:
                    move = (index, offset)

                elif d == 1:
                    move = (offset, index)

                elif d == 2:
                    delta = index - LAST_INDEX

                    move = (
                        max(delta, 0) + offset,
                        max(-delta, 0) + offset,
                    )

                else:
                    move = (
                        max(0, index - LAST_INDEX) + offset,
                        min(index, LAST_INDEX) - offset,
                    )

                candidates.add(move)

                matches &= matches - 1

    return tuple(sorted(candidates))
