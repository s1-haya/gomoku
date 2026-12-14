from srcs.player.basic import Player
from srcs.game.base_state import GameStateT


class HumanPlayer(Player):
    def get_move(self, game_state: GameStateT) -> tuple[int, int]:
        pass
