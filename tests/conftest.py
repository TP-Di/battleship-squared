import pytest

from seabattle.board import Board, parse_cell
from seabattle.fleet import load_config, load_fleet
from seabattle.rules import Game


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def fleet():
    return load_fleet()


def parked_placement(fleet, cfg):
    """Все корабли стоят рядами с левого верхнего угла, по порядку номеров."""
    n, placement, top, left, depth = cfg.board_size, {}, 0, 0, 0
    for ship in fleet.ships:
        height, width = len(ship.rows), len(ship.rows[0])
        if left + width > n:
            top, left, depth = top + depth + 1, 0, 0
        placement[ship.id] = tuple((top + r) * n + left + c for r, c in ship.cells)
        left, depth = left + width + 1, max(depth, height)
    return placement


@pytest.fixture
def make_board(fleet, cfg):
    def make(mines=("99-00", "99-01", "99-02", "99-03", "99-04")):
        return Board(fleet, cfg, parked_placement(fleet, cfg),
                     [parse_cell(m, cfg) for m in mines])
    return make


class Scripted:
    """Участник с заготовленными решениями; без них стреляет в пустую воду."""

    def __init__(self, cfg):
        self.idle = cfg.board_size ** 2 - 1
        self.shots, self.salvo, self.sectors, self.nukes = [], [], [], []
        self.torpedoes, self.last_words, self.repairs = [], [], []
        self.events, self.salvo_offers = [], []
        self.hold = set()  # умения, которые участник приберегает

    def observe(self, event):
        self.events.append(event)

    def choose_skill(self, ready):
        return next((s for s in ready if s not in self.hold), None)

    def choose_sector(self):
        return self.sectors.pop(0) if self.sectors else 99

    def choose_nuke(self):
        return self.nukes.pop(0) if self.nukes else 99

    def choose_salvo(self, ship_ids):
        self.salvo_offers.append(ship_ids)
        return ship_ids[0], self.salvo.pop(0) if self.salvo else self.idle

    def choose_shot(self):
        return self.shots.pop(0) if self.shots else self.idle

    def choose_torpedo(self, ship_ids):
        return self.torpedoes.pop(0) if self.torpedoes else None

    def choose_last_word(self):
        return self.last_words.pop(0) if self.last_words else self.idle

    def choose_repair(self):
        return self.repairs.pop(0) if self.repairs else None

    def seen(self, kind, side=None):
        return [e for e in self.events
                if isinstance(e, kind) and (side is None or e.side == side)]


class Match:
    """Партия двух заготовленных участников с удобной подготовкой положения."""

    def __init__(self, fleet, cfg, boards):
        self.fleet, self.cfg, self.boards = fleet, cfg, boards
        self.players = (Scripted(cfg), Scripted(cfg))
        self.game = Game(fleet, cfg, self.players, boards)

    def at(self, own_turn, side=0):
        """Следующим будет ход own_turn указанной стороны."""
        self.game.ply = 2 * (own_turn - 1) + side
        self.game.own_turns = [own_turn - 1 + side, own_turn - 1]

    def play(self, turns=1):
        for _ in range(turns):
            self.game.play_turn()

    def damage(self, side, cells):
        answer = self.boards[side].answer_shot(cells)
        self.game.records[side].apply(answer)
        return answer

    def sink(self, side, *ship_ids):
        for sid in ship_ids:
            cells = self.boards[side].placement[sid]
            if self.fleet.by_id[sid].skill == "armor":
                self.damage(side, cells)
            assert self.damage(side, cells).sunk


@pytest.fixture
def match(fleet, cfg, make_board):
    return Match(fleet, cfg, (make_board(), make_board()))
