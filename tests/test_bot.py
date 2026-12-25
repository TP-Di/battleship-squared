import numpy as np
import pytest

from seabattle.board import SunkShip, random_board, shot_zone
from seabattle.bot import (
    Bot, EnemyModel, Strategy, load_strategy, place_fleet, placement_styles, zone_sums,
)
from seabattle.rules import Game, ReconAnswered, ShotAnswered
from seabattle.simulate import play_game, simulate, simulate_thresholds, summarize


@pytest.fixture
def model(fleet, cfg):
    return EnemyModel(fleet, cfg)


class Recorder:
    """Передаёт вызовы боту и запоминает события и решения по порядку."""

    def __init__(self, bot):
        self._bot, self.log = bot, []

    def __getattr__(self, name):
        method = getattr(self._bot, name)

        def call(*args):
            result = method(*args)
            self.log.append((name, args, result))
            return result
        return call


def test_bot_decides_only_from_announcements(fleet, cfg):
    """Новый бот без партии и чужого поля повторяет все решения по записи событий."""
    rng = np.random.default_rng(5)
    boards = random_board(fleet, cfg, rng), random_board(fleet, cfg, rng)
    players = [Recorder(Bot(fleet, cfg, s, boards[s], np.random.default_rng(s))) for s in (0, 1)]
    Game(fleet, cfg, players, boards).run()
    rng = np.random.default_rng(5)
    own = random_board(fleet, cfg, rng)
    clone = Bot(fleet, cfg, 0, own, np.random.default_rng(0))
    checked = 0
    for name, args, result in players[0].log:
        if name == "observe" and isinstance(args[0], ShotAnswered) and args[0].side == 1:
            own.answer_shot(args[0].shot.zone)
        answer = getattr(clone, name)(*args)
        assert answer == result
        if name == "choose_repair" and result:
            own.apply_repair(result)
        checked += name != "observe"
    assert checked > 200


def test_model_never_excludes_real_ships(fleet, cfg):
    """Клетка настоящего корабля не может попасть в «точно пустые»."""
    rng = np.random.default_rng(11)
    boards = random_board(fleet, cfg, rng), random_board(fleet, cfg, rng)
    bots = [Bot(fleet, cfg, s, boards[s], np.random.default_rng(s)) for s in (0, 1)]
    game = Game(fleet, cfg, bots, boards)
    armor = {s.id for s in fleet.with_skill("armor")}
    while game.result is None:
        game.play_turn()
        for side in (0, 1):
            m, enemy = bots[side].model, boards[1 - side]
            for sid, cells in enemy.placement.items():
                if enemy.is_alive(sid):
                    index = m._p(cells)
                    assert not m.water[index].any()
                    assert sid in armor or not m.armor_only[index].any()
                    assert fleet.by_id[sid].skill == "stealth" or not m.stealth_only[index].any()


def test_no_answer_keeps_zumwalt_possible(model, cfg):
    before = model.probabilities()[:10, :10].sum()
    model.recon(0, False)
    after = model.probabilities()[:10, :10].sum()
    assert 0 < after < before / 5


def test_yes_answer_raises_probability(model):
    before = model.probabilities()[40:50, 40:50].sum()
    model.recon(44, True)
    assert model.probabilities()[40:50, 40:50].sum() > before * 1.3


def test_wounded_ship_is_finished_first(model):
    model.shot((5050,), (5050,), (), False)
    model.shot((5051,), (5051,), (), False)
    model.shot((5049,), (), (), False)
    model.shot((4950,), (), (), False)
    model.shot((5150,), (), (), False)
    target = int(model.targets().argmax())
    assert target == 5052


def test_single_cell_ricochet_means_armored_ship_is_there(model):
    model.shot((5050,), (), (), True)
    p = model.probabilities()
    assert p[50, 50] == pytest.approx(1)
    assert int(model.targets().argmax()) == 5050


def test_sunk_ship_surroundings_are_empty(model):
    model.shot((5050,), (5050,), (SunkShip(33, (5050,)),), False)
    p = model.probabilities()
    assert p[49:52, 49:52].sum() == 0
    assert model.targets() is None


def test_probability_map_is_calibrated(model):
    """Пока сведений нет, сумма оценок равна площади флота."""
    assert model.probabilities().sum() == pytest.approx(360, rel=1e-3)


def test_impossible_hypotheses_get_no_weight(model):
    """Три попадания без потопления и рикошета: корабль длиннее трёх и без брони."""
    model.shot((5049, 5050, 5051, 5052), (5050, 5051, 5052), (), False)
    model.shot(tuple(range(4949, 4954)), (), (), False)
    model.shot(tuple(range(5149, 5154)), (), (), False)
    assert model.probabilities()[50, 53] == pytest.approx(1)


def test_zone_sums_match_shot_zones(cfg):
    value = np.random.default_rng(0).random((100, 100))
    sums = zone_sums(value, 5, 5)
    for cell in (0, 99, 5050, 9999, 102):
        zone = list(shot_zone("main_caliber", cell, cfg))
        assert sums.flat[cell] == pytest.approx(value.flat[zone].sum())


def test_same_seed_same_result(fleet, cfg):
    first = [play_game(fleet, cfg, 7, i) for i in range(3)]
    assert simulate(3, 7, processes=2) == first
    assert [play_game(fleet, cfg, 8, i) for i in range(3)] != first
    s = summarize(first)
    assert s.games == 3 and s.shortest <= s.median <= s.longest


def test_threshold_sweep_equals_separate_runs(fleet, cfg):
    import dataclasses
    sweep = simulate_thresholds(3, 7, (240, 310, 310), processes=2)
    for area, results in sweep.items():
        c = dataclasses.replace(cfg, victory_area=area)
        assert [(r.plies, r.reason) for r in results] == \
            [(r.plies, r.reason) for r in (play_game(fleet, c, 7, i) for i in range(3))]


def test_recon_schedule_in_real_game(fleet, cfg):
    rng = np.random.default_rng(2)
    boards = random_board(fleet, cfg, rng), random_board(fleet, cfg, rng)
    players = [Recorder(Bot(fleet, cfg, s, boards[s], np.random.default_rng(s))) for s in (0, 1)]
    game = Game(fleet, cfg, players, boards)
    for _ in range(2 * cfg.recon_every - 1):
        game.play_turn()
    recon = [a[0] for n, a, _ in players[0].log if n == "observe" and isinstance(a[0], ReconAnswered)]
    assert len(recon) == 4 and {e.side for e in recon} == {0}


def test_placement_styles_are_normalized(cfg):
    for name, style in placement_styles(cfg).items():
        assert style.mean() == pytest.approx(1), name


@pytest.mark.parametrize("name,certain", [("в верхней половине", True), ("случайно", False)])
def test_bot_reads_placement_style(fleet, cfg, name, certain):
    """Все находки сверху – бот узнаёт манеру; находки везде – остаётся при сомнениях."""
    model = EnemyModel(fleet, cfg, Strategy(reading=0.3))
    rng = np.random.default_rng(4)
    for i in range(60):
        model.probabilities()
        model._stale = 1000
        row = int(rng.integers(50)) if certain or i % 2 else 50 + int(rng.integers(50))
        cell = row * 100 + int(rng.integers(100))
        hit = (i % 3 == 0) if certain else (i % 3 == 0 and i % 2 == 0) or i % 6 == 1
        if not model.water[model._p([cell])[0]]:
            model.shot((cell,), (cell,) if hit else (), (), False)
    weights = dict(zip(model.style_names, model.style_weights()))
    assert max(weights, key=weights.get) == name


def test_trained_strategy_is_loaded_and_used(fleet, cfg):
    trained = load_strategy()
    assert trained != Strategy() and trained.reading > 0
    boards = [place_fleet(fleet, cfg, np.random.default_rng(s), trained) for s in (0, 1)]
    bots = [Bot(fleet, cfg, s, boards[s], np.random.default_rng(s), trained) for s in (0, 1)]
    assert Game(fleet, cfg, bots, boards).run().reason == "area"
