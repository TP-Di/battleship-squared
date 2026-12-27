"""Правила раздела 2 плана: порядок хода, каждый навык, победа и особые случаи."""
import dataclasses

import pytest

from seabattle.board import COLUMN, ROW, Answer, Board, RuleError, sector_of
from seabattle.rules import (
    GameOver, ReconAnswered, Repaired, ShotAnswered, ShotFired, TurnStarted,
)
from tests.conftest import Match, parked_placement

BRANDER, KOBUKSON, MONITOR, AMUR, VESTAL = 8, 5, 17, 31, 32
YAMATO, BISMARCK, FORD, ENTERPRISE, KUZNETSOV, ZUMWALT = 25, 26, 34, 29, 35, 40
HUNLEY, U47, AKULA, TRIREME, PT109 = 19, 30, 36, 1, 33


def center_of(match, side, ship_id):
    c = match.boards[side].placement[ship_id]
    return c[len(c) // 2]


def kinds(match, side=0):
    return [e.shot.kind for e in match.players[0].seen(ShotAnswered, side)]


def last_answer(match) -> Answer:
    return match.players[0].seen(ShotAnswered)[-1].answer


# --- порядок хода ----------------------------------------------------------

def test_turn_order_and_schedule(match):
    match.play(200)
    schedule = {}
    for e in match.players[0].events:
        if isinstance(e, TurnStarted) and e.side == 0:
            current = schedule.setdefault(e.own_turn, [])
        elif isinstance(e, TurnStarted):
            current = []
        elif isinstance(e, ReconAnswered):
            current.append("recon")
        elif isinstance(e, ShotAnswered):
            current.append(e.shot.kind)
    salvo = ["main_caliber"] + ["caliber"] * 5
    for turn, actions in schedule.items():
        expected = (["recon"] * 4 if turn % 20 == 0 else [])
        expected += (["nuke"] if turn % 50 == 0 else []) + (salvo if turn % 10 == 0 else [])
        assert actions == expected + ["normal"], turn


def test_skill_can_be_held_and_recharges_from_use(match):
    p = match.players[0]
    p.hold = {"salvo"}
    match.at(10)
    match.play(6)  # свои ходы 10–12: залп готов, но придержан
    assert "main_caliber" not in kinds(match)
    p.hold = set()
    match.play(22)  # свои ходы 13–23
    turns, now = [], 0
    for e in p.events:
        if isinstance(e, TurnStarted) and e.side == 0:
            now = e.own_turn
        elif isinstance(e, ShotAnswered) and e.side == 0 and e.shot.kind == "main_caliber":
            turns.append(now)
    assert turns == [13, 23]


def test_skills_go_in_any_order_before_the_shot(match):
    order = ["salvo", "recon", None]
    match.players[0].choose_skill = lambda ready: order.pop(0)
    match.at(50)
    match.play()
    log = [e for e in match.players[0].events if isinstance(e, (ReconAnswered, ShotAnswered))]
    assert [isinstance(e, ReconAnswered) for e in log] == [False] * 6 + [True] * 4 + [False]
    assert log[-1].shot.kind == "normal" and match.game.ready_at[0]["nuke"] == 50


def test_unready_skill_is_refused(match):
    match.players[0].choose_skill = lambda ready: "nuke"
    match.at(10)
    with pytest.raises(RuleError):
        match.play()


def test_no_salvo_without_guns(match, fleet):
    match.sink(0, *(s.id for skill in ("main_caliber", "caliber") for s in fleet.with_skill(skill)))
    match.at(10)
    assert match.game.ready_skills(0) == ()
    match.play()
    assert kinds(match) == ["normal"]


def test_hit_gives_no_extra_turn(match):
    match.players[0].shots = [match.boards[1].placement[FORD][0]]
    match.play(2)
    assert [e.side for e in match.players[0].seen(TurnStarted)] == [0, 1]


def test_shots_resolve_one_by_one(match):
    match.at(10)
    match.play()
    log = [type(e) for e in match.players[0].events if isinstance(e, (ShotFired, ShotAnswered))]
    assert log == [ShotFired, ShotAnswered] * 7


def test_both_players_get_same_events(match):
    match.play(60)
    assert match.players[0].events == match.players[1].events


# --- разведка, авиация, скрытность -----------------------------------------

def test_aviation_adds_sector_per_living_carrier(match):
    match.sink(0, ENTERPRISE, FORD)
    match.at(20)
    match.play()
    assert len(match.players[0].seen(ReconAnswered, 0)) == 2


def test_recon_answers(fleet, cfg, make_board):
    board = make_board()
    assert board.answer_recon(0) is True
    assert board.answer_recon(99) is False
    for sid in fleet.by_id:
        for sector in {sector_of(x, cfg) for x in board.placement[sid]}:
            if sid != ZUMWALT:
                assert board.answer_recon(sector)


def test_stealth_and_sunk_ships_are_not_reported(fleet, cfg):
    placement = parked_placement(fleet, cfg)
    placement[ZUMWALT] = tuple(9000 + 100 * r + c for r, c in fleet.by_id[ZUMWALT].cells)
    placement[PT109] = (9595,)
    board = Board(fleet, cfg, placement, range(9900, 9905))
    assert board.answer_recon(90) is False
    assert board.answer_recon(99) is True
    board.answer_shot((9595,))
    assert board.answer_recon(99) is False


# --- залп ------------------------------------------------------------------

def test_salvo_sizes_and_living_ships(match):
    match.sink(0, BISMARCK)
    match.at(10)
    match.play()
    shots = [e.shot for e in match.players[0].seen(ShotAnswered, 0)]
    assert [len(s.zone) for s in shots if s.kind == "main_caliber"] == [9]  # угол поля
    assert [s.ship_id for s in shots[:-1]] == [YAMATO, 10, 24, 27, 37]
    match.players[0].salvo = [5050] * 5
    match.at(20)
    match.play()
    shots = [e.shot for e in match.players[0].seen(ShotAnswered, 0)][-6:]
    assert [len(s.zone) for s in shots] == [25, 9, 9, 9, 9, 1]


def test_ship_sunk_during_salvo_does_not_fire(match):
    """Ответ брандера топит «Викторию» до её выстрела в том же залпе."""
    victory = match.boards[0].placement[10]
    match.players[0].salvo = [center_of(match, 1, BRANDER)]
    match.players[1].last_words = [victory[2]]
    match.at(10)
    match.play()
    fired = [e.shot.ship_id for e in match.players[0].seen(ShotAnswered, 0)]
    assert 10 not in fired and YAMATO in fired
    assert 10 in match.game.records[0].sunk


def test_nuke_hits_whole_sector_as_one_shot(match, cfg):
    """Сектор 0-0: все корабли в нём поражены, броня держит один удар, мины срабатывают."""
    board = match.boards[1]
    match.players[0].nukes = [0]
    match.at(cfg.nuke_every)
    match.play()
    first = match.players[0].seen(ShotAnswered, 0)[0]
    assert first.shot.kind == "nuke" and len(first.shot.zone) == 100
    assert {(c // 1000, c % 100 // 10) for c in first.shot.zone} == {(0, 0)}
    in_sector = {c for sid, cells in board.placement.items() for c in cells
                 if c in first.shot.zone and match.fleet.by_id[sid].skill != "armor"}
    assert set(first.answer.hits) == in_sector and first.answer.sunk
    match.players[0].nukes = [90]
    match.at(2 * cfg.nuke_every)
    match.play()
    assert [e for e in match.players[0].seen(ShotAnswered, 0) if e.shot.kind == "nuke"][1].answer.mine


def test_salvo_rejects_ship_that_cannot_fire(match):
    match.players[0].choose_salvo = lambda ready: (YAMATO, 5050)
    match.at(10)
    with pytest.raises(RuleError):
        match.play()


# --- броня -----------------------------------------------------------------

def test_armor_ignores_first_shot_only(match):
    cell = match.boards[1].placement[KOBUKSON][0]
    match.players[0].shots = [cell, cell]
    match.play()
    assert last_answer(match) == Answer(ricochet=True)
    match.play(2)
    assert last_answer(match) == Answer(hits=(cell,))


def test_ricochet_from_salvo_hides_cells_but_reports_other_hits(match):
    """5×5 накрывает «Кобуксон» и соседей: у брони урона нет, остальное объявлено."""
    board = match.boards[1]
    center = board.placement[KOBUKSON][0]
    match.players[0].salvo = [center]
    match.at(10)
    match.play()
    answer = match.players[0].seen(ShotAnswered, 0)[0].answer
    assert answer.ricochet
    assert answer.hits and set(answer.hits).isdisjoint(board.placement[KOBUKSON])
    assert not board.hits.intersection(board.placement[KOBUKSON])
    assert board.answer_shot(board.placement[KOBUKSON]).sunk[0].ship_id == KOBUKSON


def test_each_armored_ship_has_its_own_armor(match):
    board = match.boards[1]
    kobukson, monitor = board.placement[KOBUKSON], board.placement[MONITOR]
    mercury = board.placement[16]
    # Один выстрел по двум кораблям: броня первого не прикрывает второй.
    assert board.answer_shot((kobukson[0], mercury[0])) == Answer(hits=(mercury[0],), ricochet=True)
    assert board.answer_shot(monitor[:1]) == Answer(ricochet=True)
    both = board.answer_shot((kobukson[0], monitor[0]))
    assert both == Answer(hits=tuple(sorted((kobukson[0], monitor[0]))))


def test_repeated_shot_reports_only_new_hits(match):
    cells = match.boards[1].placement[FORD]
    match.damage(1, cells[:3])
    assert match.damage(1, cells[:5]).hits == cells[3:5]


# --- торпеды ---------------------------------------------------------------

def test_torpedo_from_turn_21_one_per_turn_once_per_ship(match):
    p = match.players[0]
    p.torpedoes = [(HUNLEY, 5050, ROW), (U47, 5050, COLUMN), (AKULA, 5050, ROW), (HUNLEY, 1, ROW)]
    match.at(20)
    match.play(2)
    assert "torpedo" not in kinds(match)
    match.play(10)
    shots = [e.shot for e in p.seen(ShotAnswered, 0) if e.shot.kind == "torpedo"]
    assert [s.ship_id for s in shots] == [HUNLEY, U47, AKULA]
    assert shots[0].zone == tuple(range(5040, 5061))
    assert shots[1].zone == tuple(range(4050, 6051, 100))
    assert len(p.torpedoes) == 1  # после трёх торпед предложений больше нет


def test_used_or_sunk_torpedo_ship_cannot_fire(match):
    match.sink(0, HUNLEY)
    match.players[0].torpedoes = [(HUNLEY, 5050, ROW)]
    match.at(21)
    with pytest.raises(RuleError):
        match.play()


# --- мины ------------------------------------------------------------------

def test_mine_costs_next_normal_shot_only(match):
    match.players[0].shots = [9900]
    match.play()
    assert last_answer(match) == Answer(mine=True)
    match.play(6)
    lost = [e.shot_lost for e in match.players[0].seen(TurnStarted, 0)]
    assert lost == [False, True, False, False]
    assert kinds(match) == ["normal"] * 3


def test_mine_during_salvo_keeps_current_normal_shot(match):
    match.players[0].salvo = [9901]
    match.at(10)
    match.play()
    assert kinds(match)[-1] == "normal"
    match.play(2)
    assert match.players[0].seen(TurnStarted, 0)[-1].shot_lost


def test_salvo_goes_on_when_normal_shot_is_lost(match):
    match.players[0].shots = [9900]
    match.players[0].hold = {"salvo"}
    match.at(19)
    match.play(2)
    match.players[0].hold = set()
    match.play()
    assert kinds(match) == ["normal", "main_caliber"] + ["caliber"] * 5
    assert len(match.players[0].seen(ReconAnswered, 0)) == 4


def test_torpedo_is_kept_when_normal_shot_is_lost(match):
    match.players[0].salvo = [9900]
    match.at(20)
    match.play(2)
    match.players[0].torpedoes = [(HUNLEY, 5050, ROW)]
    match.play()
    assert kinds(match)[-2:] == ["normal", "torpedo"]  # обычный – ещё из 20-го хода


def test_shot_that_sinks_amur_still_triggers_mine(match):
    amur = match.boards[1].placement[AMUR]
    match.damage(1, amur[:-1])
    answer = match.boards[1].answer_shot((amur[-1], 9900))
    assert answer.mine and answer.sunk[0].ship_id == AMUR


def test_each_mine_works_once_and_dies_with_amur(match):
    board = match.boards[1]
    assert board.answer_shot((9900, 9901)).mine
    assert not board.answer_shot((9900, 9901)).mine
    match.sink(1, AMUR)
    assert not board.answer_shot((9902,)).mine


def test_mine_hits_last_word_shooter_too(match):
    match.players[0].shots = [match.boards[1].placement[BRANDER][0]]
    match.players[1].last_words = [9900]
    match.play(2)
    assert match.players[0].seen(TurnStarted, 1)[0].shot_lost


# --- ремонт ----------------------------------------------------------------

def test_repair_before_death(match):
    """У «Триеры» осталась клетка; ремонт заставляет поражать и починенную."""
    a, b = match.boards[1].placement[TRIREME]
    match.players[0].shots = [a, b, a]
    match.players[1].repairs = [(a,), (b,)]
    match.play()
    assert match.players[0].seen(Repaired) == [Repaired(1, (a,))]
    match.play(2)
    assert Answer(hits=(b,)) in [e.answer for e in match.players[0].seen(ShotAnswered, 0)]
    assert TRIREME not in match.game.records[1].sunk
    assert len(match.players[1].repairs) == 1  # второй ремонт не предлагают
    match.play(2)
    assert TRIREME in match.game.records[1].sunk


def test_repair_limits(match):
    ford, yamato = (match.boards[1].placement[x] for x in (FORD, YAMATO))
    match.damage(1, ford[:5])
    match.damage(1, yamato[:2])
    for bad in (ford[:4], (ford[0], yamato[0]), (ford[9],), (ford[0], ford[0])):
        match.players[1].repairs = [bad]
        match.players[0].shots = [5050]
        with pytest.raises(RuleError):
            match.play()
        match.game.ply = 0
    match.players[1].repairs = [ford[:3]]
    match.play()
    assert match.game.records[1].hits == match.boards[1].hits == {*ford[3:5], *yamato[:2]}


def test_no_repair_after_vestal_or_ship_is_sunk(match):
    ford = match.boards[1].placement[FORD]
    match.damage(1, ford[:3])
    vestal = match.boards[1].placement[VESTAL]
    match.damage(1, vestal[:-1])
    match.players[0].shots = [vestal[-1]]
    match.players[1].repairs = [ford[:3]]
    match.play()
    assert VESTAL in match.game.records[1].sunk
    assert not match.players[0].seen(Repaired)


# --- последнее слово -------------------------------------------------------

def test_brander_answers_with_5x5(match):
    match.players[0].shots = [match.boards[1].placement[BRANDER][0]]
    match.players[1].last_words = [center_of(match, 0, FORD)]
    match.play()
    first, second = match.players[0].seen(ShotAnswered)
    assert (first.side, second.side, second.shot.kind) == (0, 1, "last_word")
    assert len(second.shot.zone) == 25 and second.answer.hits
    assert match.game.ply == 1


def test_branders_can_answer_each_other(match):
    match.players[0].shots = [match.boards[1].placement[BRANDER][0]]
    match.players[1].last_words = [match.boards[0].placement[BRANDER][0]]
    match.players[0].last_words = [5050]
    match.play()
    assert [e.side for e in match.players[0].seen(ShotAnswered)] == [0, 1, 0]


def test_repair_comes_before_last_word(match):
    """Выстрел топит брандер, когда ранен другой корабль: сначала ремонт."""
    ford = match.boards[1].placement[FORD]
    match.damage(1, ford[:3])
    match.players[0].shots = [match.boards[1].placement[BRANDER][0]]
    match.players[1].repairs = [ford[:3]]
    match.play()
    order = [type(e) for e in match.players[0].events if isinstance(e, (ShotAnswered, Repaired))]
    assert order == [ShotAnswered, Repaired, ShotAnswered]


def test_repair_is_offered_after_last_word(match):
    ford = match.boards[0].placement[FORD]
    match.players[0].shots = [match.boards[1].placement[BRANDER][0]]
    match.players[1].last_words = [ford[22]]
    match.players[0].repairs = [ford[22:24]]
    match.play()
    assert match.players[0].seen(Repaired) == [Repaired(0, ford[22:24])]


# --- победа ----------------------------------------------------------------

@pytest.fixture
def ships_of_area(fleet):
    """Подбирает корабли заданной общей площади, не трогая нужные тестам."""
    def pick(area, keep=(PT109, BRANDER, HUNLEY, 21)):
        sums = {0: ()}
        for s in fleet.ships:
            if s.id not in keep:
                for total, ids in list(sums.items()):
                    sums.setdefault(total + s.area, (*ids, s.id))
        return sums[area]
    return pick


def test_victory_needs_exact_area(match, cfg, ships_of_area):
    match.sink(1, *ships_of_area(cfg.victory_area - 1))
    match.play()
    assert match.game.result is None
    match.at(2)
    match.players[0].shots = [match.boards[1].placement[PT109][0]]
    match.play()
    won = (cfg.victory_area, 0)
    assert match.game.result == GameOver(0, "area", 3, won, won)
    with pytest.raises(RuleError):
        match.play()


def test_brander_sunk_in_deciding_turn_still_answers(match, cfg, ships_of_area):
    """Гибель брандера даёт порог, но сначала выполняется его ответ."""
    match.sink(1, *ships_of_area(cfg.victory_area - 1))
    match.players[0].shots = [match.boards[1].placement[BRANDER][0]]
    match.players[1].last_words = [center_of(match, 0, FORD)]
    match.play()
    over = match.game.result
    assert (over.winner, over.sunk_area[0]) == (0, cfg.victory_area)
    assert over.hit_count[1] > 0


def test_both_reach_threshold_at_once(match, cfg, ships_of_area):
    """Ответ брандера топит больше: побеждает его владелец, хотя ход чужой."""
    match.sink(1, *ships_of_area(cfg.victory_area - 1))
    match.sink(0, *ships_of_area(cfg.victory_area - 1))
    warrior = match.boards[0].placement[21]
    match.damage(0, warrior[:-1])
    match.players[0].shots = [match.boards[1].placement[BRANDER][0]]
    match.players[1].last_words = [warrior[-1]]  # «Уорриор» добит: ещё 6 клеток
    match.play()
    over = match.game.result
    assert over.reason == "area" and min(over.sunk_area) >= cfg.victory_area
    assert over.sunk_area[1] > over.sunk_area[0] and over.winner == 1


@pytest.mark.parametrize("in_salvo", [True, False])
def test_nothing_happens_after_victory(match, cfg, ships_of_area, in_salvo):
    """Порог достигнут в залпе или обычным выстрелом: дальше ничего не стреляет."""
    match.sink(1, *ships_of_area(cfg.victory_area - 1, keep=(PT109, HUNLEY)))
    target = match.boards[1].placement[PT109][0]
    match.players[0].salvo = [target if in_salvo else 5050] + [5050] * 5
    match.players[0].shots = [target]
    match.players[0].torpedoes = [(HUNLEY, 5050, ROW)]
    match.at(30)
    guns = len(match.game.records[0].alive("caliber")) + 1
    match.play()
    assert len(kinds(match)) == (1 if in_salvo else guns + 2)  # торпеда идёт до обычного выстрела
    assert len(match.players[0].seen(GameOver)) == 1
    assert isinstance(match.players[0].events[-1], GameOver)


def test_full_tie_at_threshold(match, cfg, ships_of_area):
    ships = ships_of_area(cfg.victory_area - 1)
    match.sink(1, *ships)
    match.sink(0, *ships, PT109)
    match.players[0].shots = [match.boards[1].placement[PT109][0]]
    match.play()
    both = (cfg.victory_area, cfg.victory_area)
    assert match.game.result == GameOver(None, "area", 1, both, both)


def test_draw_after_last_turn(match, cfg):
    match.at(cfg.max_plies // 2)
    match.play()
    assert match.game.result is None
    match.play()
    assert match.game.result == GameOver(None, "limit", cfg.max_plies, (0, 0), (0, 0))


@pytest.mark.parametrize("sunk,hits,winner", [
    ((TRIREME,), (), 0), ((), (0, 1), 0), ((PT109,), (0, 1, 2, 3), 0),
])
def test_limit_compares_area_then_hits(match, cfg, sunk, hits, winner):
    match.sink(1, *sunk)
    match.damage(1, [match.boards[1].placement[FORD][i] for i in hits])
    if len(hits) == 4:  # у второго больше попаданий, но меньше потопленной площади
        match.damage(0, match.boards[0].placement[FORD][:20])
    match.at(cfg.max_plies // 2, side=1)
    match.play()
    assert match.game.result.reason == "limit"
    assert match.game.result.winner == winner


def test_victory_on_last_turn_counts_as_area(match, cfg, ships_of_area):
    match.sink(0, *ships_of_area(cfg.victory_area - 1))
    match.at(cfg.max_plies // 2, side=1)
    match.players[1].shots = [match.boards[0].placement[PT109][0]]
    match.players[1].salvo = [5050] * 6
    match.play()
    assert (match.game.result.reason, match.game.result.winner) == ("area", 1)


def test_numbers_come_from_config(fleet, cfg, make_board):
    small = dataclasses.replace(cfg, recon_every=2, salvo_every=3, torpedo_from_turn=1, max_plies=6)
    m = Match(fleet, small, (make_board(), make_board()))
    m.players[0].torpedoes = [(HUNLEY, 5050, ROW)]
    result = m.game.run()
    assert (result.reason, result.plies) == ("limit", 6)
    assert kinds(m)[:2] == ["torpedo", "normal"]
    assert {e.own_turn for e in m.players[0].seen(TurnStarted, 0)} == {1, 2, 3}
