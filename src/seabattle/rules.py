"""Ход партии, навыки и победа.

Движок сводит двух участников. Участник (`Player`) принимает решения и
узнаёт о противнике только из событий `observe`. Поле противника спрятано за
интерфейсом `Defence`; ссылку на него участник не получает.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from .board import Answer, RuleError, check_repair_count, sector_cells, shot_zone
from .fleet import Config, Fleet

# Умения игрока. В этом же порядке их применяет тот, кому всё равно, с чего начать.
SKILLS = ("recon", "nuke", "salvo", "torpedo")


# --- события: всё, что объявляется вслух -----------------------------------

@dataclass(frozen=True)
class TurnStarted:
    side: int
    own_turn: int
    ply: int
    shot_lost: bool


@dataclass(frozen=True)
class ReconAnswered:
    side: int
    sector: int
    found: bool


@dataclass(frozen=True)
class Shot:
    kind: str
    center: int
    zone: tuple[int, ...]
    axis: str | None = None
    ship_id: int | None = None


@dataclass(frozen=True)
class ShotFired:
    side: int
    shot: Shot


@dataclass(frozen=True)
class ShotAnswered:
    side: int
    shot: Shot
    answer: Answer


@dataclass(frozen=True)
class Repaired:
    side: int
    cells: tuple[int, ...]


@dataclass(frozen=True)
class GameOver:
    winner: int | None
    reason: str  # "area" – достигнут порог, "limit" – исчерпан предел ходов
    plies: int
    sunk_area: tuple[int, int]
    hit_count: tuple[int, int]


Event = TurnStarted | ReconAnswered | ShotFired | ShotAnswered | Repaired | GameOver


# --- интерфейсы ------------------------------------------------------------

class Defence(Protocol):
    """Поле, которое отвечает на разведку и выстрелы."""

    def answer_recon(self, sector: int) -> bool: ...
    def answer_shot(self, zone: Sequence[int]) -> Answer: ...
    def apply_repair(self, cells: Sequence[int]) -> None: ...


class Player(Protocol):
    """Решения участника. Все сведения о противнике приходят в observe."""

    def observe(self, event: Event) -> None: ...
    def choose_skill(self, ready: tuple[str, ...]) -> str | None: ...
    def choose_sector(self) -> int: ...
    def choose_nuke(self) -> int: ...
    def choose_salvo(self, ship_ids: tuple[int, ...]) -> tuple[int, int]: ...
    def choose_shot(self) -> int: ...
    def choose_torpedo(self, ship_ids: tuple[int, ...]) -> tuple[int, int, str] | None: ...
    def choose_last_word(self) -> int: ...
    def choose_repair(self) -> Sequence[int] | None: ...


@dataclass
class PublicRecord:
    """Объявленный ущерб одного флота. Известен обоим игрокам."""

    fleet: Fleet
    hits: set[int] = field(default_factory=set)
    sunk: dict[int, tuple[int, ...]] = field(default_factory=dict)
    repair_used: bool = False
    torpedoes_used: set[int] = field(default_factory=set)

    @property
    def sunk_area(self) -> int:
        return sum(self.fleet.by_id[sid].area for sid in self.sunk)

    @property
    def hit_count(self) -> int:
        return len(self.hits)

    def alive(self, skill: str) -> tuple[int, ...]:
        return tuple(s.id for s in self.fleet.with_skill(skill) if s.id not in self.sunk)

    @property
    def wounded_cells(self) -> set[int]:
        """Попадания в ещё не потопленные корабли."""
        return self.hits.difference(*self.sunk.values()) if self.sunk else set(self.hits)

    def apply(self, answer: Answer) -> None:
        self.hits.update(answer.hits)
        for ship in answer.sunk:
            self.sunk[ship.ship_id] = ship.cells


class Game:
    """Партия двух участников. Сторона 0 ходит первой."""

    def __init__(self, fleet: Fleet, cfg: Config,
                 players: tuple[Player, Player], defences: tuple[Defence, Defence]) -> None:
        self.fleet, self.cfg = fleet, cfg
        self._players, self._defences = players, defences
        self.records = (PublicRecord(fleet), PublicRecord(fleet))
        self.own_turns = [0, 0]
        self.ply = 0
        self._shot_lost = [False, False]
        first = {"recon": cfg.recon_every, "nuke": cfg.nuke_every,
                 "salvo": cfg.salvo_every, "torpedo": cfg.torpedo_from_turn}
        self.ready_at = (dict(first), dict(first))  # с какого своего хода умение готово
        self.result: GameOver | None = None

    def run(self) -> GameOver:
        while self.result is None:
            self.play_turn()
        return self.result

    # --- ход ---------------------------------------------------------------

    def play_turn(self) -> None:
        if self.result is not None:
            raise RuleError("партия окончена")
        side = self.ply % 2
        self.ply += 1
        self.own_turns[side] += 1
        turn = self.own_turns[side]
        shot_lost, self._shot_lost[side] = self._shot_lost[side], False
        self._emit(TurnStarted(side, turn, self.ply, shot_lost))

        while self.result is None and (ready := self.ready_skills(side)):
            skill = self._players[side].choose_skill(ready)
            if skill is None:
                break
            if skill not in ready:
                raise RuleError("это умение сейчас не готово")
            self._use(side, skill)
        if self.result is None and not shot_lost:
            self._shoot(side, "normal", self._players[side].choose_shot())
        if self.result is None and self.ply >= self.cfg.max_plies:
            self._finish("limit")

    def ready_skills(self, side: int) -> tuple[str, ...]:
        """Умения, которые сторона может применить в этом своём ходу."""
        able = {"recon": True, "nuke": True, "salvo": bool(self._guns(side)),
                "torpedo": bool(self._torpedoes(side))}
        return tuple(s for s in SKILLS
                     if able[s] and self.own_turns[side] >= self.ready_at[side][s])

    def _use(self, side: int, skill: str) -> None:
        """Применяет умение. Перезарядка идёт с этого хода."""
        cfg, turn = self.cfg, self.own_turns[side]
        self.ready_at[side][skill] = turn + {
            "recon": cfg.recon_every, "nuke": cfg.nuke_every,
            "salvo": cfg.salvo_every, "torpedo": 1}[skill]
        {"recon": self._recon, "nuke": self._nuke,
         "salvo": self._salvo, "torpedo": self._torpedo}[skill](side)

    def _guns(self, side: int) -> tuple[int, ...]:
        own = self.records[side]
        return own.alive("main_caliber") + own.alive("caliber")

    def _torpedoes(self, side: int) -> tuple[int, ...]:
        own = self.records[side]
        return tuple(sid for sid in own.alive("torpedo") if sid not in own.torpedoes_used)

    def _recon(self, side: int) -> None:
        for _ in range(1 + len(self.records[side].alive("aviation"))):
            sector = self._check_sector(self._players[side].choose_sector())
            found = self._defences[1 - side].answer_recon(sector)
            self._emit(ReconAnswered(side, sector, found))

    def _check_sector(self, sector: int) -> int:
        if not 0 <= sector < self.cfg.sectors_per_side ** 2:
            raise RuleError("такого сектора нет")
        return sector

    def _nuke(self, side: int) -> None:
        sector = self._check_sector(self._players[side].choose_nuke())
        self._shoot(side, "nuke", sector_cells(sector, self.cfg)[0])

    def _salvo(self, side: int) -> None:
        fired: set[int] = set()
        while self.result is None:
            ready = tuple(sid for sid in self._guns(side) if sid not in fired)
            if not ready:
                return
            ship_id, center = self._players[side].choose_salvo(ready)
            if ship_id not in ready:
                raise RuleError("этот корабль не может стрелять в залпе")
            fired.add(ship_id)
            self._shoot(side, self.fleet.by_id[ship_id].skill, center, ship_id=ship_id)

    def _torpedo(self, side: int) -> None:
        ready = self._torpedoes(side)
        choice = self._players[side].choose_torpedo(ready)
        if choice is None:
            return
        ship_id, center, axis = choice
        if ship_id not in ready:
            raise RuleError("у этого корабля нет торпеды")
        self.records[side].torpedoes_used.add(ship_id)
        self._shoot(side, "torpedo", center, axis, ship_id)

    # --- выстрел и его последствия -----------------------------------------

    def _shoot(self, side: int, kind: str, center: int,
               axis: str | None = None, ship_id: int | None = None) -> None:
        self._resolve(side, kind, center, axis, ship_id)
        self._check_victory()

    def _resolve(self, side: int, kind: str, center: int,
                 axis: str | None, ship_id: int | None) -> None:
        enemy = 1 - side
        shot = Shot(kind, center, shot_zone(kind, center, self.cfg, axis), axis, ship_id)
        self._emit(ShotFired(side, shot))
        answer = self._defences[enemy].answer_shot(shot.zone)
        self.records[enemy].apply(answer)
        if answer.mine:
            self._shot_lost[side] = True
        self._emit(ShotAnswered(side, shot, answer))
        self._offer_repair(enemy)
        for ship in answer.sunk:
            if self.fleet.by_id[ship.ship_id].skill == "last_word":
                target = self._players[enemy].choose_last_word()
                self._resolve(enemy, "last_word", target, None, ship.ship_id)

    def _offer_repair(self, side: int) -> None:
        own = self.records[side]
        if own.repair_used or not own.alive("repair") or not own.wounded_cells:
            return
        cells = self._players[side].choose_repair()
        if not cells:
            return
        cells = tuple(sorted(cells))
        check_repair_count(cells, self.cfg)
        if not own.wounded_cells.issuperset(cells):
            raise RuleError("ремонтируют только поражённые клетки непотопленного корабля")
        self._defences[side].apply_repair(cells)
        own.repair_used = True
        own.hits.difference_update(cells)
        self._emit(Repaired(side, cells))

    # --- победа ------------------------------------------------------------

    def _check_victory(self) -> None:
        if any(r.sunk_area >= self.cfg.victory_area for r in self.records):
            self._finish("area")

    def _finish(self, reason: str) -> None:
        # Достижения стороны – ущерб, нанесённый флоту противника.
        sunk = (self.records[1].sunk_area, self.records[0].sunk_area)
        hits = (self.records[1].hit_count, self.records[0].hit_count)
        score = [(sunk[i], hits[i]) for i in (0, 1)]
        winner = None if score[0] == score[1] else int(score[1] > score[0])
        self.result = GameOver(winner, reason, self.ply, sunk, hits)
        self._emit(self.result)

    def _emit(self, event: Event) -> None:
        for player in self._players:
            player.observe(event)
