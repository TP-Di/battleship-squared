"""Поле: координаты, зоны поражения, расстановка, попадания, потопление.

Клетка хранится как целое число `строка * размер + столбец`.
`Board` – тайное поле владельца. Противнику доступны только ответы
`answer_recon` и `answer_shot`.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from .fleet import Config, Fleet, normalize

ROW, COLUMN = "row", "column"


class RuleError(ValueError):
    """Действие запрещено правилами."""


# --- координаты и зоны -----------------------------------------------------

def format_cell(cell: int, cfg: Config) -> str:
    width = len(str(cfg.board_size - 1))
    r, c = divmod(cell, cfg.board_size)
    return f"{r:0{width}d}-{c:0{width}d}"


def parse_cell(text: str, cfg: Config) -> int:
    width = len(str(cfg.board_size - 1))
    m = re.fullmatch(rf"([0-9]{{{width}}})-([0-9]{{{width}}})", text.strip())
    if not m or int(m[1]) >= cfg.board_size or int(m[2]) >= cfg.board_size:
        raise RuleError(f"«{text.strip()}» – не клетка; нужен вид 47-13")
    return int(m[1]) * cfg.board_size + int(m[2])


def format_sector(sector: int, cfg: Config) -> str:
    r, c = divmod(sector, cfg.sectors_per_side)
    return f"{r}-{c}"


def parse_sector(text: str, cfg: Config) -> int:
    m = re.fullmatch(r"([0-9]+)-([0-9]+)", text.strip())
    n = cfg.sectors_per_side
    if not m or int(m[1]) >= n or int(m[2]) >= n or len(m[1]) > len(str(n - 1)) \
            or len(m[2]) > len(str(n - 1)):
        raise RuleError(f"«{text.strip()}» – не сектор; нужен вид 4-1")
    return int(m[1]) * n + int(m[2])


def sector_of(cell: int, cfg: Config) -> int:
    r, c = divmod(cell, cfg.board_size)
    return r // cfg.sector_size * cfg.sectors_per_side + c // cfg.sector_size


def sector_cells(sector: int, cfg: Config) -> tuple[int, ...]:
    n, k = cfg.board_size, cfg.sector_size
    sr, sc = divmod(sector, cfg.sectors_per_side)
    return tuple(r * n + c for r in range(sr * k, sr * k + k) for c in range(sc * k, sc * k + k))


def neighbours(cell: int, size: int) -> list[int]:
    """До восьми соседних клеток, включая угловые."""
    r, c = divmod(cell, size)
    return [
        rr * size + cc
        for rr in range(max(r - 1, 0), min(r + 2, size))
        for cc in range(max(c - 1, 0), min(c + 2, size))
        if rr != r or cc != c
    ]


def halo(cells: Iterable[int], size: int) -> set[int]:
    """Клетки вокруг корабля: по правилам они пусты."""
    cells = set(cells)
    return {n for cell in cells for n in neighbours(cell, size)} - cells


def zone_extent(kind: str, cfg: Config, axis: str | None = None) -> tuple[int, int]:
    """Высота и ширина зоны поражения."""
    if kind == "torpedo":
        if axis == ROW:
            return 1, cfg.torpedo_length
        if axis == COLUMN:
            return cfg.torpedo_length, 1
        raise RuleError("для торпеды нужно направление: по строке или по столбцу")
    side = {
        "normal": 1,
        "caliber": cfg.caliber_size,
        "main_caliber": cfg.main_caliber_size,
        "last_word": cfg.last_word_size,
    }.get(kind)
    if side is None:
        raise RuleError(f"неизвестный вид выстрела: {kind}")
    return side, side


def shot_zone(kind: str, center: int, cfg: Config, axis: str | None = None) -> tuple[int, ...]:
    """Клетки, накрытые выстрелом. Часть за краем поля сгорает.

    Ядерный удар (`nuke`) накрывает весь сектор, в котором лежит указанная клетка.
    """
    n = cfg.board_size
    if not 0 <= center < n * n:
        raise RuleError("центр выстрела вне поля")
    if kind == "nuke":
        return sector_cells(sector_of(center, cfg), cfg)
    height, width = zone_extent(kind, cfg, axis)
    r, c = divmod(center, n)
    dr, dc = height // 2, width // 2
    return tuple(
        rr * n + cc
        for rr in range(max(r - dr, 0), min(r + dr + 1, n))
        for cc in range(max(c - dc, 0), min(c + dc + 1, n))
    )


# --- объявления ------------------------------------------------------------

@dataclass(frozen=True)
class SunkShip:
    ship_id: int
    cells: tuple[int, ...]


@dataclass(frozen=True)
class Answer:
    """Ответ владельца поля на выстрел – всё, что узнаёт стрелявший."""

    hits: tuple[int, ...] = ()
    sunk: tuple[SunkShip, ...] = ()
    ricochet: bool = False
    mine: bool = False


# --- тайное поле -----------------------------------------------------------

class Board:
    """Поле с расставленным флотом. Доступно только владельцу."""

    def __init__(self, fleet: Fleet, cfg: Config,
                 placement: dict[int, Sequence[int]], mines: Iterable[int]) -> None:
        self.fleet, self.cfg = fleet, cfg
        self.placement = {sid: tuple(sorted(cells)) for sid, cells in placement.items()}
        self.mines = frozenset(mines)
        self._grid = self._check()
        self.hits: set[int] = set()
        self.sunk: set[int] = set()
        self._live_mines = set(self.mines)
        self._armor = {s.id for s in fleet.with_skill("armor")}
        self._stealth = {s.id for s in fleet.with_skill("stealth")}
        self._minelayers = {s.id for s in fleet.with_skill("mines")}
        self._left = {sid: len(cells) for sid, cells in self.placement.items()}

    def _check(self) -> dict[int, int]:
        n = self.cfg.board_size
        if set(self.placement) != set(self.fleet.by_id):
            raise RuleError("расставлены не все корабли")
        grid: dict[int, int] = {}
        for sid, cells in self.placement.items():
            ship = self.fleet.by_id[sid]
            if any(not 0 <= x < n * n for x in cells):
                raise RuleError(f"{ship.name}: корабль выходит за поле")
            if normalize(divmod(x, n) for x in cells) not in ship.orientations:
                raise RuleError(f"{ship.name}: форма не соответствует таблице флота")
            for x in cells:
                if x in grid:
                    raise RuleError(f"{ship.name}: корабли пересекаются")
                grid[x] = sid
        for sid, cells in self.placement.items():
            if any(x in grid for x in halo(cells, n)):
                raise RuleError(f"{self.fleet.by_id[sid].name}: корабли касаются друг друга")
        if len(self.mines) != self.cfg.mine_count:
            raise RuleError(f"мин должно быть {self.cfg.mine_count}")
        if any(not 0 <= x < n * n or x in grid for x in self.mines):
            raise RuleError("мины ставят только на пустую воду")
        return grid

    def is_alive(self, ship_id: int) -> bool:
        return ship_id not in self.sunk

    def answer_recon(self, sector: int) -> bool:
        """Есть ли в секторе непотопленный корабль, кроме скрытного."""
        ships = {self._grid.get(cell) for cell in sector_cells(sector, self.cfg)}
        return bool(ships - {None} - self.sunk - self._stealth)

    def answer_shot(self, zone: Sequence[int]) -> Answer:
        """Разрешает один выстрел и возвращает объявление."""
        mines_active = any(sid not in self.sunk for sid in self._minelayers)
        covered: dict[int, list[int]] = {}
        for cell in zone:
            sid = self._grid.get(cell)
            if sid is not None:
                covered.setdefault(sid, []).append(cell)
        ricochet = False
        new_hits: list[int] = []
        sunk: list[SunkShip] = []
        for sid, cells in covered.items():
            if sid in self._armor:
                self._armor.remove(sid)
                ricochet = True
                continue
            fresh = [x for x in cells if x not in self.hits]
            if not fresh:
                continue
            new_hits += fresh
            self.hits.update(fresh)
            self._left[sid] -= len(fresh)
            if self._left[sid] == 0:
                self.sunk.add(sid)
                sunk.append(SunkShip(sid, self.placement[sid]))
        mine = False
        if mines_active:
            blown = self._live_mines.intersection(zone)
            mine = bool(blown)
            self._live_mines -= blown
        return Answer(tuple(sorted(new_hits)), tuple(sunk), ricochet, mine)

    def damaged(self) -> dict[int, tuple[int, ...]]:
        """Непотопленные корабли с попаданиями: номер → поражённые клетки."""
        result: dict[int, list[int]] = {}
        for cell in sorted(self.hits):
            sid = self._grid[cell]
            if sid not in self.sunk:
                result.setdefault(sid, []).append(cell)
        return {sid: tuple(cells) for sid, cells in result.items()}

    def apply_repair(self, cells: Sequence[int]) -> None:
        """Снимает попадания с одного непотопленного корабля."""
        check_repair_count(cells, self.cfg)
        for hit in self.damaged().values():
            if set(cells) <= set(hit):
                self.hits.difference_update(cells)
                self._left[self._grid[cells[0]]] += len(cells)
                return
        raise RuleError("ремонтируют поражённые клетки одного непотопленного корабля")


def check_repair_count(cells: Sequence[int], cfg: Config) -> None:
    if not 1 <= len(cells) <= cfg.repair_cells or len(set(cells)) != len(cells):
        raise RuleError(f"ремонт снимает от 1 до {cfg.repair_cells} попаданий")


def random_board(fleet: Fleet, cfg: Config, rng: np.random.Generator) -> Board:
    """Случайная расстановка по правилам: крупные корабли ставятся первыми."""
    n = cfg.board_size
    while True:
        blocked = bytearray(n * n)
        placement: dict[int, tuple[int, ...]] = {}
        for ship in sorted(fleet.ships, key=lambda s: -s.area):
            for _ in range(2000):
                form = ship.orientations[int(rng.integers(len(ship.orientations)))]
                height = max(r for r, _ in form) + 1
                width = max(c for _, c in form) + 1
                r0 = int(rng.integers(n - height + 1))
                c0 = int(rng.integers(n - width + 1))
                cells = tuple((r0 + r) * n + c0 + c for r, c in form)
                if not any(blocked[x] for x in cells):
                    break
            else:
                break  # не хватило места: расставить заново
            placement[ship.id] = cells
            for x in cells:
                blocked[x] = 1
                for y in neighbours(x, n):
                    blocked[y] = 1
        if len(placement) < len(fleet.ships):
            continue
        ships = {x for cells in placement.values() for x in cells}
        mines: set[int] = set()
        while len(mines) < cfg.mine_count:
            x = int(rng.integers(n * n))
            if x not in ships:
                mines.add(x)
        return Board(fleet, cfg, placement, mines)
