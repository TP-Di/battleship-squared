"""Загрузка и проверка данных: числа правил и состав флота."""
from __future__ import annotations

import json
from dataclasses import dataclass, fields
from functools import cached_property, lru_cache
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

SKILLS = (
    "main_caliber", "caliber", "aviation", "armor", "torpedo",
    "mines", "repair", "stealth", "last_word",
)
STATUSES = ("confirmed", "partly", "unconfirmed")


class FleetError(ValueError):
    """Данные флота или конфигурации не соответствуют правилам."""


@dataclass(frozen=True)
class Config:
    """Все числа из правил. Источник – data/config.json."""

    board_size: int
    sector_size: int
    ship_count: int
    fleet_area: int
    mine_count: int
    recon_every: int
    salvo_every: int
    nuke_every: int
    torpedo_from_turn: int
    torpedo_length: int
    caliber_size: int
    main_caliber_size: int
    last_word_size: int
    repair_cells: int
    victory_area: int
    max_plies: int

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if type(value) is not int or value <= 0:
                raise FleetError(f"config: {f.name} должно быть целым числом больше нуля")
        for name in ("torpedo_length", "caliber_size", "main_caliber_size", "last_word_size"):
            if getattr(self, name) % 2 == 0:
                raise FleetError(f"config: {name} должно быть нечётным, иначе нет центральной клетки")
        if self.board_size % self.sector_size:
            raise FleetError("config: поле должно делиться на целое число секторов")

    @property
    def sectors_per_side(self) -> int:
        return self.board_size // self.sector_size


Offsets = tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class Ship:
    """Корабль из таблицы флота."""

    id: int
    name: str
    shape: str
    skill: str | None = None
    year: str = ""
    year_kind: str = ""
    country: str = ""
    fact: str = ""
    source: str = ""
    status: str = "unconfirmed"

    @cached_property
    def rows(self) -> tuple[str, ...]:
        return tuple(self.shape.split("/"))

    @cached_property
    def cells(self) -> Offsets:
        return tuple(
            (r, c) for r, row in enumerate(self.rows) for c, ch in enumerate(row) if ch == "#"
        )

    @property
    def area(self) -> int:
        return len(self.cells)

    @cached_property
    def orientations(self) -> tuple[Offsets, ...]:
        """Все различные положения корпуса: повороты на 90° и отражения."""
        return _orientations(self.cells)


def normalize(cells) -> Offsets:
    """Сдвигает фигуру к началу координат и упорядочивает клетки."""
    cells = list(cells)
    r0 = min(r for r, _ in cells)
    c0 = min(c for _, c in cells)
    return tuple(sorted((r - r0, c - c0) for r, c in cells))


@lru_cache(maxsize=None)
def _orientations(cells: Offsets) -> tuple[Offsets, ...]:
    found: set[Offsets] = set()
    current = cells
    for _ in range(4):
        current = normalize((c, -r) for r, c in current)
        found.add(current)
        found.add(normalize((r, -c) for r, c in current))
    return tuple(sorted(found))


def is_connected(cells) -> bool:
    """Связность по сторонам клеток."""
    rest = set(cells)
    if not rest:
        return False
    stack = [rest.pop()]
    while stack:
        r, c = stack.pop()
        for n in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if n in rest:
                rest.remove(n)
                stack.append(n)
    return not rest


@dataclass(frozen=True)
class Fleet:
    ships: tuple[Ship, ...]

    @cached_property
    def by_id(self) -> dict[int, Ship]:
        return {s.id: s for s in self.ships}

    @property
    def area(self) -> int:
        return sum(s.area for s in self.ships)

    def with_skill(self, skill: str) -> tuple[Ship, ...]:
        return tuple(s for s in self.ships if s.skill == skill)


def validate(fleet: Fleet, cfg: Config) -> None:
    """Проверяет состав флота, иначе FleetError."""
    if len(fleet.ships) != cfg.ship_count:
        raise FleetError(f"кораблей {len(fleet.ships)}, должно быть {cfg.ship_count}")
    if [s.id for s in fleet.ships] != list(range(1, cfg.ship_count + 1)):
        raise FleetError("номера кораблей должны идти подряд с 1")
    if len({s.name for s in fleet.ships}) != len(fleet.ships):
        raise FleetError("названия кораблей повторяются")
    for s in fleet.ships:
        if set(s.shape) - set("#./") or len({len(r) for r in s.rows}) != 1:
            raise FleetError(f"{s.name}: форма записана неверно")
        if not is_connected(s.cells):
            raise FleetError(f"{s.name}: форма не связна")
        if s.skill is not None and s.skill not in SKILLS:
            raise FleetError(f"{s.name}: неизвестный навык {s.skill}")
        if s.status not in STATUSES:
            raise FleetError(f"{s.name}: неизвестная пометка {s.status}")
        if s.status != "unconfirmed" and not s.source.startswith("http"):
            raise FleetError(f"{s.name}: у подтверждённого факта нет источника")
    if fleet.area != cfg.fleet_area:
        raise FleetError(f"площадь флота {fleet.area}, должно быть {cfg.fleet_area}")


def load_config(path: Path | None = None) -> Config:
    raw = json.loads((path or DATA_DIR / "config.json").read_text(encoding="utf-8"))
    return Config(**raw)


def load_fleet(path: Path | None = None, cfg: Config | None = None) -> Fleet:
    raw = json.loads((path or DATA_DIR / "fleet.json").read_text(encoding="utf-8"))
    fleet = Fleet(tuple(Ship(**item) for item in raw["ships"]))
    validate(fleet, cfg or load_config())
    return fleet
