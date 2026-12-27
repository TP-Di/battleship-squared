"""Бот: оценка вероятностей по объявленным сведениям и выбор действий.

Бот не получает ссылок на партию и поле противника. Ему передают только его
собственное поле (для ремонта) и события `observe`.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .board import COLUMN, ROW, Board, random_board, sector_of, zone_extent
from .fleet import DATA_DIR, Config, Fleet
from .rules import Event, ReconAnswered, Repaired, ShotAnswered, TurnStarted

# После стольких новых пустых клеток общая карта пересчитывается.
STALE_LIMIT = 20
# Ответы о соседних клетках зависят друг от друга, поэтому каждый весит меньше единицы.
EVIDENCE = 0.5
# Поиск меняется, когда вероятность случайной расстановки ниже этой.
DOUBT = 0.1
STRATEGY_FILE = DATA_DIR / "strategy.json"


@dataclass(frozen=True)
class Strategy:
    """Склонности бота. Нулевые веса означают игру только на число попаданий."""

    guns: float = 0.0            # ценность кораблей с навыком калибра
    carriers: float = 0.0        # ценность авианосцев
    size: float = 0.0            # предпочтение крупных кораблей (со знаком «–» – мелких)
    recon_cells: float = 0.0     # разведка: вес ожидаемого числа клеток в секторе
    torpedo_gain: float = 6.0    # торпеда уходит при таком ожидании попаданий
    torpedo_late: float = 150.0  # или начиная с этого своего хода
    repair_left: float = 2.0     # ремонт, когда у корабля осталось столько клеток
    repair_late: float = 200.0   # или начиная с этого своего хода
    placement: float = 0.0       # расстановка: > 0 – по разным секторам, < 0 – кучно
    edges: float = 0.0           # расстановка: > 0 – ближе к краям поля, < 0 – к центру
    reading: float = 0.0         # доверие к тому, что у противника есть манера расстановки


def load_strategy(path: Path | None = None) -> Strategy:
    """Обученная стратегия из data/strategy.json."""
    return Strategy(**json.loads((path or STRATEGY_FILE).read_text(encoding="utf-8"))["strategy"])


def placement_styles(cfg: Config) -> dict[str, np.ndarray]:
    """Манеры расстановки: во сколько раз чаще корабль стоит в клетке, чем в среднем."""
    n, k = cfg.board_size, cfg.sector_size
    rows, cols = np.divmod(np.arange(n * n), n)
    edge = np.minimum(np.minimum(rows, cols), np.minimum(n - 1 - rows, n - 1 - cols))
    line = np.minimum(np.minimum(rows % k, k - 1 - rows % k),
                      np.minimum(cols % k, k - 1 - cols % k))
    regions = {
        "по краям поля": edge < n // 10, "в центре поля": edge >= n // 4,
        "по границам секторов": line < 2, "внутри секторов": line >= 2,
        "в верхней половине": rows < n // 2, "в нижней половине": rows >= n // 2,
        "в левой половине": cols < n // 2, "в правой половине": cols >= n // 2,
    }
    styles = {"случайно": np.ones(n * n)}
    for name, region in regions.items():
        inside = region.mean()
        share = inside + 0.6 * (1 - inside)  # такая доля кораблей попадает в область
        styles[name] = np.where(region, share / inside, (1 - share) / (1 - inside))
    return styles


def place_fleet(fleet: Fleet, cfg: Config, rng: np.random.Generator, strategy: Strategy,
                candidates: int = 12) -> Board:
    """Лучшая по вкусу стратегии из нескольких случайных расстановок."""
    if not strategy.placement and not strategy.edges:
        return random_board(fleet, cfg, rng)
    boards = [random_board(fleet, cfg, rng) for _ in range(candidates)]
    middle = (cfg.board_size - 1) / 2
    sectors, edges = [], []
    for board in boards:
        cells = np.array([x for ship in board.placement.values() for x in ship])
        rows, cols = np.divmod(cells, cfg.board_size)
        sectors.append(len({sector_of(int(x), cfg) for x in cells}))
        edges.append(np.maximum(abs(rows - middle), abs(cols - middle)).mean())

    def scale(values) -> np.ndarray:
        values = np.array(values, float)
        return (values - values.mean()) / (values.std() + 1e-9)

    score = strategy.placement * scale(sectors) + strategy.edges * scale(edges)
    return boards[int(score.argmax())]


@dataclass(frozen=True)
class _ShipClass:
    """Корабли, неотличимые для поиска: одна форма и одинаковая скрытность."""

    ship_ids: tuple[int, ...]
    armored: bool
    stealth: bool
    orientations: tuple[tuple[tuple[int, int], ...], ...]


def _rectangles(cells: Sequence[tuple[int, int]]) -> list[tuple[int, int, int, int]]:
    """Разбивает фигуру на прямоугольники (строка, столбец, высота, ширина)."""
    rest = set(cells)
    result = []
    while rest:
        r, c = min(rest)
        width = 1
        while (r, c + width) in rest:
            width += 1
        height = 1
        while all((r + height, c + k) in rest for k in range(width)):
            height += 1
        rest -= {(r + i, c + k) for i in range(height) for k in range(width)}
        result.append((r, c, height, width))
    return result


def _ship_classes(fleet: Fleet) -> list[_ShipClass]:
    groups: dict[tuple, list[int]] = {}
    for s in fleet.ships:
        key = (s.orientations, s.skill == "armor", s.skill == "stealth")
        groups.setdefault(key, []).append(s.id)
    return [_ShipClass(tuple(ids), key[1], key[2], key[0]) for key, ids in groups.items()]


class EnemyModel:
    """Представление о флоте противника, построенное только из объявлений."""

    def __init__(self, fleet: Fleet, cfg: Config, strategy: Strategy = Strategy()) -> None:
        self.cfg = cfg
        bonus = {"main_caliber": strategy.guns, "caliber": strategy.guns,
                 "aviation": strategy.carriers}
        self._ship_value = {
            s.id: float(np.exp(strategy.size * np.log(s.area) + bonus.get(s.skill, 0.0)))
            for s in fleet.ships}
        self.n = n = cfg.board_size
        self.classes = _ship_classes(fleet)
        self._armored = np.array([c.armored for c in self.classes])
        self.pad = max(max(max(cell) for cell in s.cells) for s in fleet.ships) + 1
        self.width = w = n + 2 * self.pad
        rows, cols = np.divmod(np.arange(n * n), n)
        self._to_pad = (rows + self.pad) * w + cols + self.pad
        self._from_pad = np.zeros(w * w, np.intp)
        self._from_pad[self._to_pad] = np.arange(n * n)
        # Состояние хранится на поле с каймой; кайма считается пустой водой.
        self.water = np.ones(w * w, bool)          # корабля нет точно
        self.water[self._to_pad] = False
        self.armor_only = np.zeros(w * w, bool)    # возможен лишь корабль с целой бронёй
        self.ricochet = np.zeros(w * w, bool)      # зоны всех выстрелов с рикошетом
        self.stealth_only = np.zeros(w * w, bool)  # сектор с ответом «нет»
        self.known = np.zeros(w * w, bool)         # клетки непотопленных раненых кораблей
        self.hit = np.zeros(w * w, bool)           # из них поражённые
        self.near = np.zeros(w * w, bool)          # соседи известных клеток
        self.sector_yes = np.zeros(cfg.sectors_per_side ** 2, bool)
        self._recon_done = np.zeros(cfg.sectors_per_side ** 2, bool)  # ответы ещё не на карте
        self.sunk: set[int] = set()
        self.suspects: list[tuple[int, ...]] = []  # зоны рикошета без объяснения
        self._ring = np.array([-w - 1, -w, -w + 1, -1, 1, w - 1, w, w + 1])
        self._table_stale = True
        self._local_stale = True
        self._stale = STALE_LIMIT
        styles = placement_styles(cfg)
        self.style_names = tuple(styles)
        self._styles = np.array(list(styles.values()))
        others = len(styles) - 1
        self._reading = strategy.reading > 0
        self._style_log = np.log(np.array(
            [1 - strategy.reading] + [strategy.reading / others] * others) + 1e-300)
        self._chance: np.ndarray | None = None  # вероятность корабля в клетке на карте поиска
        self._presence: np.ndarray | None = None   # вероятность корабля в секторе
        self._build_rectangles()

    # --- приём сведений ----------------------------------------------------

    def _p(self, cells) -> np.ndarray:
        return self._to_pad[np.asarray(cells, dtype=np.intp)]

    def _sector_cells(self, sector: int) -> np.ndarray:
        k, n = self.cfg.sector_size, self.n
        sr, sc = divmod(sector, self.cfg.sectors_per_side)
        r = np.arange(sr * k, sr * k + k)[:, None]
        return self._to_pad[(r * n + np.arange(sc * k, sc * k + k)).ravel()]

    def style_weights(self) -> np.ndarray:
        """Насколько вероятна каждая манера расстановки после всех ответов."""
        weights = np.exp(self._style_log - self._style_log.max())
        return weights / weights.sum()

    def _learn_from_recon(self, sector: int, found: bool) -> None:
        if not self._reading or self._chance is None:
            return
        expected = np.clip(self._sector_even[:, sector], 1e-9, 5.0)
        self._style_log += EVIDENCE * (np.log(1 - np.exp(-expected)) if found else -expected)

    def _learn_from_shot(self, missed: np.ndarray, fresh: np.ndarray) -> None:
        """Промахи и первые попадания в новые корабли меняют мнение о манере."""
        if not self._reading or self._chance is None:
            return
        chance = np.minimum(self._chance[missed], 0.3)
        factors = self._styles[:, self._from_pad[missed]] / self._style_norm[:, None]
        # Клетки одного залпа зависимы: общий вес промахов ограничен.
        weight = EVIDENCE / max(len(missed) ** 0.5, 1)
        self._style_log += weight * np.log(
            np.maximum(1 - chance * factors, 1e-3) / (1 - chance)).sum(1)
        new = fresh[~(self.near[fresh] | self.known[fresh])]
        if len(new):
            self._style_log += EVIDENCE * np.log(
                self._styles[:, self._from_pad[new]].mean(1) / self._style_norm)

    def recon(self, sector: int, found: bool) -> None:
        if not self._recon_done[sector]:
            self._learn_from_recon(sector, found)
        if found:
            self.sector_yes[sector] = not self.known[self._sector_cells(sector)].any()
        else:
            self.sector_yes[sector] = False
            self.stealth_only[self._sector_cells(sector)] = True
        self._recon_done[sector] = True
        self._local_stale = True

    def shot(self, zone, hits, sunk, ricochet: bool) -> None:
        cells = self._p(zone)
        fresh = self._p(hits)
        missed = cells[~self.known[cells] & ~self.water[cells]]
        missed = missed[~np.isin(missed, fresh)]
        if not ricochet:
            self._learn_from_shot(missed, fresh)
        if ricochet:
            self.ricochet[cells] = True
            self.armor_only[missed] = True
            if len(missed):
                self.suspects.append(tuple(missed.tolist()))
        else:
            self.water[missed] = True
        self._stale += len(missed)
        if len(fresh):
            self.known[fresh] = True
            self.hit[fresh] = True
            self.near[(fresh[:, None] + self._ring).ravel()] = True
            for cell in hits:
                self.sector_yes[sector_of(cell, self.cfg)] = False
        for ship in sunk:
            self._sink(ship)
        if self.suspects:
            self._drop_explained_suspects()
        self._local_stale = True

    def _sink(self, ship) -> None:
        self.sunk.add(ship.ship_id)
        cells = self._p(ship.cells)
        self.known[cells] = False
        self.hit[cells] = False
        self.water[cells] = True
        self.water[(cells[:, None] + self._ring).ravel()] = True
        self.near[:] = False
        known = np.flatnonzero(self.known)
        self.near[(known[:, None] + self._ring).ravel()] = True
        gone = set(cells.tolist())
        if any(ship.ship_id in c.ship_ids and c.armored for c in self.classes):
            self.suspects = [s for s in self.suspects if gone.isdisjoint(s)]
        self._table_stale = True
        self._stale = STALE_LIMIT

    def _drop_explained_suspects(self) -> None:
        # Попадание внутри зоны рикошета – это и есть бронированный корабль.
        kept = []
        for group in self.suspects:
            index = np.array(group)
            if not self.known[index].any() and not self.water[index].all():
                kept.append(group)
        self.suspects = kept

    def repaired(self, cells) -> None:
        self.hit[self._p(cells)] = False
        self._local_stale = True

    # --- раненые корабли ---------------------------------------------------

    def _alive(self, cls: _ShipClass) -> int:
        return sum(sid not in self.sunk for sid in cls.ship_ids)

    def _blocked(self, cls: _ShipClass) -> np.ndarray:
        blocked = self.water
        if not cls.armored:
            blocked = blocked | self.armor_only
        if not cls.stealth:
            blocked = blocked | self.stealth_only
        return blocked

    def _build_table(self) -> None:
        """Все положения живых кораблей, накрывающие опорную клетку."""
        size = max((len(c.orientations[0]) for c in self.classes if self._alive(c)), default=1)
        # Ценность клетки корабля каждого класса, наибольшая равна единице.
        worth = np.array([
            np.mean([self._ship_value[i] for i in c.ship_ids if i not in self.sunk] or [0.0])
            for c in self.classes])
        self._worth = worth / max(worth.max(), 1e-12)
        kinds: dict[tuple[bool, bool], list] = {}
        for ci, cls in enumerate(self.classes):
            alive = self._alive(cls)
            if not alive:
                continue
            for form in cls.orientations:
                flat = np.array([r * self.width + c for r, c in form])
                for anchor in flat:
                    row = np.zeros(size, np.intp)
                    row[:len(flat)] = flat - anchor
                    kinds.setdefault((cls.armored, cls.stealth), []).append(
                        (row, len(flat), alive / len(cls.orientations), ci))
        self._table = []
        for (armored, stealth), rows in kinds.items():
            offsets = np.array([r[0] for r in rows])
            lengths = np.array([r[1] for r in rows])
            self._table.append((
                armored, stealth, offsets,
                np.arange(size) < lengths[:, None],
                np.array([r[2] for r in rows]),
                np.array([r[3] for r in rows]),
            ))
        self._table_stale = False

    def components(self) -> list[np.ndarray]:
        """Группы соседних известных клеток: каждая принадлежит одному кораблю."""
        rest = set(np.flatnonzero(self.known).tolist())
        ring = self._ring.tolist()
        result = []
        while rest:
            stack = [rest.pop()]
            group = []
            while stack:
                cell = stack.pop()
                group.append(cell)
                for d in ring:
                    if cell + d in rest:
                        rest.remove(cell + d)
                        stack.append(cell + d)
            result.append(np.array(sorted(group)))
        return result

    def _placements(self, anchors, armored_only: bool = False):
        """Допустимые положения через опорные клетки: (клетки, вес, маска, класс)."""
        if self._table_stale:
            self._build_table()
        for armored, stealth, offsets, mask, weight, cls in self._table:
            if armored_only and not armored:
                continue
            blocked = self.water
            if not armored:
                blocked = blocked | self.armor_only
            if not stealth:
                blocked = blocked | self.stealth_only
            for anchor in anchors:
                index = anchor + offsets
                ok = ~blocked[index].any(1)
                if ok.any():
                    yield index[ok], weight[ok], mask[ok], cls[ok]

    def explainable(self, group: np.ndarray) -> bool:
        """Есть ли живой корабль, который накрывает группу и ещё не весь поражён."""
        member = np.zeros_like(self.known)
        member[group] = True
        return any(
            self._explains(member, len(group), index, mask, cls).any()
            for index, _, mask, cls in self._placements(group[:1])
        )

    def _explains(self, member, size: int, index, mask, cls) -> np.ndarray:
        """Какие положения накрывают группу и не противоречат объявлениям."""
        covers = (member[index] & mask).sum(1) == size
        # Полностью поражённый корабль был бы объявлен потопленным.
        afloat = (self.hit[index] & mask).sum(1) < mask.sum(1)
        # Корабль с бронёй получает попадания только после своего рикошета.
        pierced = ~self._armored[cls] | (self.ricochet[index] & mask).any(1)
        return covers & afloat & pierced

    def _spread(self, parts) -> tuple[np.ndarray, np.ndarray]:
        """Вероятности клеток и классов по взвешенным положениям."""
        density = np.zeros(self.width ** 2)
        by_class = np.zeros(len(self.classes))
        total = 0.0
        for index, weight, mask, cls in parts:
            total += weight.sum()
            by_class += np.bincount(cls, weight, len(self.classes))
            density += np.bincount(
                index.ravel(), (mask * (weight * self._worth[cls])[:, None]).ravel(),
                self.width ** 2)
        if total > 0:
            density /= total
            by_class /= total
        return density, by_class

    def _update_local(self) -> None:
        self._local = np.zeros(self.width ** 2)
        self._found = np.zeros(len(self.classes))
        for group in self.components():
            member = np.zeros_like(self.known)
            member[group] = True
            parts = []
            for index, weight, mask, cls in self._placements(group[:1]):
                ok = self._explains(member, len(group), index, mask, cls)
                if ok.any():
                    parts.append((index[ok], weight[ok], mask[ok], cls[ok]))
            density, by_class = self._spread(parts)
            self._local += density
            self._found += by_class
        for group in self.suspects:
            anchors = [x for x in group if not self.water[x]]
            member = np.zeros_like(self.known)
            member[anchors] = True
            barred = self.known | self.near
            parts = []
            for index, weight, mask, cls in self._placements(anchors, armored_only=True):
                ok = ~barred[index].any(1)
                if ok.any():
                    index, mask = index[ok], mask[ok]
                    # Положение встретится по разу на каждую клетку в зоне.
                    repeats = (member[index] & mask).sum(1)
                    parts.append((index, weight[ok] / repeats, mask, cls[ok]))
            density, by_class = self._spread(parts)
            self._local += density
            self._found += by_class
        self._local_stale = False

    # --- карта поиска ------------------------------------------------------

    def _build_rectangles(self) -> None:
        self._forms = []
        for cls in self.classes:
            forms = []
            for form in cls.orientations:
                height = max(r for r, _ in form) + 1
                width = max(c for _, c in form) + 1
                forms.append((height, width, _rectangles(form)))
            self._forms.append(forms)

    def _inner(self, flat: np.ndarray) -> np.ndarray:
        p = self.pad
        return flat.reshape(self.width, self.width)[p:-p, p:-p]

    def _update_search(self) -> None:
        """Ожидаемое число клеток ещё не найденных кораблей в каждой клетке."""
        if self._table_stale:
            self._build_table()
        n = self.n
        near = self.known | self.near
        integrals: dict = {}
        windows: dict = {}   # занятые клетки в каждом прямоугольнике h×w
        area = touches = plain = 0.0
        deposits: dict = {}  # вес каждого прямоугольника h×w по его углу

        def window(key, h: int, w: int) -> np.ndarray:
            if (key, h, w) not in windows:
                t = integrals[key]
                windows[key, h, w] = t[h:, w:] - t[:-h, w:] - t[h:, :-w] + t[:-h, :-w]
            return windows[key, h, w]

        for ci, cls in enumerate(self.classes):
            expected = self._alive(cls) - self._found[ci]
            if expected <= 1e-9:
                continue
            key = (cls.armored, cls.stealth)
            if key not in integrals:
                table = np.zeros((n + 1, n + 1), np.int16)
                taken = self._inner(self._blocked(cls) | near)
                table[1:, 1:] = taken.cumsum(0, dtype=np.int16).cumsum(1, dtype=np.int16)
                integrals[key] = table
            valid = []
            for height, width, rects in self._forms[ci]:
                rows, cols = n - height + 1, n - width + 1
                taken = sum(window(key, h, w)[r:r + rows, c:c + cols] for r, c, h, w in rects)
                valid.append(taken == 0)
            count = sum(int(np.count_nonzero(v)) for v in valid)
            if not count:
                continue
            worth = self._worth[ci]
            area += expected * len(cls.orientations[0]) * worth
            plain += expected * len(cls.orientations[0])
            height, width, _ = self._forms[ci][0]
            k = self.cfg.sector_size
            touches += expected * (1 + (height - 1) / k) * (1 + (width - 1) / k)
            for ok, (_, _, rects) in zip(valid, self._forms[ci]):
                rows, cols = ok.shape
                spread = ok * np.float32(expected / count * worth)
                for r, c, h, w in rects:
                    place = (cls.stealth, h, w)
                    if place not in deposits:
                        deposits[place] = np.zeros((n - h + 1, n - w + 1), np.float32)
                    deposits[place][r:r + rows, c:c + cols] += spread
        # Среднее число клеток, которое ненайденный корабль занимает в задетом секторе.
        cells_per_touch = area / touches if touches else 1.0
        diff = np.zeros((n + 1, n + 1), np.float32)
        diff_stealth = np.zeros((n + 1, n + 1), np.float32)
        for (stealth, h, w), spread in deposits.items():
            target = diff_stealth if stealth else diff
            target[:-h, :-w] += spread
            target[h:, :-w] -= spread
            target[:-h, w:] -= spread
            target[h:, w:] += spread
        base = np.maximum(diff.cumsum(0, dtype=np.float64).cumsum(1)[:n, :n], 0)
        if self._reading:
            # Карта без учёта манеры: от неё отсчитываются все манеры. Делитель
            # учитывает, где корабли ещё могут стоять: общее их число известно.
            even = base.ravel() * (plain / area if area else 0.0)
            self._style_norm = np.maximum(self._styles @ even / max(even.sum(), 1e-12), 1e-9)
            self._chance = np.zeros(self.width ** 2)
            self._inner(self._chance)[:] = even.reshape(n, n)
            k, m = self.cfg.sector_size, self.cfg.sectors_per_side
            self._sector_even = (
                (self._styles * even).reshape(-1, m, k, m, k).sum((2, 4)).reshape(-1, m * m)
                / self._style_norm[:, None] / (cells_per_touch * (plain / area if area else 1.0)))
            weights = self.style_weights()
            if weights[0] < DOUBT:  # иначе случайные совпадения сбивали бы поиск
                base *= ((weights / self._style_norm) @ self._styles).reshape(n, n)
        k, m = self.cfg.sector_size, self.cfg.sectors_per_side
        touching = base.reshape(m, k, m, k).sum((1, 3)) / cells_per_touch
        self._presence = 1 - np.exp(-touching)
        self._promise = base.reshape(m, k, m, k).sum((1, 3)).ravel()
        # Ответ «есть» повышает вероятность: в секторе точно кто-то стоит.
        boost = np.where(self.sector_yes.reshape(m, m) & (touching > 1e-9),
                         1 / np.maximum(self._presence, 0.02), 1.0)
        base *= np.repeat(np.repeat(boost, k, 0), k, 1)
        base += np.maximum(diff_stealth.cumsum(0, dtype=np.float64).cumsum(1)[:n, :n], 0)
        self._search = np.zeros(self.width ** 2)
        self._inner(self._search)[:] = base
        self._stale = 0
        self._recon_done[:] = False

    # --- оценки для выбора цели --------------------------------------------

    def refresh(self) -> None:
        if self._local_stale:
            self._update_local()
        if self._stale >= STALE_LIMIT or self._recon_done.any():
            self._update_search()

    def probabilities(self) -> np.ndarray:
        """Вероятность нового попадания в каждой клетке, взвешенная ценностью корабля."""
        self.refresh()
        free = ~(self.water | self.known | self.near)
        local = np.minimum(self._local, 1.0)
        value = np.minimum(local + (1 - local) * self._search * free, 1.0)
        value[self.known] = 1.0
        value[self.water | self.hit] = 0.0
        return self._inner(value)

    def targets(self) -> np.ndarray | None:
        """Карта только по раненым и подозреваемым; None, если таких нет."""
        self.refresh()
        value = np.minimum(self._local, 1.0)
        value[self.known] = 1.0
        value[self.water | self.hit] = 0.0
        return self._inner(value) if value.any() else None

    def recon_gain(self) -> np.ndarray:
        """Неопределённость ответа по каждому сектору, в битах."""
        if self._presence is None or not self._recon_done.any():
            # Первый запрос в этой разведке; дальше карта меняется слишком мало.
            self._stale = STALE_LIMIT
            self.refresh()
        k, m = self.cfg.sector_size, self.cfg.sectors_per_side
        p = np.where(self.sector_yes, 1.0, self._presence.ravel())
        plain = self.known & ~self.stealth_only
        p = np.where(self._inner(plain).reshape(m, k, m, k).any((1, 3)).ravel(), 1.0, p)
        p = np.where(self._recon_done, 0.0, p)
        p = np.clip(p, 1e-12, 1 - 1e-12)
        return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def zone_sums(value: np.ndarray, height: int, width: int) -> np.ndarray:
    """Сумма оценок в зоне height×width вокруг каждой клетки (с обрезкой)."""
    n = value.shape[0]
    table = np.zeros((n + 1, n + 1))
    table[1:, 1:] = value.cumsum(0).cumsum(1)
    index = np.arange(n)
    top, bottom = np.maximum(index - height // 2, 0), np.minimum(index + height // 2 + 1, n)
    left, right = np.maximum(index - width // 2, 0), np.minimum(index + width // 2 + 1, n)
    rows = table[bottom] - table[top]
    return rows[:, right] - rows[:, left]


class Bot:
    """Алгоритмический соперник."""

    def __init__(self, fleet: Fleet, cfg: Config, side: int, own_board: Board,
                 rng: np.random.Generator, strategy: Strategy = Strategy()) -> None:
        self.strategy = strategy
        self.fleet, self.cfg, self.side = fleet, cfg, side
        self._own = own_board
        self.model = EnemyModel(fleet, cfg, strategy)
        n = cfg.board_size
        # Малый постоянный шум разрешает ничьи между равными клетками.
        self._noise = rng.random((n, n)) * 1e-6
        self._sector_noise = rng.random(cfg.sectors_per_side ** 2) * 1e-6
        self._turn = 0

    def observe(self, event: Event) -> None:
        if isinstance(event, TurnStarted) and event.side == self.side:
            self._turn = event.own_turn
        elif isinstance(event, ReconAnswered) and event.side == self.side:
            self.model.recon(event.sector, event.found)
        elif isinstance(event, ShotAnswered) and event.side == self.side:
            a = event.answer
            self.model.shot(event.shot.zone, a.hits, a.sunk, a.ricochet)
        elif isinstance(event, Repaired) and event.side != self.side:
            self.model.repaired(event.cells)

    def _best(self, value: np.ndarray, kind: str, axis: str | None = None) -> tuple[int, float]:
        height, width = zone_extent(kind, self.cfg, axis)
        sums = value if height == width == 1 else zone_sums(value, height, width)
        cell = int((sums + self._noise).argmax())
        return cell, float(sums.flat[cell])

    def choose_skill(self, ready: tuple[str, ...]) -> str | None:
        """Готовое применяет сразу: перезарядка идёт с применения, ожидание её теряет."""
        return ready[0]

    def choose_sector(self) -> int:
        gain = self.model.recon_gain()
        if self.strategy.recon_cells:
            gain = gain * np.exp(self.strategy.recon_cells * np.log(self.model._promise + 0.1))
        return int((gain + self._sector_noise).argmax())

    def choose_nuke(self) -> int:
        k, m = self.cfg.sector_size, self.cfg.sectors_per_side
        gain = self.model.probabilities().reshape(m, k, m, k).sum((1, 3)).ravel()
        return int((gain + self._sector_noise).argmax())

    def choose_shot(self) -> int:
        targets = self.model.targets()
        value = targets if targets is not None else self.model.probabilities()
        return self._best(value, "normal")[0]

    def choose_salvo(self, ship_ids: tuple[int, ...]) -> tuple[int, int]:
        kind = self.fleet.by_id[ship_ids[0]].skill
        return ship_ids[0], self._best(self.model.probabilities(), kind)[0]

    def choose_last_word(self) -> int:
        return self._best(self.model.probabilities(), "last_word")[0]

    def choose_torpedo(self, ship_ids: tuple[int, ...]) -> tuple[int, int, str] | None:
        value = self.model.probabilities()
        options = [(*self._best(value, "torpedo", axis), axis) for axis in (ROW, COLUMN)]
        cell, gain, axis = max(options, key=lambda o: o[1])
        if gain < self.strategy.torpedo_gain and self._turn < self.strategy.torpedo_late:
            return None
        return ship_ids[0], cell, axis

    def choose_repair(self) -> tuple[int, ...] | None:
        """Чинит самый крупный корабль, которому остались последние клетки."""
        limit = self.cfg.repair_cells
        best = None
        for sid, hits in self._own.damaged().items():
            if len(hits) < limit:
                continue
            ship = self.fleet.by_id[sid]
            left = ship.area - len(hits)
            urgent = (left <= self.strategy.repair_left or ship.skill == "repair"
                      or self._turn >= self.strategy.repair_late)
            if urgent and (best is None or ship.area > best[0]):
                best = (ship.area, hits[:limit])
        return best[1] if best else None
