"""Заготовка для ботов соревнования.

Бот наследует `BaseBot` и переопределяет методы `choose_*` и, если хочет,
`place`. Клетка – пара (строка, столбец) от 0 до 99, сектор – пара от 0 до 9.
Базовый класс сам ведёт карту противника и урон своего флота.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

UNKNOWN, WATER, HIT, SUNK = 0, 1, 2, 3
Cell = tuple[int, int]


def box_sum(values: np.ndarray, height: int, width: int) -> np.ndarray:
    """Сумма values в окне height×width вокруг каждой клетки, с обрезкой по краю."""
    rows, cols = values.shape
    table = np.zeros((rows + 1, cols + 1))
    table[1:, 1:] = values.cumsum(0).cumsum(1)
    r, c = np.arange(rows), np.arange(cols)
    top, bottom = np.maximum(r - height // 2, 0), np.minimum(r + height // 2 + 1, rows)
    left, right = np.maximum(c - width // 2, 0), np.minimum(c + width // 2 + 1, cols)
    strip = table[bottom] - table[top]
    return strip[:, right] - strip[:, left]


def best_cell(values: np.ndarray) -> Cell:
    """Клетка с наибольшим значением."""
    r, c = np.unravel_index(int(np.argmax(values)), values.shape)
    return int(r), int(c)


class BaseBot:
    """Простой, но рабочий бот: добивает раненых, остальное обстреливает наугад."""

    def __init__(self, info: dict, seed: int) -> None:
        self.info = info
        self.size: int = info["config"]["board_size"]
        self.k: int = info["config"]["sector_size"]
        self.rng = np.random.default_rng(seed)
        self.ships: dict[int, dict] = {s["id"]: s for s in info["ships"]}
        self.enemy_alive = set(self.ships)     # номера живых кораблей противника
        self.my_alive = set(self.ships)        # номера своих живых кораблей
        n, m = self.size, self.size // self.k
        self.sea = np.zeros((n, n), np.int8)   # карта противника: UNKNOWN, WATER, HIT, SUNK
        self.recon = np.full((m, m), -1)       # разведка: -1 не проверен, 0 нет, 1 есть
        self.suspects: list[list[Cell]] = []   # зоны рикошетов: где-то здесь корабль с бронёй
        self.repaired: set[Cell] = set()       # клетки, которые противник починил: корабль там есть
        self.turn = 0                          # номер своего хода
        self.my_area = self.enemy_area = 0     # потоплено мной и противником, клеток
        self.my_cells: dict[Cell, int] = {}    # свои корабли: клетка → номер
        self.my_hits: set[Cell] = set()        # поражённые клетки своих кораблей

    # --- сведения ----------------------------------------------------------

    def observe(self, event: dict) -> None:
        """Обновляет карту. Для своих нужд переопределяйте on_event."""
        kind, mine = event["type"], event.get("mine")
        if kind == "placed":
            self.my_cells = {tuple(c): int(i) for i, cells in event["ships"].items() for c in cells}
        elif kind == "turn" and mine:
            self.turn = event["turn"]
        elif kind == "recon" and mine:
            self.recon[tuple(event["sector"])] = int(event["found"])
        elif kind == "shot" and mine:
            self._my_shot(event)
        elif kind == "shot":
            self.my_hits.update(map(tuple, event["hits"]))
            for ship in event["sunk"]:
                self.my_alive.discard(ship["id"])
                self.enemy_area += len(ship["cells"])
        elif kind == "repair" and mine:
            self.my_hits.difference_update(map(tuple, event["cells"]))
        elif kind == "repair":
            for cell in map(tuple, event["cells"]):
                self.sea[cell] = UNKNOWN
                self.repaired.add(cell)
        self.on_event(event)

    def _my_shot(self, event: dict) -> None:
        hits = set(map(tuple, event["hits"]))
        for cell in hits:
            self.sea[cell] = HIT
            self.repaired.discard(cell)
        missed = [c for c in map(tuple, event["zone"])
                  if c not in hits and self.sea[c] == UNKNOWN and c not in self.repaired]
        if event["ricochet"]:
            if missed:
                self.suspects.append(missed)
        else:
            for cell in missed:
                self.sea[cell] = WATER
        for ship in event["sunk"]:
            self.enemy_alive.discard(ship["id"])
            self.my_area += len(ship["cells"])
            for r, c in ship["cells"]:
                around = self.sea[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2]
                around[around == UNKNOWN] = WATER  # корабли не касаются друг друга
            for cell in map(tuple, ship["cells"]):
                self.sea[cell] = SUNK
        self.suspects = [z for z in self.suspects
                         if any(self.sea[c] == UNKNOWN for c in z)
                         and not any(self.sea[c] in (HIT, SUNK) for c in z)]

    def on_event(self, event: dict) -> None:
        """Место для собственной обработки событий."""

    # --- помощники ---------------------------------------------------------

    def wounds(self) -> list[list[Cell]]:
        """Группы соседних поражённых клеток.

        Каждая – часть одного корабля, но один корабль, раненный в двух местах
        с промежутком, даёт несколько групп.
        """
        rest = {(int(r), int(c)) for r, c in np.argwhere(self.sea == HIT)} | self.repaired
        groups = []
        while rest:
            stack = [rest.pop()]
            group = []
            while stack:
                r, c = stack.pop()
                group.append((r, c))
                for near in [(r + i, c + j) for i in (-1, 0, 1) for j in (-1, 0, 1)]:
                    if near in rest:
                        rest.remove(near)
                        stack.append(near)
            groups.append(sorted(group))
        return groups

    def fits(self, form: Sequence[Cell], blocked: np.ndarray | None = None) -> np.ndarray:
        """Где может стоять левый верхний угол формы: матрица True/False.

        По умолчанию мешают промахи и потопленные корабли.
        """
        if blocked is None:
            blocked = (self.sea == WATER) | (self.sea == SUNK)
        height = max(r for r, _ in form) + 1
        width = max(c for _, c in form) + 1
        ok = np.ones((self.size - height + 1, self.size - width + 1), bool)
        for r, c in form:
            ok &= ~blocked[r:r + ok.shape[0], c:c + ok.shape[1]]
        return ok

    def sector_sum(self, values: np.ndarray) -> np.ndarray:
        """Сумма значений по секторам, матрица 10×10."""
        m, k = self.size // self.k, self.k
        return values.reshape(m, k, m, k).sum((1, 3))

    def random_placement(self) -> dict[int, list[Cell]]:
        """Случайная расстановка своего флота по правилам."""
        n = self.size
        while True:
            blocked = np.zeros((n + 2, n + 2), bool)
            result: dict[int, list[Cell]] = {}
            for ship in sorted(self.ships.values(), key=lambda s: -s["area"]):
                for _ in range(500):
                    form = ship["forms"][int(self.rng.integers(len(ship["forms"])))]
                    height = max(r for r, _ in form) + 1
                    width = max(c for _, c in form) + 1
                    r0 = int(self.rng.integers(n - height + 1))
                    c0 = int(self.rng.integers(n - width + 1))
                    if not any(blocked[r0 + r + 1, c0 + c + 1] for r, c in form):
                        break
                else:
                    break
                result[ship["id"]] = [(r0 + r, c0 + c) for r, c in form]
                for r, c in result[ship["id"]]:
                    blocked[r:r + 3, c:c + 3] = True
            if len(result) == len(self.ships):
                return result

    def random_mines(self, placement: dict[int, Iterable[Cell]]) -> list[Cell]:
        taken = {tuple(c) for cells in placement.values() for c in cells}
        mines: set[Cell] = set()
        while len(mines) < self.info["config"]["mine_count"]:
            cell = tuple(int(x) for x in self.rng.integers(self.size, size=2))
            if cell not in taken:
                mines.add(cell)
        return sorted(mines)

    # --- решения: переопределяйте ------------------------------------------

    def place(self) -> tuple[dict[int, list[Cell]], list[Cell]]:
        """Расстановка: ({номер корабля: клетки}, мины)."""
        placement = self.random_placement()
        return placement, self.random_mines(placement)

    def _values(self) -> np.ndarray:
        value = (self.sea == UNKNOWN) * (1 + 0.01 * self.rng.random(self.sea.shape))
        for r, c in [cell for group in self.wounds() for cell in group]:
            for cell in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if min(cell) >= 0 and max(cell) < self.size and self.sea[cell] == UNKNOWN:
                    value[cell] += 5
        return value

    def choose_shot(self) -> Cell:
        """Обычный выстрел, одна клетка."""
        return best_cell(self._values())

    def choose_skill(self, ready: list[str]) -> str | None:
        """Какое из готовых умений применить; None – приберечь все и стрелять."""
        return ready[0]

    def choose_sector(self) -> Cell:
        """Разведка: какой сектор проверить."""
        return best_cell((self.recon < 0) + 0.01 * self.rng.random(self.recon.shape))

    def choose_nuke(self) -> Cell:
        """Ядерный удар: какой сектор поразить целиком."""
        return best_cell(self.sector_sum(self._values()) * (self.recon != 0))

    def choose_salvo(self, ship_ids: list[int]) -> tuple[int, Cell]:
        """Залп: (номер стреляющего корабля из списка, центр)."""
        side = 5 if self.ships[ship_ids[0]]["skill"] == "main_caliber" else 3
        return ship_ids[0], best_cell(box_sum(self._values(), side, side))

    def choose_torpedo(self, ship_ids: list[int]) -> tuple[int, Cell, str] | None:
        """Торпеда: (номер корабля, центр, "row" или "column") либо None – приберечь."""
        for group in self.wounds():
            if len(group) >= 3:
                rows, cols = {r for r, _ in group}, {c for _, c in group}
                return ship_ids[0], group[len(group) // 2], "row" if len(cols) > len(rows) else "column"
        return None

    def choose_last_word(self) -> Cell:
        """Ответ потопленного брандера, выстрел 5×5: центр."""
        return best_cell(box_sum(self._values(), 5, 5))

    def choose_repair(self) -> list[Cell] | None:
        """Ремонт раз за партию: до 3 поражённых клеток одного своего корабля либо None."""
        hits: dict[int, list[Cell]] = {}
        for cell in sorted(self.my_hits):
            if self.my_cells.get(cell) in self.my_alive:
                hits.setdefault(self.my_cells[cell], []).append(cell)
        for ship_id, cells in hits.items():
            if len(cells) >= 3 and self.ships[ship_id]["area"] - len(cells) <= 2:
                return cells[:3]
        return None
