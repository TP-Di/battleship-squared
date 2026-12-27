import numpy as np
from seabattle.botkit import BaseBot, UNKNOWN, WATER, HIT, SUNK, best_cell, box_sum


class Bot(BaseBot):
    """Бот 05: вероятностная карта, залпы 5x5 и 3x3 как основной источник урона.

    Карта P строится по неизвестным клеткам с шахматным весом и бонусом
    за соседство с ранеными клетками. Свои выстрелы в текущей партии
    запоминаются сами: карта противника может не обновиться между двумя
    вызовами внутри одного хода (несколько залпов подряд), и тогда бот
    стрелял бы в одно и то же место.
    """

    def __init__(self, info, seed):
        super().__init__(info, seed)
        self.fired = np.zeros((100, 100), dtype=bool)

    def _prob(self):
        sea = self.sea
        u = ((sea == UNKNOWN) & ~self.fired).astype(np.float64)
        ii, jj = np.indices(u.shape)
        P = u * np.where((ii + jj) % 2 == 0, 1.0, 0.75)
        hits = (sea == HIT).astype(np.float64)
        if hits.any():
            nb = np.zeros_like(P)
            nb[1:, :] += hits[:-1, :]
            nb[:-1, :] += hits[1:, :]
            nb[:, 1:] += hits[:, :-1]
            nb[:, :-1] += hits[:, 1:]
            P = P + 25.0 * u * nb
        return P

    def _mark(self, r0, r1, c0, c1):
        self.fired[max(0, r0):min(100, r1), max(0, c0):min(100, c1)] = True

    def _size_for(self, sid):
        skill = self.ships[sid].get("skill")
        if skill == "main_caliber":
            return 5
        if skill == "caliber":
            return 3
        return 0

    def _fire_point(self, r, c):
        self._mark(r, r + 1, c, c + 1)
        return int(r), int(c)

    def choose_shot(self):
        P = self._prob()
        Q = P + 1e-6 * self.rng.random(P.shape)
        r, c = np.unravel_index(int(np.argmax(Q)), Q.shape)
        if P[r, c] <= 0:
            cells = np.argwhere(~self.fired)
            r, c = cells[0]
        return self._fire_point(int(r), int(c))

    def place(self):
        pl = self.random_placement()
        mines = self.random_mines(pl)
        return pl, mines
