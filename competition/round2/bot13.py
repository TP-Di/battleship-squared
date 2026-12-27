"""Бот 13: защитная расстановка, мины, ремонт + плотностная атака."""
import numpy as np
from seabattle.botkit import BaseBot, UNKNOWN, WATER, HIT, SUNK, best_cell, box_sum


def _argmax2d(m):
    idx = int(np.argmax(m))
    return (idx // m.shape[1], idx % m.shape[1])


class Bot(BaseBot):
    def __init__(self, info, seed):
        super().__init__(info, seed)
        self._heat = None
        self._heat_turn = -10
        self._heat_key = -1
        self._repaired = False
        self._mine_cells = set()

    # ---------- расстановка и мины ----------
    def place(self):
        placement = self.random_placement()
        mines = self.random_mines(placement)
        return placement, mines

    # ---------- карта плотности ----------
    def _density(self):
        """Сколько размещений оставшихся кораблей противника покрывает каждую клетку."""
        key = len(self.enemy_alive)
        if (self._heat is not None and self.turn - self._heat_turn < 10
                and key == self._heat_key):
            heat = self._heat
            unk = (self.sea == UNKNOWN)
            return heat * unk * self._recon_weight()
        unk = (self.sea == UNKNOWN).astype(np.float32)
        heat = np.zeros((100, 100), np.float32)
        for sid in self.enemy_alive:
            for form in self.ships[sid]['forms']:
                arr = np.asarray(form)
                H = 100 - int(arr[:, 0].max())
                W = 100 - int(arr[:, 1].max())
                valid = np.ones((H, W), np.float32)
                for dr, dc in form:
                    valid *= unk[dr:dr + H, dc:dc + W]
                if valid.any():
                    for dr, dc in form:
                        heat[dr:dr + H, dc:dc + W] += valid
        self._heat = heat
        self._heat_turn = self.turn
        self._heat_key = key
        return heat * unk * self._recon_weight()

    def _recon_weight(self):
        """Разведка: где корабли точно есть – вес выше, где пусто – ноль."""
        w = np.ones((10, 10), np.float32)
        w[self.recon == 1] = 4.0
        w[self.recon == 0] = 0.0
        return np.kron(w, np.ones((10, 10), np.float32))

    def _wound_bonus(self, heat):
        """Клетки рядом с раненым кораблём – почти наверняка часть его."""
        h = heat.copy()
        sea = self.sea
        for grp in self.wounds():
            for r, c in grp:
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < 100 and 0 <= cc < 100 and sea[rr, cc] == UNKNOWN:
                        h[rr, cc] += 1000.0
        return h

    def choose_shot(self):
        heat = self._wound_bonus(self._density())
        if heat.max() <= 0:
            unk = np.argwhere(self.sea == UNKNOWN)
            return tuple(int(x) for x in unk[self.rng.integers(len(unk))])
        return _argmax2d(heat)

    # ---------- разведка и ядерный удар ----------
    def _sector_scores(self):
        heat = self._wound_bonus(self._density())
        return heat.reshape(10, 10, 10, 10).sum(axis=(1, 3))






    def choose_repair(self):
        if self._repaired:
            return None
        counts = {}
        cells = {}
        for cell in self.my_hits:
            sid = self.my_cells.get(cell)
            if sid is None or sid not in self.my_alive:
                continue
            counts[sid] = counts.get(sid, 0) + 1
            cells.setdefault(sid, []).append(cell)
        if not counts:
            return None
        sid = max(counts, key=lambda s: counts[s])
        if counts[sid] < 3:
            return None
        self._repaired = True
        return sorted(cells[sid])[:3]

    def on_event(self, event):
        pass
