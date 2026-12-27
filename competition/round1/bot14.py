import numpy as np
from seabattle.botkit import BaseBot, UNKNOWN, WATER, HIT, SUNK, best_cell, box_sum


class Bot(BaseBot):
    """Охота по плотности: для каждой живой формы противника считаем через
    self.fits, в скольких местах она может лежать над каждой клеткой.
    Одинаковые по геометрии формы схлопываются, а клетки рядом с ранеными
    получают большой бонус. Пересчёт кэшируется до смены состояния."""

    def __init__(self, info, seed):
        super().__init__(info, seed)
        self._dens = None
        self._key = None
        self._age = 0
        self._last = None

    def _shape_counts(self):
        counts = {}
        forms_by_key = {}
        for sid in self.enemy_alive:
            for form in self.ships[sid]["forms"]:
                key = tuple(sorted((int(r), int(c)) for r, c in form))
                counts[key] = counts.get(key, 0) + 1
                forms_by_key[key] = form
        return counts, forms_by_key

    def _density(self, sea):
        n = sea.shape[0]
        counts, forms_by_key = self._shape_counts()
        dens = np.zeros((n, n), dtype=np.float64)
        for key, mult in counts.items():
            fit = np.asarray(self.fits(forms_by_key[key]), dtype=np.float64)
            if not fit.any():
                continue
            m, k = fit.shape
            for dr, dc in key:
                dens[dr:dr + m, dc:dc + k] += fit * mult
        return dens

    def _near_hits(self, sea):
        n = sea.shape[0]
        hit = sea == HIT
        near = np.zeros((n, n), dtype=bool)
        if hit.any():
            near[1:, :] |= hit[:-1, :]
            near[:-1, :] |= hit[1:, :]
            near[:, 1:] |= hit[:, :-1]
            near[:, :-1] |= hit[:, 1:]
        return near

    def _fresh(self):
        sea = np.asarray(self.sea)
        key = (
            int(np.count_nonzero(sea == SUNK)),
            len(self.enemy_alive),
        )
        self._age += 1
        if self._dens is None or key != self._key or self._age >= 25:
            self._dens = self._density(sea)
            self._key = key
            self._age = 0
        return sea, self._dens + 1000.0 * self._near_hits(sea)

    def _open_dens(self):
        sea, dens = self._fresh()
        return np.where(sea == UNKNOWN, dens, 0.0)

    def _suppress(self, r, c):
        # выстрел в клетку уменьшает шансы соседних размещений (клетки рядом
        # с промахом реже накрывают тот же корабль)
        d = self._dens
        n = d.shape[0]
        d[max(0, r - 2):min(n, r + 3), max(0, c - 2):min(n, c + 3)] *= 0.6
        d[max(0, r - 1):min(n, r + 2), max(0, c - 1):min(n, c + 1 + 1)] *= 0.3
        d[r, c] = 0.0

    def choose_shot(self):
        try:
            sea, dens = self._fresh()
            if self._last is not None:
                self._suppress(self._last[0], self._last[1])
                dens = self._dens + 1000.0 * self._near_hits(sea)
            score = np.where(sea == UNKNOWN, dens, -1.0)
            if score.max() <= 0:
                return super().choose_shot()
            idx = np.unravel_index(int(np.argmax(score)), score.shape)
            self._last = (int(idx[0]), int(idx[1]))
            return self._last
        except Exception:
            return super().choose_shot()

    def choose_sector(self):
        try:
            sums = np.asarray(self.sector_sum(self._open_dens()))
            idx = np.unravel_index(int(np.argmax(sums)), sums.shape)
            return (int(idx[0]), int(idx[1]))
        except Exception:
            return super().choose_sector()

    def choose_nuke(self):
        try:
            sums = np.asarray(self.sector_sum(self._open_dens()))
            idx = np.unravel_index(int(np.argmax(sums)), sums.shape)
            return (int(idx[0]), int(idx[1]))
        except Exception:
            return super().choose_nuke()

    def choose_salvo(self, ship_ids):
        try:
            if not ship_ids:
                return super().choose_salvo(ship_ids)
            win = np.asarray(box_sum(self._open_dens(), 5, 5))
            idx = np.unravel_index(int(np.argmax(win)), win.shape)
            return (ship_ids[0], (int(idx[0]), int(idx[1])))
        except Exception:
            return super().choose_salvo(ship_ids)
