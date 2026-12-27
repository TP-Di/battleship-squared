import numpy as np
from seabattle.botkit import BaseBot, UNKNOWN, WATER, HIT, SUNK, best_cell, box_sum


class Bot(BaseBot):
    """Залпы планируются целиком: центры не перекрываются, плотность
    считается по всем оставшимся кораблям противника (где они ещё могут стоять)."""

    def __init__(self, info, seed):
        super().__init__(info, seed)
        self._sv_turn = -1
        self._sv_centers = []
        self._heat_turn = -1
        self._heat = None

    # ---- карта плотности: сколько живых кораблей могут покрывать клетку ----
    def _density(self):
        unk = (np.asarray(self.sea) == UNKNOWN).astype(float)
        if self._heat is not None and self.turn - self._heat_turn < 4:
            return self._heat * unk
        heat = np.zeros((100, 100), dtype=float)
        for sid in self.enemy_alive:
            for form in self.ships[sid]["forms"]:
                fit = np.asarray(self.fits(form), dtype=float)
                if fit.sum() == 0:
                    continue
                for (dr, dc) in form:
                    dr, dc = int(dr), int(dc)
                    h = min(fit.shape[0], 100 - dr)
                    w = min(fit.shape[1], 100 - dc)
                    if h <= 0 or w <= 0:
                        continue
                    heat[dr:dr + h, dc:dc + w] += fit[:h, :w]
        self._heat = heat
        self._heat_turn = self.turn
        return heat * unk

    def _pick_center(self, score):
        if self._sv_turn != self.turn:
            self._sv_turn = self.turn
            self._sv_centers = []
        s = np.array(score, dtype=float) + 1e-9 * self.rng.random(np.shape(score))
        for (r, c) in self._sv_centers:
            s[max(0, r - 4):r + 5, max(0, c - 4):c + 5] *= 0.2
        cell = best_cell(s)
        self._sv_centers.append((int(cell[0]), int(cell[1])))
        return cell

    def _unused(self, ship_ids):
        heat = self._density()
        cell = self._pick_center(box_sum(heat, 5, 5))
        return (ship_ids[0], (int(cell[0]), int(cell[1])))

    def choose_shot(self):
        if self.wounds():
            return super().choose_shot()
        heat = self._density()
        cell = best_cell(heat + 1e-9 * self.rng.random(heat.shape))
        return (int(cell[0]), int(cell[1]))

    def choose_sector(self):
        heat = self._density()
        sums = np.asarray(self.sector_sum(heat), dtype=float)
        sums = sums * (np.asarray(self.recon) == -1)
        cell = best_cell(sums + 1e-9 * self.rng.random(sums.shape))
        return (int(cell[0]), int(cell[1]))

    def choose_nuke(self):
        heat = self._density()
        sums = np.asarray(self.sector_sum(heat), dtype=float)
        cell = best_cell(sums + 1e-9 * self.rng.random(sums.shape))
        return (int(cell[0]), int(cell[1]))
