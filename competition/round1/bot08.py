import numpy as np
from seabattle.botkit import BaseBot, UNKNOWN, WATER, HIT, SUNK, best_cell, box_sum


class Bot(BaseBot):
    """Разведочный бот: вероятностная карта. Для каждого живого корабля противника
    считаем, сколько мест он может занять, с учётом открытой воды, раненых клеток
    и ответов разведки (сектор «нет» исключён). Места, накрывающие раненые клетки,
    весят сильнее. Выстрелы, залпы, торпеды и ядерные удары идут в самые плотные зоны."""

    def _ok_mask(self):
        ok = (self.sea == UNKNOWN) | (self.sea == HIT)
        rec = np.asarray(self.recon)
        sec = np.kron(rec != 0, np.ones((10, 10), dtype=bool))
        return ok & sec

    def _heat(self):
        ok = self._ok_mask()
        hit = (self.sea == HIT)
        heat = np.zeros((100, 100))
        groups = {}
        for sid in self.enemy_alive:
            forms = self.ships[sid]["forms"]
            key = tuple(tuple(tuple(int(x) for x in cell) for cell in np.asarray(f).reshape(-1, 2).tolist()) for f in forms)
            if key not in groups:
                groups[key] = [sid, 0]
            groups[key][1] += 1
        for key, (sid, cnt) in groups.items():
            for form in self.ships[sid]["forms"]:
                cells = np.asarray(form).reshape(-1, 2)
                mr, mc = int(cells[:, 0].max()), int(cells[:, 1].max())
                H, W = 100 - mr, 100 - mc
                if H <= 0 or W <= 0:
                    continue
                valid = np.ones((H, W), dtype=bool)
                hitcov = np.zeros((H, W), dtype=bool)
                for r, c in cells:
                    valid &= ok[r:r + H, c:c + W]
                    hitcov |= hit[r:r + H, c:c + W]
                if not valid.any():
                    continue
                w = valid * (1.0 + 9.0 * hitcov) * cnt
                for r, c in cells:
                    heat[r:r + H, c:c + W] += w
        return heat

    def __init__(self, info, seed):
        super().__init__(info, seed)
        self._hc = None
        self._hc_turn = -100
        self._hc_nhit = -1

    def _heat_cached(self):
        # карта пересчитывается каждый ход: ответы приходят каждый ход
        nhit = int((self.sea == HIT).sum())
        if self._hc is None or self.turn - self._hc_turn >= 12 or (nhit != self._hc_nhit and self.turn - self._hc_turn >= 6):
            self._hc_nhit = nhit
            self._hc = self._heat()
            self._hc_turn = self.turn
        return self._hc

    def _near_hits(self):
        h = (self.sea == HIT)
        nb = np.zeros((100, 100), dtype=bool)
        nb[1:, :] |= h[:-1, :]
        nb[:-1, :] |= h[1:, :]
        nb[:, 1:] |= h[:, :-1]
        nb[:, :-1] |= h[:, 1:]
        return nb.astype(float)

    def _argmax_noisy(self, score):
        noise = self.rng.random(score.shape) * 1e-6
        idx = np.unravel_index(np.argmax(score + noise), score.shape)
        return (int(idx[0]), int(idx[1]))

    def choose_shot(self):
        heat = self._heat_cached()
        # раненые клетки: добиваем по линии (не нужно, если есть вероятность)
        score = heat + 0.001 + 50.0 * self._near_hits() * heat.max()
        score = np.where(self.sea == UNKNOWN, score, -1e9)
        return self._argmax_noisy(score)

    def choose_sector(self):
        rec = np.asarray(self.recon)
        unk = (self.sea == UNKNOWN).reshape(10, 10, 10, 10).sum(axis=(1, 3)).astype(float)
        score = np.where(rec == -1, unk, -1e9)
        return self._argmax_noisy(score)

    def choose_nuke(self):
        rec = np.asarray(self.recon)
        unk = (self.sea == UNKNOWN).reshape(10, 10, 10, 10).sum(axis=(1, 3)).astype(float)
        heat = self._heat_cached()
        hs = heat.reshape(10, 10, 10, 10).sum(axis=(1, 3))
        score = unk * np.where(rec == 1, 3.0, np.where(rec == -1, 1.0, 0.0)) + hs
        return self._argmax_noisy(score)

    def choose_salvo(self, ship_ids):
        heat = self._heat_cached() + 50.0 * self._near_hits() * self._heat_cached().max()
        dens = np.where(self.sea == UNKNOWN, heat, 0.0)
        best, best_val = None, -1.0
        for sid in ship_ids:
            size = 5 if self.ships[sid].get("skill") == "main_caliber" else 3
            s = box_sum(dens, size, size)
            r, c = self._argmax_noisy(s)
            if s[r, c] > best_val:
                best_val = s[r, c]
                best = (sid, (r, c))
        if best is None:
            best = (ship_ids[0], (50, 50))
        return best

    def choose_torpedo(self, ship_ids):
        if not ship_ids:
            return None
        heat = self._heat_cached()
        dens = np.where(self.sea == UNKNOWN, heat, 0.0)
        cs = np.cumsum(dens, axis=1)
        rowv = cs[:, 20:] - np.concatenate([np.zeros((100, 1)), cs[:, :79]], axis=1)  # shape (100, 80)
        cs2 = np.cumsum(dens, axis=0)
        colv = cs2[20:, :] - np.concatenate([np.zeros((1, 100)), cs2[:79, :]], axis=0)  # shape (80, 100)
        ri = np.unravel_index(np.argmax(rowv), rowv.shape)
        ci = np.unravel_index(np.argmax(colv), colv.shape)
        if rowv[ri] >= colv[ci]:
            best = (int(ri[0]), int(ri[1]) + 10, "row")
        else:
            best = (int(ci[0]) + 10, int(ci[1]), "column")
        if best is None:
            return None
        return (ship_ids[0], (best[0], best[1]), best[2])

    def choose_last_word(self):
        heat = self._heat_cached()
        dens = np.where(self.sea == UNKNOWN, heat, 0.0)
        return self._argmax_noisy(box_sum(dens, 5, 5))

    def choose_repair(self):
        return None
