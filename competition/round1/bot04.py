import numpy as np
from seabattle.botkit import BaseBot, UNKNOWN, WATER, HIT, SUNK, best_cell, box_sum


def _box(a, k):
    """Сумма в окне k×k с центром в каждой клетке (окно обрезается краем поля)."""
    h = k // 2
    n = a.shape[0]
    cs = np.zeros((n + 1, n + 1))
    cs[1:, 1:] = np.cumsum(np.cumsum(a, axis=0), axis=1)
    idx = np.arange(n)
    r0 = np.maximum(0, idx - h)
    r1 = np.minimum(n, idx + h + 1)
    return (cs[r1[:, None], r1[None, :]] - cs[r0[:, None], r1[None, :]]
            - cs[r1[:, None], r0[None, :]] + cs[r0[:, None], r0[None, :]])


class Bot(BaseBot):
    """Бот 04: вероятностная карта по оставшимся кораблям противника
    (сколько размещений кораблей проходит через клетку), добивание
    раненых по соседним клеткам, ядерные удары по лучшим секторам,
    торпеды по лучшей линии."""

    def __init__(self, info, seed):
        super().__init__(info, seed)
        self._heat_turn = -1
        self._heat_cache = None
        self._heat_alive = ()
        self._salvo_turn = -1
        self._salvo_taken = set()
        self._torpedoes_used = 0
        self._wn_turn = -1
        self._wn_cache = None

    # ---------- карта вероятностей ----------
    def _heat(self):
        sea = self.sea
        unk = (sea == UNKNOWN)
        alive = tuple(sorted(self.enemy_alive))
        fresh = (self._heat_cache is not None and alive == self._heat_alive
                 and self.turn - self._heat_turn < 8)
        if fresh:
            return self._heat_cache * unk
        heat = np.zeros((100, 100), dtype=float)
        per_area = {}
        for sid in sorted(self.enemy_alive):
            s = self.ships[sid]
            area = s['area']
            # для каждой площади берём не больше 3 кораблей: этого хватает для карты
            per_area[area] = per_area.get(area, 0) + 1
            if per_area[area] > 1:
                continue
            for form in s['forms']:
                fit = self.fits(form)
                h, w = fit.shape
                fit = fit.astype(float)
                for dr, dc in form:
                    heat[dr:dr + h, dc:dc + w] += fit
        self._heat_turn = self.turn
        self._heat_alive = alive
        self._heat_cache = heat
        return heat * unk

    def _wound_neighbors(self):
        sea = self.sea
        mask = np.zeros((100, 100), dtype=float)
        for g in self.wounds():
            for x in g:
                r, c = int(x[0]), int(x[1])
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < 100 and 0 <= nc < 100 and sea[nr, nc] == UNKNOWN:
                        mask[nr, nc] = 1.0
        return mask

    # ---------- выстрел ----------
    def choose_shot(self):
        try:
            heat = self._heat()
            wn = self._wound_neighbors()
            if wn.any():
                score = wn * 1000.0 + heat
            else:
                rr, cc = np.indices((100, 100))
                lattice = ((rr + 2 * cc) % 3 == 0).astype(float)
                score = heat * (1.0 + 0.2 * lattice)
                score = score + 1e-3 * lattice * (self.sea == UNKNOWN)
            r, c = best_cell(score)
            return (int(r), int(c))
        except Exception:
            return super().choose_shot()

    # ---------- разведка ----------
    def choose_sector(self):
        try:
            heat = self._heat()
            sums = self.sector_sum(heat)
            recon = self.recon
            bonus = np.where(recon == -1, 1.0, 0.5)
            r, c = best_cell(sums * bonus)
            return (int(r), int(c))
        except Exception:
            return super().choose_sector()

    def _salvo_base(self):
        if self._wn_turn != self.turn:
            self._wn_turn = self.turn
            self._wn_cache = self._heat() + self._wound_neighbors() * 1000.0
        return self._wn_cache

    # ---------- ядерный удар ----------
    def choose_nuke(self):
        try:
            heat = self._heat()
            sums = self.sector_sum(heat)
            # ядерный удар бьёт по всему сектору: берём сектора, где разведка нашла корабль
            weight = np.where(self.recon == 1, 1.0, np.where(self.recon == -1, 0.6, 0.0))
            r, c = best_cell(sums * weight)
            return (int(r), int(c))
        except Exception:
            return super().choose_nuke()

    # ---------- залп ----------
    def choose_salvo(self, ship_ids):
        try:
            if self._salvo_turn != self.turn:
                self._salvo_turn = self.turn
                self._salvo_taken = set()
            heat = self._salvo_base()
            best = None
            for sid in ship_ids:
                skill = self.ships[sid]['skill']
                size = 2 if skill == 'main_caliber' else 1
                box = _box(heat, 5 if size == 2 else 3)
                for (r, c) in self._salvo_taken:
                    box[max(0, r - 2):r + 3, max(0, c - 2):c + 3] = -1.0
                r, c = best_cell(box)
                val = box[r, c]
                if best is None or val > best[0]:
                    best = (val, sid, (int(r), int(c)))
            if best is None:
                return super().choose_salvo(ship_ids)
            self._salvo_taken.add(best[2])
            return (best[1], best[2])
        except Exception:
            return super().choose_salvo(ship_ids)

    # ---------- торпеда ----------
    def choose_torpedo(self, ship_ids):
        try:
            if self.turn < 21 or self._torpedoes_used >= 3 or not ship_ids:
                return None
            heat = self._heat()
            # линии из 21 клетки: центр лежит в середине, поэтому начало в [0..79]
            cs = np.concatenate([np.zeros((100, 1)), np.cumsum(heat, axis=1)], axis=1)
            rows = cs[:, 21:] - cs[:, :-21]      # (100, 80): сумма отрезка [c, c+21)
            cr = np.concatenate([np.zeros((1, 100)), np.cumsum(heat, axis=0)], axis=0)
            cols = (cr[21:, :] - cr[:-21, :]).T  # (100, 80)
            best_r = np.unravel_index(np.argmax(rows), rows.shape)
            best_c = np.unravel_index(np.argmax(cols), cols.shape)
            if rows[best_r] >= cols[best_c]:
                r, c0 = int(best_r[0]), int(best_r[1])
                centre, orient, val = (r, c0 + 10), "row", rows[best_r]
            else:
                c, r0 = int(best_c[0]), int(best_c[1])
                centre, orient, val = (r0 + 10, c), "column", cols[best_c]
            # стреляем, только если линия заметно плотнее среднего
            unk_n = max(1, int(np.sum(self.sea == UNKNOWN)))
            if val < 2.5 * heat.sum() / unk_n * 21:
                return None
            self._torpedoes_used += 1
            return (ship_ids[0], centre, orient)
        except Exception:
            return super().choose_torpedo(ship_ids)
