import numpy as np
from seabattle.botkit import BaseBot, UNKNOWN, WATER, HIT, SUNK, best_cell, box_sum


BOOST = 3.0        # вес сектора «есть», где корабль ещё не найден
REFRESH = 3        # карту плотности пересчитываем не чаще, чем раз в REFRESH ходов


class Bot(BaseBot):
    """Плотностная карта с учётом разведки и нормировки на число положений,
    добивание через перебор положений кораблей, накрывающих всю раненую группу,
    залпы и торпеды по той же карте."""

    def __init__(self, info, seed):
        super().__init__(info, seed)
        self._sv_turn = -1
        self._sv_centers = []
        self._heat_turn = -10**9
        self._heat_key = None
        self._heat = None

    # ---- вспомогательное ----
    def _sea(self):
        return np.asarray(self.sea)

    def _cell_recon(self):
        rec = np.asarray(self.recon)
        return np.repeat(np.repeat(rec, 10, 0), 10, 1)

    def _stealth(self, sid):
        return self.ships[sid].get("skill") == "stealth"

    # ---- карта плотности: сколько живых кораблей могут покрывать клетку ----
    def _density(self):
        key = (tuple(sorted(self.enemy_alive)), np.asarray(self.recon).tobytes())
        if self._heat is not None and self._heat_key == key and self.turn - self._heat_turn < REFRESH:
            return self._heat
        sea = self._sea()
        unk = (sea == UNKNOWN)
        rec = np.asarray(self.recon)
        cellrec = self._cell_recon()
        sec_sunk = np.asarray(self.sector_sum((sea == SUNK).astype(float))) > 0
        wsec = np.where((rec == 1) & (~sec_sunk), BOOST, 1.0)
        cellw = np.repeat(np.repeat(wsec, 10, 0), 10, 1)
        ok_sector = cellrec != 0
        heat = np.zeros((100, 100), dtype=float)
        for sid in self.enemy_alive:
            stealth = self._stealth(sid)
            allowed = unk if stealth else (unk & ok_sector)
            valid = []
            total = 0
            for form in self.ships[sid]["forms"]:
                fit = np.asarray(self.fits(form), dtype=bool)
                h, w = fit.shape
                if h <= 0 or w <= 0:
                    continue
                m = fit.copy()
                for (dr, dc) in form:
                    dr, dc = int(dr), int(dc)
                    m &= allowed[dr:dr + h, dc:dc + w]
                n = int(m.sum())
                if n:
                    valid.append((form, m, n))
                    total += n
            if total == 0:
                continue
            for form, m, n in valid:
                h, w = m.shape
                for (dr, dc) in form:
                    dr, dc = int(dr), int(dc)
                    heat[dr:dr + h, dc:dc + w] += (m / total) * cellw[dr:dr + h, dc:dc + w]
        heat = heat * unk
        self._heat = heat
        self._heat_key = key
        self._heat_turn = self.turn
        return heat

    # ---- добивание ----
    def _finish_map(self):
        """Для каждой раненой группы перебираем живые корабли и их положения,
        которые накрывают все клетки группы и не задевают воду, потопленные
        клетки, чужих раненых и сектора «нет». Возвращает карту долей."""
        sea = self._sea()
        rec = np.asarray(self.recon)
        hit_all = set((int(r), int(c)) for r, c in zip(*np.nonzero(sea == HIT)))
        if not hit_all:
            return None
        forbid_base = set((int(r), int(c)) for r, c in zip(*np.nonzero((sea == WATER) | (sea == SUNK))))
        groups = [set((int(r), int(c)) for (r, c) in g) for g in self.wounds()]
        score = np.zeros((100, 100), dtype=float)
        found_any = False
        for G in groups:
            if not G:
                continue
            gr = [r for r, _ in G]
            gc = [c for _, c in G]
            gh = max(gr) - min(gr) + 1
            gw = max(gc) - min(gc) + 1
            others = hit_all - G
            forbid = set(forbid_base)
            for (r, c) in others:
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        forbid.add((r + dr, c + dc))
            h0 = min(G)
            placements = []
            for sid in self.enemy_alive:
                stealth = self._stealth(sid)
                for form in self.ships[sid]["forms"]:
                    fcells = [(int(a), int(b)) for a, b in form]
                    if len(fcells) < len(G):
                        continue
                    fset = set(fcells)
                    fh = max(a for a, _ in fcells) + 1
                    fw = max(b for _, b in fcells) + 1
                    if fh < gh or fw < gw:
                        continue
                    for (oa, ob) in fcells:
                        ar, ac = h0[0] - oa, h0[1] - ob
                        if ar < 0 or ac < 0 or ar + fh > 100 or ac + fw > 100:
                            continue
                        if any((g[0] - ar, g[1] - ac) not in fset for g in G):
                            continue
                        cells = [(ar + a, ac + b) for a, b in fcells]
                        if any(x in forbid for x in cells):
                            continue
                        if not stealth and any(rec[r // 10, c // 10] == 0 for r, c in cells):
                            continue
                        placements.append(cells)
            if not placements:
                continue
            found_any = True
            part = np.zeros((100, 100), dtype=float)
            for cells in placements:
                for (r, c) in cells:
                    if sea[r, c] == UNKNOWN:
                        part[r, c] += 1.0
            score += part / len(placements)
        if not found_any:
            return None
        return score * (sea == UNKNOWN)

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

    def choose_shot(self):
        if self.wounds():
            fin = self._finish_map()
            if fin is not None and fin.max() > 0:
                cell = best_cell(fin + 1e-9 * self.rng.random(fin.shape))
                return (int(cell[0]), int(cell[1]))
            return super().choose_shot()
        heat = self._density()
        cell = best_cell(heat + 1e-9 * self.rng.random(heat.shape))
        return (int(cell[0]), int(cell[1]))

    def choose_salvo(self, ship_ids):
        heat = self._density()
        best = None
        for sid in ship_ids:
            skill = self.ships[sid].get("skill")
            if skill == "main_caliber":
                k = 5
            elif skill == "caliber":
                k = 3
            else:
                continue
            if best is None or k > best[1]:
                best = (sid, k)
        if best is None:
            sid, k = ship_ids[0], 3
        else:
            sid, k = best
        score = box_sum(heat, k, k)
        cell = self._pick_center(score)
        return (sid, (int(cell[0]), int(cell[1])))

    def choose_torpedo(self, ship_ids):
        heat = self._density()
        best = None
        for axis, name in ((1, "row"), (0, "column")):
            moved = heat if axis == 1 else heat.T
            pad = np.pad(moved, ((0, 0), (10, 10)))
            cs = np.concatenate([np.zeros((100, 1)), np.cumsum(pad, axis=1)], axis=1)
            line = cs[:, 21:21 + 100] - cs[:, 0:100]
            if axis == 0:
                line = line.T
            idx = np.unravel_index(np.argmax(line + 1e-9 * self.rng.random(line.shape)), line.shape)
            val = line[idx]
            if best is None or val > best[0]:
                best = (val, int(idx[0]), int(idx[1]), name)
        _, r, c, name = best
        return (ship_ids[0], (r, c), name)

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
