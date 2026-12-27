import numpy as np
from seabattle.botkit import BaseBot, UNKNOWN, WATER, HIT, SUNK, best_cell, box_sum

N = 100


def _line_sums(mask, length, orient):
    """Sum of mask over every line of `length` cells, indexed by (row, start)
    for 'row' or (start, column) for 'column'."""
    if orient == "row":
        cs = np.cumsum(np.pad(mask, ((0, 0), (1, 0))), axis=1)
        return cs[:, length:] - cs[:, :-length]
    cs = np.cumsum(np.pad(mask, ((1, 0), (0, 0))), axis=0)
    return cs[length:, :] - cs[:-length, :]


def _dilate(m):
    """Клетки m и их соседи по 8 направлениям."""
    a = m.copy()
    a[1:, :] |= m[:-1, :]
    a[:-1, :] |= m[1:, :]
    b = a.copy()
    b[:, 1:] |= a[:, :-1]
    b[:, :-1] |= a[:, 1:]
    return b


def _box(m, k):
    """Сумма в окне k×k с центром в каждой клетке (за краем – нули)."""
    r = k // 2
    p = np.pad(m, r)
    out = np.zeros_like(m, dtype=float)
    for dr in range(k):
        for dc in range(k):
            out += p[dr:dr + N, dc:dc + N]
    return out




class Bot(BaseBot):
    _hc = None
    _stc = None
    _fc = None
    """Тяжёлое оружие: ядерные удары по секторам с максимальной
    неизвестной площадью, залпы калибра по плотным окнам,
    торпеды по линиям из 21 клетки с максимумом неизвестных клеток,
    последнее слово по самому плотному окну 5x5.

    Стрельба: добивание раненых по всем положениям живых кораблей,
    накрывающим группу; поиск – по вероятности положений живых кораблей
    (с учётом правил касания, воды и разведки)."""

    # ---------- карты ----------

    def _unknown(self):
        return (self.sea == UNKNOWN).astype(float)

    def _sector_scores(self):
        u = self._unknown()
        # неизвестные клетки по секторам 10x10
        return u.reshape(10, 10, 10, 10).sum(axis=(1, 3))

    def _ship_types(self):
        """Живые корабли противника, сгруппированные по форме:
        список (формы, stealth, количество). Кэш по набору живых кораблей."""
        ak = tuple(sorted(self.enemy_alive))
        if self._stc is not None and self._stc[0] == ak:
            return self._stc[1]
        types = {}
        for sid in self.enemy_alive:
            info = self.ships[sid]
            skill = str(info["skill"] or "").lower()
            stealth = "stealth" in skill
            forms = []
            seen = set()
            for f in info["forms"]:
                a = np.asarray(f, dtype=int).reshape(-1, 2)
                a = a - a.min(axis=0)
                key = tuple(map(tuple, a.tolist()))
                if key not in seen:
                    seen.add(key)
                    forms.append(a)
            key = (stealth, tuple(sorted(seen)))
            if key in types:
                types[key][2] += 1
            else:
                types[key] = [forms, stealth, 1]
        res = list(types.values())
        self._stc = (ak, res)
        return res

    def _bad_masks(self, group=None):
        sea = np.asarray(self.sea)
        sunk = sea == SUNK
        hit = sea == HIT
        if group is not None:
            g = np.zeros((N, N), dtype=bool)
            for (r, c) in group:
                g[r, c] = True
            other_hit = hit & ~g
        else:
            other_hit = hit
        bad = (sea == WATER) | sunk | _dilate(sunk | other_hit)
        rec = np.asarray(self.recon)
        rec0 = np.kron((rec == 0).astype(np.uint8), np.ones((10, 10), np.uint8)).astype(bool)
        return bad, rec0

    def _hunt_map(self):
        """Вероятность клетки стать частью положения живого корабля,
        нормированная по каждому кораблю. Пересчитывается раз в несколько
        ходов или при новом попадании/потоплении."""
        sea = np.asarray(self.sea)
        key = (int((sea == SUNK).sum()), len(self.enemy_alive))
        cache = self._hc
        if cache is not None and cache[0] == key and self.turn - cache[1] < 3:
            heat = cache[2]
        else:
            heat = self._hunt_heat()
            self._hc = (key, self.turn, heat)
        return np.where(sea == UNKNOWN, heat, 0.0)

    def _hunt_heat(self):
        sea = np.asarray(self.sea)
        unk = sea == UNKNOWN
        bad, rec0 = self._bad_masks()
        heat = np.zeros((N, N), dtype=float)
        for forms, stealth, mult in self._ship_types():
            badm = bad if stealth else (bad | rec0)
            h_total = np.zeros((N, N), dtype=float)
            nv_total = 0
            for f in forms:
                h = int(f[:, 0].max()) + 1
                w = int(f[:, 1].max()) + 1
                hh, ww = N - h + 1, N - w + 1
                valid = np.ones((hh, ww), dtype=bool)
                for r, c in f:
                    valid &= ~badm[r:r + hh, c:c + ww]
                nv = int(valid.sum())
                if nv == 0:
                    continue
                nv_total += nv
                for r, c in f:
                    h_total[r:r + hh, c:c + ww] += valid & unk[r:r + hh, c:c + ww]
            if nv_total:
                heat += mult * h_total / nv_total
        rec = np.asarray(self.recon)
        rec1 = np.kron((rec == 1).astype(float), np.ones((10, 10)))
        return heat * (1.0 + 0.5 * rec1)

    def _finish_map(self, group):
        """Для группы раненых клеток: доля положений живых кораблей,
        накрывающих всю группу, по клеткам."""
        sea = np.asarray(self.sea)
        unk = sea == UNKNOWN
        bad, rec0 = self._bad_masks(group)
        g0 = np.asarray(group[0], dtype=int)
        score = np.zeros((N, N), dtype=float)
        gs = [np.asarray(g, dtype=int) for g in group]
        for forms, stealth, mult in self._ship_types():
            badm = bad if stealth else (bad | rec0)
            placements = []
            for f in forms:
                # смещения, при которых клетка g0 накрыта формой
                t = np.unique(g0[None, :] - f, axis=0)
                if len(t) == 0:
                    continue
                cells = f[None, :, :] + t[:, None, :]          # (K, n, 2)
                inb = (cells >= 0).all(axis=(1, 2)) & (cells < N).all(axis=(1, 2))
                cells = cells[inb]
                if len(cells) == 0:
                    continue
                r_, c_ = cells[..., 0], cells[..., 1]
                ok = ~badm[r_, c_].any(axis=1)
                for g in gs:
                    ok &= (cells == g).all(axis=2).any(axis=1)
                ok &= unk[r_, c_].any(axis=1)
                if ok.any():
                    placements.append(cells[ok])
            if not placements:
                continue
            P = np.concatenate(placements, axis=0)
            m = len(P)
            uk = unk[P[..., 0], P[..., 1]]
            wts = np.full(uk.shape, mult / m)
            np.add.at(score, (P[..., 0][uk], P[..., 1][uk]), wts[uk])
        return score

    def _finish_cached(self, g):
        """Карта добивания группы; кэш сбрасывается при потоплении
        или смене набора живых кораблей."""
        gk = tuple(sorted(tuple(map(int, c)) for c in g))
        sunk = int((np.asarray(self.sea) == SUNK).sum())
        ak = tuple(sorted(self.enemy_alive))
        fc = self._fc
        if fc is None or fc[0] != (sunk, ak):
            fc = ((sunk, ak), {})
            self._fc = fc
        if gk not in fc[1]:
            fc[1][gk] = self._finish_map(g)
        return fc[1][gk]

    def _target_maps(self):
        """(карта добивания или None, карта поиска)."""
        groups = [g for g in self.wounds() if len(g)]
        fin = None
        if groups:
            fin = np.zeros((N, N), dtype=float)
            for g in groups:
                fin += self._finish_cached(g)
            if fin.max() <= 0:
                fin = None
        return fin, self._hunt_map()

    def _pick_cell(self, m):
        sea = np.asarray(self.sea)
        m = np.where(sea == UNKNOWN, m, -1.0)
        if m.max() <= 0:
            unk = np.argwhere(sea == UNKNOWN)
            r, c = unk[int(self.rng.integers(len(unk)))]
            return int(r), int(c)
        r, c = np.unravel_index(int(np.argmax(m)), m.shape)
        return int(r), int(c)

    # ---------- решения ----------

    def choose_shot(self):
        fin, hunt = self._target_maps()
        if fin is not None:
            return self._pick_cell(fin)
        return self._pick_cell(hunt)

    def choose_sector(self):
        scores = self._sector_scores()
        # разведка: сектор, по которому ещё не известно, и где много неизвестного
        rec = np.asarray(self.recon)
        scores = np.where(rec == -1, scores, -1.0)
        if scores.max() < 0:
            scores = self._sector_scores()
        i, j = np.unravel_index(int(np.argmax(scores)), scores.shape)
        return int(i), int(j)

    def choose_nuke(self):
        # ядерный удар стирает сектор целиком: приоритет – сектора с известным
        # кораблём (разведка), с ранеными и с большим числом неизвестных клеток
        scores = self._sector_scores()
        rec = np.asarray(self.recon)
        score = scores + 40.0 * (rec == 1)
        for w in self.wounds():
            for (r, c) in w:
                score[r // 10, c // 10] += 15.0
        score = np.where(scores == 0, -1e9, score)
        i, j = np.unravel_index(int(np.argmax(score)), score.shape)
        return int(i), int(j)

    def choose_salvo(self, ship_ids):
        fin, hunt = self._target_maps()
        base = fin if fin is not None else hunt
        if not ship_ids:
            return None
        sea = np.asarray(self.sea)
        m = np.where(sea == UNKNOWN, base, 0.0)
        best = None
        for sid in ship_ids:
            skill = str(self.ships[sid]["skill"] or "").lower()
            k = 5 if "main" in skill else 3
            box = _box(m, k)
            r, c = np.unravel_index(int(np.argmax(box)), box.shape)
            key = (k == 5, box[r, c] / (k * k))
            if best is None or key > best[0]:
                best = (key, sid, (int(r), int(c)))
        return best[1], best[2]

    def choose_torpedo(self, ship_ids):
        if self.turn < 21 or not ship_ids:
            return None
        fin, hunt = self._target_maps()
        m = hunt if fin is None else hunt + fin
        bestv, best = 0.0, None
        for orient in ("row", "column"):
            sums = _line_sums(m, 21, orient)
            idx = int(np.argmax(sums))
            v = float(sums.flat[idx])
            if v > bestv:
                k, s = np.unravel_index(idx, sums.shape)
                if orient == "row":
                    center = (int(k), int(s) + 10)
                else:
                    center = (int(k) + 10, int(s))
                bestv, best = v, (center, orient)
        if best is None:
            return None
        center, orient = best
        return ship_ids[0], center, orient

    def choose_last_word(self):
        u = self._unknown()
        score = box_sum(u, 5, 5)
        r, c = np.unravel_index(int(np.argmax(score)), score.shape)
        return int(r), int(c)
