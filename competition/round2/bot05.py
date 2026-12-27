import numpy as np
from seabattle.botkit import BaseBot, UNKNOWN, WATER, HIT, SUNK

N = 100
RECON_BOOST = 3.0   # вес сектора «есть», где корабль ещё не найден
RECON_FOUND = 1.5   # вес сектора «есть», где уже есть найденный корабль
TORP_MIN = 3.0      # ожидаемых попаданий линии, ниже которого торпеду не тратим


def _dilate(m):
    """Клетки m и их 8 соседей."""
    out = m.copy()
    out[1:, :] |= m[:-1, :]
    out[:-1, :] |= m[1:, :]
    out[:, 1:] |= m[:, :-1]
    out[:, :-1] |= m[:, 1:]
    out[1:, 1:] |= m[:-1, :-1]
    out[1:, :-1] |= m[:-1, 1:]
    out[:-1, 1:] |= m[1:, :-1]
    out[:-1, :-1] |= m[1:, 1:]
    return out


def _win(m, hr, hc):
    """Сумма m в окне (2hr+1)×(2hc+1) с центром в каждой клетке, с обрезкой у края."""
    cs = np.zeros((N + 1, N + 1))
    cs[1:, 1:] = m.cumsum(0).cumsum(1)
    idx = np.arange(N)
    r0 = np.clip(idx - hr, 0, N)
    r1 = np.clip(idx + hr + 1, 0, N)
    c0 = np.clip(idx - hc, 0, N)
    c1 = np.clip(idx + hc + 1, 0, N)
    return (cs[np.ix_(r1, c1)] - cs[np.ix_(r0, c1)]
            - cs[np.ix_(r1, c0)] + cs[np.ix_(r0, c0)])


def _blocks(m):
    """Сумма по секторам 10×10: [i, j] – сектор (i, j)."""
    return m.reshape(10, 10, 10, 10).sum(axis=(1, 3))


class Bot(BaseBot):
    """Бот 05: вероятностная карта по размещениям живых кораблей.

    Для каждого живого корабля перебираются все его положения, не касающиеся
    раненых и воды; вес типа нормируется на число положений. Для раненых
    групп перебираются положения, накрывающие всю группу. Выстрел, залп,
    сектор, ядерный удар и торпеда выбираются по этой карте. Свои выстрелы
    текущего хода запоминаются отдельно: карта противника может не обновиться
    между двумя вызовами внутри одного хода.
    """

    def __init__(self, info, seed):
        super().__init__(info, seed)
        self.fired = np.zeros((N, N), dtype=bool)
        self._fturn = None
        self._nf = {}
        self._mcache = None

    # ---- служебное -------------------------------------------------------

    def _sync(self):
        # Выстрел по призраку рикошета не объявляется: клетка остаётся
        # неизвестной, поэтому пометки сбрасываются на каждом новом ходе.
        if self._fturn != self.turn:
            self.fired[:] = False
            self._fturn = self.turn

    def _targ(self):
        return (self.sea == UNKNOWN) & ~self.fired

    def _mark(self, r0, r1, c0, c1):
        self.fired[max(0, r0):min(N, r1), max(0, c0):min(N, c1)] = True

    def _size_for(self, sid):
        skill = self.ships[sid].get("skill")
        if skill == "main_caliber":
            return 5
        if skill == "caliber":
            return 3
        return 0

    def _forms(self, sid):
        f = self._nf.get(sid)
        if f is None:
            out = []
            for form in self.ships[sid]["forms"]:
                arr = np.asarray(form, dtype=np.int64).reshape(-1, 2)
                arr = arr - arr.min(axis=0)
                cells = tuple((int(r), int(c)) for r, c in arr)
                out.append((cells, int(arr[:, 0].max()) + 1, int(arr[:, 1].max()) + 1))
            f = tuple(out)
            self._nf[sid] = f
        return f

    def _types(self):
        """Живые корабли, сгруппированные по (навык, формы) с количеством."""
        types = {}
        for sid in self.enemy_alive:
            key = (self.ships[sid].get("skill"), self._forms(sid))
            types[key] = types.get(key, 0) + 1
        return types

    def _masks(self, forms, ok, Gi=None, ng=0, box=None):
        """Положения формы, все клетки которых в ok.

        Если заданы Gi и ng – положения, накрывающие всю группу из ng клеток.
        Если задан box = (r0, r1, c0, c1) – только положения, касающиеся box.
        Возвращает список (клетки, a0, b0, маска якорей) и их общее число.
        """
        out = []
        tot = 0
        for cells, h, w in forms:
            if len(cells) <= ng:
                continue
            if box is None:
                a0, a1, b0, b1 = 0, N - h + 1, 0, N - w + 1
            else:
                r0, r1, c0, c1 = box
                a0 = max(0, r0 - h + 1)
                a1 = min(N - h + 1, r1 + 1)
                b0 = max(0, c0 - w + 1)
                b1 = min(N - w + 1, c1 + 1)
                if a1 <= a0 or b1 <= b0:
                    continue
            M = np.stack([ok[a0 + dr:a1 + dr, b0 + dc:b1 + dc] for dr, dc in cells]).all(axis=0)
            if Gi is not None:
                cov = np.stack([Gi[a0 + dr:a1 + dr, b0 + dc:b1 + dc] for dr, dc in cells]).sum(axis=0)
                M &= cov == ng
            n = int(np.count_nonzero(M))
            if n:
                out.append((cells, a0, b0, M))
                tot += n
        return out, tot

    def _add(self, acc, masks, wt):
        for cells, a0, b0, M in masks:
            Mf = M * np.float32(wt)
            A, B = M.shape
            for dr, dc in cells:
                acc[a0 + dr:a0 + dr + A, b0 + dc:b0 + dc + B] += Mf

    def _env(self):
        key = (self.sea.tobytes(), tuple(sorted(self.enemy_alive)))
        if self._mcache is None or self._mcache[0] != key:
            self._mcache = (key, {})
        return self._mcache[1]

    def _H(self):
        """Карта поиска: вероятность, что клетка занята ещё не найденным кораблём."""
        cache = self._env()
        if 'H' in cache:
            return cache['H']
        sea = self.sea
        unk = sea == UNKNOWN
        hit = sea == HIT
        rec = np.repeat(np.repeat(np.asarray(self.recon), 10, axis=0), 10, axis=1)
        rec_ok = rec != 0
        near = _dilate(hit)
        ok_base = unk & ~near & rec_ok
        ok_st = unk & ~near
        H = np.zeros((N, N), dtype=np.float32)
        for (skill, forms), count in self._types().items():
            ok = ok_st if skill == "stealth" else ok_base
            masks, tot = self._masks(forms, ok)
            if tot:
                self._add(H, masks, count / tot)
        # сектор «есть» без найденных кораблей: в нём корабль точно есть
        found = np.repeat(np.repeat(_blocks(hit | (sea == SUNK)) > 0, 10, axis=0), 10, axis=1)
        boost = np.where(rec == 1, np.where(found, RECON_FOUND, RECON_BOOST), 1.0)
        H = H * boost
        cache['H'] = H
        return H

    def _F(self):
        """Карта добивания: положения, накрывающие всю раненую группу."""
        cache = self._env()
        if 'F' in cache:
            return cache['F']
        sea = self.sea
        unk = sea == UNKNOWN
        hit = sea == HIT
        F = None
        if hit.any():
            rec = np.repeat(np.repeat(np.asarray(self.recon), 10, axis=0), 10, axis=1)
            rec_ok = rec != 0
            types = self._types()
            F = np.zeros((N, N), dtype=np.float32)
            for group in self.wounds():
                pts = np.array([(int(r), int(c)) for r, c in group])
                box = (pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].min(), pts[:, 1].max())
                G = np.zeros((N, N), dtype=bool)
                G[pts[:, 0], pts[:, 1]] = True
                ng = len(pts)
                Gi = G.astype(np.int16)
                others = hit & ~G
                allow = (unk | G) & ~_dilate(others)
                ob = allow & rec_ok
                for (skill, forms), count in types.items():
                    ok = allow if skill == "stealth" else ob
                    masks, tot = self._masks(forms, ok, Gi, ng, box)
                    if tot:
                        self._add(F, masks, count / tot)
        cache['F'] = F
        return F

    def _value(self):
        F = self._F()
        if F is not None and (F * self._targ()).max() > 0:
            return F
        return self._H()

    def _best_cell(self, V):
        T = self._targ()
        if not T.any():
            return 0, 0
        Q = np.where(T, V, -1.0) + 1e-9 * self.rng.random((N, N))
        r, c = np.unravel_index(int(np.argmax(Q)), Q.shape)
        return int(r), int(c)

    # ---- решения ---------------------------------------------------------

    def choose_shot(self):
        self._sync()
        r, c = self._best_cell(self._value())
        self._mark(r, r + 1, c, c + 1)
        return r, c

    def choose_sector(self):
        self._sync()
        H = self._H()
        rec = np.asarray(self.recon)
        B = _blocks(H * (self.sea == UNKNOWN))
        B = np.where(rec == -1, B, -1.0)
        i, j = np.unravel_index(int(np.argmax(B)), B.shape)
        return int(i), int(j)

    def choose_nuke(self):
        self._sync()
        W = self._value() * self._targ()
        i, j = np.unravel_index(int(np.argmax(_blocks(W))), (10, 10))
        self._mark(10 * int(i), 10 * int(i) + 10, 10 * int(j), 10 * int(j) + 10)
        return int(i), int(j)

    def choose_salvo(self, ship_ids):
        self._sync()
        W = self._value() * self._targ()
        sizes = {}
        for sid in ship_ids:
            size = self._size_for(sid)
            if size:
                sizes.setdefault(size, sid)
        if not sizes:
            sizes = {3: ship_ids[0]}
        best = None
        for size, sid in sizes.items():
            h = size // 2
            S = _win(W, h, h)
            r, c = np.unravel_index(int(np.argmax(S)), S.shape)
            if best is None or S[r, c] > best[0]:
                best = (S[r, c], sid, int(r), int(c), h)
        _, sid, r, c, h = best
        self._mark(r - h, r + h + 1, c - h, c + h + 1)
        return int(sid), (r, c)

    def choose_last_word(self):
        self._sync()
        W = self._value() * self._targ()
        S = _win(W, 2, 2)
        r, c = np.unravel_index(int(np.argmax(S)), S.shape)
        self._mark(int(r) - 2, int(r) + 3, int(c) - 2, int(c) + 3)
        return int(r), int(c)

    def choose_torpedo(self, ship_ids):
        self._sync()
        if not ship_ids:
            return None
        W = self._value() * self._targ()
        Hh = _win(W, 0, 10)   # линия вдоль строки, 21 клетка
        Hv = _win(W, 10, 0)   # линия вдоль столбца, 21 клетка
        Hh[:, :10] = -1.0
        Hh[:, 90:] = -1.0
        Hv[:10, :] = -1.0
        Hv[90:, :] = -1.0
        ih = np.unravel_index(int(np.argmax(Hh)), Hh.shape)
        iv = np.unravel_index(int(np.argmax(Hv)), Hv.shape)
        if Hh[ih] >= Hv[iv]:
            r, c = int(ih[0]), int(ih[1])
            val, orient = Hh[ih], "row"
            if val < TORP_MIN:
                return None
            self.fired[r, c - 10:c + 11] = True
        else:
            r, c = int(iv[0]), int(iv[1])
            val, orient = Hv[iv], "column"
            if val < TORP_MIN:
                return None
            self.fired[r - 10:r + 11, c] = True
        return int(ship_ids[0]), (r, c), orient

    def place(self):
        pl = self.random_placement()
        mines = self.random_mines(pl)
        return pl, mines
