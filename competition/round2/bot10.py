import numpy as np
from seabattle.botkit import BaseBot, UNKNOWN, WATER, HIT, SUNK, best_cell, box_sum  # noqa: F401

N = 100
TORP_MIN = 1.0


def _area(ship):
    try:
        return ship['area']
    except (TypeError, KeyError):
        return ship.area


def _forms(ship):
    try:
        return ship['forms']
    except (TypeError, KeyError):
        return ship.forms


def _skill(ship):
    try:
        return ship['skill']
    except (TypeError, KeyError):
        return ship.skill


def _is_stealth(ship):
    return 'stealth' in str(_skill(ship)).lower()


def _cells(form):
    return [(int(a), int(b)) for a, b in form]


def _uniq_forms(ship):
    seen = set()
    out = []
    for f in _forms(ship):
        cells = _cells(f)
        key = frozenset(cells)
        if key not in seen:
            seen.add(key)
            out.append(cells)
    return out


def _dilate(mask):
    """Клетки, соседние (в том числе по диагонали) с отмеченными, плюс сами отмеченные."""
    out = mask.copy()
    out[1:, :] |= mask[:-1, :]
    out[:-1, :] |= mask[1:, :]
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    out[1:, 1:] |= mask[:-1, :-1]
    out[1:, :-1] |= mask[:-1, 1:]
    out[:-1, 1:] |= mask[1:, :-1]
    out[:-1, :-1] |= mask[1:, 1:]
    return out


def _hit_groups(hit):
    """Связные (с диагоналями) группы раненых клеток: каждая – часть одного корабля."""
    seen = np.zeros(hit.shape, dtype=bool)
    groups = []
    for r, c in np.argwhere(hit):
        if seen[r, c]:
            continue
        seen[r, c] = True
        stack = [(int(r), int(c))]
        comp = []
        while stack:
            x, y = stack.pop()
            comp.append((x, y))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < N and 0 <= ny < N and hit[nx, ny] and not seen[nx, ny]:
                        seen[nx, ny] = True
                        stack.append((nx, ny))
        groups.append(comp)
    return groups


def _up(mask10):
    return np.repeat(np.repeat(mask10, 10, axis=0), 10, axis=1)


class _Tracker:
    """Размещения живых кораблей одного вида (обычные или stealth).

    Для каждого размещения храним число заблокированных клеток. Когда клетки
    становятся заблокированными (промах, попадание, соседство с раненым),
    обновляем только затронутые размещения: вклад размещения в карту
    вероятностей снимается, как только оно перестаёт быть допустимым.
    """

    def __init__(self, ids, ships, blocked):
        NN = N * N
        self.ids = ids
        S = len(ids)
        forms = []
        for si, sid in enumerate(ids):
            for cells in _uniq_forms(ships[sid]):
                forms.append((si, cells))
        nf = len(forms)
        L = max([len(c) for _, c in forms] + [1])
        self.fship = np.array([si for si, _ in forms], dtype=np.int64)
        self.H = np.array([N - max(dr for dr, _ in c) for _, c in forms], dtype=np.int64)
        self.W = np.array([N - max(dc for _, dc in c) for _, c in forms], dtype=np.int64)
        self.OFFR = np.zeros((nf, L), dtype=np.int64)
        self.OFFC = np.zeros((nf, L), dtype=np.int64)
        self.OFFM = np.zeros((nf, L), dtype=bool)
        for f, (_, c) in enumerate(forms):
            for j, (dr, dc) in enumerate(c):
                self.OFFR[f, j] = dr
                self.OFFC[f, j] = dc
                self.OFFM[f, j] = True
        sizes = self.H * self.W
        self.base = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
        total = int(sizes.sum())
        self.anc_form = np.repeat(np.arange(nf), sizes)
        loc = np.arange(total) - self.base[self.anc_form]
        self.anc_r = loc // self.W[self.anc_form]
        self.anc_c = loc % self.W[self.anc_form]
        self.anc_ship = self.fship[self.anc_form]
        blk = np.asarray(blocked, dtype=np.int32)
        self.B = np.zeros(total, dtype=np.int32)
        for f, (_, c) in enumerate(forms):
            H, W = int(self.H[f]), int(self.W[f])
            acc = np.zeros((H, W), dtype=np.int32)
            for dr, dc in c:
                acc += blk[dr:dr + H, dc:dc + W]
            self.B[self.base[f]:self.base[f] + H * W] = acc.ravel()
        self.acc = np.zeros(S * NN)
        self.Z = np.zeros(S)
        valid = np.nonzero(self.B == 0)[0]
        self.Z = np.bincount(self.anc_ship[valid], minlength=S).astype(float)
        self._scatter(valid, 1.0)
        self.prev = np.asarray(blocked, dtype=bool).copy()
        K = int(max(self.OFFR.max(), self.OFFC.max())) + 1
        self.K = K
        self.MEM = np.zeros((nf, K + 1, K + 1), dtype=bool)
        fi, ji = np.nonzero(self.OFFM)
        self.MEM[fi, self.OFFR[fi, ji], self.OFFC[fi, ji]] = True

    def _scatter(self, flat, sign):
        NN = N * N
        fo = self.anc_form[flat]
        sh = self.anc_ship[flat]
        rr = self.anc_r[flat]
        cc = self.anc_c[flat]
        for j in range(self.OFFM.shape[1]):
            m = self.OFFM[fo, j]
            if not m.any():
                continue
            cell = sh[m] * NN + (rr[m] + self.OFFR[fo[m], j]) * N + (cc[m] + self.OFFC[fo[m], j])
            np.add.at(self.acc, cell, sign)

    def block(self, blocked):
        """Обновить размещения под новую маску заблокированных клеток."""
        X = np.argwhere(np.asarray(blocked, dtype=bool) & ~self.prev)
        self.prev = np.asarray(blocked, dtype=bool).copy()
        if len(X) == 0:
            return
        XR = X[:, 0][None, None, :]
        XC = X[:, 1][None, None, :]
        ar = XR - self.OFFR[:, :, None]
        ac = XC - self.OFFC[:, :, None]
        inb = ((ar >= 0) & (ar < self.H[:, None, None]) & (ac >= 0) & (ac < self.W[:, None, None])
               & self.OFFM[:, :, None])
        fid = np.broadcast_to(np.arange(len(self.H))[:, None, None], ar.shape)[inb]
        ar = ar[inb]
        ac = ac[inb]
        flat = self.base[fid] + ar * self.W[fid] + ac
        before = self.B[flat].copy()
        np.add.at(self.B, flat, 1)
        flipped = np.unique(flat[before == 0])
        if flipped.size == 0:
            return
        self._scatter(flipped, -1.0)
        np.subtract.at(self.Z, self.anc_ship[flipped], 1.0)

    def prob(self, active):
        NN = N * N
        S = len(self.Z)
        ok = active & (self.Z > 0)
        if not ok.any():
            return np.zeros((N, N))
        w = np.where(ok, 1.0 / np.where(self.Z > 0, self.Z, 1.0), 0.0)
        return (w @ self.acc.reshape(S, NN)).reshape(N, N)

    def hunt(self, Garr, gmask, ok, wcell, active):
        """Вклад этого вида в добивание группы Garr: размещения, накрывающие всю группу."""
        S = len(self.Z)
        g0 = Garr[0]
        fI, jI = np.nonzero(self.OFFM)
        ar = g0[0] - self.OFFR[fI, jI]
        ac = g0[1] - self.OFFC[fI, jI]
        dr = Garr[None, :, 0] - ar[:, None]
        dc = Garr[None, :, 1] - ac[:, None]
        inr = (dr >= 0) & (dr <= self.K) & (dc >= 0) & (dc <= self.K)
        mem = self.MEM[fI[:, None], np.clip(dr, 0, self.K), np.clip(dc, 0, self.K)] & inr
        sel = np.nonzero(mem.all(axis=1))[0]
        out = np.zeros((N, N))
        if len(sel) == 0:
            return out
        f = fI[sel]
        ar = ar[sel]
        ac = ac[sel]
        sh = self.fship[f]
        keep = active[sh]
        f, ar, ac, sh = f[keep], ar[keep], ac[keep], sh[keep]
        if len(f) == 0:
            return out
        msk = self.OFFM[f]
        cr = ar[:, None] + self.OFFR[f]
        cc = ac[:, None] + self.OFFC[f]
        inb = (cr >= 0) & (cr < N) & (cc >= 0) & (cc < N) & msk
        crc = np.clip(cr, 0, N - 1)
        ccc = np.clip(cc, 0, N - 1)
        free = ok[crc, ccc] | gmask[crc, ccc]
        good = (~msk | (inb & free)).all(axis=1)
        unk = inb & ~gmask[crc, ccc]
        good &= unk.any(axis=1)
        if not good.any():
            return out
        unk = unk[good]
        crc = crc[good]
        ccc = ccc[good]
        sh = sh[good]
        n_ship = np.bincount(sh, minlength=S).astype(float)
        wp = 1.0 / n_ship[sh]
        flat = (crc * N + ccc)[unk]
        wts = (wcell[crc, ccc] * wp[:, None])[unk]
        return np.bincount(flat, weights=wts, minlength=N * N).reshape(N, N)


class Bot(BaseBot):
    """Бот «Темп»: вероятностная карта по живым кораблям противника.

    Каждый ход пересчитываем, где могут стоять живые корабли: размещение
    должно лежать на неизвестных клетках, не касаться раненых кораблей
    чужой группы, не заходить в сектора «нет» (кроме stealth). Вес каждого
    корабля нормируем на число его размещений. Раненые группы добиваем по
    размещениям, которые накрывают всю группу целиком.
    """

    def __init__(self, info, seed):
        super().__init__(info, seed)
        self._torps = 0
        self._cache_key = None
        self._cache = None
        self._trk = None

    # ---- состояние поля -------------------------------------------------
    def _state(self):
        sea = np.asarray(self.sea)
        hit = sea == HIT
        unk = sea == UNKNOWN
        found = hit | (sea == SUNK)
        rec = np.asarray(self.recon)
        no_sec = _up(rec == 0)
        yes_new = _up((rec == 1) & ~found.reshape(10, 10, 10, 10).any(axis=(1, 3)))
        dil_hit = _dilate(hit)
        allow_ns = unk & ~no_sec & ~dil_hit
        allow_st = unk & ~dil_hit
        wcell = np.where(yes_new, 2.0, 1.0)
        return hit, unk, no_sec, allow_ns, allow_st, wcell

    # ---- вероятностная карта ------------------------------------------
    def _prob_map(self, st):
        hit, unk, no_sec, allow_ns, allow_st, wcell = st
        if self._trk is None:
            ids = sorted(self.ships.keys()) if hasattr(self.ships, 'keys') else sorted(self.enemy_alive)
            ns_ids = [s for s in ids if not _is_stealth(self.ships[s])]
            st_ids = [s for s in ids if _is_stealth(self.ships[s])]
            self._trk = (_Tracker(ns_ids, self.ships, ~allow_ns),
                         _Tracker(st_ids, self.ships, ~allow_st))
        else:
            self._trk[0].block(~allow_ns)
            self._trk[1].block(~allow_st)
        alive = set(self.enemy_alive)
        prob = np.zeros((N, N))
        for trk in self._trk:
            active = np.array([sid in alive for sid in trk.ids], dtype=bool)
            prob += trk.prob(active)
        return np.clip(prob * wcell, 0.0, 1.0)

    # ---- добивание ------------------------------------------------------
    def _hunt_map(self, st, groups):
        hit, unk, no_sec, allow_ns, allow_st, wcell = st
        alive = set(self.enemy_alive)
        total = np.zeros((N, N))
        for G in groups:
            Garr = np.asarray(G, dtype=np.int64)
            gmask = np.zeros((N, N), dtype=bool)
            gmask[Garr[:, 0], Garr[:, 1]] = True
            dil_other = _dilate(hit & ~gmask)
            counts = np.zeros((N, N))
            for trk, okm in ((self._trk[0], unk & ~no_sec & ~dil_other),
                             (self._trk[1], unk & ~dil_other)):
                active = np.array([sid in alive for sid in trk.ids], dtype=bool)
                counts += trk.hunt(Garr, gmask, okm, wcell, active)
            m = counts.max()
            if m > 0:
                total += counts / m
        return total

    def _score(self):
        st = self._state()
        hit, unk = st[0], st[1]
        key = (hash(np.asarray(self.sea).tobytes()), hash(np.asarray(self.recon).tobytes()),
               tuple(sorted(self.enemy_alive)))
        if self._cache is None or key != self._cache_key:
            prob = self._prob_map(st)
            groups = _hit_groups(hit)
            hunt = self._hunt_map(st, groups) if groups else np.zeros((N, N))
            self._cache = (prob, hunt)
            self._cache_key = key
        prob, hunt = self._cache
        return (prob + 3.0 * hunt) * unk

    def _fallback_cell(self):
        sea = np.asarray(self.sea)
        cells = np.argwhere(sea == UNKNOWN)
        r, c = cells[self.rng.integers(len(cells))]
        return (int(r), int(c))

    # ---- решения --------------------------------------------------------
    def choose_shot(self):
        try:
            score = self._score()
            if score.max() <= 0:
                return self._fallback_cell()
            r, c = np.unravel_index(int(np.argmax(score)), score.shape)
            return (int(r), int(c))
        except Exception:
            return self._fallback_cell()

    def choose_sector(self):
        try:
            prob = self._prob_map(self._state())
            sec = prob.reshape(10, 10, 10, 10).sum(axis=(1, 3))
            recon = np.asarray(self.recon)
            weight = np.where(recon == -1, 1.0, np.where(recon == 1, 0.6, 0.25))
            score = sec * weight
            r, c = np.unravel_index(int(np.argmax(score)), score.shape)
            return (int(r), int(c))
        except Exception:
            return (int(self.rng.integers(10)), int(self.rng.integers(10)))

    def choose_nuke(self):
        try:
            sec = self._score().reshape(10, 10, 10, 10).sum(axis=(1, 3))
            r, c = np.unravel_index(int(np.argmax(sec)), sec.shape)
            return (int(r), int(c))
        except Exception:
            return (int(self.rng.integers(10)), int(self.rng.integers(10)))

    def choose_salvo(self, ship_ids):
        try:
            score = self._score()
            best = None
            for sid in ship_ids:
                skill = str(_skill(self.ships[sid]))
                k = 5 if 'main' in skill else 3
                w = box_sum(score, k, k)
                r, c = np.unravel_index(int(np.argmax(w)), w.shape)
                val = w[r, c]
                if best is None or val > best[0]:
                    best = (val, sid, (int(r), int(c)))
            return (best[1], best[2])
        except Exception:
            return (ship_ids[0], (int(self.rng.integers(100)), int(self.rng.integers(100))))

    def choose_torpedo(self, ship_ids):
        if self.turn < 21 or self._torps >= 3 or not ship_ids:
            return None
        try:
            score = self._score()
            cs_h = np.cumsum(np.pad(score, ((0, 0), (1, 0))), axis=1)
            H = cs_h[:, 21:101] - cs_h[:, 0:80]          # центры c = 10..89
            cs_v = np.cumsum(np.pad(score, ((1, 0), (0, 0))), axis=0)
            V = cs_v[21:101, :] - cs_v[0:80, :]          # центры r = 10..89
            bh = np.unravel_index(int(np.argmax(H)), H.shape)
            bv = np.unravel_index(int(np.argmax(V)), V.shape)
            vh, vv = H[bh], V[bv]
            if max(vh, vv) < TORP_MIN:
                return None
            self._torps += 1
            if vh >= vv:
                r, c = int(bh[0]), int(bh[1]) + 10
                return (ship_ids[0], (r, c), "row")
            r, c = int(bv[0]) + 10, int(bv[1])
            return (ship_ids[0], (r, c), "column")
        except Exception:
            return None
