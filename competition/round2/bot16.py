import numpy as np
from seabattle.botkit import BaseBot, UNKNOWN, WATER, HIT, SUNK

N = 100


def _info(ships, sid, key):
    rec = ships[sid]
    return rec[key]


def _box(M, r):
    """Sum over a (2r+1)x(2r+1) window centred on each cell, zero padded."""
    k = 2 * r + 1
    P = np.pad(M, r)
    n, m = M.shape
    C = np.zeros((P.shape[0] + 1, P.shape[1] + 1))
    C[1:, 1:] = P.cumsum(0).cumsum(1)
    return C[k:k + n, k:k + m] - C[0:n, k:k + m] - C[k:k + n, 0:m] + C[0:n, 0:m]


def _dilate8(M):
    """Cells within one step (8 neighbours, incl. itself) of a True cell."""
    P = np.pad(M, 1)
    out = np.zeros_like(M)
    n, m = M.shape
    for dr in range(3):
        for dc in range(3):
            out |= P[dr:dr + n, dc:dc + m]
    return out


def _argmax2(M):
    idx = int(np.argmax(M))
    return divmod(idx, M.shape[1])


class Bot(BaseBot):
    """Hunter by probability density over enemy placements, endgame-aware.

    Density = sum over all legal placements of the still-alive enemy ships
    (exact forms, weighted by area) of the cells they cover. Ship area is the
    score, so big ships get extra weight once we are close to 270.
    """

    REFRESH = 6

    def __init__(self, info, seed):
        super().__init__(info, seed)
        self._raw = None
        self._raw_key = None
        self._torpedoes = 0
        self._tturn = None
        self._tdens = None
        self._tkey = None
        self._aimed = None

    def _turn_density(self):
        """Density shared by all decisions of one turn; cells already aimed
        at this turn stay zeroed so that repeated calls spread the fire. The
        map is rebuilt after every event, so each salvo reply counts."""
        if self._tturn != self.turn:
            self._tturn = self.turn
            self._aimed = np.zeros((N, N), dtype=bool)
            self._tdens = None
        if self._tdens is None:
            self._tdens = np.array(self._density(), dtype=float)
            self._tdens[self._aimed] = 0.0
        return self._tdens

    def on_event(self, event):
        self._tdens = None
        super().on_event(event)

    def _zero_box(self, d, r0, c0, r1, c1):
        r0, c0 = max(0, r0), max(0, c0)
        r1, c1 = min(N, r1), min(N, c1)
        d[r0:r1, c0:c1] = 0.0
        self._aimed[r0:r1, c0:c1] = True

    # ---- density -------------------------------------------------------
    @staticmethod
    def _cover(free, e):
        """How many straight windows of length e (horizontal or vertical,
        all cells free) contain each cell."""
        cov = np.zeros((N, N))
        if e > N:
            return cov
        idx = np.arange(N)
        hi = np.minimum(idx, N - e) + 1
        lo = np.maximum(idx - e + 1, 0)
        for F in (free, free.T):
            cs = np.zeros((N, N + 1))
            cs[:, 1:] = np.cumsum(F, axis=1)
            run = cs[:, e:] - cs[:, :N + 1 - e]
            W = (run == e).astype(float)
            ws = np.zeros((N, N - e + 2))
            ws[:, 1:] = np.cumsum(W, axis=1)
            part = ws[:, hi] - ws[:, lo]
            cov += part if F is free else part.T
        return cov

    def _raw_density(self):
        """Exact placement density: every legal placement of every live enemy
        ship adds 1 / (its placement count) to each cell it covers, so each
        ship weighs the same whatever its shape."""
        sea = np.asarray(self.sea)
        rec = np.repeat(np.repeat(np.asarray(self.recon), 10, axis=0), 10, axis=1)
        hitlike = (sea == HIT) | (sea == SUNK)
        near = _dilate8(hitlike)
        base = (sea == UNKNOWN) & ~near
        dens = np.zeros((N, N))
        for sid in self.enemy_alive:
            stealth = 'stealth' in str(_info(self.ships, sid, 'skill') or '')
            free = base if stealth else (base & (rec != 0))
            parts = []
            total = 0
            for form in _info(self.ships, sid, 'forms'):
                cells = [(int(r), int(c)) for r, c in form]
                R = max(r for r, _ in cells)
                C = max(c for _, c in cells)
                if R >= N or C >= N:
                    continue
                ok = np.zeros((N, N), dtype=bool)
                ok[:N - R, :N - C] = True
                for dr, dc in cells:
                    ok[:N - R, :N - C] &= free[dr:dr + N - R, dc:dc + N - C]
                cnt = int(ok.sum())
                if cnt:
                    parts.append((cells, ok, R, C))
                    total += cnt
            if not total:
                continue
            for cells, ok, R, C in parts:
                for dr, dc in cells:
                    dens[dr:dr + N - R, dc:dc + N - C] += ok[:N - R, :N - C] / total
        return dens

    def _density(self):
        key = (len(self.enemy_alive), self.enemy_area, self.my_area,
               self.turn // self.REFRESH)
        if self._raw is None or key != self._raw_key:
            self._raw = self._raw_density()
            self._raw_key = key
        sea = np.asarray(self.sea)
        d = np.where(sea == UNKNOWN, self._raw, 0.0)
        # scouting results: an empty sector cannot hold ships, a seen one must
        rec = np.repeat(np.repeat(np.asarray(self.recon), 10, axis=0), 10, axis=1)
        d = np.where(rec == 0, 0.0, np.where(rec == 1, d * 3.0, d))
        return d

    # ---- decisions -----------------------------------------------------
    def _templates(self):
        """Per enemy ship: form offsets as flat padded-grid steps (cached)."""
        key = tuple(self.enemy_alive)
        if self._tkey != key:
            self._tkey = key
            ext = 1
            tm = {}
            for sid in self.enemy_alive:
                forms = [[(int(r), int(c)) for r, c in f] for f in _info(self.ships, sid, 'forms')]
                forms = [f for f in forms if f]
                for f in forms:
                    for r, c in f:
                        ext = max(ext, r + 1, c + 1)
                stealth = 'stealth' in str(_info(self.ships, sid, 'skill') or '')
                tm[sid] = (np.array(forms, dtype=np.int64), stealth) if forms else None
            self._tmpl = tm
            self._ext = ext
        return self._tmpl, self._ext

    def _group_scores(self, gcells):
        """Share of live placements covering each cell, among the placements
        of each ship that cover the whole wounded group and nothing else."""
        tm, ext = self._templates()
        pad = ext + 1
        Wp = N + 2 * pad
        sea = np.asarray(self.sea)
        rec_ok = np.repeat(np.repeat(np.asarray(self.recon), 10, axis=0), 10, axis=1) != 0
        gmask = np.zeros((N, N), dtype=bool)
        for r, c in gcells:
            gmask[r, c] = True
        k = len(gcells)
        hitlike = ((sea == HIT) | (sea == SUNK)) & ~gmask
        base = (sea == UNKNOWN) & ~_dilate8(hitlike)
        var = {}
        for stealth in (False, True):
            V = base if stealth else (base & rec_ok)
            Vp = np.zeros((Wp, Wp), dtype=bool)
            Vp[pad:pad + N, pad:pad + N] = V | gmask
            var[stealth] = Vp.ravel()
        gp = np.zeros((Wp, Wp), dtype=bool)
        gp[pad:pad + N, pad:pad + N] = gmask
        gflat = gp.ravel()
        rows = [r for r, _ in gcells]
        cols = [c for _, c in gcells]
        ar = np.arange(min(rows) - (ext - 1), max(rows) + 1) + pad
        ac = np.arange(min(cols) - (ext - 1), max(cols) + 1) + pad
        A = (ar[:, None] * Wp + ac[None, :]).ravel()
        score = np.zeros(Wp * Wp)
        ships = 0
        for sid, t in tm.items():
            if t is None:
                continue
            forms, stealth = t
            off = forms[:, :, 0] * Wp + forms[:, :, 1]          # (F, n)
            cidx = off[:, :, None] + A[None, None, :]           # (F, n, Anum)
            Vf = var[stealth]
            ok = Vf[cidx].all(axis=1)                           # (F, Anum)
            ok &= gflat[cidx].sum(axis=1) == k
            total = int(ok.sum())
            if not total:
                continue
            ships += 1
            sel = np.broadcast_to(ok[:, None, :], cidx.shape)
            score += np.bincount(cidx[sel], minlength=Wp * Wp) / total
        share = score.reshape(Wp, Wp)[pad:pad + N, pad:pad + N]
        return share / max(ships, 1), ships

    def _finish_probs(self, groups):
        """Per wounded group: (share map over the whole board, ships)."""
        out = []
        for g in groups:
            gcells = [(int(r), int(c)) for r, c in g]
            share, ships = self._group_scores(gcells)
            if ships:
                out.append((share, ships))
        return out

    def _finish(self, d, groups):
        """Aim at the cell that the most live placements of the wounded group
        cover; fall back to neighbour scoring when none fits."""
        sea = np.asarray(self.sea)
        best = None
        scale = float(d.max()) or 1.0
        wounded = np.zeros((N, N), dtype=bool)
        for g in groups:
            for r, c in g:
                wounded[int(r), int(c)] = True
        open_cells = (sea == UNKNOWN) & ~wounded
        for share, _ in self._finish_probs(groups):
            cand = np.where(open_cells & (share > 0), share + 1e-6 * d / scale, -1.0)
            r, c = _argmax2(cand)
            if cand[r, c] > 0 and (best is None or cand[r, c] > best[0]):
                best = (float(cand[r, c]), r, c)
        if best is not None:
            return best
        return self._finish_neighbours(d, groups)

    def _finish_neighbours(self, d, groups):
        """Aim at the orthogonal neighbours of wounded ships; the bigger the
        wounded group and the straighter the line, the higher the score."""
        sea = np.asarray(self.sea)
        best = None
        scale = float(d.max()) or 1.0
        for g in groups:
            cells = [(int(r), int(c)) for r, c in g]
            rows = set(r for r, _ in cells)
            cols = set(c for _, c in cells)
            aligned_h = len(cells) >= 2 and len(rows) == 1
            aligned_v = len(cells) >= 2 and len(cols) == 1
            for r, c in cells:
                for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                    nr, nc = r + dr, c + dc
                    if not (0 <= nr < N and 0 <= nc < N):
                        continue
                    if sea[nr, nc] != UNKNOWN:
                        continue
                    sc = 100.0 * len(cells) + 10.0 * d[nr, nc] / scale
                    if (aligned_h and dr == 0) or (aligned_v and dc == 0):
                        sc += 50.0
                    if best is None or sc > best[0]:
                        best = (sc, nr, nc)
        return best

    def choose_shot(self):
        d = self._turn_density()
        groups = self.wounds()
        if groups:
            best = self._finish(d, groups)
            if best is not None:
                return (int(best[1]), int(best[2]))
            return super().choose_shot()
        r, c = _argmax2(d)
        if d[r, c] <= 0:
            return super().choose_shot()
        return (int(r), int(c))

    def _sectors(self, d):
        return d.reshape(10, 10, 10, 10).sum(axis=(1, 3))

    def choose_sector(self):
        d = self._turn_density()
        S = self._sectors(d)
        recon = np.asarray(self.recon)
        # scouting: prefer sectors not yet checked
        S = np.where(recon == -1, S, S * 0.2)
        r, c = _argmax2(S)
        self._zero_box(d, r * 10, c * 10, r * 10 + 10, c * 10 + 10)
        return (int(r), int(c))

    def choose_nuke(self):
        d = self._turn_density()
        r, c = _argmax2(self._sectors(d))
        self._zero_box(d, r * 10, c * 10, r * 10 + 10, c * 10 + 10)
        return (int(r), int(c))

    def choose_salvo(self, ship_ids):
        d = self._turn_density()
        best = (-1.0, None, None, 0)
        for sid in ship_ids:
            skill = _info(self.ships, sid, 'skill') or ''
            rad = 2 if 'main' in str(skill) else 1
            B = _box(d, rad)
            r, c = _argmax2(B)
            if B[r, c] > best[0]:
                best = (B[r, c], sid, (int(r), int(c)), rad)
        if best[1] is None:
            return (ship_ids[0], (50, 50))
        _, sid, (r, c), rad = best
        self._zero_box(d, r - rad, c - rad, r + rad + 1, c + rad + 1)
        return (sid, (r, c))

    def choose_torpedo(self, ship_ids):
        if self._torpedoes >= 3 or not ship_ids or self.turn < 21:
            return None
        d = self._turn_density()
        S = np.zeros((N, N + 1))
        S[:, 1:] = d.cumsum(axis=1)
        W = S[:, 21:] - S[:, :N - 20]          # rows: W[r, s] covers cols s..s+20
        T = np.zeros((N + 1, N))
        T[1:, :] = d.cumsum(axis=0)
        V = T[21:, :] - T[:N - 20, :]          # cols: V[s, c] covers rows s..s+20
        mw, mv = float(W.max()), float(V.max())
        if max(mw, mv) < 1.3 * float(d.sum()) / (N * N) * 21:
            return None
        sid = ship_ids[0]
        for cand in ship_ids:
            if 'torp' in str(_info(self.ships, cand, 'skill') or ''):
                sid = cand
                break
        self._torpedoes += 1
        if mw >= mv:
            r, s = _argmax2(W)
            self._zero_box(d, r, s, r + 1, s + 21)
            return (sid, (int(r), int(s) + 10), "row")
        s, c = _argmax2(V)
        self._zero_box(d, s, c, s + 21, c + 1)
        return (sid, (int(s) + 10, int(c)), "column")

    def choose_last_word(self):
        d = self._turn_density()
        r, c = _argmax2(_box(d, 2))
        return (int(r), int(c))
