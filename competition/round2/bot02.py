import numpy as np
from seabattle.botkit import BaseBot, UNKNOWN, WATER, HIT, SUNK, best_cell, box_sum

N = 100
S = 10
YES_W = 3.0
RESEARCH_EVERY = 25
WOUND_W = 1.0


def _get(obj, key):
    try:
        return obj[key]
    except Exception:
        return obj.forms if key == "forms" else obj.skill


def _skill_text(obj):
    try:
        return str(_get(obj, "skill")).lower()
    except Exception:
        return ""


def _dilate(m):
    out = m.copy()
    out[1:, :] |= m[:-1, :]
    out[:-1, :] |= m[1:, :]
    out2 = out.copy()
    out2[:, 1:] |= out[:, :-1]
    out2[:, :-1] |= out[:, 1:]
    return out2


class Bot(BaseBot):
    """Monte Carlo style hunter.

    Search: for every living enemy ship (grouped by shape set) enumerate all
    placements that fit into unknown sea, avoid cells touching known hits and
    respect recon 'no' sectors (stealth ships ignore recon).  Each ship has unit
    mass spread over its placements; 'yes' sectors without found ships boost.

    Finishing: for every wounded group enumerate exact placements of living
    ships that cover the whole group and do not touch other known hits; the
    cell that lies in the largest share of those placements is shot.

    Salvos, nukes and torpedoes aim at the sum of the search density and the
    finishing distributions; all maps are recomputed after every answer.
    """

    def __init__(self, info, seed):
        super().__init__(info, seed)
        self._dens = None
        self._dkey = None
        self._dturn = -100
        self._taken = np.zeros((N, N), dtype=bool)
        self._taken_turn = -1
        self._torps = 0
        self._groups_cache = None
        self._groups_key = None

    # ---------- state ----------
    def _alive_ids(self):
        return list(self.enemy_alive) if self.enemy_alive else list(self.ships.keys())

    def _state(self):
        sea = np.asarray(self.sea)
        try:
            rec = np.asarray(self.recon)
        except Exception:
            rec = np.full((S, S), -1)
        full = np.repeat(np.repeat(rec, S, axis=0), S, axis=1)
        return sea, rec, full

    def _ship_groups(self):
        ids = self._alive_ids()
        key = tuple(ids)
        if self._groups_cache is not None and self._groups_key == key:
            return self._groups_cache
        groups = {}
        for sid in ids:
            try:
                ship = self.ships[sid]
                forms = _get(ship, "forms")
            except Exception:
                continue
            stealth = "stealth" in _skill_text(ship)
            key_forms = []
            for f in forms:
                cells = [(int(p[0]), int(p[1])) for p in f]
                mr = min(c[0] for c in cells)
                mc = min(c[1] for c in cells)
                key_forms.append(tuple(sorted((c[0] - mr, c[1] - mc) for c in cells)))
            fk = tuple(sorted(set(key_forms)))
            if not fk:
                continue
            g = (fk, stealth)
            groups[g] = groups.get(g, 0) + 1
        self._groups_cache = groups
        self._groups_key = key
        return groups

    def _wound_groups(self, sea):
        hit = sea == HIT
        seen = np.zeros((N, N), dtype=bool)
        groups = []
        for r, c in zip(*np.nonzero(hit)):
            if seen[r, c]:
                continue
            stack = [(int(r), int(c))]
            seen[r, c] = True
            comp = []
            while stack:
                a, b = stack.pop()
                comp.append((a, b))
                for da in (-1, 0, 1):
                    for db in (-1, 0, 1):
                        x, y = a + da, b + db
                        if 0 <= x < N and 0 <= y < N and hit[x, y] and not seen[x, y]:
                            seen[x, y] = True
                            stack.append((x, y))
            groups.append(comp)
        return groups

    # ---------- search density ----------
    def _density(self, sea, rec, full):
        hit = sea == HIT
        sunk = sea == SUNK
        key = (tuple(self._alive_ids()), int(np.count_nonzero(hit | sunk)),
               int(np.count_nonzero(rec != -1)))
        if (self._dens is not None and key == self._dkey
                and self.turn - self._dturn < RESEARCH_EVERY):
            return self._dens
        unk = sea == UNKNOWN
        base = unk & ~_dilate(hit)
        found = (hit | sunk).reshape(S, S, S, S).any(axis=(1, 3))
        yes_sector = (rec == 1) & ~found
        yes_full = np.repeat(np.repeat(yes_sector, S, axis=0), S, axis=1)
        dens = np.zeros((N, N), dtype=float)
        for (forms, stealth), count in self._ship_groups().items():
            m = base if stealth else (base & (full != 0))
            local = np.zeros((N, N), dtype=float)
            total = 0.0
            for cells in forms:
                h = max(c[0] for c in cells) + 1
                w = max(c[1] for c in cells) + 1
                if h > N or w > N:
                    continue
                nh, nw = N - h + 1, N - w + 1
                fit = np.ones((nh, nw), dtype=bool)
                for (r, c) in cells:
                    fit &= m[r:r + nh, c:c + nw]
                fv = fit.astype(float)
                if not fv.any():
                    continue
                if not stealth:
                    ya = np.zeros((nh, nw), dtype=bool)
                    for (r, c) in cells:
                        ya |= yes_full[r:r + nh, c:c + nw]
                    fv = fv * (1.0 + (YES_W - 1.0) * ya)
                total += fv.sum()
                for (r, c) in cells:
                    local[r:r + nh, c:c + nw] += fv
            if total > 0:
                dens += count * local / total
        self._dens = dens
        self._dkey = key
        self._dturn = self.turn
        return dens

    # ---------- finishing ----------
    def _wound_maps(self, sea, full):
        """for each wounded group: probability map over cells (sums to 1)"""
        groups = self._ship_groups()
        comps = self._wound_groups(sea)
        hit_cells = [(int(r), int(c)) for r, c in zip(*np.nonzero(sea == HIT))]
        out = []
        for comp in comps:
            comp_set = set(comp)
            g0 = comp[0]
            other_hits = [p for p in hit_cells if p not in comp_set]
            cand = []  # (weight-per-placement, placed cells)
            for (forms, stealth), count in groups.items():
                plist = []
                for cells in forms:
                    for (kr, kc) in cells:
                        orr, occ = g0[0] - kr, g0[1] - kc
                        P = [(orr + r, occ + c) for r, c in cells]
                        Pset = set(P)
                        if not comp_set <= Pset:
                            continue
                        ok = True
                        for (r, c) in P:
                            if not (0 <= r < N and 0 <= c < N):
                                ok = False
                                break
                            if (r, c) in comp_set:
                                continue
                            s = sea[r, c]
                            if s == UNKNOWN:
                                if not stealth and full[r, c] == 0:
                                    ok = False
                                    break
                            elif s != HIT:
                                ok = False
                                break
                        if not ok:
                            continue
                        for (r, c) in P:
                            for (x, y) in other_hits:
                                if abs(x - r) <= 1 and abs(y - c) <= 1 and (x, y) not in Pset:
                                    ok = False
                                    break
                            if not ok:
                                break
                        if ok:
                            plist.append(P)
                if plist:
                    w = count / float(len(plist))
                    for P in plist:
                        cand.append((w, P))
            if not cand:
                continue
            pm = np.zeros((N, N), dtype=float)
            for w, P in cand:
                for (r, c) in P:
                    if sea[r, c] == UNKNOWN:
                        pm[r, c] += w
            tot = pm.sum()
            if tot > 0:
                out.append(pm / tot)
        return out

    def _wound_fallback(self, sea, unk):
        best = None
        best_score = -1.0
        for comp in self._wound_groups(sea):
            rows = {p[0] for p in comp}
            cols = {p[1] for p in comp}
            ends = set()
            if len(comp) >= 2 and len(rows) == 1:
                r = next(iter(rows))
                lo, hi = min(p[1] for p in comp), max(p[1] for p in comp)
                ends = {(r, lo - 1), (r, hi + 1)}
            elif len(comp) >= 2 and len(cols) == 1:
                c = next(iter(cols))
                lo, hi = min(p[0] for p in comp), max(p[0] for p in comp)
                ends = {(lo - 1, c), (hi + 1, c)}
            for a, b in comp:
                for x, y in [(a - 1, b), (a + 1, b), (a, b - 1), (a, b + 1)]:
                    if 0 <= x < N and 0 <= y < N and unk[x, y]:
                        score = (1000.0 if (x, y) in ends else 0.0) + 500.0
                        if score > best_score:
                            best_score = score
                            best = (x, y)
        return best

    # ---------- combined aiming map ----------
    def _aim_map(self):
        sea, rec, full = self._state()
        dens = self._density(sea, rec, full)
        unk = (sea == UNKNOWN) & ~self._taken_now()
        aim = dens * unk
        for pm in self._wound_maps(sea, full):
            aim = aim + WOUND_W * pm * (sea == UNKNOWN)
        return aim + 1e-9 * self.rng.random((N, N))

    def _taken_now(self):
        if self._taken_turn != self.turn:
            self._taken = np.zeros((N, N), dtype=bool)
            self._taken_turn = self.turn
        return self._taken

    def _mark(self, cells):
        t = self._taken_now()
        for r, c in cells:
            t[r, c] = True

    # ---------- decisions ----------
    def choose_sector(self):
        sea, rec, full = self._state()
        dens = self._density(sea, rec, full)
        unk = (sea == UNKNOWN)
        sec = (dens * unk).reshape(S, S, S, S).sum(axis=(1, 3))
        score = sec + 1e-9 * self.rng.random((S, S))
        score = np.where(rec == -1, score + 1e6, score)
        r, c = np.unravel_index(int(np.argmax(score)), score.shape)
        return (int(r), int(c))

    def choose_shot(self):
        sea, rec, full = self._state()
        unk = (sea == UNKNOWN) & ~self._taken_now()
        target = None
        best_p = 0.0
        for pm in self._wound_maps(sea, full):
            pm = pm * unk
            idx = int(np.argmax(pm))
            p = pm.flat[idx]
            if p > best_p:
                best_p = p
                target = (idx // N, idx % N)
        if target is None:
            try:
                target = self._wound_fallback(sea, unk)
            except Exception:
                target = None
        if target is None:
            dens = self._density(sea, rec, full)
            score = dens * unk + 1e-9 * self.rng.random((N, N))
            r, c = np.unravel_index(int(np.argmax(score)), score.shape)
            target = (int(r), int(c))
        self._mark([target])
        return (int(target[0]), int(target[1]))

    def choose_nuke(self):
        aim = self._aim_map()
        sec = aim.reshape(S, S, S, S).sum(axis=(1, 3))
        r, c = np.unravel_index(int(np.argmax(sec)), sec.shape)
        sr, sc = int(r), int(c)
        self._mark([(sr * S + i, sc * S + j) for i in range(S) for j in range(S)])
        return (sr, sc)

    def choose_salvo(self, ship_ids):
        aim = self._aim_map()
        best = None
        for sid in ship_ids:
            try:
                sk = _skill_text(self.ships[sid])
            except Exception:
                sk = ""
            if "main" in sk:
                size = 5
            else:
                size = 3
            box = box_sum(aim, size, size)
            idx = int(np.argmax(box))
            val = float(box.flat[idx])
            if best is None or val > best[0]:
                best = (val, sid, idx // N, idx % N, size)
        if best is None:
            return super().choose_salvo(ship_ids)
        _, sid, r, c, size = best
        h = size // 2
        cells = [(r + i - h, c + j - h) for i in range(size) for j in range(size)
                 if 0 <= r + i - h < N and 0 <= c + j - h < N]
        self._mark(cells)
        return (sid, (int(r), int(c)))

    def choose_torpedo(self, ship_ids):
        if self._torps >= 3 or not ship_ids:
            return None
        aim = self._aim_map()
        best = None
        for orient in ("row", "column"):
            m = aim if orient == "row" else aim.T
            cs = np.concatenate([np.zeros((N, 1)), np.cumsum(m, axis=1)], axis=1)
            win = cs[:, 21:] - cs[:, :-21]
            idx = int(np.argmax(win))
            r, s = np.unravel_index(idx, win.shape)
            val = win[r, s]
            if best is None or val > best[0]:
                best = (val, orient, int(r), int(s))
        val, orient, r, s = best
        if val < 3.0:
            return None
        self._torps += 1
        center = s + 10
        if orient == "row":
            cells = [(r, s + k) for k in range(21)]
            pos = (r, center)
        else:
            cells = [(s + k, r) for k in range(21)]
            pos = (center, r)
        self._mark(cells)
        return (ship_ids[0], pos, orient)

    def choose_last_word(self):
        aim = self._aim_map()
        box = box_sum(aim, 5, 5)
        r, c = np.unravel_index(int(np.argmax(box)), box.shape)
        self._mark([(int(r), int(c))])
        return (int(r), int(c))

    def choose_repair(self):
        return None

    def place(self):
        placement = self.random_placement()
        mines = self.random_mines(placement)
        return placement, mines
