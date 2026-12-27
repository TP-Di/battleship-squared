import numpy as np
from seabattle.botkit import BaseBot, UNKNOWN, WATER, HIT, SUNK, best_cell, box_sum

N = 100
PAD = 100


def _dilate(m):
    """Расширяет булеву карту на 8 соседей."""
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


class Bot(BaseBot):
    """Разведочный бот: вероятностная карта. Для каждого живого корабля противника
    считаем, сколько мест он может занять, с учётом открытой воды, раненых клеток
    и ответов разведки (сектор «нет» исключён). Каждый корабль вносит одинаковую массу,
    поэтому мелкие корабли не забивают карту. Добивание – по положениям, накрывающим
    всю раненую группу. Залпы, торпеды и ядерные удары идут в самые плотные зоны."""

    def __init__(self, info, seed):
        super().__init__(info, seed)
        self._hc = None
        self._hc_turn = -100
        self._hc_alive = None
        self._gc = None
        self._fa = None

    def _groups_of_ships(self, alive):
        akey = tuple(sorted(alive))
        if self._gc is not None and self._gc[0] == akey:
            return self._gc[1]
        groups = {}
        for sid in alive:
            info = self.ships[sid]
            fl = [np.asarray(f, dtype=int).reshape(-1, 2) for f in info["forms"]]
            gkey = (tuple(tuple(map(tuple, f.tolist())) for f in fl), info.get("skill") == "stealth")
            if gkey not in groups:
                groups[gkey] = [fl, 0]
            groups[gkey][1] += 1
        self._gc = (akey, groups)
        return groups

    def _ship_arrays(self):
        # все положения живых кораблей одним набором массивов (для добивания)
        akey = tuple(sorted(self.enemy_alive))
        if self._fa is not None and self._fa[0] == akey:
            return self._fa[1]
        rows = []
        for (_, stealth), (forms, cnt) in self._groups_of_ships(self.enemy_alive).items():
            for F in forms:
                rows.append((F, stealth, cnt))
        K = len(rows)
        M = max(len(F) for F, _, _ in rows)
        Fp = np.zeros((K, M, 2), dtype=int)
        cm = np.zeros((K, M), dtype=bool)
        st = np.zeros(K, dtype=int)
        cw = np.zeros(K)
        for k, (F, s, c) in enumerate(rows):
            n = len(F)
            Fp[k, :n] = F
            Fp[k, n:] = F[0]
            cm[k, :n] = True
            st[k] = 1 if s else 0
            cw[k] = c
        arr = (Fp, cm, st, cw)
        self._fa = (akey, arr)
        return arr

    def _heat(self):
        # вероятностная карта: каждый живой корабль вносит массу 1, распределённую по его положениям
        sea = self.sea
        unk = (sea == UNKNOWN)
        bad = _dilate((sea == HIT) | (sea == SUNK))
        free = unk & ~bad
        rec = np.asarray(self.recon)
        sec = np.kron(rec != 0, np.ones((10, 10), dtype=bool))
        free_ns = free & sec
        heat = np.zeros((N, N))
        for (_, stealth), (forms, cnt) in self._groups_of_ships(self.enemy_alive).items():
            mask = free if stealth else free_ns
            acc = np.zeros((N, N))
            tot = 0
            for cells in forms:
                mr, mc = int(cells[:, 0].max()), int(cells[:, 1].max())
                H, W = N - mr, N - mc
                if H <= 0 or W <= 0:
                    continue
                valid = np.ones((H, W), dtype=bool)
                for r, c in cells.tolist():
                    valid &= mask[r:r + H, c:c + W]
                k = int(valid.sum())
                if k == 0:
                    continue
                tot += k
                for r, c in cells.tolist():
                    acc[r:r + H, c:c + W] += valid
            if tot > 0:
                heat += cnt * acc / tot
        # сектор «есть», где корабль ещё не найден, вероятнее
        hs = ((sea == HIT) | (sea == SUNK)).reshape(10, 10, 10, 10).any(axis=(1, 3))
        boost = np.where((rec == 1) & ~hs, 2.5, 1.0)
        return heat * np.kron(boost, np.ones((10, 10)))

    def _heat_cached(self):
        # карта пересчитывается раз в 6 ходов и при смене состава флота
        akey = tuple(sorted(self.enemy_alive))
        if self._hc is None or akey != self._hc_alive or self.turn - self._hc_turn >= 6:
            self._hc_alive = akey
            self._hc_turn = self.turn
            self._hc = self._heat()
        return self._hc

    def _finish_map(self):
        # доля положений живых кораблей, накрывающих всю раненую группу, по клеткам
        groups = self.wounds()
        if not groups:
            return None
        Fp, cm, st, cw = self._ship_arrays()
        sea = self.sea
        hit = (sea == HIT)
        sunk = (sea == SUNK)
        unk = (sea == UNKNOWN)
        sec = np.kron(np.asarray(self.recon) != 0, np.ones((10, 10), dtype=bool))
        total = np.zeros(N * N)
        used = False
        for g in groups:
            G = np.asarray(g, dtype=int).reshape(-1, 2)
            if len(G) == 0:
                continue
            gm = np.zeros((N, N), dtype=bool)
            gm[G[:, 0], G[:, 1]] = True
            bad = _dilate((hit & ~gm) | sunk)
            ok_st = unk & ~bad
            ok_ns = ok_st & sec
            boards = np.zeros((2, N + 2 * PAD, N + 2 * PAD), dtype=bool)
            boards[0, PAD:PAD + N, PAD:PAD + N] = ok_ns | (gm & ~bad)
            boards[1, PAD:PAD + N, PAD:PAD + N] = ok_st | (gm & ~bad)
            U = np.zeros((N + 2 * PAD, N + 2 * PAD), dtype=bool)
            U[PAD:PAD + N, PAD:PAD + N] = unk
            # якорь: клетка формы k, совпавшая с первой клеткой группы
            O = G[0][None, None, :] - Fp                          # (K, M, 2)
            Pos = O[:, :, None, :] + Fp[:, None, :, :]            # (K, A, M, 2)
            rr = Pos[..., 0] + PAD
            cc = Pos[..., 1] + PAD
            cell = cm[:, None, :]                                 # (K, 1, M)
            vals = boards[st[:, None, None], rr, cc]              # (K, A, M)
            ok = np.where(cell, vals, True).all(axis=2) & cm      # (K, A)
            gmp = np.zeros((N + 2 * PAD, N + 2 * PAD), dtype=bool)
            gmp[PAD:PAD + N, PAD:PAD + N] = gm
            cov = (gmp[rr, cc] & cell).sum(axis=2) == len(G)     # (K, A): все клетки группы накрыты
            val = ok & cov
            if not val.any():
                continue
            un = U[rr, cc] & cell                                 # (K, A, M)
            val &= un.any(axis=2)
            if not val.any():
                continue
            T = float((cw[:, None] * val).sum())
            if T <= 0:
                continue
            sel = un & val[:, :, None]
            idx = (Pos[..., 0] * N + Pos[..., 1])[sel]
            w = np.broadcast_to(cw[:, None, None], sel.shape)[sel]
            total += np.bincount(idx, weights=w, minlength=N * N) / T
            used = True
        return total.reshape(N, N) if used else None

    def _dens(self):
        # плотность для залпов, торпед и ядерных ударов: поиск + добивание
        heat = self._heat_cached()
        fin = self._finish_map()
        dens = heat + (100.0 * fin if fin is not None else 0.0)
        return np.where(self.sea == UNKNOWN, dens, 0.0)

    def _argmax_noisy(self, score):
        noise = self.rng.random(score.shape) * 1e-6
        idx = np.unravel_index(np.argmax(score + noise), score.shape)
        return (int(idx[0]), int(idx[1]))

    def choose_shot(self):
        dens = self._dens()
        return self._argmax_noisy(np.where(self.sea == UNKNOWN, dens + 1e-6, -1e9))

    def choose_sector(self):
        rec = np.asarray(self.recon)
        unk = (self.sea == UNKNOWN).reshape(10, 10, 10, 10).sum(axis=(1, 3)).astype(float)
        return self._argmax_noisy(np.where(rec == -1, unk, -1e9))

    def choose_nuke(self):
        rec = np.asarray(self.recon)
        unk = (self.sea == UNKNOWN).reshape(10, 10, 10, 10).sum(axis=(1, 3)).astype(float)
        hs = self._heat_cached().reshape(10, 10, 10, 10).sum(axis=(1, 3))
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
        dens = self._dens()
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
        return (ship_ids[0], (best[0], best[1]), best[2])

    def _near_hits(self):
        h = (self.sea == HIT)
        nb = np.zeros((100, 100), dtype=bool)
        nb[1:, :] |= h[:-1, :]
        nb[:-1, :] |= h[1:, :]
        nb[:, 1:] |= h[:, :-1]
        nb[:, :-1] |= h[:, 1:]
        return nb.astype(float)

    def choose_last_word(self):
        return self._argmax_noisy(box_sum(self._dens(), 5, 5))

    def choose_repair(self):
        return None
