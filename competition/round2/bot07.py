import numpy as np
from seabattle.botkit import BaseBot, UNKNOWN, WATER, HIT, SUNK, best_cell, box_sum

# Идея бота: обезоружить противника. Плотность вероятности строится по ещё живым
# кораблям противника, а корабли с калибром и авианосцы получают больший вес,
# поэтому залпы и разведка идут туда, где сидят его главные орудия.
# Добивание перебирает все положения живых кораблей, которые накрывают раненую
# группу целиком, и стреляет в клетку, которую накрывает больше всего положений.
W_CALIBER = {"main_caliber": 4.0, "caliber": 2.5, "aviation": 3.0}
REFRESH = 4         # как часто пересчитывать плотность поиска (в ходах)
YES_BONUS = 2.0      # премия положениям, касающимся сектора «есть», где корабль ещё не найден


def _skill(info):
    try:
        return info["skill"] if isinstance(info, dict) else info.skill
    except Exception:
        return None


def _forms(info):
    return info["forms"] if isinstance(info, dict) else info.forms


def _dilate(m):
    p = np.pad(m, 1)
    out = np.zeros_like(m)
    for dr in (0, 1, 2):
        for dc in (0, 1, 2):
            out |= p[dr:dr + m.shape[0], dc:dc + m.shape[1]]
    return out


class Bot(BaseBot):
    def _shape(self, sid):
        try:
            cache = self._shape_cache
        except AttributeError:
            cache = {}
            self._shape_cache = cache
        if sid not in cache:
            info = self.ships[sid]
            sk = _skill(info)
            w = W_CALIBER.get(str(sk), 1.0) if sk is not None else 1.0
            forms = []
            for f in _forms(info):
                a = np.asarray(f, dtype=int).reshape(-1, 2)
                H = int(a[:, 0].max()) + 1
                W = int(a[:, 1].max()) + 1
                forms.append((H, W, [(int(r), int(c)) for r, c in a]))
            cache[sid] = (str(sk), w, forms, int(max(h for h, _, _ in forms)), int(max(x for _, x, _ in forms)))
        return cache[sid]

    def _density(self, ids, normal, stealthy, box, need=None, need_n=0, bonus=None):
        """Ожидаемое число клеток кораблей в каждой клетке окна box.

        Каждый корабль получает суммарный вес w, равномерно распределённый по своим
        допустимым положениям; так мелкие корабли не забивают карту.
        """
        r0, r1, c0, c1 = box
        hh, ww = r1 - r0, c1 - c0
        out = np.zeros((hh, ww))
        m_n = normal[r0:r1, c0:c1]
        m_s = stealthy[r0:r1, c0:c1]
        nd = None if need is None else need[r0:r1, c0:c1].astype(np.int32)
        bn = None if bonus is None else bonus[r0:r1, c0:c1]
        for sid in ids:
            sk, w, forms, _, _ = self._shape(sid)
            m = m_s if sk == "stealth" else m_n
            sd = np.zeros((hh, ww))
            total = 0.0
            for H, W, offs in forms:
                nh, nw = hh - H + 1, ww - W + 1
                if nh <= 0 or nw <= 0:
                    continue
                V = np.ones((nh, nw), dtype=bool)
                for dr, dc in offs:
                    V &= m[dr:dr + nh, dc:dc + nw]
                if nd is not None:
                    cnt = np.zeros((nh, nw), dtype=np.int32)
                    for dr, dc in offs:
                        cnt += nd[dr:dr + nh, dc:dc + nw]
                    V &= cnt == need_n
                if not V.any():
                    continue
                P = V.astype(float)
                if bn is not None:
                    T = np.zeros((nh, nw), dtype=bool)
                    for dr, dc in offs:
                        T |= bn[dr:dr + nh, dc:dc + nw]
                    P = P * (1.0 + YES_BONUS * T)
                total += P.sum()
                for dr, dc in offs:
                    sd[dr:dr + nh, dc:dc + nw] += P
            if total > 0:
                out += w * sd / total
        return out

    def _hunt_map(self):
        # плотность пересчитывается раз в несколько ходов, маска известных клеток – каждый раз
        try:
            cached = self._hunt_cache
        except AttributeError:
            cached = None
        key = frozenset(self.enemy_alive)
        if cached is None or cached[0] != key or self.turn - cached[1] >= REFRESH:
            dens = self._compute_hunt()
            self._hunt_cache = (key, self.turn, dens)
        else:
            dens = cached[2]
        return dens * (np.asarray(self.sea) == UNKNOWN)

    def _compute_hunt(self):
        sea = np.asarray(self.sea)
        rec = np.asarray(self.recon)
        unk = sea == UNKNOWN
        sec_ok = np.kron((rec != 0).astype(bool), np.ones((10, 10), dtype=bool))
        bad = _dilate((sea == HIT) | (sea == SUNK))
        normal = unk & sec_ok & ~bad
        stealthy = unk & ~bad
        found = ((sea == HIT) | (sea == SUNK)).reshape(10, 10, 10, 10).any(axis=(1, 3))
        yes_unfound = (rec == 1) & ~found
        bonus = np.kron(yes_unfound, np.ones((10, 10), dtype=bool))
        return self._density(list(self.enemy_alive), normal, stealthy, (0, 100, 0, 100), bonus=bonus)

    def _sectors(self, dens):
        return dens.reshape(10, 10, 10, 10).sum(axis=(1, 3))

    def choose_shot(self):
        groups = self.wounds()
        if groups:
            sea = np.asarray(self.sea)
            unk = sea == UNKNOWN
            rec = np.asarray(self.recon)
            sec_ok = np.kron((rec != 0).astype(bool), np.ones((10, 10), dtype=bool))
            alive = list(self.enemy_alive)
            maxh = max(self._shape(s)[3] for s in alive) if alive else 1
            maxw = max(self._shape(s)[4] for s in alive) if alive else 1
            total = np.zeros((100, 100))
            for g in groups:
                cells = [(int(r), int(c)) for r, c in g]
                if not cells:
                    continue
                G = np.zeros((100, 100), dtype=bool)
                for r, c in cells:
                    G[r, c] = True
                rs = [r for r, _ in cells]
                cs = [c for _, c in cells]
                box = (max(0, min(rs) - (maxh - 1)), min(100, max(rs) + maxh),
                       max(0, min(cs) - (maxw - 1)), min(100, max(cs) + maxw))
                bad = _dilate((sea == HIT) & ~G | (sea == SUNK))
                allowed_n = (unk | G) & sec_ok & ~bad
                allowed_s = (unk | G) & ~bad
                d = self._density(alive, allowed_n, allowed_s, box, need=G, need_n=len(cells))
                pr = np.zeros((100, 100))
                pr[box[0]:box[1], box[2]:box[3]] = d
                pr = pr * unk
                s = pr.sum()
                if s > 0:
                    total += pr / s
            if total.max() > 0:
                return best_cell(total)
            return super().choose_shot()
        dens = self._hunt_map()
        if dens.max() <= 0:
            return super().choose_shot()
        return best_cell(dens)

    def choose_sector(self):
        sec = self._sectors(self._hunt_map())
        rec = np.asarray(self.recon)
        cand = rec == -1
        if cand.any():
            sec = np.where(cand, sec, -1.0)
        return tuple(int(x) for x in np.unravel_index(int(np.argmax(sec)), sec.shape))

    def choose_nuke(self):
        sec = self._sectors(self._hunt_map())
        return tuple(int(x) for x in np.unravel_index(int(np.argmax(sec)), sec.shape))

    def choose_salvo(self, ship_ids):
        base = super().choose_salvo(ship_ids)
        if base is None:
            return None
        sid = base[0]
        size = {"main_caliber": 5, "caliber": 3}.get(str(_skill(self.ships[sid])))
        if size is None:
            return base
        dens = self._hunt_map()
        val = box_sum(dens, size, size)
        r, c = best_cell(val)
        return (sid, (int(r), int(c)))

    def choose_torpedo(self, ship_ids):
        base = super().choose_torpedo(ship_ids)
        if base is None:
            return None
        sid = base[0]
        dens = self._hunt_map()
        best = None
        for direction in ("row", "column"):
            a = dens if direction == "row" else dens.T
            pad = np.pad(a, ((0, 0), (10, 10)))
            cs = np.concatenate([np.zeros((100, 1)), np.cumsum(pad, axis=1)], axis=1)
            win = cs[:, 21:] - cs[:, :-21]          # 100 x 100: сумма 21 клетки с центром в (r, c)
            r, c = np.unravel_index(int(np.argmax(win)), win.shape)
            val = win[r, c]
            if best is None or val > best[0]:
                cell = (int(r), int(c))
                if direction == "column":
                    cell = (int(c), int(r))
                best = (val, cell, direction)
        return (sid, best[1], best[2])

    def choose_repair(self):
        return super().choose_repair()

    def place(self):
        placement = self.random_placement()
        return placement, self.random_mines(placement)
