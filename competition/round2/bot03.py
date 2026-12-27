import math
import numpy as np
from seabattle.botkit import BaseBot, UNKNOWN, WATER, HIT, SUNK, best_cell, box_sum


def _skill(ship):
    return str(ship["skill"] or "").lower()


def _dilate(m):
    p = np.pad(m, 1)
    out = np.zeros_like(m)
    H, W = m.shape
    for dr in range(3):
        for dc in range(3):
            out |= p[dr:dr + H, dc:dc + W]
    return out


class Bot(BaseBot):
    """Бот «Информация»: каждое решение максимизирует ожидаемую информацию.

    Главная модель – плотность вероятности: для каждого живого корабля противника
    перебираем все размещения его форм на ещё неизвестных клетках. Каждый корабль
    распределяет единичную массу по своим размещениям (нормировка на число положений),
    размещения с известными попаданиями и «есть»-секторами без найденного корабля
    получают надбавку, а сектора «нет» и касания раненых исключаются.
    Добивание – перебор размещений живых кораблей, накрывающих всю раненую группу.
    Разведка и ядерный удар выбирают сектор с наибольшей энтропией (наибольшей
    неопределённостью по ответу «есть/нет»), залпы и торпеды – окна с наибольшим
    ожидаемым числом попаданий.
    """

    HIT_BONUS = 25.0
    YES_BONUS = 3.0
    REFRESH = 4

    def __init__(self, info, seed):
        super().__init__(info, seed)
        self._state_turn = None
        self._used = set()
        self._dens_sig = None
        self._dens_turn = -100
        self._dens = None

    def _init_turn_state(self):
        if self._state_turn != self.turn:
            self._state_turn = self.turn
            self._used = set()

    def _remaining_cells(self):
        total = 0
        for sid in self.enemy_alive:
            total += int(self.ships[sid]["area"])
        return max(total, 1)

    def _signature(self):
        sea = np.asarray(self.sea)
        recon = np.asarray(self.recon)
        marked = int(np.count_nonzero((sea == HIT) | (sea == SUNK)))
        return (
            tuple(sorted(self.enemy_alive)),
            marked,
            recon.tobytes(),
        )

    def _density(self):
        sig = self._signature()
        if (self._dens is not None and sig == self._dens_sig
                and self.turn - self._dens_turn < self.REFRESH):
            return self._dens * (np.asarray(self.sea) == UNKNOWN)
        sea = np.asarray(self.sea)
        recon = np.asarray(self.recon)
        unknown = sea == UNKNOWN
        hitm = sea == HIT
        allowed = unknown | hitm
        # сектора «нет»: пусты для всех кроме stealth
        no_sec = recon == 0
        no_mask = np.kron(no_sec, np.ones((10, 10), dtype=bool))
        allowed_ns = allowed & ~no_mask
        # сектора «есть», где ещё не найден корабль, вероятнее остальных
        known_sec = (hitm | (sea == SUNK)).reshape(10, 10, 10, 10).any(axis=(1, 3))
        yes_open = np.kron((recon == 1) & ~known_sec, np.ones((10, 10), dtype=bool))
        near_u = _dilate(hitm) & ~hitm
        H, W = sea.shape
        dens = np.zeros((H, W), dtype=np.float64)
        for sid in self.enemy_alive:
            ship = self.ships[sid]
            stealth = "stealth" in _skill(ship)
            ok_mask = allowed if stealth else allowed_ns
            seen = set()
            placements = []
            total = 0.0
            for form in ship["forms"]:
                cells = tuple(sorted((int(r), int(c)) for r, c in form))
                if cells in seen:
                    continue
                seen.add(cells)
                h = max(r for r, _ in cells) + 1
                w = max(c for _, c in cells) + 1
                if h > H or w > W:
                    continue
                nh, nw = H - h + 1, W - w + 1
                ok = np.ones((nh, nw), dtype=bool)
                hc = np.zeros((nh, nw), dtype=np.float64)
                touch_u = np.zeros((nh, nw), dtype=bool)
                for r, c in cells:
                    ok &= ok_mask[r:r + nh, c:c + nw]
                    hc += hitm[r:r + nh, c:c + nw]
                    touch_u |= near_u[r:r + nh, c:c + nw]
                # касание чужих раненых: без попаданий внутри размещения недопустимо
                ok &= ~(touch_u & (hc == 0))
                if not ok.any():
                    continue
                ybool = np.zeros((nh, nw), dtype=bool)
                if not stealth:
                    for r, c in cells:
                        ybool |= yes_open[r:r + nh, c:c + nw]
                wgt = ok * (1.0 + self.HIT_BONUS * hc) * np.where(ybool, self.YES_BONUS, 1.0)
                placements.append((cells, nh, nw, wgt))
                total += float(wgt.sum())
            if total <= 0:
                continue
            for cells, nh, nw, wgt in placements:
                p = wgt / total
                for r, c in cells:
                    dens[r:r + nh, c:c + nw] += p
        dens = dens * unknown
        self._dens = dens
        self._dens_sig = sig
        self._dens_turn = self.turn
        return dens

    def _expected_cells(self, dens):
        return dens

    # ----- разведка -----
    def choose_sector(self):
        self._init_turn_state()
        dens = self._density()
        exp_cells = dens.reshape(10, 10, 10, 10).sum(axis=(1, 3))
        recon = np.asarray(self.recon)
        best, best_score = None, -1.0
        for i in range(10):
            for j in range(10):
                if (i, j) in self._used:
                    continue
                if recon[i, j] != -1:
                    continue
                lam = exp_cells[i, j] / 9.0
                p = 1.0 - math.exp(-lam)
                if p <= 0.0 or p >= 1.0:
                    score = 0.0
                else:
                    score = -(p * math.log2(p) + (1 - p) * math.log2(1 - p))
                if score > best_score:
                    best, best_score = (i, j), score
        if best is None:
            # все сектора уже проверены – берём самый плотный
            flat = int(np.argmax(exp_cells))
            best = (flat // 10, flat % 10)
        self._used.add(best)
        return best

    # ----- ядерный удар -----
    def choose_nuke(self):
        self._init_turn_state()
        dens = self._density()
        exp_cells = dens.reshape(10, 10, 10, 10).sum(axis=(1, 3))
        flat = int(np.argmax(exp_cells))
        return (flat // 10, flat % 10)

    # ----- залпы -----
    def choose_salvo(self, ship_ids):
        self._init_turn_state()
        dens = self._density()
        best_id, best_r, best_v = None, None, -1.0
        for sid in ship_ids:
            sk = _skill(self.ships[sid]) if sid in self.ships else ""
            if "main" in sk:
                size = 5
            elif "caliber" in sk:
                size = 3
            else:
                continue
            half = size // 2
            score = np.asarray(box_sum(dens, size, size), dtype=float)
            score[:half, :] = -1.0
            score[100 - half:, :] = -1.0
            score[:, :half] = -1.0
            score[:, 100 - half:] = -1.0
            flat = int(np.argmax(score))
            r, c = flat // 100, flat % 100
            v = score[r, c]
            if v > best_v:
                best_id, best_r, best_v = sid, (r, c), v
        if best_id is None:
            if not ship_ids:
                return None
            sid = ship_ids[0]
            flat = int(np.argmax(dens))
            best_id, best_r = sid, (flat // 100, flat % 100)
            size = 3
        else:
            size = 5 if "main" in _skill(self.ships[best_id]) else 3
        r, c = best_r
        half = size // 2
        r = min(max(r, half), 99 - half)
        c = min(max(c, half), 99 - half)
        self._mark_used_box(r, c, half)
        return (best_id, (r, c))

    def _mark_used_box(self, r, c, half):
        for dr in range(-half, half + 1):
            for dc in range(-half, half + 1):
                self._used.add(("cell", r + dr, c + dc))

    # ----- добивание -----
    def _finish_map(self):
        """Для каждой клетки – доля размещений живых кораблей, накрывающих раненую группу."""
        sea = np.asarray(self.sea)
        unknown = sea == UNKNOWN
        hitm = sea == HIT
        recon = np.asarray(self.recon)
        no_mask = np.kron(recon == 0, np.ones((10, 10), dtype=bool))
        allowed = unknown | hitm
        allowed_ns = allowed & ~no_mask
        hitp = np.pad(hitm, 1)
        H, W = sea.shape
        counts = np.zeros((H, W), dtype=np.float64)
        n_all = 0
        for g in self.wounds():
            group = set((int(p[0]), int(p[1])) for p in g)
            if not group:
                continue
            for sid in self.enemy_alive:
                ship = self.ships[sid]
                stealth = "stealth" in _skill(ship)
                ok_mask = allowed if stealth else allowed_ns
                seen = set()
                for form in ship["forms"]:
                    cells = tuple(sorted((int(r), int(c)) for r, c in form))
                    if cells in seen:
                        continue
                    seen.add(cells)
                    h = max(r for r, _ in cells) + 1
                    w = max(c for _, c in cells) + 1
                    if h > H or w > W or len(cells) < len(group):
                        continue
                    fset = set(cells)
                    # сдвиги, при которых форма накрывает всю группу
                    gr0 = min(r for r, _ in group)
                    gc0 = min(c for _, c in group)
                    for ar, ac in set((gr - fr, gc - fc) for gr, gc in group for fr, fc in cells):
                        if ar < 0 or ac < 0 or ar + h > H or ac + w > W:
                            continue
                        absc = [(ar + fr, ac + fc) for fr, fc in cells]
                        if not group.issubset(set(absc)):
                            continue
                        if any(not ok_mask[r, c] for r, c in absc):
                            continue
                        # касание других раненых
                        bad = False
                        for r in range(-1, h + 1):
                            for c in range(-1, w + 1):
                                if (r, c) in fset:
                                    continue
                                rr, cc = ar + r, ac + c
                                if 0 <= rr < H and 0 <= cc < W and hitm[rr, cc]:
                                    bad = True
                                    break
                            if bad:
                                break
                        if bad:
                            continue
                        new = [(r, c) for r, c in absc if unknown[r, c]]
                        if not new:
                            continue
                        n_all += 1
                        for r, c in new:
                            counts[r, c] += 1.0
        return counts, n_all

    # ----- выстрел -----
    def choose_shot(self):
        self._init_turn_state()
        if self.wounds():
            counts, n_all = self._finish_map()
            if n_all > 0 and counts.max() > 0:
                flat = int(np.argmax(counts + 1e-9 * self.rng.random(counts.shape)))
                return (flat // 100, flat % 100)
            return super().choose_shot()
        dens = self._density().copy()
        for key in self._used:
            if isinstance(key, tuple) and len(key) == 3 and key[0] == "cell":
                rr, cc = key[1], key[2]
                if 0 <= rr < 100 and 0 <= cc < 100:
                    dens[rr, cc] = 0.0
        if dens.max() <= 0:
            return best_cell(np.asarray(self.sea) == UNKNOWN)
        flat = int(np.argmax(dens + 1e-9 * self.rng.random(dens.shape)))
        return (flat // 100, flat % 100)

    # ----- торпеды -----
    def choose_torpedo(self, ship_ids):
        self._init_turn_state()
        if self.turn < 21 or not ship_ids:
            return None
        dens = self._density()
        exp_cells = dens
        best = (-1.0, None)
        for orient in ("row", "column"):
            m = exp_cells if orient == "row" else exp_cells.T
            cs = np.concatenate([np.zeros((m.shape[0], 1)), np.cumsum(m, axis=1)], axis=1)
            win = cs[:, 21:] - cs[:, :-21]  # shape (100, 80)
            flat = int(np.argmax(win))
            r, s = flat // win.shape[1], flat % win.shape[1]
            v = win[r, s]
            if v > best[0]:
                if orient == "row":
                    best = (v, (r, s + 10), "row")
                else:
                    best = (v, (s + 10, r), "column")
        v, center, orient = best
        if v < 8.0:
            return None
        return (ship_ids[0], center, orient)
