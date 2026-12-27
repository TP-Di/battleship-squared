import time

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


def _dilate(m):
    """Расширение булевой маски на соседей по 8 направлениям."""
    d = m.copy()
    d[1:, :] |= m[:-1, :]
    d[:-1, :] |= m[1:, :]
    d2 = d.copy()
    d2[:, 1:] |= d[:, :-1]
    d2[:, :-1] |= d[:, 1:]
    return d2


def _shape_counts(forms, allow, unk):
    """Для одной формы корабля (набор поворотов): сколько размещений проходит
    через каждую клетку и сколько размещений всего.

    allow – клетки (uint8 0/1), которые может занимать корабль;
    unk – клетки без ответа (uint8): размещение обязано содержать хоть одну."""
    cnt = np.zeros((100, 100), dtype=np.int16)
    total = 0
    for offs in forms:
        mr = max(dr for dr, _ in offs)
        mc = max(dc for _, dc in offs)
        hh, ww = 100 - mr, 100 - mc
        valid = np.ones((hh, ww), dtype=np.uint8)
        for dr, dc in offs:
            np.multiply(valid, allow[dr:dr + hh, dc:dc + ww], out=valid)
        n = int(valid.sum())
        if n == 0:
            continue
        total += n
        for dr, dc in offs:
            cnt[dr:dr + hh, dc:dc + ww] += valid
    return cnt.astype(np.float64), total


class Bot(BaseBot):
    """Бот 04: вероятностная карта по оставшимся кораблям противника.

    Для каждого вида живого корабля перебираются все его размещения, которые
    не задевают воду, потопленные и раненые чужие клетки, не лежат в секторах
    с ответом «нет» (кроме stealth) и не касаются чужих кораблей. Вероятность
    клетки – доля размещений через неё (каждый корабль нормирован на число
    своих размещений). Добивание раненых – то же самое, но только для
    размещений, накрывающих всю раненую группу. Ядерные удары – по лучшим
    секторам, торпеды – по лучшей линии."""

    def __init__(self, info, seed):
        super().__init__(info, seed)
        self._cache_key = None
        self._cache = {}
        self._salvo_turn = -1
        self._salvo_taken = set()
        self._salvo_prob = None
        self._torpedoes_used = 0
        self._used = 0.0
        self._fs = None
        self._stale = None
        self._stale_turn = -10

    # ---------- данные, общие для решений ----------
    def _key(self):
        return (self.sea.tobytes(), self.recon.tobytes(), tuple(sorted(self.enemy_alive)))

    def _shapes(self):
        """Уникальные формы живых кораблей с количеством кораблей каждой формы."""
        shapes = {}
        for sid in self.enemy_alive:
            s = self.ships[sid]
            forms = []
            seen = set()
            for f in s['forms']:
                t = tuple(sorted((int(dr), int(dc)) for dr, dc in f))
                if t not in seen:
                    seen.add(t)
                    forms.append(t)
            stealth = s.get('skill') == 'stealth'
            key = (tuple(sorted(forms)), stealth)
            if key in shapes:
                shapes[key][1] += 1
            else:
                shapes[key] = [forms, 1, stealth]
        return list(shapes.values())

    def _recon_ok(self):
        return np.repeat(np.repeat(self.recon != 0, 10, axis=0), 10, axis=1)

    def _search(self):
        """Вероятностная карта неизвестных клеток для поиска."""
        key = self._key()
        if self._cache_key == key and 'search' in self._cache:
            return self._cache['search']
        if self._cache_key != key:
            self._cache_key = key
            self._cache = {}
        unk = self.sea == UNKNOWN
        # если времени процессора уже много, карту можно не пересчитывать каждый ход
        if self._used > 1.5 and self._stale is not None and self.turn - self._stale_turn < 4:
            heat = self._stale * unk
            self._cache['search'] = heat
            return heat
        sea = self.sea
        blocked = _dilate((sea == HIT) | (sea == SUNK))
        allow_norm = (unk & ~blocked & self._recon_ok()).astype(np.uint8)
        allow_stealth = (unk & ~blocked).astype(np.uint8)
        unk8 = unk.astype(np.uint8)
        heat = np.zeros((100, 100))
        for forms, n, stealth in self._shapes():
            allow = allow_stealth if stealth else allow_norm
            cnt, total = _shape_counts(forms, allow, unk8)
            if total:
                heat += n * cnt / total
        self._stale = heat
        self._stale_turn = self.turn
        heat = heat * unk
        self._cache['search'] = heat
        return heat

    def _fstruct(self):
        """Формы всех кораблей, разложенные в массивы (считается один раз за партию)."""
        if self._fs is not None:
            return self._fs
        keys = {}
        flat = []
        for sid in sorted(self.enemy_alive):
            s = self.ships[sid]
            stealth = s.get('skill') == 'stealth'
            forms = []
            seen = set()
            for f in s['forms']:
                t = tuple(sorted((int(dr), int(dc)) for dr, dc in f))
                if t not in seen:
                    seen.add(t)
                    forms.append(t)
            key = (tuple(sorted(forms)), stealth)
            if key not in keys:
                keys[key] = len(keys)
                for t in sorted(forms):
                    flat.append((keys[key], stealth, t))
        nf = len(flat)
        kmax = max(len(t) for _, _, t in flat)
        ext = max(max(max(dr, dc) for dr, dc in t) for _, _, t in flat) + 1
        fr = np.zeros((nf, kmax), dtype=np.int64)
        fc = np.zeros((nf, kmax), dtype=np.int64)
        fm = np.zeros((nf, kmax), dtype=bool)
        lut = np.zeros((nf, ext, ext), dtype=bool)
        fsi = np.zeros(nf, dtype=np.int64)
        fvar = np.zeros(nf, dtype=np.int64)
        for i, (si, stealth, t) in enumerate(flat):
            fsi[i] = si
            fvar[i] = 1 if stealth else 0
            for k, (dr, dc) in enumerate(t):
                fr[i, k] = dr
                fc[i, k] = dc
                fm[i, k] = True
                lut[i, dr, dc] = True
        self._fs = dict(keys=keys, n=len(keys), fr=fr, fc=fc, fm=fm, lut=lut,
                        fsi=fsi, fvar=fvar, ext=ext)
        return self._fs

    def _alive_counts(self, fs):
        cnt = np.zeros(fs['n'])
        for sid in self.enemy_alive:
            s = self.ships[sid]
            stealth = s.get('skill') == 'stealth'
            forms = []
            seen = set()
            for f in s['forms']:
                t = tuple(sorted((int(dr), int(dc)) for dr, dc in f))
                if t not in seen:
                    seen.add(t)
                    forms.append(t)
            key = (tuple(sorted(forms)), stealth)
            if key in fs['keys']:
                cnt[fs['keys'][key]] += 1
        return cnt

    def _finish(self):
        """Вероятность клеток для добивания раненых групп или None."""
        key = self._key()
        if self._cache_key == key and 'finish' in self._cache:
            return self._cache['finish']
        if self._cache_key != key:
            self._cache_key = key
            self._cache = {}
        groups = self.wounds()
        if not groups:
            self._cache['finish'] = None
            return None
        fs = self._fstruct()
        sea = self.sea
        unk = (sea == UNKNOWN)
        recon_ok = self._recon_ok()
        alive = self._alive_counts(fs)
        wf = alive[fs['fsi']]                 # вес каждой формы = число её кораблей
        fr, fc, fm, lut, ext = fs['fr'], fs['fc'], fs['fm'], fs['lut'], fs['ext']
        nf, kmax = fr.shape
        unkf = unk.ravel()
        result = np.zeros(10000)
        found = False
        for g in groups[:4]:
            cells = [(int(x[0]), int(x[1])) for x in g]
            gm = np.zeros((100, 100), dtype=bool)
            for r, c in cells:
                gm[r, c] = True
            blocked = _dilate(((sea == HIT) & ~gm) | (sea == SUNK))
            base = (unk | gm) & ~blocked
            allow = np.stack([(base & recon_ok).ravel(), base.ravel()])  # [норма, stealth]
            gr0, gc0 = cells[0]
            # якоря: первая клетка группы лежит в какой-то клетке формы
            ar = gr0 - fr                      # (nf, kmax)
            ac = gc0 - fc
            cand = fm & (ar >= 0) & (ac >= 0) & (ar + fr.max(axis=1, keepdims=True) < 100) \
                & (ac + fc.max(axis=1, keepdims=True) < 100)
            ok = cand.copy()
            for x, y in cells:
                rr = x - ar
                cc = y - ac
                inb = (rr >= 0) & (cc >= 0) & (rr < ext) & (cc < ext)
                rr2 = np.clip(rr, 0, ext - 1)
                cc2 = np.clip(cc, 0, ext - 1)
                fidx = np.arange(nf)[:, None]
                ok &= inb & lut[fidx, rr2, cc2]
            if not ok.any():
                continue
            fi, ki = np.nonzero(ok)
            ar_v = ar[fi, ki]
            ac_v = ac[fi, ki]
            pr = ar_v[:, None] + fr[fi]        # (n, kmax) клетки размещения
            pc = ac_v[:, None] + fc[fi]
            pm = fm[fi]
            flat = pr * 100 + pc
            var = fs['fvar'][fi][:, None]
            okc = (allow[var, np.where(pm, flat, 0)] | ~pm).all(axis=1)
            hasu = (unkf[np.where(pm, flat, 0)] & pm).any(axis=1)
            good = okc & hasu & (wf[fi] > 0)
            if not good.any():
                continue
            w = wf[fi][good]
            cellsg = np.where(pm[good], flat[good], 0)
            wmat = np.where(pm[good], w[:, None], 0.0)
            acc = np.bincount(cellsg.ravel(), weights=wmat.ravel(), minlength=10000)
            tot = float(w.sum())
            if tot > 0:
                found = True
                result += acc / tot
        result = (result * unkf).reshape(100, 100) if found else None
        self._cache['finish'] = result
        return result

    # ---------- выстрел ----------
    def choose_shot(self):
        t0 = time.process_time()
        try:
            return self._choose_shot()
        finally:
            self._used += time.process_time() - t0

    def _choose_shot(self):
        try:
            fin = self._finish()
            if fin is not None and fin.max() > 0:
                r, c = best_cell(fin)
                return (int(r), int(c))
            heat = self._search()
            rr, cc = np.indices((100, 100))
            lattice = ((rr + 2 * cc) % 3 == 0).astype(float)
            score = heat * (1.0 + 0.2 * lattice)
            score = score + 1e-6 * lattice * (self.sea == UNKNOWN)
            r, c = best_cell(score)
            return (int(r), int(c))
        except Exception:
            return super().choose_shot()

    # ---------- разведка ----------
    def choose_sector(self):
        try:
            heat = self._search()
            sums = self.sector_sum(heat)
            recon = self.recon
            bonus = np.where(recon == -1, 1.0, 0.5)
            r, c = best_cell(sums * bonus)
            return (int(r), int(c))
        except Exception:
            return super().choose_sector()

    def _prob(self):
        """Карта для залпов и торпед: добивание, если есть раненые, иначе поиск."""
        fin = self._finish()
        if fin is not None and fin.max() > 0:
            return fin
        return self._search()

    # ---------- ядерный удар ----------
    def choose_nuke(self):
        try:
            heat = self._search()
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
                self._salvo_prob = None
            if self._salvo_prob is None:
                self._salvo_prob = self._prob()
            heat = self._salvo_prob * (self.sea == UNKNOWN)
            boxes = {}
            best = None
            for sid in ship_ids:
                skill = self.ships[sid]['skill']
                k = 5 if skill == 'main_caliber' else 3
                if k not in boxes:
                    box = _box(heat, k)
                    for (r, c) in self._salvo_taken:
                        box[max(0, r - 2):r + 3, max(0, c - 2):c + 3] = -1.0
                    boxes[k] = box
                box = boxes[k]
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
            heat = self._prob()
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
            # ожидаемое число попаданий в линии должно быть заметным
            if val < 0.5:
                return None
            self._torpedoes_used += 1
            return (ship_ids[0], centre, orient)
        except Exception:
            return super().choose_torpedo(ship_ids)
