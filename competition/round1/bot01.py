import numpy as np
from seabattle.botkit import BaseBot, UNKNOWN, WATER, HIT, SUNK, best_cell, box_sum


def _forms(info):
    if isinstance(info, dict):
        return info["forms"]
    return info.forms


def _skill(info):
    if isinstance(info, dict):
        return str(info.get("skill"))
    return str(info.skill)


class Bot(BaseBot):
    """Плотность вероятности: для каждого живого корабля перебираем все
    положения (формы x сдвиги), которые не задевают известную воду и
    потопленные клетки. Клетка получает вес, равный числу допустимых
    положений, покрывающих её. Положения, накрывающие неподбитые попадания,
    весят сильнее, поэтому раненые добиваются тем же механизмом."""

    HIT_WEIGHT = 40.0
    REFRESH = 8

    def __init__(self, info, seed):
        super().__init__(info, seed)
        self._cache = None

    def _density(self):
        sea = np.asarray(self.sea)
        key = (int(np.count_nonzero(sea == SUNK)), tuple(self.enemy_alive))
        turn = int(self.turn)
        cache = self._cache
        if cache is not None and cache[0] == key and turn - cache[1] < self.REFRESH:
            return cache[2]
        heat = self._compute_density(sea)
        self._cache = (key, turn, heat)
        return heat

    def _compute_density(self, sea):
        n = sea.shape[0]
        free = (sea == UNKNOWN) | (sea == HIT)
        hit = (sea == HIT)
        heat = np.zeros((n, n), dtype=np.float32)
        # живые корабли одинаковой формы считаем одним пакетом
        groups = {}
        for sid in self.enemy_alive:
            key = tuple(sorted(tuple(sorted((int(r), int(c)) for r, c in f))
                               for f in _forms(self.ships[sid])))
            groups[key] = groups.get(key, 0) + 1
        for forms, count in groups.items():
            for cells in set(forms):
                h = max(r for r, _ in cells) + 1
                w = max(c for _, c in cells) + 1
                if h > n or w > n:
                    continue
                mh, mw = n - h + 1, n - w + 1
                valid = np.ones((mh, mw), dtype=bool)
                touch = np.zeros((mh, mw), dtype=bool)
                for dr, dc in cells:
                    valid &= free[dr:dr + mh, dc:dc + mw]
                    touch |= hit[dr:dr + mh, dc:dc + mw]
                if not valid.any():
                    continue
                weight = valid * ((1.0 + self.HIT_WEIGHT * touch) * count)
                for dr, dc in cells:
                    heat[dr:dr + mh, dc:dc + mw] += weight
        return heat

    def _unknown_heat(self, heat):
        sea = np.asarray(self.sea)
        return np.where(sea == UNKNOWN, heat, 0.0)

    def choose_shot(self):
        heat = self._density()
        sea = np.asarray(self.sea)
        unknown = sea == UNKNOWN
        score = np.where(unknown, heat, -1.0)
        # добивание: соседи неподбитых попаданий в приоритете
        hits = np.argwhere(sea == HIT)
        if len(hits):
            near = np.zeros(sea.shape, dtype=bool)
            near[np.clip(hits[:, 0] - 1, 0, None), hits[:, 1]] = True
            near[np.minimum(hits[:, 0] + 1, sea.shape[0] - 1), hits[:, 1]] = True
            near[hits[:, 0], np.clip(hits[:, 1] - 1, 0, None)] = True
            near[hits[:, 0], np.minimum(hits[:, 1] + 1, sea.shape[1] - 1)] = True
            cand = near & unknown
            if cand.any():
                score = np.where(cand, 1e9 + heat, score)
        score = score + self.rng.random(score.shape) * 1e-6
        r, c = np.unravel_index(np.argmax(score), score.shape)
        return int(r), int(c)

    def choose_salvo(self, ship_ids):
        heat = self._unknown_heat(self._density())
        sid = ship_ids[0]
        for s in ship_ids:
            if "main" in _skill(self.ships[s]):
                sid = s
                break
        size = 5 if "main" in _skill(self.ships[sid]) else 3
        box = box_sum(heat, size, size)
        return sid, best_cell(box)

    def choose_nuke(self):
        heat = self._unknown_heat(self._density())
        sectors = heat.reshape(10, 10, 10, 10).sum(axis=(1, 3))
        r, c = np.unravel_index(np.argmax(sectors), sectors.shape)
        return int(r), int(c)

    def choose_sector(self):
        heat = self._unknown_heat(self._density())
        sectors = heat.reshape(10, 10, 10, 10).sum(axis=(1, 3))
        recon = np.asarray(self.recon)
        score = np.where(recon == -1, sectors, -1.0)
        r, c = np.unravel_index(np.argmax(score), score.shape)
        return int(r), int(c)
