/* Бот: перенос src/seabattle/bot.py. Видит только свои корабли и объявленные события. */
'use strict';
(root => {
  const Sea = root.Sea || require('./engine.js').Sea;
  const STALE = 20, EVIDENCE = 0.5, DOUBT = 0.1;

  const styles = cfg => {
    const n = cfg.board_size, k = cfg.sector_size, regions = {
      'по краям поля': (e, l) => e < n / 10, 'в центре поля': (e, l) => e >= n / 4,
      'по границам секторов': (e, l) => l < 2, 'внутри секторов': (e, l) => l >= 2,
      'в верхней половине': (e, l, r) => r < n / 2, 'в нижней половине': (e, l, r) => r >= n / 2,
      'в левой половине': (e, l, r, c) => c < n / 2, 'в правой половине': (e, l, r, c) => c >= n / 2};
    const out = [['случайно', new Float64Array(n * n).fill(1)]];
    for (const [name, test] of Object.entries(regions)) {
      const map = new Float64Array(n * n);
      let inside = 0;
      for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
        const e = Math.min(r, c, n - 1 - r, n - 1 - c), l = Math.min(r % k, k - 1 - r % k, c % k, k - 1 - c % k);
        if (test(e, l, r, c)) { map[r * n + c] = 1; inside++; }
      }
      inside /= n * n;
      const share = inside + 0.6 * (1 - inside);
      out.push([name, map.map(v => v ? share / inside : (1 - share) / (1 - inside))]);
    }
    return out;
  };
  const rectangles = cells => {
    const key = (r, c) => r * 100 + c, rest = new Set(cells.map(([r, c]) => key(r, c))), out = [];
    while (rest.size) {
      const first = Math.min(...rest), r = Math.floor(first / 100), c = first % 100;
      let w = 1, h = 1;
      while (rest.has(key(r, c + w))) w++;
      const full = i => { for (let j = 0; j < w; j++) if (!rest.has(key(r + i, c + j))) return false; return true; };
      while (full(h)) h++;
      for (let i = 0; i < h; i++) for (let j = 0; j < w; j++) rest.delete(key(r + i, c + j));
      out.push([r, c, h, w]);
    }
    return out;
  };

  class Model {
    constructor(fleet, cfg, strategy) {
      this.cfg = cfg;
      const n = this.n = cfg.board_size, groups = new Map();
      const bonus = {main_caliber: strategy.guns, caliber: strategy.guns, aviation: strategy.carriers};
      this.value = Object.fromEntries(fleet.map(s => [s.id, Math.exp(strategy.size * Math.log(s.area) + (bonus[s.skill] || 0))]));
      for (const s of fleet) {
        const armored = s.skill === 'armor', stealth = s.skill === 'stealth';
        const key = s.orientations.map(o => JSON.stringify(o)).sort().join('|') + armored + stealth;
        if (!groups.has(key)) groups.set(key, {ids: [], armored, stealth, forms: s.orientations.map(o => ({
          cells: o, h: Math.max(...o.map(c => c[0])) + 1, w: Math.max(...o.map(c => c[1])) + 1, rects: rectangles(o)}))});
        groups.get(key).ids.push(s.id);
      }
      this.classes = [...groups.values()];
      const pad = this.pad = Math.max(...fleet.flatMap(s => s.cells.flat())) + 1, W = this.W = n + 2 * pad, size = W * W;
      const flags = () => new Uint8Array(size);
      this.water = flags().fill(1);
      for (let x = 0; x < n * n; x++) this.water[this.at(x)] = 0;
      this.armorOnly = flags(); this.ricochet = flags(); this.stealthOnly = flags();
      this.known = flags(); this.hit = flags(); this.near = flags();
      for (const c of this.classes) for (const f of c.forms) f.flat = f.cells.map(([r, k]) => r * W + k);
      const m = this.m = n / cfg.sector_size;
      this.sectorYes = new Uint8Array(m * m); this.reconDone = new Uint8Array(m * m);
      this.sunk = new Set(); this.suspects = [];
      this.ring = [-W - 1, -W, -W + 1, -1, 1, W - 1, W, W + 1];
      const st = styles(cfg);
      this.styleNames = st.map(s => s[0]); this.styles = st.map(s => s[1]); this.reading = strategy.reading > 0;
      this.styleLog = st.map((_, i) => Math.log((i ? strategy.reading / (st.length - 1) : 1 - strategy.reading) + 1e-300));
      this.localStale = true; this.stale = STALE; this.presence = null; this.chance = null; this.worthStale = true;
    }
    at(x) { return (Math.floor(x / this.n) + this.pad) * this.W + x % this.n + this.pad; }
    back(p) { return (Math.floor(p / this.W) - this.pad) * this.n + p % this.W - this.pad; }
    alive(c) { return c.ids.filter(id => !this.sunk.has(id)); }

    styleWeights() {
      const top = Math.max(...this.styleLog), w = this.styleLog.map(v => Math.exp(v - top)), sum = w.reduce((a, b) => a + b, 0);
      return w.map(v => v / sum);
    }
    learnRecon(sector, found) {
      if (!this.reading || !this.chance) return;
      this.styles.forEach((_, i) => {
        const e = Math.min(Math.max(this.sectorEven[i][sector], 1e-9), 5);
        this.styleLog[i] += EVIDENCE * (found ? Math.log(1 - Math.exp(-e)) : -e);
      });
    }
    learnShot(missed, fresh) {
      if (!this.reading || !this.chance) return;
      const weight = EVIDENCE / Math.max(Math.sqrt(missed.length), 1), fresher = fresh.filter(p => !this.near[p] && !this.known[p]);
      this.styles.forEach((map, i) => {
        let sum = 0;
        for (const p of missed) {
          const c = Math.min(this.chance[p], 0.3);
          sum += Math.log(Math.max(1 - c * map[this.back(p)] / this.styleNorm[i], 1e-3) / (1 - c));
        }
        this.styleLog[i] += weight * sum;
        if (fresher.length) this.styleLog[i] += EVIDENCE * Math.log(fresher.reduce((a, p) => a + map[this.back(p)], 0) / fresher.length / this.styleNorm[i]);
      });
    }
    recon(sector, found) {
      if (!this.reconDone[sector]) this.learnRecon(sector, found);
      const cells = Sea.sectorCells(sector, this.cfg).map(x => this.at(x));
      if (found) this.sectorYes[sector] = cells.some(p => this.known[p]) ? 0 : 1;
      else { this.sectorYes[sector] = 0; cells.forEach(p => { this.stealthOnly[p] = 1; }); }
      this.reconDone[sector] = 1; this.localStale = true;
    }
    shot(e) {
      const fresh = e.hits.map(x => this.at(x)), hits = new Set(fresh), cells = e.zone.map(x => this.at(x));
      const missed = cells.filter(p => !this.known[p] && !this.water[p] && !hits.has(p));
      if (!e.ricochet) this.learnShot(missed, fresh);
      if (e.ricochet) {
        cells.forEach(p => { this.ricochet[p] = 1; });
        missed.forEach(p => { this.armorOnly[p] = 1; });
        if (missed.length) this.suspects.push(missed);
      } else missed.forEach(p => { this.water[p] = 1; });
      this.stale += missed.length;
      for (const p of fresh) { this.known[p] = this.hit[p] = 1; this.ring.forEach(d => { this.near[p + d] = 1; }); }
      e.hits.forEach(x => { this.sectorYes[Sea.sectorOf(x, this.cfg)] = 0; });
      for (const s of e.sunk) this.sink(s);
      this.suspects = this.suspects.filter(g => !g.some(p => this.known[p]) && !g.every(p => this.water[p]));
      this.localStale = true;
    }
    sink({id, cells}) {
      this.sunk.add(id);
      const ps = cells.map(x => this.at(x)), gone = new Set(ps);
      for (const p of ps) { this.known[p] = this.hit[p] = 0; this.water[p] = 1; this.ring.forEach(d => { this.water[p + d] = 1; }); }
      this.near.fill(0);
      this.known.forEach((v, p) => { if (v) this.ring.forEach(d => { this.near[p + d] = 1; }); });
      if (this.classes.some(c => c.armored && c.ids.includes(id))) this.suspects = this.suspects.filter(g => !g.some(p => gone.has(p)));
      this.stale = STALE; this.worthStale = true;
    }
    repaired(cells) { cells.forEach(x => { this.hit[this.at(x)] = 0; }); this.localStale = true; }

    updateWorth() {
      const w = this.classes.map(c => { const a = this.alive(c); return a.length ? a.reduce((s, id) => s + this.value[id], 0) / a.length : 0; });
      const top = Math.max(...w, 1e-12);
      this.worth = w.map(v => v / top); this.worthStale = false;
    }
    components() {
      const seen = new Uint8Array(this.W * this.W), out = [];
      this.known.forEach((v, p) => {
        if (!v || seen[p]) return;
        const group = [p]; seen[p] = 1;
        for (let i = 0; i < group.length; i++) for (const d of this.ring) {
          const q = group[i] + d;
          if (this.known[q] && !seen[q]) { seen[q] = 1; group.push(q); }
        }
        out.push(group.sort((a, b) => a - b));
      });
      return out;
    }
    /* Перебирает допустимые положения через опорные клетки; use(смещения, начало, вес, класс). */
    placements(anchors, armoredOnly, use) {
      const {water, armorOnly, stealthOnly} = this;
      this.classes.forEach((c, ci) => {
        const count = this.alive(c).length;
        if (!count || armoredOnly && !c.armored) return;
        for (const f of c.forms) for (const a of anchors) next: for (const shift of f.flat) {
          const start = a - shift;
          for (const d of f.flat) {
            const p = start + d;
            if (water[p] || !c.armored && armorOnly[p] || !c.stealth && stealthOnly[p]) continue next;
          }
          use(f.flat, start, count / c.forms.length, ci);
        }
      });
    }
    updateLocal() {
      const size = this.W * this.W;
      if (this.worthStale) this.updateWorth();
      this.local = new Float64Array(size); this.found = new Float64Array(this.classes.length);
      const collect = (anchors, armoredOnly, weigh) => {
        const density = new Map(), byClass = new Float64Array(this.classes.length);
        let total = 0;
        this.placements(anchors, armoredOnly, (flat, start, weight, ci) => {
          const w = weigh(flat, start, ci) * weight;
          if (!w) return;
          total += w; byClass[ci] += w;
          for (const d of flat) density.set(start + d, (density.get(start + d) || 0) + w * this.worth[ci]);
        });
        if (!total) return;
        density.forEach((v, p) => { this.local[p] += v / total; });
        byClass.forEach((v, i) => { this.found[i] += v / total; });
      };
      const member = new Uint8Array(size);
      for (const group of this.components()) {
        group.forEach(p => { member[p] = 1; });
        collect([group[0]], false, (flat, start, ci) => {
          let inside = 0, struck = 0, pierced = !this.classes[ci].armored;
          for (const d of flat) { const p = start + d; inside += member[p]; struck += this.hit[p]; if (this.ricochet[p]) pierced = true; }
          return inside === group.length && struck < flat.length && pierced ? 1 : 0;
        });
        group.forEach(p => { member[p] = 0; });
      }
      for (const group of this.suspects) {
        const anchors = group.filter(p => !this.water[p]);
        anchors.forEach(p => { member[p] = 1; });
        collect(anchors, true, (flat, start) => {
          let repeats = 0;
          for (const d of flat) { const p = start + d; if (this.known[p] || this.near[p]) return 0; repeats += member[p]; }
          return 1 / repeats;
        });
        anchors.forEach(p => { member[p] = 0; });
      }
      this.localStale = false;
    }
    updateSearch() {
      const {n, W, pad, m} = this, k = this.cfg.sector_size, N = n + 1, tables = {};
      if (this.worthStale) this.updateWorth();
      const diff = new Float64Array(N * N), hidden = new Float64Array(N * N);
      let area = 0, touches = 0, plain = 0;
      this.classes.forEach((c, ci) => {
        const expected = this.alive(c).length - this.found[ci];
        if (expected <= 1e-9) return;
        const key = `${c.armored}${c.stealth}`;
        if (!tables[key]) {
          const t = tables[key] = new Int32Array(N * N);
          for (let r = 0; r < n; r++) for (let x = 0, sum = 0; x < n; x++) {
            const p = (r + pad) * W + x + pad;
            sum += this.water[p] || !c.armored && this.armorOnly[p] || !c.stealth && this.stealthOnly[p] || this.known[p] || this.near[p] ? 1 : 0;
            t[(r + 1) * N + x + 1] = t[r * N + x + 1] + sum;
          }
        }
        const t = tables[key], valid = [];
        for (const f of c.forms) {
          const rects = f.rects.map(([r, x, h, w]) => { const o = r * N + x; return [o, o + w, o + h * N, o + h * N + w]; });
          for (let r = 0; r <= n - f.h; r++) next: for (let x = 0; x <= n - f.w; x++) {
            const o = r * N + x;
            for (const q of rects) if (t[o + q[3]] - t[o + q[1]] - t[o + q[2]] + t[o + q[0]]) continue next;
            valid.push(o, rects);
          }
        }
        if (!valid.length) return;
        const worth = this.worth[ci], cells = c.forms[0].cells.length, add = expected / (valid.length / 2) * worth;
        area += expected * cells * worth; plain += expected * cells;
        touches += expected * (1 + (c.forms[0].h - 1) / k) * (1 + (c.forms[0].w - 1) / k);
        const target = c.stealth ? hidden : diff;
        for (let i = 0; i < valid.length; i += 2) for (const q of valid[i + 1]) {
          const o = valid[i];
          target[o + q[0]] += add; target[o + q[1]] -= add; target[o + q[2]] -= add; target[o + q[3]] += add;
        }
      });
      const sum = d => {
        const out = new Float64Array(n * n), col = new Float64Array(n);
        for (let r = 0; r < n; r++) for (let x = 0, run = 0; x < n; x++) { col[x] += d[r * N + x]; run += col[x]; out[r * n + x] = Math.max(run, 0); }
        return out;
      };
      const base = sum(diff), extra = sum(hidden), size = W * W;
      const perTouch = touches ? area / touches : 1;
      if (this.reading) {
        // Карта без учёта манеры: от неё отсчитываются все манеры.
        const share = area ? plain / area : 0, w = this.styleWeights();
        const total = Math.max(base.reduce((a, v) => a + v, 0) * share, 1e-12);
        this.chance = new Float64Array(size);
        base.forEach((v, x) => { this.chance[this.at(x)] = v * share; });
        this.styleNorm = this.styles.map(map => Math.max(base.reduce((a, v, x) => a + v * share * map[x], 0) / total, 1e-9));
        this.sectorEven = this.styles.map((map, i) => {
          const out = new Float64Array(m * m);
          base.forEach((v, x) => { out[Sea.sectorOf(x, this.cfg)] += v * share * map[x]; });
          return out.map(v => v / this.styleNorm[i] / (perTouch * (area ? share : 1)));
        });
        if (w[0] < DOUBT) base.forEach((v, x) => { let f = 0; for (let i = 0; i < w.length; i++) f += w[i] / this.styleNorm[i] * this.styles[i][x]; base[x] = v * f; });
      }
      const mass = new Float64Array(m * m);
      base.forEach((v, x) => { mass[Sea.sectorOf(x, this.cfg)] += v; });
      const touching = mass.map(v => v / perTouch);
      this.presence = touching.map(v => 1 - Math.exp(-v)); this.promise = mass;
      this.search = new Float64Array(size);
      base.forEach((v, x) => {
        const s = Sea.sectorOf(x, this.cfg);
        this.search[this.at(x)] = v * (this.sectorYes[s] && touching[s] > 1e-9 ? 1 / Math.max(this.presence[s], 0.02) : 1) + extra[x];
      });
      this.stale = 0; this.reconDone.fill(0);
    }
    refresh() {
      if (this.localStale) this.updateLocal();
      if (this.stale >= STALE || this.reconDone.some(v => v)) this.updateSearch();
    }
    probabilities() {
      this.refresh();
      return Float64Array.from({length: this.n ** 2}, (_, x) => {
        const p = this.at(x);
        if (this.water[p] || this.hit[p]) return 0;
        if (this.known[p]) return 1;
        const local = Math.min(this.local[p], 1);
        return Math.min(local + (this.near[p] ? 0 : (1 - local) * this.search[p]), 1);
      });
    }
    targets() {
      this.refresh();
      let any = false;
      const out = Float64Array.from({length: this.n ** 2}, (_, x) => {
        const p = this.at(x), v = this.water[p] || this.hit[p] ? 0 : this.known[p] ? 1 : Math.min(this.local[p], 1);
        if (v) any = true;
        return v;
      });
      return any ? out : null;
    }
    reconGain() {
      if (!this.presence || !this.reconDone.some(v => v)) { this.stale = STALE; this.refresh(); }
      const plain = new Uint8Array(this.m ** 2);
      this.known.forEach((v, p) => { if (v && !this.stealthOnly[p]) plain[Sea.sectorOf(this.back(p), this.cfg)] = 1; });
      return Array.from(this.presence, (v, s) => {
        const p = Math.min(Math.max(this.reconDone[s] ? 0 : plain[s] || this.sectorYes[s] ? 1 : v, 1e-12), 1 - 1e-12);
        return -(p * Math.log2(p) + (1 - p) * Math.log2(1 - p));
      });
    }
  }

  const zoneSums = (value, n, h, w) => {
    const N = n + 1, t = new Float64Array(N * N), out = new Float64Array(n * n);
    for (let r = 0; r < n; r++) for (let c = 0, s = 0; c < n; c++) { s += value[r * n + c]; t[(r + 1) * N + c + 1] = t[r * N + c + 1] + s; }
    for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
      const a = Math.max(r - (h >> 1), 0) * N, b = Math.min(r + (h >> 1) + 1, n) * N, l = Math.max(c - (w >> 1), 0), e = Math.min(c + (w >> 1) + 1, n);
      out[r * n + c] = t[b + e] - t[a + e] - t[b + l] + t[a + l];
    }
    return out;
  };

  class Bot {
    constructor(fleet, cfg, side, ownBoard, rnd, strategy) {
      this.fleet = fleet; this.cfg = cfg; this.side = side; this.own = ownBoard; this.strategy = strategy;
      this.byId = Object.fromEntries(fleet.map(s => [s.id, s]));
      this.model = new Model(fleet, cfg, strategy); this.turn = 0;
      this.noise = Float64Array.from({length: cfg.board_size ** 2}, () => rnd() * 1e-6);
      this.sectorNoise = Array.from({length: this.model.m ** 2}, () => rnd() * 1e-6);
    }
    observe(e) {
      if (e.type === 'turn' && e.side === this.side) this.turn = e.turn;
      else if (e.type === 'recon' && e.side === this.side) this.model.recon(e.sector, e.found);
      else if (e.type === 'shot' && e.side === this.side) this.model.shot(e);
      else if (e.type === 'repair' && e.side !== this.side) this.model.repaired(e.cells);
    }
    best(value, kind, axis) {
      const [h, w] = Sea.extent(kind, this.cfg, axis), sums = h * w === 1 ? value : zoneSums(value, this.cfg.board_size, h, w);
      let cell = 0;
      for (let x = 1; x < sums.length; x++) if (sums[x] + this.noise[x] > sums[cell] + this.noise[cell]) cell = x;
      return {cell, gain: sums[cell]};
    }
    bestSector(gain) {
      let best = 0;
      gain.forEach((v, s) => { if (v + this.sectorNoise[s] > gain[best] + this.sectorNoise[best]) best = s; });
      return best;
    }
    decide(q) {
      const m = this.model, s = this.strategy;
      if (q.kind === 'skill') return q.ready[0];   // ожидание теряет перезарядку
      if (q.kind === 'sector') {
        const gain = m.reconGain();
        return this.bestSector(s.recon_cells ? gain.map((v, i) => v * Math.exp(s.recon_cells * Math.log(m.promise[i] + 0.1))) : gain);
      }
      if (q.kind === 'nuke') {
        const gain = new Array(m.m ** 2).fill(0);
        m.probabilities().forEach((v, x) => { gain[Sea.sectorOf(x, this.cfg)] += v; });
        return this.bestSector(gain);
      }
      if (q.kind === 'shot') return this.best(m.targets() || m.probabilities(), 'normal').cell;
      if (q.kind === 'salvo') return {ship: q.ships[0], center: this.best(m.probabilities(), this.byId[q.ships[0]].skill).cell};
      if (q.kind === 'last_word') return this.best(m.probabilities(), 'last_word').cell;
      if (q.kind === 'torpedo') {
        const value = m.probabilities(), [a, b] = ['row', 'column'].map(axis => ({...this.best(value, 'torpedo', axis), axis}));
        const top = b.gain > a.gain ? b : a;
        return top.gain < s.torpedo_gain && this.turn < s.torpedo_late ? null : {ship: q.ships[0], center: top.cell, axis: top.axis};
      }
      if (q.kind === 'repair') {
        let best = null;
        for (const [id, hits] of this.own.damaged()) {
          if (hits.length < this.cfg.repair_cells) continue;
          const ship = this.byId[id], urgent = ship.area - hits.length <= s.repair_left || ship.skill === 'repair' || this.turn >= s.repair_late;
          if (urgent && (!best || ship.area > best.area)) best = {area: ship.area, cells: hits.slice(0, this.cfg.repair_cells)};
        }
        return best && best.cells;
      }
      throw new Error('Неизвестный запрос: ' + q.kind);
    }
  }
  /* Лучшая по вкусу стратегии из нескольких случайных расстановок. */
  const placeFleet = (fleet, cfg, rnd, strategy, candidates = 12) => {
    if (!strategy.placement && !strategy.edges) return Sea.place(fleet, cfg, rnd);
    const middle = (cfg.board_size - 1) / 2, list = Array.from({length: candidates}, () => {
      const p = Sea.place(fleet, cfg, rnd), cells = Object.values(p).flat();
      return {p, sectors: new Set(cells.map(x => Sea.sectorOf(x, cfg))).size,
        edges: cells.reduce((a, x) => a + Math.max(Math.abs(Math.floor(x / cfg.board_size) - middle), Math.abs(x % cfg.board_size - middle)), 0) / cells.length};
    });
    const scale = key => {
      const v = list.map(b => b[key]), mean = v.reduce((a, b) => a + b) / v.length, sd = Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / v.length) + 1e-9;
      return v.map(x => (x - mean) / sd);
    };
    const a = scale('sectors'), b = scale('edges'), score = list.map((_, i) => strategy.placement * a[i] + strategy.edges * b[i]);
    return list[score.indexOf(Math.max(...score))].p;
  };
  root.SeaBot = {Model, Bot, placeFleet, styles};
})(typeof module === 'object' ? module.exports : window);
