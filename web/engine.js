/* Правила «Морского боя 100×100». Перенос src/seabattle/{fleet,board,rules}.py.
   Решения запрашиваются генератором play(): он отдаёт запрос и ждёт ответ. */
'use strict';
(root => {
  const normalize = cells => {
    const r0 = Math.min(...cells.map(c => c[0])), c0 = Math.min(...cells.map(c => c[1]));
    return cells.map(([r, c]) => [r - r0, c - c0]).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  };
  const orientations = cells => {
    const found = new Map();
    let cur = cells;
    for (let i = 0; i < 4; i++) {
      cur = normalize(cur.map(([r, c]) => [c, -r]));
      for (const form of [cur, normalize(cur.map(([r, c]) => [r, -c]))]) found.set(JSON.stringify(form), form);
    }
    return [...found.values()];
  };
  const prepareFleet = list => list.map(s => {
    const cells = [];
    s.shape.split('/').forEach((row, r) => [...row].forEach((ch, c) => { if (ch === '#') cells.push([r, c]); }));
    return {...s, cells, area: cells.length, orientations: orientations(cells)};
  });
  const random = seed => () => {            // mulberry32
    seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const neighbours = (cell, n) => {
    const r = Math.floor(cell / n), c = cell % n, out = [];
    for (let i = Math.max(r - 1, 0); i <= Math.min(r + 1, n - 1); i++)
      for (let j = Math.max(c - 1, 0); j <= Math.min(c + 1, n - 1); j++)
        if (i !== r || j !== c) out.push(i * n + j);
    return out;
  };
  const sectorOf = (cell, cfg) => {
    const n = cfg.board_size, k = cfg.sector_size;
    return Math.floor(Math.floor(cell / n) / k) * (n / k) + Math.floor(cell % n / k);
  };
  const sectorCells = (sector, cfg) => {
    const n = cfg.board_size, k = cfg.sector_size, m = n / k, out = [];
    const r0 = Math.floor(sector / m) * k, c0 = sector % m * k;
    for (let r = r0; r < r0 + k; r++) for (let c = c0; c < c0 + k; c++) out.push(r * n + c);
    return out;
  };
  const extent = (kind, cfg, axis) => {
    if (kind === 'torpedo') return axis === 'row' ? [1, cfg.torpedo_length] : [cfg.torpedo_length, 1];
    const side = {normal: 1, caliber: cfg.caliber_size, main_caliber: cfg.main_caliber_size,
      last_word: cfg.last_word_size}[kind];
    return [side, side];
  };
  const shotZone = (kind, center, cfg, axis) => {
    if (kind === 'nuke') return sectorCells(sectorOf(center, cfg), cfg);
    const n = cfg.board_size, [h, w] = extent(kind, cfg, axis), r = Math.floor(center / n), c = center % n;
    const dr = h >> 1, dc = w >> 1, out = [];
    for (let i = Math.max(r - dr, 0); i <= Math.min(r + dr, n - 1); i++)
      for (let j = Math.max(c - dc, 0); j <= Math.min(c + dc, n - 1); j++) out.push(i * n + j);
    return out;
  };

  /* Тайное поле. Противнику доступны только ответы recon() и shot(). */
  class Board {
    constructor(fleet, cfg, placement, mines) {
      this.fleet = fleet; this.cfg = cfg; this.placement = placement; this.mines = mines;
      this.byId = Object.fromEntries(fleet.map(s => [s.id, s]));
      const problem = Board.problem(fleet, cfg, placement, mines);
      if (problem) throw new Error(problem);
      this.grid = new Map();
      for (const [id, cells] of Object.entries(placement)) cells.forEach(x => this.grid.set(x, +id));
      this.hits = new Set(); this.sunk = new Set(); this.liveMines = new Set(mines);
      this.armor = new Set(fleet.filter(s => s.skill === 'armor').map(s => s.id));
      this.left = Object.fromEntries(Object.entries(placement).map(([id, c]) => [id, c.length]));
    }
    static problem(fleet, cfg, placement, mines) {
      const n = cfg.board_size, grid = new Map(), real = x => Number.isInteger(x) && x >= 0 && x < n * n;
      if (Object.keys(placement).length > fleet.length || ![...Object.values(placement).flat(), ...mines].every(real)) return 'Расстановка выходит за поле';
      for (const s of fleet) {
        const cells = placement[s.id];
        if (!cells) return `«${s.name}» не расставлен`;
        const form = JSON.stringify(normalize(cells.map(x => [Math.floor(x / n), x % n])));
        if (!s.orientations.some(o => JSON.stringify(o) === form)) return `«${s.name}»: неверная форма`;
        for (const x of cells) { if (grid.has(x)) return 'Корабли пересекаются'; grid.set(x, s.id); }
      }
      for (const [x, id] of grid) if (neighbours(x, n).some(y => grid.has(y) && grid.get(y) !== id)) return 'Корабли касаются';
      if (new Set(mines).size !== cfg.mine_count || mines.some(x => grid.has(x))) return 'Мины ставят на пустую воду';
      return null;
    }
    recon(sector) {
      return sectorCells(sector, this.cfg).some(x => {
        const id = this.grid.get(x);
        return id && !this.sunk.has(id) && this.byId[id].skill !== 'stealth';
      });
    }
    shot(zone) {
      const layer = this.fleet.find(s => s.skill === 'mines');
      const minesActive = !this.sunk.has(layer.id), covered = new Map();
      for (const x of zone) {
        const id = this.grid.get(x);
        if (id) covered.has(id) ? covered.get(id).push(x) : covered.set(id, [x]);
      }
      const answer = {hits: [], sunk: [], ricochet: false, mine: false};
      for (const [id, cells] of covered) {
        if (this.armor.delete(id)) { answer.ricochet = true; continue; }
        const fresh = cells.filter(x => !this.hits.has(x));
        if (!fresh.length) continue;
        fresh.forEach(x => { this.hits.add(x); answer.hits.push(x); });
        this.left[id] -= fresh.length;
        if (!this.left[id]) { this.sunk.add(id); answer.sunk.push({id, cells: this.placement[id].slice()}); }
      }
      answer.hits.sort((a, b) => a - b);
      if (minesActive) for (const x of zone) if (this.liveMines.delete(x)) answer.mine = true;
      return answer;
    }
    damaged() {
      const out = new Map();
      for (const x of [...this.hits].sort((a, b) => a - b)) {
        const id = this.grid.get(x);
        if (!this.sunk.has(id)) out.has(id) ? out.get(id).push(x) : out.set(id, [x]);
      }
      return out;
    }
    repair(cells) { cells.forEach(x => this.hits.delete(x)); this.left[this.grid.get(cells[0])] += cells.length; }
  }

  const place = (fleet, cfg, rnd) => {
    const n = cfg.board_size, pick = k => Math.floor(rnd() * k);
    for (;;) {
      const blocked = new Uint8Array(n * n), placement = {};
      const ok = [...fleet].sort((a, b) => b.area - a.area).every(s => {
        for (let t = 0; t < 2000; t++) {
          const form = s.orientations[pick(s.orientations.length)];
          const h = Math.max(...form.map(c => c[0])) + 1, w = Math.max(...form.map(c => c[1])) + 1;
          const r0 = pick(n - h + 1), c0 = pick(n - w + 1), cells = form.map(([r, c]) => (r0 + r) * n + c0 + c);
          if (cells.some(x => blocked[x])) continue;
          placement[s.id] = cells;
          cells.forEach(x => { blocked[x] = 1; neighbours(x, n).forEach(y => { blocked[y] = 1; }); });
          return true;
        }
        return false;
      });
      if (ok) return placement;
    }
  };
  const layMines = (cfg, placement, rnd) => {
    const ships = new Set(Object.values(placement).flat()), mines = new Set();
    while (mines.size < cfg.mine_count) {
      const x = Math.floor(rnd() * cfg.board_size ** 2);
      if (!ships.has(x)) mines.add(x);
    }
    return [...mines].sort((a, b) => a - b);
  };

  const SKILLS = ['recon', 'nuke', 'salvo', 'torpedo'];
  /* Партия. records[s] – объявленный ущерб флота стороны s.
     Если чужого поля нет (boards[s] === null), ответы за оба поля запрашиваются у их владельцев. */
  class Game {
    constructor(fleet, cfg, boards, onEvent) {
      this.fleet = fleet; this.cfg = cfg; this.boards = boards; this.emit = onEvent;
      this.byId = Object.fromEntries(fleet.map(s => [s.id, s]));
      this.records = [0, 1].map(() => ({hits: new Set(), sunk: new Map(), area: 0, repairUsed: false, torpedoes: new Set()}));
      this.ply = 0; this.turns = [0, 0]; this.lost = [false, false]; this.result = null;
      this.readyAt = [0, 1].map(() => ({recon: cfg.recon_every, nuke: cfg.nuke_every, salvo: cfg.salvo_every, torpedo: cfg.torpedo_from_turn}));
    }
    alive(side, skill) { return this.fleet.filter(s => s.skill === skill && !this.records[side].sunk.has(s.id)).map(s => s.id); }
    wounded(side) {
      const r = this.records[side], sunk = new Set([...r.sunk.values()].flat());
      return [...r.hits].filter(x => !sunk.has(x));
    }
    guns(side) { return [...this.alive(side, 'main_caliber'), ...this.alive(side, 'caliber')]; }
    torpedoes(side) { return this.alive(side, 'torpedo').filter(id => !this.records[side].torpedoes.has(id)); }
    /* Умения, которые сторона может применить в этом своём ходу. */
    ready(side) {
      const able = {recon: true, nuke: true, salvo: this.guns(side).length, torpedo: this.torpedoes(side).length};
      return SKILLS.filter(s => able[s] && this.turns[side] >= this.readyAt[side][s]);
    }
    * play() { while (!this.result) yield* this.turn(); return this.result; }
    * turn() {
      const c = this.cfg, side = this.ply % 2, turn = ++this.turns[side];
      this.ply++;
      const shotLost = this.lost[side]; this.lost[side] = false;
      this.emit({type: 'turn', side, turn, ply: this.ply, shotLost});
      for (let ready; !this.result && (ready = this.ready(side)).length;) {
        const skill = yield {side, kind: 'skill', ready};
        if (skill === null || skill === undefined) break;
        if (!ready.includes(skill)) throw new Error('Это умение сейчас не готово');
        this.readyAt[side][skill] = turn + {recon: c.recon_every, nuke: c.nuke_every, salvo: c.salvo_every, torpedo: 1}[skill];
        yield* this[skill](side);
      }
      if (!this.result && !shotLost) yield* this.shoot(side, 'normal', yield {side, kind: 'shot'});
      if (!this.result && this.ply >= c.max_plies) this.finish('limit');
    }
    * ask(side, how, what) { return this.boards.includes(null) ? yield {side, kind: 'answer', how, what} : this.boards[side][how](what); }
    * recon(side) {
      const total = 1 + this.alive(side, 'aviation').length;
      for (let i = 0; i < total; i++) {
        const sector = yield {side, kind: 'sector', left: total - i};
        this.emit({type: 'recon', side, sector, found: yield* this.ask(1 - side, 'recon', sector)});
      }
    }
    * nuke(side) { yield* this.shoot(side, 'nuke', sectorCells(yield {side, kind: 'nuke'}, this.cfg)[0]); }
    * salvo(side) {
      const fired = new Set();
      while (!this.result) {
        const ships = this.guns(side).filter(id => !fired.has(id));
        if (!ships.length) return;
        const {ship, center} = yield {side, kind: 'salvo', ships};
        if (!ships.includes(ship)) throw new Error('Этот корабль не может стрелять в залпе');
        fired.add(ship);
        yield* this.shoot(side, this.byId[ship].skill, center, null, ship);
      }
    }
    * torpedo(side) {
      const ships = this.torpedoes(side), choice = yield {side, kind: 'torpedo', ships};
      if (!choice) return;
      if (!ships.includes(choice.ship)) throw new Error('У этого корабля нет торпеды');
      this.records[side].torpedoes.add(choice.ship);
      yield* this.shoot(side, 'torpedo', choice.center, choice.axis, choice.ship);
    }
    * shoot(side, kind, center, axis = null, ship = null) {
      yield* this.resolve(side, kind, center, axis, ship);
      if (this.records.some(r => r.area >= this.cfg.victory_area)) this.finish('area');
    }
    * resolve(side, kind, center, axis, ship) {
      const enemy = 1 - side, zone = shotZone(kind, center, this.cfg, axis), answer = yield* this.ask(enemy, 'shot', zone);
      const r = this.records[enemy];
      answer.hits.forEach(x => r.hits.add(x));
      answer.sunk.forEach(s => { r.sunk.set(s.id, s.cells); r.area += s.cells.length; });
      if (answer.mine) this.lost[side] = true;
      this.emit({type: 'shot', side, kind, center, axis, ship, zone, ...answer});
      if (!r.repairUsed && this.alive(enemy, 'repair').length && this.wounded(enemy).length) {
        const cells = yield {side: enemy, kind: 'repair'};
        if (cells && cells.length) {
          this.boards[enemy]?.repair(cells);
          r.repairUsed = true;
          cells.forEach(x => r.hits.delete(x));
          this.emit({type: 'repair', side: enemy, cells});
        }
      }
      for (const s of answer.sunk) if (this.byId[s.id].skill === 'last_word')
        yield* this.resolve(enemy, 'last_word', yield {side: enemy, kind: 'last_word'}, null, s.id);
    }
    finish(reason) {
      const area = [this.records[1].area, this.records[0].area], hits = [this.records[1].hits.size, this.records[0].hits.size];
      const d = area[0] - area[1] || hits[0] - hits[1];
      this.result = {type: 'over', winner: d ? (d > 0 ? 0 : 1) : null, reason, plies: this.ply, area, hits};
      this.emit(this.result);
    }
  }
  root.Sea = {normalize, prepareFleet, random, neighbours, sectorOf, sectorCells, extent, shotZone, Board, place, layMines, Game, SKILLS};
})(typeof module === 'object' ? module.exports : window);
