/* Интерфейс: расстановка, прицеливание, журнал, сохранение партии в браузере. */
'use strict';
{
  const {config: cfg, strategy: trained} = DATA, fleet = Sea.prepareFleet(DATA.ships), byId = Object.fromEntries(fleet.map(s => [s.id, s]));
  const $ = id => document.getElementById(id), N = cfg.board_size, K = cfg.sector_size, M = N / K, ME = 0, BOT = 1, KEY = 'seabattle100-v1';
  const cell = x => String(Math.floor(x / N)).padStart(2, '0') + '-' + String(x % N).padStart(2, '0');
  const sector = s => `${Math.floor(s / M)}-${s % M}`;
  const esc = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
  const KIND = {normal: 'обычный выстрел', caliber: 'залп 3×3', main_caliber: 'залп 5×5', nuke: 'ядерный удар', torpedo: 'торпеда', last_word: 'последнее слово брандера'};
  const PLAIN = {guns: 0, carriers: 0, size: 0, recon_cells: 0, torpedo_gain: 6, torpedo_late: 150, repair_left: 2, repair_late: 200, placement: 0, edges: 0, reading: 0};
  const mouse = matchMedia('(hover:hover) and (pointer:fine)').matches;

  let mode = 'setup', placement, mines, held = null, rotate = 0, S = null, cursor = Math.floor(N / 2) * N + N / 2, axis = 'row';
  let ask = null, hint = null, last = {0: [], 1: []}, armed = false, run = 0;

  // --- рисование ---
  const probe = document.createElement('i'); probe.hidden = true; document.body.append(probe);
  const colors = () => Object.fromEntries(['sea', 'deep', 'line', 'hull', 'hit', 'sunk', 'miss', 'paper', 'ink'].map(v => { probe.style.color = `var(--${v})`; return [v, getComputedStyle(probe).color]; }));
  let C = colors();
  /* view: {r0,c0,size} – какой участок поля показать; layers – что известно. */
  function paint(canvas, L, view = {r0: 0, c0: 0, size: N}) {
    const w = canvas.clientWidth, d = Math.min(devicePixelRatio || 1, 3);
    if (!w) return;
    canvas.width = canvas.height = Math.round(w * d);
    const g = canvas.getContext('2d'), q = canvas.width / view.size;
    g.translate(-view.c0 * q, -view.r0 * q);
    const box = (x, p = 0) => g.fillRect((x % N + p) * q, (Math.floor(x / N) + p) * q, (1 - 2 * p) * q, (1 - 2 * p) * q);
    const frame = (zone, color, width) => {
      const a = zone[0], b = zone[zone.length - 1];
      g.strokeStyle = color; g.lineWidth = width;
      g.strokeRect(a % N * q, Math.floor(a / N) * q, (b % N - a % N + 1) * q, (Math.floor(b / N) - Math.floor(a / N) + 1) * q);
    };
    g.fillStyle = C.deep; g.fillRect(0, 0, N * q, N * q);
    for (const [s, f] of L.sectors || []) { g.fillStyle = f ? C.paper : C.sea; g.fillRect(s % M * K * q, Math.floor(s / M) * K * q, K * q, K * q); }
    if (L.heat) { g.fillStyle = C.hit; const mean = L.heat.reduce((a, v) => a + v, 0) / L.heat.length, top = Math.min(Math.max(...L.heat, mean * 3), mean * 12); L.heat.forEach((v, x) => { const a = (v - mean * 0.7) / (top - mean * 0.7); if (a > 0.02) { g.globalAlpha = 0.8 * Math.min(a, 1); box(x); } }); g.globalAlpha = 1; }
    g.fillStyle = C.hull; (L.ships || []).forEach(x => box(x));
    g.fillStyle = C.miss; (L.miss || []).forEach(x => box(x, 0.3));
    g.fillStyle = C.hit; (L.hits || []).forEach(x => box(x));
    g.fillStyle = C.sunk; (L.sunk || []).forEach(x => box(x));
    g.strokeStyle = C.hit; g.lineWidth = Math.max(1.5 * d, q * 0.15);
    for (const x of L.mines || []) { g.beginPath(); g.arc((x % N + 0.5) * q, (Math.floor(x / N) + 0.5) * q, q * 0.75, 0, 7); g.stroke(); }
    if (view.size < N) {
      g.strokeStyle = C.line; g.lineWidth = 0.5 * d; g.beginPath();
      for (let i = 0; i <= view.size; i++) { g.moveTo((view.c0 + i) * q, view.r0 * q); g.lineTo((view.c0 + i) * q, (view.r0 + view.size) * q); g.moveTo(view.c0 * q, (view.r0 + i) * q); g.lineTo((view.c0 + view.size) * q, (view.r0 + i) * q); }
      g.stroke();
    }
    g.strokeStyle = C.line; g.lineWidth = d * (view.size < N ? 2 : 1); g.beginPath();
    for (let i = 0; i <= N; i += K) { g.moveTo(i * q, 0); g.lineTo(i * q, N * q); g.moveTo(0, i * q); g.lineTo(N * q, i * q); }
    g.stroke();
    (L.doubt || []).forEach(z => { g.setLineDash([4 * d, 3 * d]); frame(z, C.ink, 1.5 * d); g.setLineDash([]); });
    (L.frames || []).forEach(z => frame(z, C.ink, 2 * d));
    if (L.ghost) { g.globalAlpha = 0.8; g.fillStyle = L.ghost.ok ? C.sunk : C.hit; L.ghost.cells.forEach(x => box(x)); g.globalAlpha = 1; }
    if (L.aim) frame(L.aim, C.hit, 2.5 * d);
    if (view.size < N) {
      g.fillStyle = C.ink; g.font = `${11 * d}px "PT Sans",sans-serif`; g.textBaseline = 'top';
      for (let i = 0; i < view.size; i += 2) {
        g.textAlign = 'center'; g.fillText(String(view.c0 + i).padStart(2, '0'), (view.c0 + i + 0.5) * q, view.r0 * q + 2 * d);
        g.textAlign = 'left'; if (i) g.fillText(String(view.r0 + i).padStart(2, '0'), view.c0 * q + 2 * d, (view.r0 + i + 0.25) * q);
      }
    }
  }
  function enemyLayers() {
    const m = S.scout.model, L = {sectors: S.sectors, miss: [], hits: [], sunk: [...S.game.records[BOT].sunk.values()].flat(), frames: last[ME], doubt: []};
    const sunk = new Set(L.sunk);
    for (let x = 0; x < N * N; x++) { const p = m.at(x); if (m.hit[p]) L.hits.push(x); else if (m.water[p] && !sunk.has(x)) L.miss.push(x); }
    m.suspects.forEach(g => { const xs = g.map(p => m.back(p)); L.doubt.push([Math.min(...xs), Math.max(...xs)]); });
    if (mode === 'over') { const b = S.boards[BOT]; L.ships = Object.values(b.placement).flat().filter(x => !b.hits.has(x)); L.mines = b.mines; }
    if (hint) L.heat = hint;
    if (ask) L.aim = aimZone();
    return L;
  }
  function ownLayers() {
    if (mode === 'setup') {
      const L = {ships: Object.entries(placement).filter(([id]) => !held || +id !== held.id).flatMap(([, c]) => c), mines: mines.filter((_, i) => !held || held.mine !== i)};
      if (held) L.ghost = ghost();
      return L;
    }
    const b = S.boards[ME], sunk = new Set([...b.sunk].flatMap(id => b.placement[id]));
    return {ships: Object.values(b.placement).flat(), miss: [...S.shotAt].filter(x => !b.grid.has(x)), hits: [...b.hits].filter(x => !sunk.has(x)), sunk: [...sunk], mines: b.mines, frames: last[BOT]};
  }
  let lensView = {r0: 0, c0: 0, size: 17};
  function draw() {
    const L = mode === 'setup' ? ownLayers() : enemyLayers();
    paint($('main'), L);
    const at = v => Math.max(0, Math.min(N - lensView.size, v - (lensView.size >> 1)));
    lensView = {...lensView, r0: at(Math.floor(cursor / N)), c0: at(cursor % N)};
    paint($('lens'), {...L, aim: L.aim || [cursor]}, lensView);
    if (mode !== 'setup') paint($('own'), ownLayers());
  }

  // --- расстановка ---
  const presets = [['Случайно', {}], ['По всему полю', {placement: 1}], ['Кучно', {placement: -1}], ['По краям', {edges: 1}], ['Ближе к центру', {edges: -1}]];
  function shuffle(i) {
    placement = SeaBot.placeFleet(fleet, cfg, Math.random, {...PLAIN, ...presets[i][1]}, 40);
    mines = Sea.layMines(cfg, placement, Math.random); held = null; setup();
  }
  function ghost() {
    if (held.mine !== undefined) return {cells: [cursor], ok: !Object.values(placement).some(c => c.includes(cursor)) && !mines.includes(cursor)};
    const forms = byId[held.id].orientations, form = forms[rotate % forms.length], h = Math.max(...form.map(c => c[0])), w = Math.max(...form.map(c => c[1]));
    const r0 = Math.max(0, Math.min(N - 1 - h, Math.floor(cursor / N) - (h >> 1))), c0 = Math.max(0, Math.min(N - 1 - w, cursor % N - (w >> 1)));
    const cells = form.map(([r, c]) => (r0 + r) * N + c0 + c), taken = new Set(Object.entries(placement).filter(([id]) => +id !== held.id).flatMap(([, c]) => c));
    return {cells, ok: !cells.some(x => taken.has(x) || mines.includes(x) || Sea.neighbours(x, N).some(y => taken.has(y)))};
  }
  function touchSetup() {
    if (held) {
      const g = ghost();
      if (!g.ok) return say('Сюда нельзя: корабли не касаются друг друга, мины стоят на пустой воде.');
      if (held.mine !== undefined) mines[held.mine] = cursor; else placement[held.id] = g.cells;
      held = null;
    } else {
      const id = Object.keys(placement).find(k => placement[k].includes(cursor)), mine = mines.indexOf(cursor);
      if (id) {
        held = {id: +id};
        const now = JSON.stringify(Sea.normalize(placement[id].map(x => [Math.floor(x / N), x % N])));
        rotate = Math.max(0, byId[id].orientations.findIndex(f => JSON.stringify(f) === now));
      } else if (mine >= 0) held = {mine};
    }
    setup();
  }
  const say = (text, title = 'Расстановка') => { $('order').innerHTML = `<b>${esc(title)}</b>${esc(text)}`; };
  function setup() {
    mode = 'setup'; S = null; ask = null; hint = null;
    for (const id of ['score', 'ownbox', 'logbox', 'fleetbox', 'end']) $(id).hidden = true;
    say(held ? (held.id ? `«${byId[held.id].name}» поднят. Укажите новое место.` : 'Мина поднята. Укажите новое место.')
      : 'Выберите готовую расстановку. Нажмите на корабль или мину, чтобы переставить.');
    tools([
      ...(held && held.id ? [['Повернуть', () => { rotate++; setup(); }]] : []),
      ...(held ? [['Отменить', () => { held = null; setup(); }]] : presets.map(([name], i) => [name, () => shuffle(i)])),
      ...(held ? [] : [['Начать бой', begin, 'go']])]);
    if (!held) {
      const level = document.createElement('select');
      level.id = 'level'; level.setAttribute('aria-label', 'Сила бота');
      level.innerHTML = '<option value="strong">Обученный бот</option><option value="easy">Бот послабее</option>';
      level.value = levelNow; level.onchange = () => { levelNow = level.value; };
      $('tools').insertBefore(level, $('tools').lastChild);
    }
    legend([['hull', 'ваш корабль']], 'кружок – мина'); draw();
  }
  let levelNow = 'strong';
  const tools = list => { $('tools').replaceChildren(...list.map(([text, act, cls, pressed]) => {
    const b = document.createElement('button'); b.textContent = text; b.onclick = act; if (cls) b.className = cls;
    if (pressed !== undefined) b.setAttribute('aria-pressed', pressed); return b; })); };
  const legend = (items, extra) => { $('key').innerHTML = items.map(([c, t]) => `<span><i style="background:var(--${c})"></i>${t}</span>`).join('') + `<span>${extra}</span>`; };

  // --- партия ---
  function begin() {
    const theirs = SeaBot.placeFleet(fleet, cfg, Math.random, trained);
    battle({seed: Math.floor(Math.random() * 2 ** 31), level: levelNow, log: [], boards: [{ships: placement, mines}, {ships: theirs, mines: Sea.layMines(cfg, theirs, Math.random)}]});
  }
  const store = () => { try { localStorage.setItem(KEY, JSON.stringify(S.data)); } catch { /* без сохранения игра всё равно идёт */ } };
  const forget = () => { try { localStorage.removeItem(KEY); } catch { /* нечего удалять */ } };
  const pause = ms => new Promise(done => setTimeout(done, ms));

  async function battle(data) {
    const id = ++run, rnd = Sea.random(data.seed);
    const boards = data.boards.map(b => new Sea.Board(fleet, cfg, b.ships, b.mines.slice()));
    const strategy = data.level === 'easy' ? {...trained, reading: 0} : trained;
    S = {data, boards, sectors: new Map(), shotAt: new Set(), lines: [],
      bot: new SeaBot.Bot(fleet, cfg, BOT, boards[BOT], rnd, strategy),
      scout: new SeaBot.Bot(fleet, cfg, ME, boards[ME], rnd, {...trained, reading: 0})};
    S.game = new Sea.Game(fleet, cfg, boards, onEvent);
    mode = 'battle'; last = {0: [], 1: []}; hint = null; armed = false;
    for (const box of ['score', 'ownbox', 'logbox', 'fleetbox']) $(box).hidden = false;
    $('end').hidden = true;
    legend([['paper', 'разведка: есть'], ['sea', 'разведка: нет'], ['hit', 'попадание'], ['sunk', 'потоплен'], ['miss', 'пусто']], 'пунктир – где-то здесь броня');
    const it = S.game.play();
    let step = it.next(), done = 0;
    while (!step.done) {
      const q = step.value;
      let value;
      if (done < data.log.length) value = data.log[done];
      else {
        S.live = true;
        if (q.side === BOT) { status(q); await pause(q.kind === 'repair' ? 0 : 260); value = botMove(q); }
        else if (q.kind === 'repair') value = myRepair(q);
        else value = await order(q);
        if (id !== run) return;            // начата другая партия
        data.log.push(value === undefined ? null : value); store();
      }
      done++; step = it.next(value);
    }
    S.live = true; finish();
  }
  function botMove(q) {
    const value = S.bot.decide(q);
    if (S.data.level !== 'easy' || q.kind !== 'shot' || S.bot.model.targets() || Math.random() > 0.6) return value;
    const free = []; for (let x = 0; x < N * N; x++) if (!S.bot.model.water[S.bot.model.at(x)]) free.push(x);
    return free[Math.floor(Math.random() * free.length)];
  }
  function myRepair(q) {
    if (armed) {
      const most = [...S.boards[ME].damaged()].sort((a, b) => b[1].length - a[1].length)[0];
      if (most) { armed = false; return most[1].slice(0, cfg.repair_cells); }
    }
    return $('auto').checked ? S.scout.decide(q) : null;
  }
  function onEvent(e) {
    S.bot.observe(e); S.scout.observe(e);
    const who = e.side === ME ? 'Вы' : 'Бот';
    if (e.type === 'turn') { last[e.side] = []; if (e.shotLost) note(e.side, `${who}: обычный выстрел потерян из-за мины`); }
    if (e.type === 'recon') { if (e.side === ME) S.sectors.set(e.sector, e.found); note(e.side, `${who}: разведка ${sector(e.sector)} – ${e.found ? 'есть' : 'нет'}`); }
    if (e.type === 'shot') {
      last[e.side].push(e.zone); if (e.side === BOT) e.zone.forEach(x => S.shotAt.add(x));
      const target = e.kind === 'nuke' ? sector(Sea.sectorOf(e.center, cfg)) : cell(e.center);
      note(e.side, `${who}: ${KIND[e.kind]} ${target} – ${e.hits.length ? `попаданий ${e.hits.length}` : 'мимо'}`
        + e.sunk.map(s => `, потоплен «${byId[s.id].name}»`).join('') + (e.ricochet ? ', рикошет' : '') + (e.mine ? ', мина' : ''));
    }
    if (e.type === 'repair') note(e.side, `${who}: ремонт ${e.cells.map(cell).join(', ')}`);
    if (S.live) { hint = null; panel(); draw(); }
  }
  const note = (side, text) => { S.lines.unshift([side, text]); S.lines.length = Math.min(S.lines.length, 80); };
  function panel() {
    const [mine, theirs] = [S.game.records[BOT].area, S.game.records[ME].area], part = v => Math.min(100, 100 * v / cfg.victory_area) + '%';
    $('ub').style.width = part(mine); $('bb').style.width = part(theirs);
    $('un').textContent = `${mine} / ${cfg.victory_area}`; $('bn').textContent = `${theirs} / ${cfg.victory_area}`;
    $('log').innerHTML = S.lines.map(([s, t]) => `<li class="${s === ME ? 'me' : ''}">${esc(t)}</li>`).join('');
    $('fleet').innerHTML = [...fleet].sort((a, b) => b.area - a.area).map(s => `<li class="${S.game.records[BOT].sunk.has(s.id) ? 'x' : ''}">${esc(s.name)} ${s.area}</li>`).join('');
    const can = !S.game.records[ME].repairUsed && S.game.alive(ME, 'repair').length > 0;
    $('repair').disabled = !can; $('repair').setAttribute('aria-pressed', armed); $('repair').textContent = can ? 'Ремонт при ударе' : 'Ремонта больше нет';
  }
  const status = q => { ask = null; tools([]); say(q.kind === 'sector' ? 'Противник ведёт разведку.' : 'Противник выбирает цель.', `Ход ${S.game.ply} из ${cfg.max_plies}: стреляет бот`); };

  // --- приказ игрока ---
  const isSector = q => q.kind === 'sector' || q.kind === 'nuke';
  function aimZone(q = ask.q) {
    if (isSector(q)) return Sea.sectorCells(Sea.sectorOf(cursor, cfg), cfg);
    const kind = {shot: 'normal', last_word: 'last_word', torpedo: 'torpedo'}[q.kind] || byId[q.ships[0]].skill;
    return Sea.shotZone(kind, cursor, cfg, axis);
  }
  function describe(q) {
    const c = cfg, turn = S.game.turns[ME];
    if (q.kind === 'sector') return ['Разведка', `Выберите сектор, осталось запросов: ${q.left}.`];
    if (q.kind === 'nuke') return ['Ядерный удар', 'Выберите сектор 10×10: он будет поражён целиком.'];
    if (q.kind === 'salvo') return [`Залп: «${byId[q.ships[0]].name}»`, `Зона ${byId[q.ships[0]].skill === 'main_caliber' ? '5×5' : '3×3'}, выстрелов в залпе: ${q.ships.length}.`];
    if (q.kind === 'torpedo') return [`Торпеда: «${byId[q.ships[0]].name}»`, 'Линия в 21 клетку. Торпеду можно приберечь.'];
    if (q.kind === 'last_word') return ['Последнее слово', 'Ваш брандер потоплен. Ответный выстрел 5×5.'];
    const until = every => every - turn % every;
    return ['Обычный выстрел', `Разведка через ${until(c.recon_every)}, залп через ${until(c.salvo_every)}, ядерный удар через ${until(c.nuke_every)}.`];
  }
  function order(q) {
    if (q.kind === 'torpedo' && S.torpedoOff === S.game.turns[ME]) return Promise.resolve(null);
    return new Promise(resolve => { ask = {q, resolve}; orders(); draw(); });
  }
  function orders(warning) {
    const q = ask.q, [title, text] = describe(q);
    say(warning || text, `Ход ${S.game.ply}. ${title}`);
    tools([
      ...(q.kind === 'torpedo' ? [[axis === 'row' ? 'По строке' : 'По столбцу', () => { axis = axis === 'row' ? 'column' : 'row'; orders(); draw(); }], ['Приберечь', () => answer(null)]] : []),
      ['Карта штаба', () => { hint = hint ? null : S.scout.model.probabilities(); orders(); draw(); }, '', !!hint],
      ['Решить за меня', () => answer(S.scout.decide(q))],
      ...(mouse ? [] : [['Огонь ' + (isSector(q) ? sector(Sea.sectorOf(cursor, cfg)) : cell(cursor)), fire, 'go']])]);
  }
  function answer(value) { const {resolve} = ask; ask = null; hint = null; resolve(value); }
  function fire() {
    if (!ask) return;
    const q = ask.q, m = S.scout.model, p = m.at(cursor), s = Sea.sectorOf(cursor, cfg);
    if (q.kind === 'shot' && (m.water[p] || m.hit[p])) return orders(`${cell(cursor)}: здесь уже всё известно, выберите другую клетку.`);
    if (q.kind === 'sector' && S.sectors.get(s) === false) return orders(`Сектор ${sector(s)} уже проверен: там пусто.`);
    if (isSector(q)) return answer(s);
    if (q.kind === 'salvo') return answer({ship: q.ships[0], center: cursor});
    if (q.kind === 'torpedo') return answer({ship: q.ships[0], center: cursor, axis});
    answer(cursor);
  }
  function finish() {
    const r = S.game.result, w = S.bot.model.styleWeights(), top = w.indexOf(Math.max(...w)), won = r.winner === ME;
    mode = 'over'; ask = null; tools([['Сыграть ещё', restart, 'go']]);
    say('Поле бота открыто: видны и непотопленные корабли.', won ? 'Победа' : r.winner === null ? 'Ничья' : 'Победил бот');
    $('end').innerHTML = `<h2>${won ? 'Вы победили' : r.winner === null ? 'Ничья' : 'Победил бот'}: ${r.area[ME]} против ${r.area[BOT]} клеток</h2>
      <p>${r.reason === 'area' ? 'Достигнут порог потопленной площади' : 'Исчерпан предел ходов'}, сыграно ходов: ${r.plies}.</p>
      ${S.data.level === 'easy' ? '' : `<p>${top && w[0] < 0.1 ? `Бот решил, что вы ставите корабли ${esc(S.bot.model.styleNames[top])} (уверенность ${Math.round(w[top] * 100)}%), и искал там чаще.` : 'Определённой манеры в вашей расстановке бот не нашёл.'}</p>`}`;
    $('end').hidden = false; forget(); panel(); draw();
  }
  function restart() { run++; if (ask) ask = null; forget(); shuffle(0); }

  // --- ввод ---
  const pick = (canvas, view) => e => {
    const b = canvas.getBoundingClientRect(), edge = canvas.clientLeft, at = (v, o, size) => Math.max(0, Math.min(view().size - 1, Math.floor((v - o - edge) / (size - 2 * edge) * view().size)));
    return (view().r0 + at(e.clientY, b.top, b.height)) * N + view().c0 + at(e.clientX, b.left, b.width);
  };
  const act = () => { if (mode === 'setup') touchSetup(); else if (mode === 'battle') fire(); };
  const big = pick($('main'), () => ({r0: 0, c0: 0, size: N})), small = pick($('lens'), () => lensView);
  let queued = false;
  const later = () => { if (!queued) { queued = true; requestAnimationFrame(() => { queued = false; draw(); }); } };
  $('main').addEventListener('pointermove', e => { if (e.pointerType === 'mouse') { const x = big(e); if (x !== cursor) { cursor = x; later(); } } });
  $('main').addEventListener('click', e => { cursor = big(e); if (mouse || mode === 'setup') act(); else if (ask) orders(); draw(); });
  $('lens').addEventListener('click', e => { cursor = small(e); if (mouse && ask) fire(); else if (ask) orders(); draw(); });
  $('main').addEventListener('keydown', e => {
    const move = {ArrowUp: -N, ArrowDown: N, ArrowLeft: -1, ArrowRight: 1}[e.key];
    if (move) {
      const next = cursor + move * (e.shiftKey ? 5 : 1);
      if (next >= 0 && next < N * N && (Math.abs(move) > 1 || Math.floor(next / N) === Math.floor(cursor / N))) cursor = next;
      e.preventDefault(); if (ask) orders(); draw();
    } else if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); act(); draw(); }
    else if (/^[rRкК]$/.test(e.key)) { if (held) { rotate++; setup(); } else if (ask && ask.q.kind === 'torpedo') { axis = axis === 'row' ? 'column' : 'row'; orders(); draw(); } }
  });
  let sure = false;
  $('fresh').onclick = () => {
    if (mode !== 'battle' || sure) { sure = false; $('fresh').textContent = 'Новая партия'; return restart(); }
    sure = true; $('fresh').textContent = 'Точно бросить эту?'; setTimeout(() => { sure = false; $('fresh').textContent = 'Новая партия'; }, 4000);
  };
  $('repair').onclick = () => { armed = !armed; panel(); };
  $('rules').innerHTML = [
    `Побеждает тот, кто первым потопит корабли на ${cfg.victory_area} клеток из ${cfg.fleet_area}. Предел – ${cfg.max_plies} ходов на двоих, затем сравнивают потопленное.`,
    'Каждый ход – обычный выстрел в одну клетку. Попадание не даёт второго хода.',
    `Каждый ${cfg.recon_every}-й свой ход – разведка: 1 сектор и ещё по одному за живой авианосец.`,
    `Каждый ${cfg.salvo_every}-й – залп: 5×5 от «Ямато» и по 3×3 от пяти кораблей с калибром, пока они живы.`,
    `Каждый ${cfg.nuke_every}-й – ядерный удар по целому сектору.`, `С ${cfg.torpedo_from_turn}-го хода – три торпеды за партию, линия в ${cfg.torpedo_length} клетку.`,
    'Рикошет: броня «Кобуксона», «Монитора» и «Новгорода» держит первый удар. «Замволт» разведка не видит.',
    'Мина отнимает следующий обычный выстрел, пока жив «Амур». Потопленный брандер отвечает выстрелом 5×5.',
    'Корабли не касаются друг друга, поэтому вокруг потопленного других кораблей нет.'].map(t => `<li>${t}</li>`).join('');
  const repaint = () => { C = colors(); draw(); };
  new ResizeObserver(repaint).observe($('main'));
  new MutationObserver(repaint).observe(document.documentElement, {attributes: true, attributeFilter: ['data-theme']});
  matchMedia('(prefers-color-scheme:dark)').addEventListener('change', repaint);

  let saved = null;
  try { saved = JSON.parse(localStorage.getItem(KEY)); } catch { /* сохранения нет */ }
  shuffle(0);
  if (saved && saved.log) battle(saved).catch(() => { run++; forget(); shuffle(0); });
}
