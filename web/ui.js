/* Интерфейс: расстановка, прицеливание, журнал, сохранение партии в браузере. */
'use strict';
{
  const {config: cfg, strategy: trained} = DATA, fleet = Sea.prepareFleet(DATA.ships), byId = Object.fromEntries(fleet.map(s => [s.id, s]));
  const $ = id => document.getElementById(id), N = cfg.board_size, K = cfg.sector_size, M = N / K, KEY = 'seabattle100-v2', TAB = 'seabattle100-tab';
  const VERSION = SeaNet.sha256(JSON.stringify([1, DATA.config, DATA.ships])).slice(0, 8);
  let ME = 0, BOT = 1;             // номера сторон; в сетевой партии первый ход по жребию, поэтому они могут поменяться
  const cell = x => String(Math.floor(x / N)).padStart(2, '0') + '-' + String(x % N).padStart(2, '0');
  const sector = s => `${Math.floor(s / M)}-${s % M}`;
  const esc = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
  const KIND = {normal: 'выстрел', caliber: 'залп 3×3', main_caliber: 'залп 5×5', nuke: 'ядерный удар', torpedo: 'торпеда', last_word: 'ответ брандера'};
  const PLAIN = {guns: 0, carriers: 0, size: 0, recon_cells: 0, torpedo_gain: 6, torpedo_late: 150, repair_left: 2, repair_late: 200, placement: 0, edges: 0, reading: 0};
  const mouse = matchMedia('(hover:hover) and (pointer:fine)').matches;

  let mode = 'setup', placement, mines, held = null, rotate = 0, S = null, cursor = Math.floor(N / 2) * N + N / 2, axis = 'row';
  let ask = null, pick = 'shot', hint = null, last = {0: [], 1: []}, run = 0, spot = 0, preset = 0, levelNow = 'strong';
  /* Как называть соперника: именительный и родительный падеж. */
  const foe = (form = 0) => (S ? S.data.net : levelNow === 'net') ? ['соперник', 'соперника'][form] : ['бот', 'бота'][form], cap = t => t[0].toUpperCase() + t.slice(1);
  const num = v => v.toLocaleString('ru-RU'), two = v => String(v).padStart(2, '0');
  const plural = (n, one, few, many) => `${n} ${n % 10 === 1 && n % 100 !== 11 ? one : n % 10 > 1 && n % 10 < 5 && (n % 100 < 10 || n % 100 > 20) ? few : many}`;
  const GIFT = {aviation: 'даёт сектор разведки', caliber: 'залп 3×3', main_caliber: 'залп 5×5', torpedo: 'одна торпеда', armor: 'броня держит первый удар', mines: 'пока на плаву, мины действуют', repair: 'один ремонт до 3 клеток', stealth: 'не виден разведке', last_word: 'потопленный отвечает 5×5'};

  // --- условные знаки: форма отличает их и без цвета ---
  const MARK = {
    miss: '<rect x="1" y="1" width="15" height="15" fill="var(--seen)" stroke="var(--sector)"/><circle cx="8.5" cy="8.5" r="2" fill="var(--soft)"/>',
    fix: '<path d="M8.5 2v13M2 8.5h13" stroke="var(--soft)" stroke-width="2"/>',
    unseen: '<rect x="1" y="1" width="15" height="15" fill="var(--field)" stroke="var(--sector)"/>',
    seen: '<rect x="1" y="1" width="15" height="15" fill="var(--seen)" stroke="var(--sector)"/>',
    hit: '<path d="M8.5 0 17 8.5 8.5 17 0 8.500Z" fill="var(--hostile)"/>',
    sunk: '<rect x="1" y="4" width="15" height="9" fill="var(--hostiletint)" stroke="var(--hostile)" stroke-width="1.5"/><path d="M5 13 12 4" stroke="var(--hostile)" stroke-width="1.5"/>',
    yes: '<rect x="1.5" y="1.5" width="14" height="14" fill="var(--unknowntint)" stroke="var(--unknown)" stroke-width="2"/>',
    no: '<rect x="1" y="1" width="15" height="15" fill="var(--seen)" stroke="var(--sector)"/><path d="M1 1h7L1 8z" fill="var(--sector)"/>',
    armor: '<rect x="1" y="1" width="15" height="15" fill="none" stroke="var(--unknown)" stroke-width="1.5" stroke-dasharray="3 2"/><path d="M6 6.500a2.5 2.5 0 1 1 3.5 2.300c-.8.4-1 .8-1 1.700M8.5 12v1.6" fill="none" stroke="var(--unknown)" stroke-width="1.5"/>',
    left: '<rect x="1" y="4" width="15" height="9" fill="var(--hostile)"/>',
    last: '<rect x="2" y="2" width="13" height="13" fill="none" stroke="var(--friend)" stroke-width="1.5"/>',
    trap: '<circle cx="8.5" cy="8.5" r="6" fill="none" stroke="var(--hostile)" stroke-width="2"/>',
    ship: '<rect x="1" y="4" width="15" height="9" fill="var(--friend)"/>',
    mine: '<circle cx="8.5" cy="8.5" r="6" fill="none" stroke="var(--friend)" stroke-width="2"/>'};
  const sign = m => `<svg viewBox="0 0 17 17" aria-hidden="true">${MARK[m]}</svg>`;
  const legend = items => { $('key').innerHTML = items.map(([m, t, n]) => `<span>${sign(m)}${t}${n === undefined ? '' : ` <b>${num(n)}</b>`}</span>`).join(''); };

  // --- рисование ---
  const probe = document.createElement('i'); probe.hidden = true; document.body.append(probe);
  const colors = () => Object.fromEntries(['field', 'seen', 'grid', 'sector', 'ink', 'soft', 'friend', 'friendtint', 'hostile', 'hostiletint', 'unknown', 'unknowntint', 'heat'].map(v => { probe.style.color = `var(--${v})`; return [v, getComputedStyle(probe).color]; }));
  let C = colors();
  /* Подписи осей; метка показывает строку и столбец прицела. */
  function axes(canvas, view, step, at) {
    const [x, y] = canvas.parentNode.querySelectorAll('.ax'), pos = i => (i + (step === K ? 0 : 0.5)) / view.size * 100;
    const w = canvas.clientWidth || 1, row = (start, mark, side) => {
      let out = '';
      for (let i = 0; i < view.size; i += step) if (at === undefined || Math.abs(pos(i) - (mark - start + 0.5) / view.size * 100) * w > (side === 'left' ? 2300 : 1700)) out += `<span style="${side}:${pos(i)}%">${two(start + i)}</span>`;
      return at === undefined ? out : `${out}<b style="${side}:${(mark - start + 0.5) / view.size * 100}%">${two(mark)}</b>`;
    };
    x.innerHTML = row(view.c0, at % N, 'left'); y.innerHTML = row(view.r0, Math.floor(at / N), 'top');
  }
  const groups = cells => {
    const rest = new Set(cells), out = [];
    for (const x of rest) { const z = [x]; rest.delete(x); for (const y of z) for (const k of Sea.neighbours(y, N)) if (rest.delete(k)) z.push(k); out.push(z); }
    return out;
  };
  /* view: {r0,c0,size} – какой участок поля показать; layers – что известно. */
  function paint(canvas, L, view = {r0: 0, c0: 0, size: N}) {
    const w = canvas.clientWidth, d = Math.min(devicePixelRatio || 1, 3);
    if (!w) return;
    canvas.width = canvas.height = Math.round(w * d);
    const g = canvas.getContext('2d'), q = canvas.width / view.size, near = view.size < N;
    const X = c => Math.round((c - view.c0) * q), Y = r => Math.round((r - view.r0) * q), R = x => Math.floor(x / N), O = x => x % N;
    const seen = x => R(x) >= view.r0 && R(x) < view.r0 + view.size && O(x) >= view.c0 && O(x) < view.c0 + view.size;
    const box = x => g.fillRect(X(O(x)), Y(R(x)), X(O(x) + 1) - X(O(x)), Y(R(x) + 1) - Y(R(x)));
    const fill = (list, color) => { g.fillStyle = color; for (const x of list) if (!near || seen(x)) box(x); };
    const line = (color, width, path) => { g.strokeStyle = color; g.lineWidth = width; g.beginPath(); path(); g.stroke(); };
    const bounds = z => [Math.min(...z.map(O)), Math.min(...z.map(R)), Math.max(...z.map(O)) + 1, Math.max(...z.map(R)) + 1];
    const frame = (zone, color, width, pad = 0) => {
      const [a, b, c, e] = bounds(zone);
      g.strokeStyle = color; g.lineWidth = width; g.strokeRect(X(a) - pad, Y(b) - pad, X(c) - X(a) + 2 * pad, Y(e) - Y(b) + 2 * pad);
    };
    const contour = (cells, color, width) => {
      const own = new Set(cells);
      line(color, width, () => { for (const x of cells) {
        const a = X(O(x)), b = Y(R(x)), c = X(O(x) + 1), e = Y(R(x) + 1);
        if (!own.has(x - N)) { g.moveTo(a, b); g.lineTo(c, b); } if (!own.has(x + N)) { g.moveTo(a, e); g.lineTo(c, e); }
        if (!own.has(x - 1) || !O(x)) { g.moveTo(a, b); g.lineTo(a, e); } if (!own.has(x + 1) || O(x) === N - 1) { g.moveTo(c, b); g.lineTo(c, e); }
      } });
    };
    const lost = (cells, color, tint) => {          // потоплен: пустой контур, перечёркнутый наискось
      fill(cells, tint); contour(cells, color, (near ? 2 : 1.25) * d);
      const [a, b, c, e] = bounds(cells), mx = (a + c - 1) / 2, my = (b + e - 1) / 2;
      const m = cells.reduce((p, x) => Math.hypot(O(x) - mx, R(x) - my) < Math.hypot(O(p) - mx, R(p) - my) ? x : p);
      const cx = X(O(m) + 0.5), cy = Y(R(m) + 0.5), h = Math.min(c - a, e - b) / 2 * q;
      if (h > 2 * d) line(color, (near ? 2 : 1.25) * d, () => { g.moveTo(cx - h, cy + h); g.lineTo(cx + h, cy - h); });
    };
    g.fillStyle = C.field; g.fillRect(0, 0, canvas.width, canvas.height);
    const zones = [...L.sectors || []].map(([s, f]) => [Math.floor(s / M) * K, s % M * K, f]);
    for (const [r, c, f] of zones) { g.fillStyle = f ? (L.heat ? C.field : C.unknowntint) : C.seen; g.fillRect(X(c), Y(r), X(c + K) - X(c), Y(r + K) - Y(r)); }
    if (L.heat) {                                    // карта штаба: пять ровных ступеней
      const mean = L.heat.reduce((a, v) => a + v, 0) / L.heat.length, top = Math.min(Math.max(...L.heat, mean * 3), mean * 12);
      g.fillStyle = C.heat;
      L.heat.forEach((v, x) => { const a = Math.ceil(5 * Math.min((v - mean * 0.7) / (top - mean * 0.7), 1)); if (a > 0 && (!near || seen(x))) { g.globalAlpha = 0.17 * a; box(x); } });
      g.globalAlpha = 1;
    }
    fill(L.miss || [], C.seen);
    if (near) line(C.grid, d, () => { for (let i = 0; i <= view.size; i++) { const v = Math.round(i * q) + d / 2; g.moveTo(v, 0); g.lineTo(v, canvas.width); g.moveTo(0, v); g.lineTo(canvas.width, v); } });
    line(C.sector, d, () => { for (let i = 0; i <= N; i += K) { const a = Math.min(X(i), canvas.width - d) + d / 2, b = Math.min(Y(i), canvas.width - d) + d / 2; g.moveTo(a, 0); g.lineTo(a, canvas.width); g.moveTo(0, b); g.lineTo(canvas.width, b); } });
    for (const [r, c, f] of zones) {
      if (f) { const p = 2 * d; g.strokeStyle = C.unknown; g.lineWidth = 1.5 * d; g.strokeRect(X(c) + p, Y(r) + p, X(c + K) - X(c) - 2 * p, Y(r + K) - Y(r) - 2 * p); }
      else { const k = Math.min(1.6 * q, 12 * d); g.fillStyle = C.sector; g.beginPath(); g.moveTo(X(c), Y(r)); g.lineTo(X(c) + k, Y(r)); g.lineTo(X(c), Y(r) + k); g.fill(); }
    }
    if (near) { g.fillStyle = C.soft; for (const x of L.shots || []) if (seen(x)) { g.beginPath(); g.arc(X(O(x) + 0.5), Y(R(x) + 0.5), q * 0.12, 0, 7); g.fill(); } }
    fill(L.ships || [], C.friend); fill(L.left || [], C.hostile);
    if (q < 5 * d) for (const z of groups(L.hits || [])) {   // мелкий масштаб: один ромб на раненый корабль
      fill(z, C.hostiletint); contour(z, C.hostile, 1.25 * d);
    } else for (const x of L.hits || []) if (!near || seen(x)) {
      g.fillStyle = C.hostiletint; box(x);
      const a = X(O(x)), b = Y(R(x)), c = X(O(x) + 1), e = Y(R(x) + 1), m = (a + c) / 2, n = (b + e) / 2;
      g.fillStyle = C.hostile; g.beginPath(); g.moveTo(m, b); g.lineTo(c, n); g.lineTo(m, e); g.lineTo(a, n); g.fill();
    }
    for (const z of L.sunk || []) L.ships ? lost(z, C.friend, C.friendtint) : lost(z, C.hostile, C.hostiletint);
    for (const x of L.mines || []) line(L.left ? C.hostile : C.friend, Math.max(1.5 * d, q * 0.12), () => g.arc(X(O(x) + 0.5), Y(R(x) + 0.5), Math.max(q * 0.4, 3 * d), 0, 7));
    for (const z of L.doubt || []) {
      const [a, b, c, e] = bounds(z), pad = near ? 0 : 2 * d;
      g.setLineDash([4 * d, 3 * d]); frame(z, C.unknown, 2 * d, pad); g.setLineDash([]);
      g.fillStyle = C.unknown; g.font = `700 ${Math.max(15 * d, Math.min(q, 26 * d))}px "Sofia Sans Semi Condensed",sans-serif`; g.textBaseline = 'middle';
      if (near) { g.textAlign = 'center'; g.fillText('?', (X(a) + X(c)) / 2, (Y(b) + Y(e)) / 2); }
      else { const flip = X(c) > canvas.width - 14 * d; g.textAlign = flip ? 'right' : 'left'; g.fillText('?', flip ? X(a) - 5 * d : X(c) + 5 * d, (Y(b) + Y(e)) / 2); }
    }
    if (L.frames) {
      const k = L.ships ? C.hostile : C.friend, wide = z => z.length > 1 || q > 5 * d;     // одиночный выстрел на мелком поле обводится с запасом
      contour([...new Set(L.frames.filter(wide).flat())], k, 1.5 * d); L.frames.filter(z => !wide(z)).forEach(z => frame(z, k, 1.5 * d, 2 * d));
    }
    if (q < 5 * d) for (const z of groups(L.hits || [])) {
      const [a, b, c, e] = bounds(z), m = X((a + c) / 2), n = Y((b + e) / 2), h = 5 * d;
      g.fillStyle = C.hostile; g.beginPath(); g.moveTo(m, n - h); g.lineTo(m + h, n); g.lineTo(m, n + h); g.lineTo(m - h, n); g.fill();
    }
    if (L.spot) frame(L.spot, C.ink, 2 * d, 3 * d);
    if (L.ghost) {
      const z = L.ghost.cells, [a, b, c, e] = bounds(z), k = L.ghost.ok ? C.friend : C.hostile;
      fill(z, L.ghost.ok ? C.friendtint : C.hostiletint); contour(z, k, 2 * d);
      if (!L.ghost.ok) line(k, 2 * d, () => { g.moveTo(X(a), Y(b)); g.lineTo(X(c), Y(e)); g.moveTo(X(a), Y(e)); g.lineTo(X(c), Y(b)); });
    }
    if (L.aim) {                                     // прицел: рамка с четырьмя рисками
      const [a, b, c, e] = bounds(L.aim), mx = (X(a) + X(c)) / 2, my = (Y(b) + Y(e)) / 2, t = (near ? 9 : 8) * d;
      frame(L.aim, C.ink, 2 * d);
      line(C.ink, 2 * d, () => { g.moveTo(mx, Y(b)); g.lineTo(mx, Y(b) - t); g.moveTo(mx, Y(e)); g.lineTo(mx, Y(e) + t); g.moveTo(X(a), my); g.lineTo(X(a) - t, my); g.moveTo(X(c), my); g.lineTo(X(c) + t, my); });
    }
  }
  function enemyLayers() {
    const m = S.scout.model, L = {sectors: new Map(), miss: [], hits: [], sunk: [...S.game.records[BOT].sunk.values()], shots: S.shots, frames: last[ME], doubt: []};
    const sunk = new Set(L.sunk.flat()), open = new Set();
    for (let x = 0; x < N * N; x++) { const p = m.at(x); if (m.hit[p]) L.hits.push(x); else if (sunk.has(x)) continue; else if (m.water[p]) L.miss.push(x); else open.add(Sea.sectorOf(x, cfg)); }
    S.sectors.forEach((found, s) => { if (mode !== 'over' && (!found || open.has(s))) L.sectors.set(s, found); });   // проверенный целиком сектор больше не загадка
    m.suspects.forEach(g => { const xs = g.map(p => m.back(p)); L.doubt.push([Math.min(...xs), Math.max(...xs)]); });
    if (mode === 'over' && S.boards[BOT]) { const b = S.boards[BOT]; L.left = Object.values(b.placement).flat().filter(x => !b.hits.has(x)); L.mines = b.mines; }
    if (hint) L.heat = hint;
    if (ask) L.aim = aimZone();
    if (spot) L.spot = S.game.records[BOT].sunk.get(spot) || (mode === 'over' && S.boards[BOT]?.placement[spot]);
    return L;
  }
  function ownLayers() {
    if (mode === 'setup') {
      const L = {ships: Object.entries(placement).filter(([id]) => !held || +id !== held.id).flatMap(([, c]) => c), mines: mines.filter((_, i) => !held || held.mine !== i)};
      if (held) L.ghost = ghost(); else if (spot) L.spot = placement[spot];
      return L;
    }
    const b = S.boards[ME], sunk = [...b.sunk].map(id => b.placement[id]), gone = new Set(sunk.flat());
    return {ships: Object.values(b.placement).flat().filter(x => !gone.has(x)), miss: [...S.shotAt].filter(x => !b.grid.has(x)), hits: [...b.hits].filter(x => !gone.has(x)), sunk, mines: [...b.liveMines], frames: last[BOT]};
  }
  let lensView = {r0: 0, c0: 0, size: 17};
  function draw() {
    const L = mode === 'setup' ? ownLayers() : enemyLayers(), whole = {r0: 0, c0: 0, size: N};
    paint($('main'), L); axes($('main'), whole, K, cursor);
    const at = v => Math.max(0, Math.min(N - lensView.size, v - (lensView.size >> 1)));
    lensView = {...lensView, r0: at(Math.floor(cursor / N)), c0: at(cursor % N)};
    paint($('lens'), {...L, aim: L.aim || (L.ghost ? null : [cursor])}, lensView); axes($('lens'), lensView, 4, cursor);
    if (mode !== 'setup') { paint($('own'), ownLayers()); axes($('own'), whole, 2 * K); }
    $('at').textContent = cell(cursor); $('info').textContent = about(cursor);
  }
  /* Что известно о клетке под прицелом. */
  function about(x) {
    if (mode === 'setup') {
      if (held) return ghost().ok ? 'Место подходит.' : 'Сюда нельзя: рядом другой корабль или мина.';
      const id = +Object.keys(placement).find(k => placement[k].includes(x));
      return id ? card(byId[id]) : mines.includes(x) ? `Мина: попав в неё, ${foe()} теряет следующий выстрел.` : 'Пустая вода.';
    }
    const m = S.scout.model, p = m.at(x), s = Sea.sectorOf(x, cfg), found = S.sectors.get(s);
    const id = [...S.game.records[BOT].sunk].find(([, cells]) => cells.includes(x));
    const state = id ? `потоплен «${byId[id[0]].name}»` : m.hit[p] ? 'попадание, корабль на плаву' : m.suspects.some(g => g.includes(p)) ? 'рикошет, где-то здесь броня' : S.shots.has(x) ? 'промах' : m.water[p] ? 'пусто, рядом потопленный' : 'не проверена';
    return `Клетка: ${state}. Сектор ${sector(s)}: ${found === undefined ? 'разведки не было' : found ? 'разведка – есть' : 'разведка – нет'}.`;
  }
  const card = s => `«${s.name}», ${plural(s.area, 'клетка', 'клетки', 'клеток')}${s.skill ? `, ${GIFT[s.skill]}` : ''}.`;

  // --- силуэты флота ---
  const hulls = document.createElement('ul');
  hulls.innerHTML = [...fleet].sort((a, b) => b.area - a.area || a.id - b.id).map(s => {
    const form = s.orientations.reduce((p, f) => { const w = v => Math.max(...v.map(c => c[1])) - Math.max(...v.map(c => c[0])); return w(f) > w(p) ? f : p; }, s.cells);
    const u = 4, h = Math.max(...form.map(c => c[0])) + 1, w = Math.max(...form.map(c => c[1])) + 1, own = new Set(form.map(c => c.join()));
    const solid = form.map(([r, c]) => `M${c * u} ${r * u}h${u}v${u}h-${u}z`).join('');
    const rim = form.map(([r, c]) => (own.has(`${r - 1},${c}`) ? '' : `M${c * u} ${r * u}h${u}`) + (own.has(`${r + 1},${c}`) ? '' : `M${c * u} ${r * u + u}h${u}`)
      + (own.has(`${r},${c - 1}`) ? '' : `M${c * u} ${r * u}v${u}`) + (own.has(`${r},${c + 1}`) ? '' : `M${c * u + u} ${r * u}v${u}`)).join('');
    const mx = w * u / 2, my = h * u / 2, k = Math.min(w, h) * u / 2;
    return `<li data-id="${s.id}"><svg role="img" width="${w * u}" height="${h * u}" viewBox="0 0 ${w * u} ${h * u}" shape-rendering="geometricPrecision"><path class="solid" d="${solid}"/><path class="hull" d="${rim}"/><path class="cut" d="M${mx - k} ${my + k}L${mx + k} ${my - k}"/></svg></li>`;
  }).join('');
  const rank = [...hulls.children];
  function silhouettes() {
    const sunk = mode === 'setup' ? new Map() : S.game.records[BOT].sunk;
    for (const li of rank) {
      const s = byId[li.dataset.id], x = sunk.has(s.id);
      $(x ? 'lost' : 'fleet').append(li); li.firstChild.setAttribute('aria-label', `${s.name}, ${s.area}${x ? ', потоплен' : ''}`);
    }
    $('fleethead').textContent = mode === 'setup' ? 'Состав флота' : `Флот ${foe(1)}`;
    $('fleetleft').textContent = mode === 'setup' ? `${fleet.length} кораблей, ${cfg.fleet_area} клеток` : `в строю ${fleet.length - sunk.size} из ${fleet.length}`;
    const n = skill => fleet.filter(s => s.skill === skill && !sunk.has(s.id)).length;
    $('ship').textContent = spot ? card(byId[spot]) : mode === 'setup' ? `${mouse ? 'Наведите' : 'Нажмите'} на силуэт, чтобы узнать корабль.`
      : `Авианосцев ${n('aviation')}, с калибром ${n('caliber') + n('main_caliber')}, с торпедой ${n('torpedo')}. ` + (n('caliber') + n('main_caliber') ? `Залп ${left(BOT, 'salvo') ? `через ${left(BOT, 'salvo')}` : 'готов'}, у` : 'У') + `дар ${left(BOT, 'nuke') ? `через ${left(BOT, 'nuke')}` : 'готов'}.`;
  }
  $('fleets').addEventListener('pointerover', e => { const li = e.target.closest('li'); if (li && spot !== +li.dataset.id) { spot = +li.dataset.id; silhouettes(); draw(); } });
  $('fleets').addEventListener('pointerleave', e => { if (e.pointerType === 'mouse') { spot = 0; silhouettes(); draw(); } });

  // --- средства: что есть и через сколько своих ходов ---
  const SKILL = {recon: ['Разведка', 'recon_every'], salvo: ['Залп', 'salvo_every'], nuke: ['Удар', 'nuke_every'], torpedo: ['Торпеда', 'torpedo_from_turn']};
  let mend = 'auto';
  const left = (side, s) => Math.max(0, S.game.readyAt[side][s] - S.game.turns[side]);
  function arms() {
    const live = skill => S.game.alive(ME, skill), guns = S.game.guns(ME).length, tubes = S.game.torpedoes(ME).length;
    const what = {recon: plural(1 + live('aviation').length, 'сектор', 'сектора', 'секторов'), salvo: plural(guns, 'выстрел', 'выстрела', 'выстрелов'), nuke: 'сектор целиком', torpedo: `осталось ${tubes}`};
    const mine = ask && ask.q.kind === 'skill';
    Object.entries(SKILL).forEach(([s, [name, every]], i) => {
      const b = $('counts').children[i], none = s === 'salvo' ? !guns : s === 'torpedo' && !tubes, wait = left(ME, s), ok = !none && !wait;
      b.className = none ? 'none' : ok ? 'ready' : ''; b.setAttribute('aria-disabled', !(ok && mine)); b.setAttribute('aria-pressed', !!ask && ask.skill === s);
      b.innerHTML = `<span><b>${name}</b><small>${none ? (s === 'salvo' ? 'орудий нет' : 'больше нет') : ok ? what[s] : `через ${wait}<i> ${plural(wait, 'ход', 'хода', 'ходов').split(' ')[1]}</i>`}</small></span>`
        + (ok ? `<em>${ask && ask.skill === s ? '✓' : 'готово'}</em>` : '') + `<u style="width:${none ? 0 : 100 * (1 - Math.min(wait / cfg[every], 1))}%"></u>`;
    });
    const mended = S.game.records[ME].repairUsed, dock = live('repair').length;
    const rows = [['Мины', live('mines').length ? `действуют: ${S.boards[ME].liveMines.size}` : 'нет «Амура»', !live('mines').length],
      ['Ремонт', mended ? 'сделан' : !dock ? 'нет «Вестала»' : null, mended || !dock]];
    $('arms').innerHTML = rows.map(([a, b, off]) => `<tr class="${off ? 'off' : ''}"><td>${a}</td><td>${b ?? '<select id="mend" aria-label="Когда чинить"><option value="auto">автоматически</option><option value="next">при ударе</option><option value="hold">приберечь</option></select>'}</td></tr>`).join('');
    if ($('mend')) { $('mend').value = mend; $('mend').onchange = e => { S.data.mend = mend = e.target.value; store(); }; }
  }
  $('skills').innerHTML = [['Авианосцы', '3', 'по сектору разведки'], ['Калибр', '6', 'по выстрелу в залпе'], ['Торпеды', '3', `линия в ${cfg.torpedo_length} клетку`],
    ['Броня', '3', 'держит первый удар'], ['Вестал', '1', 'чинит до 3 клеток'], ['Амур', '1', 'мины действуют, пока цел'], ['Замволт', '1', 'не виден разведке'], ['Брандер', '1', 'потопленный бьёт 5×5']].map(([a, b, c]) => `<tr><td>${a}${b > 1 ? ', ' + b : ''}</td><td>${c}</td></tr>`).join('');
  /* Жетон хода: номер и сторона. */
  function whose(side, top, word, ply) { $('token').className = side === ME ? '' : 'foe'; $('token').innerHTML = `<b>${top}</b>${word}`; $('ply').textContent = ply; }

  // --- расстановка ---
  const presets = [['Случайно', {}], ['По всему полю', {placement: 1}], ['Кучно', {placement: -1}], ['По краям', {edges: 1}], ['Ближе к центру', {edges: -1}]];
  function shuffle(i) {
    preset = i;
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
    if (net.mine) return;          // расстановка уже объявлена сопернику
    if (held) {
      const g = ghost();
      if (!g.ok) return say('Сюда нельзя: корабли не касаются друг друга, мины стоят на пустой воде.');
      if (held.mine !== undefined) mines[held.mine] = cursor; else placement[held.id] = g.cells;
      held = null; preset = -1;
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
  const say = (text, title = 'Расстановка', special = false, warn = false) => { $('order').innerHTML = `<b>${esc(title)}</b>${esc(text)}`; $('order').className = warn ? 'warn' : ''; $('orderline').className = special ? 'order special' : 'order'; };
  function setup() {
    mode = document.body.dataset.mode = 'setup'; S = null; ask = null; hint = null; spot = 0; ME = 0; BOT = 1;
    for (const id of ['score', 'counts', 'armsbox', 'ownbox', 'logbox', 'end']) $(id).hidden = true;
    for (const id of ['setupbox', 'skillbox', 'blank']) $(id).hidden = false;
    whose(ME, fleet.length, 'кораблей', 'Расстановка флота');
    say(held ? (held.id ? `«${byId[held.id].name}» поднят. Укажите новое место.` : 'Мина поднята. Укажите новое место.')
      : net.mine ? 'Бой начнётся, когда соперник закончит расстановку.' : 'Нажмите на корабль или мину, чтобы переставить.', held ? 'Перестановка' : net.mine ? 'Флот готов' : 'Ваше поле');
    tools(held ? [...(held.id ? [['Повернуть', () => { rotate++; setup(); }]] : []), ['Отменить', () => { held = null; setup(); }]] : net.mine ? [['Ждём соперника', null], ['Отменить', withdraw]] : [['Начать бой', begin, 'go wide']]);
    if (levelNow === 'net' && !held && (net.mine || !linked())) $('tools').firstChild.setAttribute('aria-disabled', true);
    $('presets').replaceChildren(...presets.map(([name], i) => {
      const b = document.createElement('button'); b.textContent = name; b.onclick = () => { shuffle(i); $('presets').children[i].focus({preventScroll: true}); };
      b.setAttribute('aria-pressed', i === preset); b.disabled = !!net.mine; return b; }));
    $('fresh').disabled = !!net.mine; $('level').value = levelNow; $('level').disabled = !!net.mine; linkbox();
    legend([['ship', 'Ваш корабль'], ['mine', 'Мина']]); silhouettes(); draw();
  }
  $('level').onchange = () => { levelNow = $('level').value; if (levelNow !== 'net') unlink(); setup(); };
  const tools = list => {
    const kept = $('tools').contains(document.activeElement) && document.activeElement.textContent;
    $('tools').replaceChildren(...list.map(([text, act, cls, pressed]) => {
      const b = document.createElement('button'); b.textContent = text; b.onclick = act; if (cls) b.className = cls;
      if (pressed !== undefined) b.setAttribute('aria-pressed', pressed); return b; }));
    if (kept) ([...$('tools').children].find(b => b.textContent === kept) || $('main')).focus({preventScroll: true});
  };

  // --- партия ---
  function begin(e) {
    if (levelNow === 'net') return declare(e);
    const theirs = SeaBot.placeFleet(fleet, cfg, Math.random, trained);
    battle({seed: Math.floor(Math.random() * 2 ** 31), level: levelNow, log: [], boards: [{ships: placement, mines}, {ships: theirs, mines: Sea.layMines(cfg, theirs, Math.random)}]});
  }
  /* У сетевой партии свой ключ с номером стороны: два окна на одном компьютере не затирают друг друга. */
  const keyOf = d => d && d.net ? `${KEY}-net-${d.net.id}-${d.net.me}` : KEY;
  const store = () => {
    const d = S.data, key = keyOf(d);
    if (d.net) Object.assign(d, {ply: S.game.ply, at: Date.now()});
    try { localStorage.setItem(key, JSON.stringify(d)); if (d.net) sessionStorage.setItem(TAB, key); } catch { /* без сохранения игра всё равно идёт */ }
  };
  const forget = () => { try { localStorage.removeItem(keyOf(S && S.data)); sessionStorage.removeItem(TAB); } catch { /* нечего удалять */ } };
  const pause = ms => new Promise(done => setTimeout(done, ms));

  async function battle(data) {
    const id = ++run, rnd = Sea.random(data.seed), far = data.net;
    [ME, BOT] = far && far.me ? [1, 0] : [0, 1];
    const boards = data.boards.map(b => b && new Sea.Board(fleet, cfg, b.ships, b.mines.slice()));
    const strategy = data.level === 'easy' ? {...trained, reading: 0} : trained;
    S = {data, boards, sectors: new Map(), shotAt: new Set(), shots: new Set(), lines: [[], []], stale: [false, false], queue: [], lost: false, inbox: new Map(), lent: 0, kept: net.kept, staff: !far || far.hints,
      bot: far ? null : new SeaBot.Bot(fleet, cfg, BOT, boards[BOT], rnd, strategy),
      scout: new SeaBot.Bot(fleet, cfg, ME, boards[ME], rnd, {...trained, reading: 0})};
    S.game = new Sea.Game(fleet, cfg, boards, onEvent); net.kept = Infinity;
    mode = document.body.dataset.mode = 'battle'; last = {0: [], 1: []}; hint = null; mend = data.mend || 'auto'; spot = 0; pick = 'shot';
    for (const box of ['score', 'counts', 'ownbox', 'logbox', 'armsbox']) $(box).hidden = false;
    for (const box of ['end', 'setupbox', 'skillbox', 'blank']) $(box).hidden = true;
    $('foe').textContent = cap(foe()); $('foelog').textContent = `Выстрелы ${foe(1)}`; $('log1').setAttribute('aria-label', `Выстрелы ${foe(1)}`);
    $('fresh').disabled = false; linkbox(); if (far) awake();
    const it = S.game.play();
    let step = it.next(), done = 0;
    while (!step.done) {
      const q = step.value;
      let value, own;
      if (q.kind === 'answer' && q.side === ME) value = own = boards[ME][q.how](q.what);    // своё поле отвечает само, и при повторе тоже
      if (done < data.log.length) {
        value = data.log[done];
        if (far && !trusted(q, value, own, done)) return dead('Запись партии повреждена: её не продолжить.');
      } else {
        if (!S.live) { S.live = true; panel(); if (far) store(); }     // после восстановления панели заполняются сразу
        if (far && !net.synced) return offline();
        if (far && q.side === BOT) { await_(q); value = await hear(done); if (id !== run) return; }
        else if (q.kind === 'answer') { /* ответ уже готов */ }
        else if (q.side === BOT) { status(q); await pause(q.kind === 'repair' ? 0 : 260); if (id !== run) return; value = botMove(q); }
        else if (q.kind === 'repair') value = myRepair(q);
        else if (S.queue.length) value = S.queue.shift();                        // цель уже выбрана вместе с умением
        else value = await order(q);
        if (id !== run) return;            // начата другая партия
        if (value === undefined && q.side === ME) value = null;
        if (far && q.side === BOT && !SeaNet.legal(S.game, q, value)) return dead('Пришёл недопустимый ход: эту партию не продолжить.');
        data.log.push(value); store();
        if (far && q.side === ME) net.link?.send({t: 'move', id: far.id, i: done, v: value});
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
    if (mend === 'next') {
      const most = [...S.boards[ME].damaged()].sort((a, b) => b[1].length - a[1].length)[0];
      if (most) { return most[1].slice(0, cfg.repair_cells); }
    }
    return mend === 'auto' ? S.scout.decide(q) : null;
  }
  function onEvent(e) {
    S.bot?.observe(e); S.scout.observe(e);
    if (e.type === 'turn') { S.stale[e.side] = true; if (e.side === ME) S.lost = e.shotLost; if (e.shotLost) note(e.side, 'miss', 'мина: выстрел пропущен'); }
    if (e.type === 'recon') { if (e.side === ME) S.sectors.set(e.sector, e.found); note(e.side, e.found ? 'yes' : 'no', `${sector(e.sector)} разведка: ${e.found ? 'есть' : 'нет'}`); }
    if (e.type === 'shot') {
      if (S.stale[e.side]) { last[e.side] = []; S.stale[e.side] = false; }     // рамка держится до следующего огня этой стороны
      last[e.side].push(e.zone); if (e.side === BOT) e.zone.forEach(x => S.shotAt.add(x)); else if (!e.ricochet) e.zone.forEach(x => S.shots.add(x));   // после рикошета клетки ещё под вопросом
      const target = e.kind === 'nuke' ? sector(Sea.sectorOf(e.center, cfg)) : cell(e.center);
      note(e.side, e.sunk.length ? 'sunk' : e.hits.length ? 'hit' : e.ricochet ? 'armor' : 'miss', `${target} ${KIND[e.kind]}: ${e.hits.length > 1 ? `попаданий ${e.hits.length}` : e.hits.length ? 'попадание' : 'мимо'}`
        + e.sunk.map(s => `, потоплен «${byId[s.id].name}»`).join('') + (e.ricochet ? ', рикошет' : '') + (e.mine ? ', мина' : ''));
    }
    if (e.type === 'repair') note(e.side, 'fix', `ремонт ${e.cells.map(cell).join(', ')}`);
    if (S.live) { hint = null; panel(); draw(); }
  }
  const note = (side, mark, text) => { S.lines[side].unshift([S.game.ply, mark, text]); S.lines[side].length = Math.min(S.lines[side].length, 80); };
  function panel() {
    const [mine, theirs] = [S.game.records[BOT].area, S.game.records[ME].area], part = v => Math.min(100, 100 * v / cfg.victory_area) + '%';
    const rest = v => v >= cfg.victory_area ? 'порог взят' : `ещё ${cfg.victory_area - v}`;
    $('goal').textContent = `до ${cfg.victory_area}`;
    $('ub').style.width = part(mine); $('bb').style.width = part(theirs); $('un').textContent = mine; $('bn').textContent = theirs;
    $('ul').textContent = rest(mine); $('bl').textContent = rest(theirs);
    $('ownleft').textContent = `в строю ${fleet.length - S.game.records[ME].sunk.size} из ${fleet.length}`;
    for (const s of [ME, BOT]) { const top = S.lines[s][0]?.[0]; $('log' + (s === ME ? 0 : 1)).innerHTML = S.lines[s].map(([n, m, t]) => `<li class="${n === top ? 'new' : ''}"><span>${n}</span>${sign(m)}${esc(t)}</li>`).join(''); }
    const L = enemyLayers(), known = L.miss.length + L.hits.length + L.sunk.flat().length, found = [...S.sectors.values()].filter(Boolean).length;
    legend([['unseen', 'Не проверено', N * N - known], ['seen', 'Пусто', L.miss.length], ['hit', 'Попадание', L.hits.length], ['sunk', 'Потоплен', L.sunk.length],
      ...(mode === 'over' && !S.boards[BOT] ? [] : mode === 'over' ? [['left', 'Уцелел', fleet.length - L.sunk.length], ['trap', `Мина ${foe(1)}`]] : [['yes', 'Сектор: есть', [...L.sectors.values()].filter(Boolean).length], ['no', 'Сектор: нет', S.sectors.size - found], ...(L.doubt.length ? [['armor', 'Где-то броня', L.doubt.length]] : []), ['last', 'Ваш последний огонь']])]);
    silhouettes(); arms();
  }
  const freeze = () => { ask = null; for (const b of $('tools').children) { b.onclick = null; b.setAttribute('aria-disabled', true); } arms(); };
  const status = q => {
    freeze(); whose(BOT, S.game.ply, foe(), `Ход ${S.game.ply} из ${cfg.max_plies}`); say(q.kind === 'sector' ? 'Ведёт разведку.' : 'Выбирает цель.', `Ходит ${foe()}`);
  };

  // --- приказ игрока ---
  const isSector = q => q.kind === 'sector' || q.kind === 'nuke';
  function aimZone(q = ask.v) {
    if (!q) return [cursor];
    if (isSector(q)) return Sea.sectorCells(Sea.sectorOf(cursor, cfg), cfg);
    const kind = {shot: 'normal', last_word: 'last_word', torpedo: 'torpedo'}[q.kind] || byId[q.ships[0]].skill;
    return Sea.shotZone(kind, cursor, cfg, axis);
  }
  function describe(q) {
    const c = cfg;
    if (q.kind === 'sector') return ['Разведка', `Укажите сектор. Осталось запросов: ${q.left}.`];
    if (q.kind === 'nuke') return ['Ядерный удар', 'Укажите сектор: он будет поражён целиком.'];
    if (q.kind === 'salvo') return [`«${byId[q.ships[0]].name}»`, `Залп ${byId[q.ships[0]].skill === 'main_caliber' ? '5×5' : '3×3'}. Осталось выстрелов: ${q.ships.length}.`];
    if (q.kind === 'torpedo') return [`Торпеда: «${byId[q.ships[0]].name}»`, `${c.torpedo_length} клетка ${axis === 'row' ? 'по строке' : 'по столбцу'}.`];
    if (q.kind === 'last_word') return ['Последнее слово', 'Ваш брандер потоплен. Ответный выстрел 5×5.'];
    const m = S.scout.model, hits = []; for (let x = 0; x < N * N; x++) if (m.hit[m.at(x)]) hits.push(x);
    const z = groups(hits).sort((a, b) => b.length - a.length)[0];
    return ['Обычный выстрел', z ? `Подбита цель у ${cell(z[0])}, попаданий: ${z.length}. Добейте её.` : mouse ? 'Нажмите клетку на поле.' : 'Коснитесь поля, затем «Огонь».'];
  }
  /* Вопрос, который задаст движок, когда умение применят. */
  const target = skill => ({shot: S.lost ? null : {kind: 'shot'}, recon: {kind: 'sector', left: 1 + S.game.alive(ME, 'aviation').length}, nuke: {kind: 'nuke'},
    salvo: {kind: 'salvo', ships: S.game.guns(ME)}, torpedo: {kind: 'torpedo', ships: S.game.torpedoes(ME)}})[skill];
  function order(q) {
    pick = 'shot';
    if (S.told !== S.game.ply) { S.told = S.game.ply; $('live').textContent = [ME, BOT].map(s => S.lines[s].filter(l => l[0] >= S.game.ply - 2).map(l => `${s === ME ? 'Вы' : cap(foe())}: ${l[2]}`).join('. ')).join('. '); }
    return new Promise(resolve => { ask = {q, resolve}; orders(); draw(); });
  }
  function choose(skill) {
    if (!ask || ask.q.kind !== 'skill' || !ask.q.ready.includes(skill)) return;
    pick = pick === skill ? 'shot' : skill; hint = null; orders(); draw();
  }
  function orders(warning) {
    const q = ask.q, free = q.kind === 'skill', v = ask.v = free ? target(pick) : q;
    ask.skill = free ? pick : {sector: 'recon', nuke: 'nuke', salvo: 'salvo', torpedo: 'torpedo'}[q.kind];
    const [title, text] = v ? describe(v) : ['Выстрел потерян', 'Сработала мина. Примените умение или закончите ход.'];
    say(warning || (hint ? 'Чем гуще жёлтый, тем вероятнее корабль.' : text), title, v && v.kind !== 'shot', !!warning); whose(ME, S.game.ply, 'вы', `Ход ${S.game.ply} из ${cfg.max_plies}`); arms();
    const wide = mouse && v && v.kind !== 'torpedo' ? 'wide' : '';
    tools([
      ...(v && v.kind === 'torpedo' ? [[mouse ? 'Повернуть (R)' : 'Повернуть', () => { axis = axis === 'row' ? 'column' : 'row'; orders(); draw(); }]] : []),
      ...(v && !S.staff ? [] : v ? [['Карта штаба', () => { hint = hint ? null : S.scout.model.probabilities(); orders(); draw(); }, wide, !!hint]] : [['Закончить ход', () => answer(null), 'go wide']]),
      ...(v && S.staff ? [['Решить за меня', staff, wide || (mouse ? 'wide' : '')]] : []),
      ...(mouse || !v ? [] : [['Огонь ' + (isSector(v) ? sector(Sea.sectorOf(cursor, cfg)) : cell(cursor)), fire, v.kind === 'torpedo' ? 'go' : 'go wide']])]);
  }
  /* Штаб выбирает цель для того, что на экране; умения сам не тратит. */
  function staff() {
    const value = S.scout.decide(ask.v);
    value === null ? orders('Штаб советует приберечь торпеду: верной цели нет.') : send(value);
  }
  /* Отправляет цель; если умение только выбрано, сначала называет его движку. */
  function send(value) {
    if (ask.q.kind !== 'skill') return answer(value);
    S.queue.push(value); answer(pick === 'shot' ? null : pick);
  }
  function answer(value) { const {resolve} = ask; ask = null; hint = null; resolve(value); }
  function fire() {
    if (!ask || !ask.v) return;
    const q = ask.v, m = S.scout.model, p = m.at(cursor), s = Sea.sectorOf(cursor, cfg);
    if (q.kind === 'shot' && (m.water[p] || m.hit[p])) return orders(`${cell(cursor)}: здесь уже всё известно, выберите другую клетку.`);
    if (q.kind === 'sector' && S.sectors.has(s)) return orders(`Сектор ${sector(s)} уже разведан: ${S.sectors.get(s) ? 'есть' : 'нет'}.`);
    if (isSector(q)) return send(s);
    if (q.kind === 'salvo') return send({ship: q.ships[0], center: cursor});
    if (q.kind === 'torpedo') return send({ship: q.ships[0], center: cursor, axis});
    send(cursor);
  }
  function finish() {
    if (S.data.net) return curtain();
    const r = S.game.result, w = S.bot.model.styleWeights(), top = w.indexOf(Math.max(...w)), won = r.winner === ME;
    mode = document.body.dataset.mode = 'over'; ask = null; tools([['Сыграть ещё', restart, 'go wide']]);
    const title = won ? 'Победа' : r.winner === null ? 'Ничья' : 'Победил бот';
    whose(won || r.winner === null ? ME : BOT, r.plies, 'ходов', 'Партия окончена'); say('Видны и непотопленные корабли с минами.', 'Поле бота открыто');
    $('end').innerHTML = `<h2>${title}: ${r.area[ME]} против ${r.area[BOT]} клеток</h2>
      <p>${r.reason === 'area' ? `Порог в ${cfg.victory_area} клеток взят.` : 'Исчерпан предел ходов.'}</p>
      ${S.data.level === 'easy' ? '' : `<p>${top && w[0] < 0.1 ? `Бот решил, что вы ставите корабли ${esc(S.bot.model.styleNames[top])} (уверенность ${Math.round(w[top] * 100)}%), и искал там чаще.` : 'Определённой манеры в вашей расстановке бот не нашёл.'}</p>`}`;
    $('armsbox').hidden = $('counts').hidden = true;
    $('end').hidden = false; forget(); panel(); draw();
  }
  /* Конец сетевой партии: стороны открывают расстановки и сверяют их с ответами. */
  function curtain() {
    const r = S.game.result, won = r.winner === ME;
    mode = document.body.dataset.mode = 'over'; freeze(); tools([['Сыграть ещё', restart, 'go wide']]);
    whose(won || r.winner === null ? ME : BOT, r.plies, 'ходов', 'Партия окончена');
    $('armsbox').hidden = $('counts').hidden = true; $('end').hidden = false; store();
    net.link?.send({t: 'reveal', id: S.data.net.id, board: S.data.boards[ME], salt: S.data.net.salt});
    S.reveal ? unveil(S.reveal) : verdict();
  }
  function unveil(m) {
    S.boards[BOT] = SeaNet.audit(fleet, cfg, S.data.log, BOT, S.data.net.commit, m); S.opened = true;
    net.link?.send({t: 'seen', id: S.data.net.id}); if (S.sure) forget(); verdict();
  }
  function verdict() {
    const r = S.game.result, title = r.winner === ME ? 'Победа' : r.winner === null ? 'Ничья' : 'Победил соперник', b = S.boards[BOT];
    say(b ? 'Видны и непотопленные корабли с минами.' : S.opened ? 'Его расстановка не прошла проверку.' : 'Соперник пока не открыл его.', b ? 'Поле соперника открыто' : 'Поле соперника закрыто');
    $('end').innerHTML = `<h2>${title}: ${r.area[ME]} против ${r.area[BOT]} клеток</h2>
      <p>${r.reason === 'area' ? `Порог в ${cfg.victory_area} клеток взят.` : 'Исчерпан предел ходов.'}</p>
      ${b ? '<p>Расстановка соперника совпала со всеми его ответами.</p>' : S.opened ? '<p>Внимание: расстановка соперника не сходится с его ответами в бою.</p>' : '<p>Ответы соперника в бою пока не проверены: для этого он должен открыть поле.</p>'}`;
    linkbox(); panel(); draw();
  }
  function restart() {
    run++; ask = null;
    if (S && S.data.net && mode === 'battle' && !S.dead) net.link?.send({t: 'quit', id: S.data.net.id});
    forget(); net.alien = false; shuffle(0);
  }

  // --- партия по сети: браузеры соединяются напрямую, а страница со своего сервера – через него ---
  const home = window.SEA_SERVER;
  const net = {link: null, stage: 'idle', note: '', code: '', mine: null, theirs: null, alien: false, tail: false, synced: false, kept: Infinity, made: []};
  const linked = () => !!net.link && net.link.ready;
  const playing = () => S && S.data.net && !S.dead ? S : null;
  const word = () => Array.from(crypto.getRandomValues(new Uint8Array(16)), v => v.toString(16).padStart(2, '0')).join('');
  const sum = log => SeaNet.sha256(JSON.stringify(log));
  const hello = () => { const g = playing(); net.link.send({t: 'hello', game: g && {id: g.data.net.id, me: g.data.net.me, have: g.data.log.length, sum: sum(g.data.log)}}); };
  const hear = i => new Promise(done => { S.inbox.has(i) ? done(S.inbox.get(i)) : S.wait = {i, done}; });
  /* Ответы и ремонт приходят сами, поэтому о них не сообщается. */
  const await_ = q => { q.kind === 'answer' || q.kind === 'repair' ? freeze() : status(q); draw(); };
  /* Экран не гаснет во время боя: уснувший телефон рвёт соединение. */
  const awake = () => { if (playing() && mode === 'battle' && !document.hidden) navigator.wakeLock?.request('screen').catch(() => { /* не разрешено */ }); };
  document.addEventListener('visibilitychange', awake);
  addEventListener('beforeunload', e => { if (playing() && mode === 'battle' && linked()) e.preventDefault(); });

  /* Запись партии из памяти или от соперника. Свои ответы должны совпасть с полем, а своих решений
     соперник может вернуть лишь несколько последних – если браузер не успел их сохранить. */
  function trusted(q, v, own, i) {
    if (!SeaNet.legal(S.game, q, v)) return false;
    if (q.side !== ME) return true;
    if (q.kind === 'answer') return JSON.stringify(own) === JSON.stringify(v);
    return i < S.kept || ++S.lent <= 12;
  }
  /* Без связи ходы не принимаются: иначе записи сторон могли бы разойтись. */
  function offline() {
    run++; freeze(); hint = null; whose(ME, S.game.ply, 'ход', `Ход ${S.game.ply} из ${cfg.max_plies}`);
    net.alien ? say('На устройстве соперника этой партии нет.', 'Не та партия', false, true) : say(home ? 'Партия сохранена и продолжится сама.' : 'Партия сохранена. Соединитесь с соперником, и бой продолжится.', 'Нет связи');
    linkbox(); draw();
  }
  function fight(d) { const id = run + 1; return battle(d).catch(() => { if (id === run) dead('Партия остановлена: запись не читается.'); }); }
  function dead(text) {
    run++; forget(); S.dead = true; freeze(); hint = null; tools([['Новая партия', restart, 'go wide']]);
    whose(ME, S.game.ply, 'ходов', 'Партия прервана'); say(text, 'Партия прервана', false, true); linkbox(); draw();
  }
  /* Флот готов: сопернику уходит только отпечаток расстановки. */
  function declare(e) {
    if (net.mine || e && e.detail > 1) return;           // второй щелчок по «Новая партия» попадает сюда же
    if (!linked()) return say(home ? 'Бой можно начать, когда соперник откроет эту страницу.' : 'Сначала соединитесь: создайте партию или вставьте код соперника.', 'Соперника ещё нет', false, true);
    const board = {ships: placement, mines}, salt = word();
    net.mine = {board, salt, hints: $('hints').checked, commit: SeaNet.seal(board, salt)};
    ready(); setup(); meet();
  }
  function ready() {
    const a = net.mine;
    a.coin = word(); a.seal = SeaNet.sha256(a.coin); a.told = false;
    net.link.send({t: 'ready', seal: a.seal, hints: a.hints, commit: a.commit});
  }
  function withdraw() { if (!net.mine || net.mine.told) return; net.mine = null; net.link?.send({t: 'unready'}); setup(); }
  /* Оба готовы: первый ход решают два случайных числа. Сначала стороны обменялись их отпечатками,
     поэтому подобрать своё число под чужое нельзя. */
  function meet() {
    const {mine: a, theirs: b} = net;
    if (!a || !b || mode !== 'setup') return;
    if (!a.told) { a.told = true; net.link.send({t: 'coin', coin: a.coin, to: b.seal}); setup(); }
    if (!b.coin) return;
    const odd = parseInt(a.coin.at(-1), 16) + parseInt(b.coin.at(-1), 16) & 1, me = !!odd === a.coin > b.coin ? 0 : 1, boards = [null, null];
    boards[me] = a.board; net.synced = true; net.mine = net.theirs = null;
    fight({seed: 1, level: 'net', log: [], boards, net: {id: SeaNet.sha256([a.coin, b.coin].sort().join()).slice(0, 16), me, hints: a.hints && b.hints, commit: b.commit, salt: a.salt}});
  }
  function receive(m) {
    if (m.t === 'hello' && !S && m.game && !net.mine) {       // соперник ждёт партию, которая здесь только сохранена
      const kept = saves(99).find(d => d.net.id === m.game.id && d.net.me === 1 - m.game.me);
      if (kept) { resume(kept); hello(); }
    }
    const g = playing(), d = g && g.data;
    if (m.t === 'hello') {
      const same = g && m.game && m.game.id === d.net.id && m.game.me === 1 - d.net.me;
      net.alien = !!g && mode === 'battle' && !same;
      if (!same) return net.alien ? offline() : linkbox();
      const {have} = m.game, more = d.log.length - have;
      net.tail = more < 0;
      if (more < 0) return;                          // у соперника запись длиннее: он пришлёт остаток
      if (sum(d.log.slice(0, have)) !== m.game.sum) { net.link.send({t: 'split', id: d.net.id}); return dead('Записи партии у вас и у соперника разошлись.'); }
      if (more) net.link.send({t: 'tail', id: d.net.id, from: have, list: d.log.slice(have)});
      net.synced = true; fight(d);
    } else if (m.t === 'tail') {
      if (!net.tail || !d || m.id !== d.net.id || m.from !== d.log.length || !Array.isArray(m.list)) return;
      net.tail = false; net.synced = true; net.kept = d.log.length; d.log.push(...m.list); fight(d);
    } else if (m.t === 'split') {
      if (g && m.id === d.net.id) dead('Записи партии у вас и у соперника разошлись.');
    } else if (m.t === 'ready') {
      if (![m.seal, m.commit].every(x => /^[0-9a-f]{64}$/.test(x)) || net.mine && net.mine.seal === m.seal) return;
      net.theirs = {seal: m.seal, hints: m.hints === true, commit: m.commit}; if (net.mine) net.mine.told = false;
      linkbox(); meet();
    } else if (m.t === 'coin') {
      if (!net.mine || !net.theirs || m.to !== net.mine.seal || typeof m.coin !== 'string' || SeaNet.sha256(m.coin) !== net.theirs.seal) return;
      net.theirs.coin = m.coin; meet();
    } else if (m.t === 'unready') {                   // своё число уже названо – нужно новое
      net.theirs = null; if (net.mine && net.mine.told) ready();
      if (mode === 'setup') setup();
    } else if (m.t === 'move') {
      if (!g || m.id !== d.net.id || net.alien) return;
      g.inbox.set(m.i, m.v);
      if (g.wait && g.wait.i === m.i) { const {done} = g.wait; g.wait = null; done(m.v); }
    } else if (m.t === 'reveal') {
      if (!g || m.id !== d.net.id) return;
      if (g.opened) return net.link.send({t: 'seen', id: m.id});
      mode === 'over' ? unveil(m) : g.reveal = m;
    } else if (m.t === 'seen') {
      if (g && m.id === d.net.id && mode === 'over') { g.sure = true; if (g.opened) forget(); linkbox(); }
    } else if (m.t === 'quit' && g && m.id === d.net.id && mode === 'battle') dead('Соперник вышел из партии.');
  }
  function unlink(note = '', link = null) {
    if (!link) net.link?.close();
    Object.assign(net, {link, stage: link ? 'server' : 'idle', note, code: '', mine: null, theirs: null, alien: false, tail: false, synced: false});
  }
  function connect() {
    const typed = $('ip').value, ip = SeaNet.address(typed);
    if (typed.trim() && !ip) throw new Error('IP-адрес записан неверно. Пример: 192.168.43.1');
    unlink();
    const on = {
      open: () => {
        const inside = $('linkbox').contains(document.activeElement);
        net.stage = 'open'; net.note = ''; hello();
        mode === 'setup' ? setup() : linkbox();
        if (inside) (mode === 'setup' && $('tools').firstChild || $('main')).focus({preventScroll: true});
      },
      message: m => { if (link === net.link) receive(m); },
      lost: () => {
        if (link !== net.link) return;
        unlink(mode !== 'setup' ? '' : home ? 'Соперник отключился.' : 'Связь прервалась. Соединитесь заново.', home && link); mode === 'setup' ? setup() : mode === 'battle' && !S.dead && S.data.net ? offline() : linkbox();
      },
      state: () => { if (link === net.link) linkbox(); }};
    const link = net.link = home ? new SeaNet.Relay(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}${location.pathname}`, home.build, on) : new SeaNet.Link(VERSION, on, ip);
    if (home) net.stage = 'server';
    return link;
  }
  /* Выполняет шаг соединения; ошибка показывается словами, а шаг остаётся прежним. */
  async function attempt(work, after, busy = true) {
    const before = net.stage; let link;
    net.note = ''; if (busy) $('linkact').disabled = true;
    if (busy === 'new') $('linknote').textContent = 'Готовим код…';
    try { link = busy === 'new' ? connect() : net.link; net.stage = before; const code = await work(link); if (link !== net.link || link.ready) return; net.code = code || ''; net.made.push(net.code); net.stage = after; }
    catch (e) { if (link && link !== net.link) return; net.note = e.message; net.stage = before; }
    linkbox(true);
  }
  function saves(most = 2) {
    const out = [];
    try { for (let i = 0; i < localStorage.length; i++) { const k = localStorage.key(i); if (k.startsWith(KEY + '-net-')) out.push(JSON.parse(localStorage.getItem(k))); } } catch { /* сохранений нет */ }
    return out.filter(d => d && d.net && d.log).sort((a, b) => b.at - a.at).slice(0, most);
  }
  const STAGE = {
    idle: () => [mode === 'over' ? 'Связь прервалась. Соединитесь заново, чтобы открыть друг другу поля.' : mode !== 'setup' ? 'Связь прервалась, партия сохранена. Соединитесь заново: один создаёт код, другой его вставляет.' : 'Браузеры соединяются напрямую. Соперник открывает у себя такой же файл. Лучше быть в одной сети Wi-Fi.'],
    host: () => ['1. Отправьте этот код сопернику.\n2. Вставьте его ответный код ниже.', 'Соединить', () => attempt(async l => {
      await l.finish($('codein').value);
      setTimeout(() => { if (l === net.link && !l.ready) { net.note = 'Не соединилось. Нажмите «Начать заново», откройте «Не соединяется?» и впишите IP-адрес.'; linkbox(); } }, 20000);
    }, 'wait')],
    guest: () => ['Вставьте код, который прислал соперник.', 'Получить ответный код', () => attempt(l => {
      const text = $('codein').value;
      if (net.made.some(c => c && text.replace(/\s+/g, '').includes(c))) throw new Error('Это ваш собственный код. Нужен код соперника.');
      return l.accept(text);
    }, 'reply', 'new')],
    reply: () => ['Отправьте этот ответный код сопернику. Бой станет доступен, когда он его вставит.'],
    wait: () => ['Соединяемся, обычно это несколько секунд.'],
    server: () => [{wait: mode === 'setup' ? 'Отправьте сопернику этот адрес. Когда он откроет страницу, игра соединится сама.' : 'Ждём соперника. Он должен открыть этот адрес в том же браузере, где играл.',
      full: 'За этим столом уже двое. Закройте лишние вкладки с игрой или добавьте к адресу любое слово: получится отдельный стол.', old: 'Игра на сервере обновилась. Обновите страницу.'}[net.link.state] || 'Ищем сервер. Если это надолго, проверьте, что он запущен.'],
    open: () => [net.alien ? 'На устройстве соперника этой партии нет. Если он играл в другом браузере, пусть откроет игру там.' : net.mine ? 'Вы готовы, ждём соперника.' : net.theirs ? 'Соперник готов и ждёт вас.' : 'Соединение есть. Расставьте корабли и начинайте бой.']};
  /* Адрес для соперника: localhost у него означал бы его собственное устройство. */
  const invite = () => (/^(localhost|127\.|\[)/.test(location.host) && home.urls[0] || location.origin) + location.pathname;
  /* Панель соединения: видна при расстановке и когда связь в бою потеряна. */
  function linkbox(focus) {
    const far = S ? S.data.net && !S.dead && !(S.opened && S.sure) : levelNow === 'net';
    if (home && far && !net.link) connect();
    const stage = net.stage, asks = stage === 'server' && net.link.state === 'wait', [text, act, go] = STAGE[stage]();
    $('linkbox').hidden = !far || S && linked() && !net.alien;
    document.body.classList.toggle('apart', !$('linkbox').hidden && (!!S || stage !== 'open'));
    $('linkstate').textContent = stage === 'open' ? 'есть' : 'нет'; $('linknote').textContent = text; $('linkerror').textContent = net.note;
    if (stage === 'server') net.code = invite();
    $('outbox').hidden = stage !== 'host' && stage !== 'reply' && !asks; if ($('codeout').value !== net.code) $('codeout').value = net.code;
    $('inbox').hidden = !act; $('linkact').disabled = false; if (act) { $('linkact').textContent = act; $('linkact').onclick = go; }
    $('ipbox').hidden = stage !== 'idle' && stage !== 'guest'; $('hintsbox').hidden = !!S || !['idle', 'open', 'server'].includes(stage); $('hints').disabled = !!net.mine; $('copy').textContent = home ? 'Скопировать адрес' : 'Скопировать код';
    const old = S ? [] : saves().map(d => [`Продолжить бой, ход ${d.ply}`, () => { resume(d); if (linked()) hello(); }, 'wide']);
    const list = stage === 'idle' ? [['Создать партию', () => { $('codein').value = ''; attempt(l => l.offer(), 'host', 'new'); }, 'go'], ['Ввести код', () => { unlink(); $('codein').value = ''; net.stage = 'guest'; net.note = ''; linkbox(true); }], ...old]
      : stage === 'server' ? old : stage === 'open' ? (net.alien ? [['Бросить эту партию', restart, 'wide']] : net.mine || net.theirs ? [] : old) : [['Начать заново', () => { unlink(); linkbox(true); }, 'wide']];
    if (S && stage === 'idle') list[0][0] = 'Создать код';
    $('linktools').replaceChildren(...list.map(([name, f, cls]) => { const b = document.createElement('button'); b.textContent = name; b.onclick = f; if (cls) b.className = cls; return b; }));
    if (focus === true) (stage === 'guest' ? $('codein') : stage === 'host' || stage === 'reply' ? $('copy') : $('linktools').firstChild || $('main')).focus({preventScroll: true});
  }
  $('copy').onclick = async () => {
    try { await navigator.clipboard.writeText(net.code); } catch { $('codeout').select(); if (!document.execCommand('copy')) { $('copy').textContent = 'Выделено: скопируйте вручную'; return; } }
    $('copy').textContent = 'Скопировано';
  };
  function resume(d) {
    const id = run + 1; levelNow = d.net ? 'net' : d.level || 'strong';
    battle(d).catch(() => { if (id === run) { run++; forget(); shuffle(0); } });
  }

  // --- ввод ---
  const pointer = (canvas, view) => e => {
    const b = canvas.getBoundingClientRect(), edge = canvas.clientLeft, at = (v, o, size) => Math.max(0, Math.min(view().size - 1, Math.floor((v - o - edge) / (size - 2 * edge) * view().size)));
    return (view().r0 + at(e.clientY, b.top, b.height)) * N + view().c0 + at(e.clientX, b.left, b.width);
  };
  const act = () => { if (mode === 'setup') touchSetup(); else if (mode === 'battle') fire(); };
  const big = pointer($('main'), () => ({r0: 0, c0: 0, size: N})), fine = pointer($('lens'), () => lensView);
  let queued = false;
  const later = () => { if (!queued) { queued = true; requestAnimationFrame(() => { queued = false; draw(); }); } };
  $('main').addEventListener('pointermove', e => { if (e.pointerType === 'mouse') { const x = big(e); if (x !== cursor) { cursor = x; later(); } } });
  $('main').addEventListener('click', e => { if (e.detail > 1 && mode === 'battle' && mouse) return; cursor = big(e); if (spot) { spot = 0; silhouettes(); } if (mouse || mode === 'setup') act(); else if (ask) orders(); draw(); });
  $('lens').addEventListener('click', e => { if (e.detail > 1 && mode === 'battle' && mouse) return; cursor = fine(e); if (mouse && ask) fire(); else if (ask) orders(); draw(); });
  $('main').addEventListener('keydown', e => {
    const move = {ArrowUp: -N, ArrowDown: N, ArrowLeft: -1, ArrowRight: 1}[e.key];
    if (move) {
      const next = cursor + move * (e.shiftKey ? 5 : 1);
      if (next >= 0 && next < N * N && (Math.abs(move) > 1 || Math.floor(next / N) === Math.floor(cursor / N))) cursor = next;
      $('live').textContent = `${cell(cursor)}. ${about(cursor)}`; e.preventDefault(); if (ask) orders(); draw();
    } else if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); if (!e.repeat) act(); draw(); }
  });
  document.addEventListener('keydown', e => {
    if (e.ctrlKey || e.metaKey || e.altKey || ['SELECT', 'TEXTAREA', 'INPUT'].includes(e.target.tagName) || $('help').open) return;
    if (e.key === 'Escape' && ask && ask.q.kind === 'skill' && pick !== 'shot') choose(pick);
    else if (/^[1-4]$/.test(e.key)) choose(Object.keys(SKILL)[e.key - 1]);
    else if (/^[rRкК]$/.test(e.key)) { if (held) { rotate++; setup(); } else if (ask && ask.v && ask.v.kind === 'torpedo') { axis = axis === 'row' ? 'column' : 'row'; orders(); draw(); } }
  });
  $('counts').replaceChildren(...Object.keys(SKILL).map((s, i) => { const b = document.createElement('button'); b.title = `Клавиша ${i + 1}`; b.onclick = () => choose(s); return b; }));
  let sure = false;
  $('fresh').onclick = () => {
    if (mode !== 'battle' || sure) { sure = false; $('fresh').textContent = 'Новая партия'; return restart(); }
    sure = true; $('fresh').textContent = 'Точно бросить?'; setTimeout(() => { sure = false; $('fresh').textContent = 'Новая партия'; }, 4000);
  };
  $('rules').innerHTML = [
    `Побеждает тот, кто первым потопит корабли на ${cfg.victory_area} клеток из ${cfg.fleet_area}. Предел – ${cfg.max_plies} ходов на двоих, затем сравнивают потопленное.`,
    'Каждый ход заканчивается обычным выстрелом в одну клетку. Перед ним можно применить любые готовые умения или приберечь их.',
    `Разведка (перезарядка ${cfg.recon_every} своих ходов) – 1 сектор и ещё по одному за живой авианосец.`,
    `Залп (${cfg.salvo_every}) – 5×5 от «Ямато» и по 3×3 от пяти кораблей с калибром, пока они живы.`,
    `Удар (${cfg.nuke_every}) – ядерный удар по целому сектору.`, `Торпеда (с ${cfg.torpedo_from_turn}-го хода) – линия в ${cfg.torpedo_length} клетку, три на партию.`,
    'Перезарядка идёт с хода применения, впрок умения не копятся.',
    'Рикошет: броня «Кобуксона», «Монитора» и «Новгорода» держит первый удар. «Замволт» разведка не видит.',
    'Мина отнимает следующий обычный выстрел, пока жив «Амур». Потопленный брандер отвечает выстрелом 5×5.',
    'Корабли не касаются друг друга, поэтому вокруг потопленного других кораблей нет.'].map(t => `<li>${t}</li>`).join('');
  const repaint = () => { C = colors(); draw(); };
  new ResizeObserver(repaint).observe($('main'));
  new MutationObserver(repaint).observe(document.documentElement, {attributes: true, attributeFilter: ['data-theme']});
  matchMedia('(prefers-color-scheme:dark)').addEventListener('change', repaint);

  document.addEventListener('pointerdown', e => { if (!$('help').contains(e.target)) $('help').open = false; });
  document.addEventListener('keydown', e => { if (e.key === 'Escape' && $('help').open) { $('help').open = false; $('help').firstChild.focus(); } });

  let saved = null;
  try { saved = JSON.parse(localStorage.getItem(sessionStorage.getItem(TAB) || KEY)); } catch { /* сохранения нет */ }
  document.fonts?.ready.then(repaint);
  if (!saved && (home || saves().length)) levelNow = 'net';      // незаконченный сетевой бой сразу на виду
  shuffle(0);
  if (saved && saved.log) resume(saved);
}
