// Сетевая партия без браузера: две стороны, у каждой только своё поле, обмениваются решениями и ответами.
const fs = require('fs'), path = require('path'), crypto = require('crypto'), web = path.join(__dirname, '..', 'web');
const {Sea} = require(path.join(web, 'engine.js')), {SeaBot} = require(path.join(web, 'bot.js')), {SeaNet} = require(path.join(web, 'net.js'));
const {config: cfg, ships, strategy} = JSON.parse(fs.readFileSync(0, 'utf8')), fleet = Sea.prepareFleet(ships);
const check = (ok, text) => { if (!ok) { console.log('ошибка: ' + text); process.exit(1); } };
const copy = v => JSON.parse(JSON.stringify(v));

for (const n of [0, 3, 55, 56, 64, 500]) check(SeaNet.sha256('ж'.repeat(n)) === crypto.createHash('sha256').update('ж'.repeat(n)).digest('hex'), `sha256, длина ${n}`);

const deal = rnd => { const p = Sea.place(fleet, cfg, rnd); return {ships: p, mines: Sea.layMines(cfg, p, rnd)}; };
/* Один игрок: движок с пустым местом вместо чужого поля. */
const player = (me, own, rnd) => {
  const boards = [null, null]; boards[me] = new Sea.Board(fleet, cfg, own.ships, own.mines.slice());
  const bot = new SeaBot.Bot(fleet, cfg, me, boards[me], rnd, strategy), events = [];
  const game = new Sea.Game(fleet, cfg, boards, e => { events.push(e); bot.observe(e); }), it = game.play();
  return {me, boards, bot, events, game, it, step: it.next(),
    value() { const q = this.step.value; return q.kind === 'answer' ? boards[me][q.how](q.what) : bot.decide(q); }};
};
const battle = seed => {
  const rnd = Sea.random(seed), deals = [deal(rnd), deal(rnd)], sides = [0, 1].map(s => player(s, deals[s], rnd)), log = [];
  while (!sides[0].step.done) {
    const q = sides[0].step.value, other = sides[1].step.value;
    check(q.kind === other.kind && q.side === other.side, `запросы разошлись: ${q.kind}/${other.kind}`);
    const v = copy(sides[q.side].value() ?? null);              // копия: по сети идёт текст
    check(SeaNet.legal(sides[1 - q.side].game, q, v), `честный ход отвергнут: ${q.kind}`);
    log.push(v); sides.forEach(p => { p.step = p.it.next(copy(v)); });
  }
  check(sides[1].step.done && JSON.stringify(sides[0].events) === JSON.stringify(sides[1].events), 'события сторон разошлись');
  // Та же партия на обычном движке с обоими полями: ответы те же, лишь без отдельных запросов.
  const full = [], boards = deals.map(d => new Sea.Board(fleet, cfg, d.ships, d.mines.slice())), kinds = [];
  const probe = new Sea.Game(fleet, cfg, [null, null], () => {}).play(); let step = probe.next();
  for (const v of log) { kinds.push(step.value.kind); step = probe.next(copy(v)); }
  const it = new Sea.Game(fleet, cfg, boards, e => full.push(e)).play(); it.next();
  log.forEach((v, i) => { if (kinds[i] !== 'answer') it.next(copy(v)); });
  check(JSON.stringify(full) === JSON.stringify(sides[0].events), 'сетевая партия расходится с обычной');
  return {deals, log, kinds, sides};
};

const games = [1, 2].map(battle);
const {deals, log, kinds, sides} = games[0], sealed = SeaNet.seal(deals[1], 'соль'), open = {board: deals[1], salt: 'соль'};
const audit = (l, o, s = sealed) => SeaNet.audit(fleet, cfg, copy(l), 1, s, copy(o));
check(audit(log, open), 'честная расстановка не принята');
check(!audit(log, {...open, salt: 'другая'}), 'принята другая соль');
const moved = copy(open); moved.board.mines = Sea.layMines(cfg, moved.board.ships, Sea.random(9));
check(!audit(log, moved), 'принята подменённая расстановка');
check(!audit(log, moved, SeaNet.seal(moved.board, moved.salt)), 'принята расстановка, не сходящаяся с ответами');
check(!audit(log, null) && !audit(log, {}) && !audit(log.slice(0, -1), open), 'принята пустая расстановка или неполная запись');
// Флот, в который нельзя попасть, не проходит проверку, даже если отпечаток верен.
const all = Object.values(open.board.ships).flat();
for (const [what, spoil] of [['за краем поля', b => { for (const id in b.ships) b.ships[id] = b.ships[id].map(x => x + 1e4); }], ['клетки строками', b => { for (const id in b.ships) b.ships[id] = b.ships[id].map(String); }],
  ['лишний ключ', b => { b.ships.x = all; }], ['лишний корабль', b => { b.ships[999] = [...all, 0]; }], ['мина за полем', b => { b.mines[0] = -1; }]]) {
  const b = copy(open.board); spoil(b); check(Sea.Board.problem(fleet, cfg, b.ships, b.mines), `принято поле: ${what}`); check(!audit(log, {board: b, salt: 'соль'}, SeaNet.seal(b, 'соль')), `проверка пропустила: ${what}`);
}
const probe = new Sea.Game(fleet, cfg, [null, null], () => {}).play(); let q = probe.next().value, lie = -1;
log.forEach((v, i) => { if (lie < 0 && q.side === 1 && kinds[i] === 'answer' && v.hits && v.hits.length && !v.sunk.length) lie = i; q = probe.next(copy(v)).value; });
const lied = copy(log); lied[lie].hits = []; check(lie >= 0 && !audit(lied, open), 'не замечено скрытое попадание');

// Чужие данные: всё, чего игра прислать не могла, отвергается.
const g = {cfg, byId: Object.fromEntries(fleet.map(s => [s.id, s])), records: sides[0].game.records.map(() => ({hits: new Set([5]), sunk: new Map()})), wounded: () => [5]};
const miss = {hits: [], sunk: [], ricochet: false, mine: false}, shot = {side: 1, kind: 'answer', how: 'shot', what: [5, 6]}, tiny = fleet.find(s => s.area === 1) || fleet[0];
const bad = [[{kind: 'skill', ready: ['recon']}, 'nuke'], [{kind: 'skill', ready: []}, undefined], [{kind: 'shot'}, 1e4], [{kind: 'shot'}, '5'], [{kind: 'shot'}, null], [{kind: 'nuke'}, 100],
  [{kind: 'salvo', ships: [1]}, {ship: 2, center: 0}], [{kind: 'torpedo', ships: [1]}, {ship: 1, center: 0, axis: 'x'}], [{side: 1, kind: 'repair'}, [6]],
  [{...shot, how: 'recon'}, 1], [shot, null], [shot, {...miss, hits: [7]}], [shot, {...miss, hits: [5]}], [shot, {...miss, hits: ['<b>']}], [shot, {...miss, sunk: [{id: 999, cells: [6]}]}], [shot, {...miss, sunk: [{id: tiny.id, cells: [80]}]}],
  [shot, {...miss, sunk: [null]}], [shot, {...miss, sunk: [{id: String(tiny.id), cells: [6]}]}], [shot, {...miss, side: 0}], [{kind: 'salvo', ships: [1]}, 7]];
for (const [ask, v] of bad) check(!SeaNet.legal(g, ask, v), `принято ${JSON.stringify([ask, v])}`);
check(SeaNet.legal(g, shot, {...miss, hits: [6]}) && SeaNet.legal(g, {side: 1, kind: 'repair'}, [5]), 'отвергнут верный ответ');

(async () => {
  const sdp = 'v=0\r\na=candidate:1 1 udp 1 host.local 5 typ host\r\n', code = await SeaNet.pack(1, '0123abcd', sdp);
  check(await SeaNet.unpack(1, '0123abcd', `Привет! Вот код:\n${code.slice(0, 20)}\n ${code.slice(20)}\nжду`) === sdp, 'код не пережил пересылку');
  const wide = SeaNet.widen(sdp, ['10.0.0.7']);
  check(wide.startsWith(sdp) && wide.includes('10.0.0.7 5 typ host') && SeaNet.widen('v=0\r\n', ['10.0.0.7']) === 'v=0\r\n', 'адрес не добавлен');
  check(SeaNet.address(' 192.168.43.1 ') === '192.168.43.1' && !SeaNet.address('192.168.43.999') && !SeaNet.address('1.2.3.4 x'), 'адрес разобран неверно');
  for (const [kind, version, text] of [[2, '0123abcd', code], [1, 'ffffffff', code], [1, '0123abcd', code.slice(0, -4)], [1, '0123abcd', '']])
    check(await SeaNet.unpack(kind, version, text).then(() => false, e => /[а-я]/.test(e.message)), `код принят: ${kind} ${version}`);
  console.log(`сеть: партий ${games.length}, решений ${games.map(x => x.log.length).join(', ')}`);
})();
