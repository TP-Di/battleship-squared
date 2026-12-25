// Повторяет в JS партии, записанные Python: те же события и та же карта вероятностей.
const fs = require('fs'), path = require('path'), web = path.join(__dirname, '..', 'web');
const {Sea} = require(path.join(web, 'engine.js')), {SeaBot} = require(path.join(web, 'bot.js'));
const {config, ships, games} = JSON.parse(fs.readFileSync(0, 'utf8')), fleet = Sea.prepareFleet(ships);
const fail = text => { console.log(text); process.exit(1); };
let maps = 0, worst = 0;
games.forEach((g, number) => {
  const boards = g.boards.map(b => new Sea.Board(fleet, config, b.ships, b.mines)), events = [];
  const bots = [0, 1].map(s => new SeaBot.Bot(fleet, config, s, boards[s], () => 0, g.strategy));
  const models = bots.map(b => b.model);
  const game = new Sea.Game(fleet, config, boards, e => {
    events.push(e);
    bots.forEach(b => b.observe(e));
  });
  const it = game.play();
  let step = it.next();
  for (const d of g.decisions) {
    if (step.done) fail(`партия ${number}: JS закончил раньше`);
    const q = step.value;
    if (q.kind !== d.kind || q.side !== d.side) fail(`партия ${number}: запрос ${q.kind}/${q.side}, в Python ${d.kind}/${d.side}`);
    if (d.map) {
      // Карта пересчитывается целиком с обеих сторон, чтобы сравнивать одно и то же.
      models[d.side].stale = 1e9; models[d.side].localStale = true;
      models[d.side].probabilities().forEach((v, x) => { worst = Math.max(worst, Math.abs(v - d.map[x])); });
      maps++;
    }
    bots[d.side].decide(q);  // решение не нужно, но карта обновляется в тот же момент, что и в Python
    step = it.next(d.value);
  }
  if (!step.done) fail(`партия ${number}: JS не закончил партию`);
  const plain = events.map(e => e.type === 'shot' ? ['shot', e.side, e.kind, e.zone.length, e.hits, e.sunk.map(s => s.id), e.ricochet, e.mine]
    : e.type === 'recon' ? ['recon', e.side, e.sector, e.found] : e.type === 'repair' ? ['repair', e.side, e.cells]
    : e.type === 'turn' ? ['turn', e.side, e.turn, e.ply, e.shotLost] : ['over', e.winner, e.reason, e.plies, e.area, e.hits]);
  plain.forEach((e, i) => { if (JSON.stringify(e) !== JSON.stringify(g.events[i])) fail(`партия ${number}, событие ${i}: ${JSON.stringify(e)} / ${JSON.stringify(g.events[i])}`); });
  if (plain.length !== g.events.length) fail('разное число событий');
});
if (worst > 1e-3) fail(`карты расходятся на ${worst}`);
console.log(`совпало: партий ${games.length}, карт ${maps}, наибольшее расхождение ${worst.toExponential(1)}`);
