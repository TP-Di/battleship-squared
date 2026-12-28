/* Партия двух браузеров. Каждый хранит только своё поле: чужое он узнаёт из ответов
   владельца. Соединение – WebRTC по кодам, которые игроки пересылают сами, или свой сервер. */
'use strict';
(root => {
  const S = root.Sea || (typeof require === 'function' && require('./engine.js').Sea);

  /* SHA-256 своими силами: crypto.subtle есть не на всякой странице, открытой из файла. */
  const sha256 = text => {
    const bytes = [...new TextEncoder().encode(text)], bits = bytes.length * 8, rot = (x, n) => x >>> n | x << 32 - n;
    const primes = []; for (let i = 2; primes.length < 64; i++) if (primes.every(p => i % p)) primes.push(i);
    const part = v => (v - Math.floor(v)) * 2 ** 32 | 0, k = primes.map(p => part(Math.cbrt(p))), h = primes.slice(0, 8).map(p => part(Math.sqrt(p)));
    bytes.push(128); while (bytes.length % 64 !== 56) bytes.push(0);
    for (let i = 7; i >= 0; i--) bytes.push(Math.floor(bits / 256 ** i) % 256);
    for (let o = 0; o < bytes.length; o += 64) {
      const w = Array.from({length: 16}, (_, i) => bytes[o + 4 * i] << 24 | bytes[o + 4 * i + 1] << 16 | bytes[o + 4 * i + 2] << 8 | bytes[o + 4 * i + 3]);
      for (let i = 16; i < 64; i++) {
        const a = w[i - 15], b = w[i - 2];
        w[i] = w[i - 16] + (rot(a, 7) ^ rot(a, 18) ^ a >>> 3) + w[i - 7] + (rot(b, 17) ^ rot(b, 19) ^ b >>> 10) | 0;
      }
      let [a, b, c, d, e, f, g, z] = h;
      for (let i = 0; i < 64; i++) {
        const p = z + (rot(e, 6) ^ rot(e, 11) ^ rot(e, 25)) + (e & f ^ ~e & g) + k[i] + w[i] | 0, q = (rot(a, 2) ^ rot(a, 13) ^ rot(a, 22)) + (a & b ^ a & c ^ b & c) | 0;
        [z, g, f, e, d, c, b, a] = [g, f, e, d + p | 0, c, b, a, p + q | 0];
      }
      [a, b, c, d, e, f, g, z].forEach((v, i) => { h[i] = h[i] + v | 0; });
    }
    return h.map(v => (v >>> 0).toString(16).padStart(8, '0')).join('');
  };
  /* Отпечаток расстановки: сообщается до боя, чтобы после боя её нельзя было подменить. */
  const seal = (board, salt) => sha256(JSON.stringify([Object.keys(board.ships).map(Number).sort((a, b) => a - b).map(id => [id, board.ships[id]]), board.mines, salt]));

  /* Допустимо ли решение соперника. Возвращает false на всё, чего не могла прислать эта игра. */
  const legal = (game, q, v) => { try { return fits(game, q, v); } catch { return false; } };
  const only = (o, keys) => !!o && Object.keys(o).sort().join() === keys;
  const fits = (game, q, v) => {
    const {cfg, byId} = game, cells = cfg.board_size ** 2, int = (x, top) => Number.isInteger(x) && x >= 0 && x < top;
    const list = (a, most) => Array.isArray(a) && a.length <= most && a.every(x => int(x, cells)) && new Set(a).size === a.length;
    if (q.kind === 'skill') return v === null || q.ready.includes(v);
    if (q.kind === 'sector' || q.kind === 'nuke') return int(v, cells / cfg.sector_size ** 2);
    if (q.kind === 'shot' || q.kind === 'last_word') return int(v, cells);
    if (q.kind === 'salvo') return !!v && q.ships.includes(v.ship) && int(v.center, cells);
    if (q.kind === 'torpedo') return v === null || !!v && q.ships.includes(v.ship) && int(v.center, cells) && ['row', 'column'].includes(v.axis);
    const r = game.records[q.side];
    if (q.kind === 'repair') { const open = new Set(game.wounded(q.side)); return v === null || list(v, cfg.repair_cells) && v.every(x => open.has(x)); }
    if (q.how === 'recon') return typeof v === 'boolean';
    if (!only(v, 'hits,mine,ricochet,sunk') || typeof v.ricochet !== 'boolean' || typeof v.mine !== 'boolean' || !Array.isArray(v.sunk) || !list(v.hits, cells)) return false;
    const zone = new Set(q.what), known = new Set([...r.hits, ...v.hits]), ids = new Set(v.sunk.map(s => s.id));
    return v.hits.every(x => zone.has(x) && !r.hits.has(x)) && ids.size === v.sunk.length
      && v.sunk.every(s => only(s, 'cells,id') && Number.isInteger(s.id) && byId[s.id] && !r.sunk.has(s.id) && list(s.cells, cells) && s.cells.length === byId[s.id].area && s.cells.every(x => known.has(x)) && s.cells.some(x => zone.has(x)));
  };

  /* После боя: сверяет открытую расстановку с отпечатком и со всеми ответами, повторяя партию.
     Возвращает поле в его последнем состоянии или null, если что-то не сходится. */
  const audit = (fleet, cfg, log, side, sealed, open) => {
    try {
      if (seal(open.board, open.salt) !== sealed) return null;
      const boards = [null, null], b = boards[side] = new S.Board(fleet, cfg, open.board.ships, open.board.mines.slice());
      const it = new S.Game(fleet, cfg, boards, () => {}).play();
      let step = it.next();
      for (const v of log) {
        const q = step.value;
        if (step.done) return null;
        if (q.side === side && q.kind === 'answer' && JSON.stringify(b[q.how](q.what)) !== JSON.stringify(v)) return null;
        if (q.side === side && q.kind === 'repair' && v && ![...b.damaged().values()].some(hits => v.every(x => hits.includes(x)))) return null;
        step = it.next(v);
      }
      return step.done ? b : null;
    } catch { return null; }
  };

  // --- коды соединения ---
  const squeeze = async (bytes, Stream) => new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(new Stream('deflate-raw'))).arrayBuffer());
  const pack = async (kind, version, sdp) => {
    const raw = new TextEncoder().encode(sdp), small = typeof CompressionStream === 'function';
    const bytes = small ? await squeeze(raw, CompressionStream) : raw;
    return `SB${kind}${small ? 'z' : 'r'}${version}.${btoa(String.fromCharCode(...bytes)).replace(/=+$/, '')}.`;
  };
  /* Код можно вставить вместе с текстом сообщения и переносами строк. */
  const unpack = async (kind, version, text) => {
    const m = /SB([12])([zr])([0-9a-f]{8})\.([A-Za-z0-9+/]+)\./.exec(text.replace(/\s+/g, ''));
    if (!m) throw new Error('Это не код игры или он скопирован не целиком.');
    if (m[3] !== version) throw new Error('У вас разные версии игры. Откройте один и тот же файл.');
    if (+m[1] !== kind) throw new Error(kind === 1 ? 'Это ответный код. Здесь нужен первый код – того, кто создал партию.' : 'Это первый код. Здесь нужен ответный – тот, что показала игра соперника.');
    try {
      const bytes = Uint8Array.from(atob(m[4]), c => c.charCodeAt(0));
      return new TextDecoder().decode(m[2] === 'z' ? await squeeze(bytes, DecompressionStream) : bytes);
    } catch { throw new Error('Код повреждён. Скопируйте его ещё раз целиком.'); }
  };

  /* Браузер прячет свой адрес за именем вида «….local», а точка доступа телефона часто не даёт его узнать.
     Поэтому к адресам добавляются настоящие: вписанный игроком и обычные адреса раздающих устройств. */
  const HOTSPOTS = [...Array.from({length: 14}, (_, i) => `172.20.10.${i + 1}`), '192.168.43.1', '192.168.137.1'];
  const address = text => { const t = text.trim(); return /^(\d{1,3}\.){3}\d{1,3}$/.test(t) && t.split('.').every(v => +v < 256) ? t : null; };
  const widen = (sdp, list) => {
    const seen = new Set();
    return sdp.replace(/^a=candidate:\S+ 1 udp (\d+) \S+ (\d+) typ host.*\r?\n/gmi, (line, rank, port) => {
      if (seen.has(port)) return line;
      seen.add(port);
      return line + list.map((ip, i) => `a=candidate:9${port}${i} 1 udp ${Math.max(1, rank - 1000 - i)} ${ip} ${port} typ host generation 0\r\n`).join('');
    });
  };

  /* Одно соединение. on.open(), on.message(объект), on.lost() вызываются не раньше, чем канал готов. */
  class Link {
    constructor(version, on, ip = null) {
      this.ip = ip; this.version = version; this.on = on; this.ready = false; this.closed = false;
      if (typeof RTCPeerConnection !== 'function') throw new Error(Link.BLOCKED);
      this.pc = new RTCPeerConnection({iceServers: [{urls: Link.STUN}]});
      this.pc.onconnectionstatechange = () => { if (this.pc.connectionState === 'failed' && this.ready) this.drop(); };
      this.pc.ondatachannel = e => this.use(e.channel);
    }
    use(dc) {
      const open = () => { if (!this.ready && !this.closed) { this.ready = true; this.on.open(); } };
      this.dc = dc;
      dc.onopen = open; dc.onclose = () => this.drop();
      dc.onmessage = e => { let m; try { m = JSON.parse(e.data); } catch { return; } if (!this.closed && m && typeof m === 'object') { open(); this.on.message(m); } };
      if (dc.readyState === 'open') open();
    }
    /* Ждём не дольше трёх секунд: без интернета сервер, сообщающий внешний адрес, не ответит. */
    async describe(kind, description) {
      const pc = this.pc;
      await pc.setLocalDescription(description);
      if (pc.iceGatheringState !== 'complete') await new Promise(done => {
        pc.onicegatheringstatechange = () => { if (pc.iceGatheringState === 'complete') done(); };
        setTimeout(done, 3000);
      });
      if (!/^a=candidate/m.test(pc.localDescription.sdp)) throw new Error(Link.BLOCKED);
      return pack(kind, this.version, this.ip ? widen(pc.localDescription.sdp, [this.ip]) : pc.localDescription.sdp);
    }
    async offer() { this.use(this.pc.createDataChannel('game')); return this.describe(1, await this.pc.createOffer()); }
    async accept(text) {
      const sdp = await unpack(1, this.version, text);
      try { await this.pc.setRemoteDescription({type: 'offer', sdp: widen(sdp, HOTSPOTS)}); } catch { throw new Error('Код не подходит. Попросите соперника создать новый.'); }
      return this.describe(2, await this.pc.createAnswer());
    }
    async finish(text) {
      const sdp = await unpack(2, this.version, text);
      try { await this.pc.setRemoteDescription({type: 'answer', sdp: widen(sdp, HOTSPOTS)}); } catch { throw new Error('Ответ не подходит к вашему коду. Начните соединение заново.'); }
    }
    send(m) { if (this.ready && this.dc.readyState === 'open') this.dc.send(JSON.stringify(m)); }
    drop() { if (this.closed) return; const was = this.ready; this.close(); if (was) this.on.lost(); }
    close() { this.closed = true; this.ready = false; try { this.pc.close(); } catch { /* уже закрыто */ } }
  }
  /* Только сообщает браузеру его внешний адрес; ходы и расстановки через него не идут. */
  Link.STUN = ['stun:stun.cloudflare.com:3478', 'stun:stun.l.google.com:19302'];
  Link.BLOCKED = 'Здесь браузер запрещает прямое соединение. Скачайте игру файлом и откройте его в обычном браузере.';

  /* Соединение через свой сервер (web/server.py): кодов нет, после обрыва подключается сам.
     on.open() и on.lost() чередуются, on.state() – сменилось состояние: seek, wait, full, old. */
  class Relay {
    constructor(url, build, on) {
      this.on = on; this.ready = false; this.closed = false; this.state = 'seek';
      this.url = `${url}?build=${build}&seat=${Array.from(crypto.getRandomValues(new Uint8Array(12)), v => v.toString(16)).join('')}`;
      this.dial();
    }
    dial() {
      const ws = this.ws = new WebSocket(this.url), mine = f => e => { if (ws === this.ws) f(e); };
      this.listen();
      ws.onclose = mine(e => this.fail(e.code));
      ws.onmessage = mine(({data}) => {
        this.listen();
        if (data === '.') return ws.send('.');
        if (data === '-') { this.lose(); return this.turn('wait'); }
        if (data[0] === '+') { this.lose(); this.round = data.slice(1); this.ready = true; this.state = 'open'; return this.on.open(); }
        let m; try { m = JSON.parse(data.slice(data.indexOf('|') + 1)); } catch { return; }
        if (this.ready && m && typeof m === 'object') this.on.message(m);
      });
    }
    /* Сервер подаёт знак каждые пять секунд; долгая тишина – это обрыв, о котором браузер ещё не знает. */
    listen() { clearTimeout(this.timer); this.timer = setTimeout(() => this.fail(), 15000); }
    fail(code) {
      const ws = this.ws; this.ws = null; clearTimeout(this.timer); ws.close(); this.lose();
      if (this.closed) return;
      if (code !== 4002) this.timer = setTimeout(() => this.dial(), code === 4003 ? 3000 : 1000);
      this.turn(code === 4002 ? 'old' : code === 4003 ? 'full' : 'seek');
    }
    turn(state) { if (this.state !== state) { this.state = state; this.on.state(); } }
    lose() { if (this.ready) { this.ready = false; this.state = 'wait'; this.on.lost(); } }
    send(m) { if (this.ready && this.ws.readyState === 1) this.ws.send(`${this.round}|${JSON.stringify(m)}`); }
    close() { this.closed = true; this.ready = false; clearTimeout(this.timer); const ws = this.ws; this.ws = null; ws?.close(); }
  }

  root.SeaNet = {sha256, seal, legal, audit, pack, unpack, address, widen, Link, Relay};
})(typeof module === 'object' ? module.exports : window);
