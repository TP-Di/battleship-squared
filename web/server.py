#!/usr/bin/env python3
"""Сервер «Морского боя 100×100» в одном файле. Нужен только Python 3.8+.

    python seabattle_server.py                 порт 8000
    python seabattle_server.py --port 9000

Раздаёт страницу игры и передаёт сообщения между двумя игроками за одним столом.
Стол – это путь в адресе: http://адрес:8000/ или http://адрес:8000/любое-слово.
Расстановок до конца боя сервер не видит: игроки сами отвечают на выстрелы.
"""
import argparse
import asyncio
import base64
import gzip
import hashlib
import itertools
import json
import re
import socket
import struct
import sys
import time
import zlib
from urllib.parse import parse_qs, unquote, urlsplit

GAME = "/*GAME*/"                      # страница игры: zlib + base64, вставляется сборкой
BEAT, SILENCE = 5, 20                  # секунды: как часто проверять связь и когда считать её потерянной
MOST_MESSAGE, MOST_CLIENTS = 1 << 20, 200
FULL, OLD = 4003, 4002                 # коды закрытия, которые понимает страница
HELP = {404: "Not Found", 405: "Method Not Allowed", 400: "Bad Request", 503: "Service Unavailable"}


def note(text):
    print(time.strftime("%H:%M:%S"), text, flush=True)


def frame(data, code=1):
    size = len(data)
    if size < 126:
        head = struct.pack("!BB", 128 | code, size)
    elif size < 1 << 16:
        head = struct.pack("!BBH", 128 | code, 126, size)
    else:
        head = struct.pack("!BBQ", 128 | code, 127, size)
    return head + data


class Seat:
    """Один подключённый игрок."""

    def __init__(self, name, reader, writer):
        self.name, self.reader, self.writer = name, reader, writer

    def send(self, data, code=1):
        if self.writer.is_closing():
            return
        self.writer.write(frame(data, code))
        if self.writer.transport.get_write_buffer_size() > 4 * MOST_MESSAGE:
            self.writer.transport.abort()          # получатель пропал: не копить для него память

    async def messages(self):
        """Текстовые сообщения браузера; заканчивается, когда связь закрыта или замолчала."""
        read, whole = self.reader.readexactly, b""
        while True:
            first, second = await asyncio.wait_for(read(2), SILENCE)
            code, size = first & 15, second & 127
            if size > 125:
                size = int.from_bytes(await asyncio.wait_for(read(2 if size == 126 else 8), SILENCE), "big")
            if not second & 128 or len(whole) + size > MOST_MESSAGE:
                return
            mask = await asyncio.wait_for(read(4), SILENCE)
            data = await asyncio.wait_for(read(size), SILENCE)
            if size:
                key = (mask * (size // 4 + 1))[:size]
                data = (int.from_bytes(data, "big") ^ int.from_bytes(key, "big")).to_bytes(size, "big")
            if code == 8:
                self.send(data[:2], 8)
                return
            if code == 9:
                self.send(data, 10)
            elif code in (0, 1, 2):
                whole += data
                if first & 128:
                    yield whole
                    whole = b""


class Server:
    def __init__(self, page):
        self.build = hashlib.sha256(page).hexdigest()[:12]
        self.page, self.packed = page, b""
        self.tables, self.rounds, self.clients = {}, itertools.count(1), 0

    def dress(self, urls):
        """Сообщает странице, что она открыта с сервера, и какие у него адреса в сети."""
        words = json.dumps({"build": self.build, "urls": urls})
        mark = b"<script>"
        self.page = self.page.replace(mark, b"<script>window.SEA_SERVER=" + words.encode() + b"</script>" + mark, 1)
        self.packed = gzip.compress(self.page)

    async def serve(self, reader, writer):
        self.clients += 1
        try:
            await self.request(reader, writer)
        except (OSError, EOFError, ValueError, asyncio.TimeoutError, asyncio.LimitOverrunError):
            pass                                   # клиент ушёл или прислал не то
        finally:
            self.clients -= 1
            writer.close()

    async def request(self, reader, writer):
        head = (await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 10)).decode("latin-1").split("\r\n")
        method, target = head[0].split(" ")[:2]
        headers = {k.strip().lower(): v.strip() for k, _, v in (line.partition(":") for line in head[1:])}
        url = urlsplit(target)
        table = url.path.strip("/")
        if self.clients > MOST_CLIENTS:
            return await self.reply(writer, 503)
        if method not in ("GET", "HEAD"):
            return await self.reply(writer, 405)
        if not re.fullmatch(r"[\w%~-]{0,200}", table, re.ASCII):
            return await self.reply(writer, 404)
        if headers.get("upgrade", "").lower() != "websocket":
            small = "gzip" in headers.get("accept-encoding", "")
            return await self.reply(writer, 200, self.packed if small else self.page, small, method == "HEAD")
        if "sec-websocket-key" not in headers:
            return await self.reply(writer, 400)
        key = headers["sec-websocket-key"] + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
        accept = base64.b64encode(hashlib.sha1(key.encode()).digest()).decode()
        writer.write(("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                      "Sec-WebSocket-Accept: %s\r\n\r\n" % accept).encode())
        ask = {k: v[0] for k, v in parse_qs(url.query).items()}
        await self.play(table, ask, Seat(ask.get("seat", "")[:64], reader, writer))

    @staticmethod
    async def reply(writer, status, body=None, small=False, bare=False):
        kind = "text/plain" if body is None else "text/html"
        body = HELP[status].encode() if body is None else body
        lines = ["HTTP/1.1 %d %s" % (status, HELP.get(status, "OK")), "Content-Type: %s; charset=utf-8" % kind,
                 "Content-Length: %d" % len(body), "Cache-Control: no-store", "Vary: Accept-Encoding",
                 "X-Content-Type-Options: nosniff", "Referrer-Policy: no-referrer", "Connection: close"]
        if small:
            lines.append("Content-Encoding: gzip")
        writer.write(("\r\n".join(lines) + "\r\n\r\n").encode() + (b"" if bare else body))
        await asyncio.wait_for(writer.drain(), 60)

    async def play(self, table, ask, me):
        """Служебное: «.» – проверка связи, «+N» – соперник здесь, «-» – соперника нет.
        Сообщения игры идут как «N|…»; N отсекает посланное до переподключения соперника."""
        if ask.get("build") != self.build:
            return me.send(struct.pack("!H", OLD), 8)
        seats = self.tables.setdefault(table, {"round": b"", "seats": []})
        for old in [s for s in seats["seats"] if s.name == me.name]:       # тот же игрок вернулся раньше, чем сервер заметил обрыв
            seats["seats"].remove(old)
            old.writer.transport.abort()
        if len(seats["seats"]) > 1:
            return me.send(struct.pack("!H", FULL), 8)
        seats["seats"].append(me)
        where = "стол /" + re.sub(r"[^\w -]", "?", unquote(table))[:40]
        note("%s: подключился %s, игроков %d" % (where, me.writer.get_extra_info("peername")[0], len(seats["seats"])))
        self.meet(seats)
        beat = asyncio.ensure_future(self.beat(me))
        try:
            async for text in me.messages():
                number, bar, _ = text.partition(b"|")
                if bar and number == seats["round"]:
                    for other in seats["seats"]:
                        if other is not me:
                            other.send(text)
        finally:
            beat.cancel()
            if me in seats["seats"]:
                seats["seats"].remove(me)
                note("%s: игрок отключился, осталось %d" % (where, len(seats["seats"])))
                self.meet(seats)
                if not seats["seats"]:
                    del self.tables[table]

    def meet(self, seats):
        both = len(seats["seats"]) == 2
        seats["round"] = str(next(self.rounds)).encode() if both else b""
        for seat in seats["seats"]:
            seat.send(b"+" + seats["round"] if both else b"-")

    @staticmethod
    async def beat(seat):
        while True:
            await asyncio.sleep(BEAT)
            seat.send(b".")


def addresses():
    """Адреса этого компьютера в сети, самый вероятный домашний – первым."""
    found = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("192.0.2.1", 9))        # ничего не отправляет, только выбирает сетевую карту
            found.append(probe.getsockname()[0])
    except OSError:
        pass
    try:
        found += [a[4][0] for a in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)]
    except OSError:
        pass
    found = [a for a in dict.fromkeys(found) if not a.startswith(("127.", "0.", "169.254."))]
    return sorted(found, key=lambda a: not a.startswith("192.168."))


async def run(host, port):
    server = Server(zlib.decompress(base64.b64decode(GAME)))
    listener = await asyncio.start_server(server.serve, host, port)
    port = listener.sockets[0].getsockname()[1]
    urls = ["http://%s:%d" % (a, port) for a in addresses()] if host in ("0.0.0.0", "") else ["http://%s:%d" % (host, port)]
    server.dress(urls)
    print("\nМорской бой 100×100: сервер работает.\n")
    print("  На этом компьютере:   http://localhost:%d" % port)
    for url in urls:
        print("  С других устройств:   %s" % url)
    print("\nОба игрока открывают один и тот же адрес. Остановить сервер: Ctrl+C.\n", flush=True)
    async with listener:
        await listener.serve_forever()


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")   # старая консоль Windows знает не все символы
    parser = argparse.ArgumentParser(description="Сервер «Морского боя 100×100» для двух игроков")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="0.0.0.0", help="адрес сетевой карты; 127.0.0.1 – только этот компьютер")
    args = parser.parse_args()
    try:
        asyncio.run(run(args.host, args.port))
    except KeyboardInterrupt:
        print("\nСервер остановлен.")
    except OSError as e:
        print("Не удалось занять порт %d: %s\nПопробуйте другой: --port %d" % (args.port, e, args.port + 1))
        if sys.stdin and sys.stdin.isatty():
            input("Enter – закрыть")
        sys.exit(1)


if __name__ == "__main__":
    main()
