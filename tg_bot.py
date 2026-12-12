#!/usr/bin/env python3
"""Telegram bot controller for ton_vanity.py (owner-only, proxy-aware)."""

import asyncio
import html
import logging
import os
import re
import signal
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import aiohttp

BASE_DIR = Path(__file__).resolve().parent
PYTHON_BIN = Path(sys.executable)
VANITY_SCRIPT = BASE_DIR / "ton_vanity.py"
OUT_FILE = BASE_DIR / "found_wallets.txt"

BOT_TOKEN = os.environ["TG_BOT_TOKEN"].strip()
OWNER_ID = int(os.environ["TG_OWNER_ID"].strip())
TG_PROXY = os.environ.get("TG_PROXY", "").strip() or None
API_BASE = f"https://api.telegram.org/bot{BOT_TOKEN}"

SUFFIX_RE = re.compile(r"^[A-Za-z0-9_-]{1,20}$")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("ton_vanity_bot")


@dataclass
class SearchJob:
    suffix: str
    mode: str
    version: str
    bounceable: str
    case_sensitive: bool
    count: int
    process: asyncio.subprocess.Process
    found_count: int = 0
    last_stat: str = "запуск..."
    stopped_by_user: bool = False
    tail_lines: list[str] = field(default_factory=list)


class VanityBot:
    def __init__(self) -> None:
        self.session: Optional[aiohttp.ClientSession] = None
        self.current_job: Optional[SearchJob] = None
        self.job_task: Optional[asyncio.Task] = None
        self._stop_event = asyncio.Event()

    async def api(self, method: str, payload: Optional[dict] = None, timeout_s: int = 35) -> dict:
        assert self.session is not None
        url = f"{API_BASE}/{method}"
        timeout = aiohttp.ClientTimeout(total=timeout_s)
        async with self.session.post(url, json=payload or {}, proxy=TG_PROXY, timeout=timeout) as resp:
            data = await resp.json()
            if not data.get("ok"):
                log.warning("Telegram API %s error: %s", method, data)
            return data

    async def send(self, text: str, parse_mode: Optional[str] = "HTML") -> None:
        # Split long messages safely under Telegram 4096 char limit
        chunks = [text[i : i + 3900] for i in range(0, len(text), 3900)] or [""]
        for chunk in chunks:
            payload: dict = {"chat_id": OWNER_ID, "text": chunk, "disable_web_page_preview": True}
            if parse_mode:
                payload["parse_mode"] = parse_mode
            try:
                res = await self.api("sendMessage", payload, timeout_s=15)
                if not res.get("ok") and parse_mode:
                    # Fallback to plain text if HTML fails
                    payload.pop("parse_mode", None)
                    await self.api("sendMessage", payload, timeout_s=15)
            except Exception as exc:
                log.error("Failed to send message: %s", exc)

    def format_found_block(self, lines: list[str]) -> str:
        header = ""
        uq = ""
        eq = ""
        words_label = "SEED"
        phrase = ""
        time_str = ""

        for line in lines:
            if line.startswith("FOUND "):
                header = line
            elif line.startswith("UQ (non-bounceable):"):
                uq = line.split(":", 1)[1].strip()
            elif line.startswith("EQ (bounceable):"):
                eq = line.split(":", 1)[1].strip()
            elif " WORDS:" in line:
                left, right = line.split(":", 1)
                words_label = left.strip()
                phrase = right.strip()
            elif line.startswith("TIME:"):
                time_str = line.split(":", 1)[1].strip()

        parts = [f"<b>{html.escape(header or 'FOUND')}</b>"]
        if uq:
            parts.append(f"UQ: <code>{html.escape(uq)}</code>")
        if eq:
            parts.append(f"EQ: <code>{html.escape(eq)}</code>")
        if phrase:
            parts.append(f"{html.escape(words_label)}:\n<pre>{html.escape(phrase)}</pre>")
        if time_str:
            parts.append(f"время: {html.escape(time_str)}")
        return "\n".join(parts)

    async def _run_job(self, job: SearchJob) -> None:
        assert job.process.stdout is not None
        in_block = False
        block_lines: list[str] = []

        try:
            while True:
                raw = await job.process.stdout.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                if not line:
                    continue

                job.tail_lines.append(line)
                if len(job.tail_lines) > 30:
                    job.tail_lines.pop(0)

                if line.startswith("=" * 16):
                    if not in_block:
                        in_block = True
                        block_lines = []
                    else:
                        in_block = False
                        if block_lines:
                            job.found_count += 1
                            await self.send(self.format_found_block(block_lines))
                            block_lines = []
                    continue

                if in_block:
                    block_lines.append(line)
                elif "wallets/s" in line:
                    job.last_stat = line
                else:
                    log.info("[vanity] %s", line)

            rc = await job.process.wait()
            if job.stopped_by_user:
                await self.send(
                    f"поиск остановлен (suffix=<code>{html.escape(job.suffix)}</code>, найдено: {job.found_count})."
                )
            elif rc == 0:
                await self.send(
                    f"поиск завершен (suffix=<code>{html.escape(job.suffix)}</code>, найдено: {job.found_count})."
                )
            else:
                tail = "\n".join(job.tail_lines[-10:])
                await self.send(
                    f"генератор упал (exit={rc}):\n<pre>{html.escape(tail or 'no output')}</pre>"
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.exception("Job monitor error")
            await self.send(f"ошибка монитора поиска: <code>{html.escape(str(exc))}</code>")
        finally:
            if self.current_job is job:
                self.current_job = None
                self.job_task = None

    async def stop_current_job(self) -> bool:
        job = self.current_job
        if not job:
            return False
        job.stopped_by_user = True
        proc = job.process
        if proc.returncode is None:
            try:
                if sys.platform == "win32":
                    proc.terminate()
                else:
                    proc.send_signal(signal.SIGINT)
                await asyncio.wait_for(proc.wait(), timeout=4.0)
            except asyncio.TimeoutError:
                proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=3.0)
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.wait()
        if self.job_task:
            await self.job_task
        return True

    def parse_find_args(self, args: list[str]) -> tuple[Optional[dict], Optional[str]]:
        if not args:
            return None, (
                "укажи суффикс, например:\n"
                "<code>/find osint</code>\n"
                "<code>/find 777 3 w5 case</code>"
            )

        suffix = args[0]
        if not SUFFIX_RE.match(suffix):
            return None, (
                "суффикс должен быть 1-20 символов из base64url (<code>A-Z a-z 0-9 _ -</code>)."
            )

        mode = "bip39"
        version = "both"
        bounceable = "both"
        case_sensitive = False
        count = 1
        count_set = False

        for token in args[1:]:
            low = token.lower()
            if low in ("bip39", "12"):
                mode = "bip39"
            elif low in ("ton24", "24"):
                mode = "ton24"
            elif low in ("w5", "v4r2", "both"):
                version = low
            elif low in ("uq", "eq"):
                bounceable = low
            elif low in ("case", "cs", "--case-sensitive"):
                case_sensitive = True
            elif low.isdigit():
                val = int(low)
                if val < 0 or val > 100:
                    return None, "count должен быть от 0 (бесконечно) до 100."
                count = val
                count_set = True
            else:
                return None, (
                    f"не понял параметр <code>{html.escape(token)}</code>.\n"
                    "допустимо: <code>[count] [case] [w5|v4r2|both] [uq|eq] [bip39|ton24]</code>"
                )

        if not count_set:
            count = 1

        return {
            "suffix": suffix,
            "mode": mode,
            "version": version,
            "bounceable": bounceable,
            "case_sensitive": case_sensitive,
            "count": count,
        }, None

    async def handle_command(self, text: str) -> None:
        parts = text.strip().split()
        if not parts:
            return
        cmd = parts[0].split("@")[0].lower()
        args = parts[1:]

        if cmd in ("/start", "/help"):
            await self.send(
                "<b>TON Vanity GPU Bot (RTX 3070)</b>\n\n"
                "команды:\n"
                "<code>/find &lt;suffix&gt; [count] [case] [w5|v4r2|both] [uq|eq] [bip39|ton24]</code>\n"
                "  пример: <code>/find lol</code> - найти 1 кошелек (12 слов, w5+v4r2)\n"
                "  пример: <code>/find 777 5 w5 case</code> - 5 шт w5 с учетом регистра\n"
                "  пример: <code>/find tg 0</code> - искать бесконечно до /stop\n"
                "<code>/status</code> - статус текущего поиска и скорость\n"
                "<code>/stop</code> - остановить поиск\n"
                "<code>/last [N]</code> - показать последние N находок из файла"
            )
            return

        if cmd == "/status":
            job = self.current_job
            if not job:
                await self.send("сейчас ничего не ищется. запускай через <code>/find &lt;suffix&gt;</code>")
            else:
                cs = "case-sensitive" if job.case_sensitive else "ignore-case"
                cnt_s = "inf" if job.count == 0 else str(job.count)
                await self.send(
                    f"<b>идет поиск</b>\n"
                    f"суффикс: <code>{html.escape(job.suffix)}</code> ({cs})\n"
                    f"режим: {job.mode} | {job.version} | {job.bounceable} | цель: {job.found_count}/{cnt_s}\n"
                    f"стат: <code>{html.escape(job.last_stat)}</code>"
                )
            return

        if cmd == "/stop":
            if not self.current_job:
                await self.send("активного поиска нет.")
            else:
                await self.send("останавливаю...")
                await self.stop_current_job()
            return

        if cmd == "/last":
            n = 3
            if args and args[0].isdigit():
                n = max(1, min(10, int(args[0])))
            if not OUT_FILE.exists():
                await self.send("файл <code>found_wallets.txt</code> пока пуст.")
                return
            raw = OUT_FILE.read_text(encoding="utf-8", errors="replace")
            sep = "=" * 64
            blocks = [b.strip() for b in raw.split(sep) if "FOUND " in b]
            if not blocks:
                await self.send("в файле пока нет найденных кошельков.")
                return
            for block in blocks[-n:]:
                await self.send(self.format_found_block(block.splitlines()))
            return

        if cmd == "/find":
            if self.current_job is not None:
                await self.send(
                    f"уже идет поиск (<code>{html.escape(self.current_job.suffix)}</code>). "
                    "сначала сделай <code>/stop</code>."
                )
                return

            cfg, err = self.parse_find_args(args)
            if err or cfg is None:
                await self.send(err or "ошибка аргументов")
                return

            cmd_args = [
                str(PYTHON_BIN),
                "-u",
                str(VANITY_SCRIPT),
                f"--suffix={cfg['suffix']}",
                "--mode", cfg["mode"],
                "--version", cfg["version"],
                "--bounceable", cfg["bounceable"],
                "--count", str(cfg["count"]),
                "--out", str(OUT_FILE),
            ]
            if cfg["case_sensitive"]:
                cmd_args.append("--case-sensitive")

            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"

            proc = await asyncio.create_subprocess_exec(
                *cmd_args,
                cwd=str(BASE_DIR),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                env=env,
            )

            job = SearchJob(
                suffix=cfg["suffix"],
                mode=cfg["mode"],
                version=cfg["version"],
                bounceable=cfg["bounceable"],
                case_sensitive=cfg["case_sensitive"],
                count=cfg["count"],
                process=proc,
            )
            self.current_job = job
            self.job_task = asyncio.create_task(self._run_job(job))

            cs = "case-sensitive" if cfg["case_sensitive"] else "ignore-case"
            cnt_s = "inf" if cfg["count"] == 0 else str(cfg["count"])
            await self.send(
                f"погнали искать <code>{html.escape(cfg['suffix'])}</code> "
                f"({cfg['mode']}, {cfg['version']}, {cfg['bounceable']}, {cs}, цель: {cnt_s})"
            )
            return

        await self.send("неизвестная команда. жми <code>/help</code>")

    async def poll_loop(self) -> None:
        offset = 0
        connector = aiohttp.TCPConnector(limit=10)
        async with aiohttp.ClientSession(connector=connector) as session:
            self.session = session
            me = await self.api("getMe", timeout_s=10)
            if not me.get("ok"):
                raise RuntimeError(f"Bot getMe failed: {me}")
            log.info("Bot started: @%s (owner=%s)", me["result"].get("username"), OWNER_ID)

            while not self._stop_event.is_set():
                try:
                    data = await self.api(
                        "getUpdates",
                        {"offset": offset, "timeout": 25, "allowed_updates": ["message"]},
                        timeout_s=35,
                    )
                    if not data.get("ok"):
                        await asyncio.sleep(3)
                        continue

                    for upd in data.get("result", []):
                        offset = upd["update_id"] + 1
                        msg = upd.get("message")
                        if not msg:
                            continue
                        from_id = msg.get("from", {}).get("id")
                        chat_id = msg.get("chat", {}).get("id")
                        if from_id != OWNER_ID or chat_id != OWNER_ID:
                            log.warning("Ignored unauthorized message from user=%s chat=%s", from_id, chat_id)
                            continue
                        text = msg.get("text")
                        if text:
                            await self.handle_command(text)
                except asyncio.CancelledError:
                    break
                except Exception as exc:
                    log.warning("Polling error: %s", exc)
                    await asyncio.sleep(3)

            await self.stop_current_job()

    def request_stop(self) -> None:
        self._stop_event.set()


async def main() -> None:
    bot = VanityBot()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, bot.request_stop)
        except NotImplementedError:
            pass
    await bot.poll_loop()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        sys.exit(0)
