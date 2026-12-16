#!/usr/bin/env python3
"""Telegram bot controller for ton_vanity.py (owner-only, proxy-aware, WalletTg activation)."""

import asyncio
import html
import json
import logging
import os
import re
import signal
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import aiohttp

from wallet_tg import activate_and_rotate

BASE_DIR = Path(__file__).resolve().parent
PYTHON_BIN = Path(sys.executable)
VANITY_SCRIPT = BASE_DIR / "ton_vanity.py"
OUT_FILE = BASE_DIR / "found_wallets.txt"
TG_STATE_FILE = BASE_DIR / "tg_pending.json"

BOT_TOKEN = os.environ["TG_BOT_TOKEN"].strip()
OWNER_ID = int(os.environ["TG_OWNER_ID"].strip())
TG_PROXY = os.environ.get("TG_PROXY", "").strip() or None
TONCENTER_API_KEY = os.environ.get("TONCENTER_API_KEY", "").strip()
API_BASE = f"https://api.telegram.org/bot{BOT_TOKEN}"

B64_RE = re.compile(r"^[A-Za-z0-9_-]{1,46}$")
MASK_RE = re.compile(r"^[A-Za-z0-9_.*-]{48}$")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("ton_vanity_bot")


@dataclass
class SearchJob:
    label: str
    mode: str
    version: str
    network: str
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
        self.tg_wallets: dict[str, dict] = self._load_tg_wallets()
        self._activating: set[str] = set()

    def _load_tg_wallets(self) -> dict[str, dict]:
        if not TG_STATE_FILE.exists():
            return {}
        try:
            data = json.loads(TG_STATE_FILE.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_tg_wallets(self) -> None:
        try:
            TG_STATE_FILE.write_text(
                json.dumps(self.tg_wallets, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as exc:
            log.warning("Failed to save tg_pending.json: %s", exc)

    async def api(self, method: str, payload: Optional[dict] = None, timeout_s: int = 35) -> dict:
        assert self.session is not None
        url = f"{API_BASE}/{method}"
        timeout = aiohttp.ClientTimeout(total=timeout_s)
        async with self.session.post(url, json=payload or {}, proxy=TG_PROXY, timeout=timeout) as resp:
            data = await resp.json()
            if not data.get("ok"):
                log.warning("Telegram API %s error: %s", method, data)
            return data

    async def send(
        self,
        text: str,
        parse_mode: Optional[str] = "HTML",
        reply_markup: Optional[dict] = None,
    ) -> None:
        chunks = [text[i : i + 3900] for i in range(0, len(text), 3900)] or [""]
        for idx, chunk in enumerate(chunks):
            payload: dict = {
                "chat_id": OWNER_ID,
                "text": chunk,
                "disable_web_page_preview": True,
            }
            if parse_mode:
                payload["parse_mode"] = parse_mode
            if reply_markup and idx == len(chunks) - 1:
                payload["reply_markup"] = reply_markup
            try:
                res = await self.api("sendMessage", payload, timeout_s=15)
                if not res.get("ok") and parse_mode:
                    payload.pop("parse_mode", None)
                    await self.api("sendMessage", payload, timeout_s=15)
            except Exception as exc:
                log.error("Failed to send message: %s", exc)

    def _parse_found_block(self, lines: list[str]) -> dict:
        info = {
            "header": "",
            "uq": "",
            "eq": "",
            "words_label": "SEED",
            "phrase": "",
            "anchor": "",
            "signing": "",
            "full24": "",
            "time_str": "",
            "is_tg": False,
            "network": "mainnet",
        }
        for line in lines:
            if line.startswith("FOUND "):
                info["header"] = line
                if "WalletTg" in line:
                    info["is_tg"] = True
                if "| testnet]" in line:
                    info["network"] = "testnet"
            elif line.startswith("UQ (non-bounceable):"):
                info["uq"] = line.split(":", 1)[1].strip()
            elif line.startswith("EQ (bounceable):"):
                info["eq"] = line.split(":", 1)[1].strip()
            elif line.startswith("ANCHOR (12 words):"):
                info["anchor"] = line.split(":", 1)[1].strip()
            elif line.startswith("SIGNING (12 words):"):
                info["signing"] = line.split(":", 1)[1].strip()
            elif line.startswith("24 WORDS (TG Wallet):"):
                info["full24"] = line.split(":", 1)[1].strip()
            elif " WORDS:" in line:
                left, right = line.split(":", 1)
                info["words_label"] = left.strip()
                info["phrase"] = right.strip()
            elif line.startswith("TIME:"):
                info["time_str"] = line.split(":", 1)[1].strip()
        return info

    def format_found_block(self, lines: list[str]) -> tuple[str, Optional[dict]]:
        info = self._parse_found_block(lines)
        parts = [f"<b>{html.escape(info['header'] or 'FOUND')}</b>"]
        if info["uq"]:
            parts.append(f"UQ: <code>{html.escape(info['uq'])}</code>")
        if info["eq"]:
            parts.append(f"EQ: <code>{html.escape(info['eq'])}</code>")

        markup = None
        if info["is_tg"] and info["full24"] and info["anchor"] and info["signing"]:
            wid = uuid.uuid4().hex[:10]
            self.tg_wallets[wid] = {
                "uq": info["uq"],
                "network": info["network"],
                "anchor": info["anchor"].split(),
                "signing": info["signing"].split(),
                "switched": False,
            }
            self._save_tg_wallets()
            parts.append(f"24 слова (Telegram Wallet):\n<pre>{html.escape(info['full24'])}</pre>")
            parts.append(
                "1) запиши 24 слова\n"
                "2) закинь 0.1 TON (или GRAM) на адрес выше\n"
                f"3) жми кнопку ниже или <code>/activate {wid}</code>"
            )
            buttons = [[{"text": "Активировать в TG Wallet (сменить ключ)", "callback_data": f"activate:{wid}"}]]
            if info["network"] == "mainnet" and info["uq"]:
                buttons.append([{"text": "Пополнить 0.1 TON", "url": f"https://app.tonkeeper.com/transfer/{info['uq']}?amount=100000000"}])
            markup = {"inline_keyboard": buttons}
        elif info["phrase"]:
            parts.append(f"{html.escape(info['words_label'])}:\n<pre>{html.escape(info['phrase'])}</pre>")

        if info["time_str"]:
            parts.append(f"время: {html.escape(info['time_str'])}")
        return "\n".join(parts), markup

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
                            text, markup = self.format_found_block(block_lines)
                            await self.send(text, reply_markup=markup)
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
                    f"поиск остановлен (<code>{html.escape(job.label)}</code>, найдено: {job.found_count})."
                )
            elif rc == 0:
                await self.send(
                    f"поиск завершен (<code>{html.escape(job.label)}</code>, найдено: {job.found_count})."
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
                "укажи шаблон, например:\n"
                "<code>/find gram tg</code> - Telegram Wallet с концом gram\n"
                "<code>/find Dog*GRAM tg</code> - начало Dog + конец GRAM\n"
                "<code>/find pre:Dog tg</code> - только начало UQDog...\n"
                "<code>/find osint</code> - обычный Tonkeeper (w5+v4r2)"
            )

        prefix = ""
        suffix = ""
        mask = ""
        mode = "bip39"
        version = "both"
        network = "mainnet"
        bounceable = "both"
        bounce_explicit = False
        case_sensitive = False
        count = 1
        pattern_set = False

        for idx, token in enumerate(args):
            low = token.lower()
            if low.startswith("pre:") or low.startswith("prefix:"):
                prefix = token.split(":", 1)[1]
                pattern_set = True
            elif low.startswith("suf:") or low.startswith("suffix:"):
                suffix = token.split(":", 1)[1]
                pattern_set = True
            elif low.startswith("mask:"):
                mask = token.split(":", 1)[1]
                pattern_set = True
            elif "*" in token and idx == 0 and len(token) < 48:
                parts = token.split("*", 1)
                prefix, suffix = parts[0], parts[1]
                pattern_set = True
            elif idx == 0 and not pattern_set:
                suffix = token
                pattern_set = True
            elif low in ("bip39", "12"):
                mode = "bip39"
            elif low in ("ton24", "24"):
                mode = "ton24"
            elif low in ("w5", "v4r2", "both", "tg", "all"):
                version = low
            elif low in ("mainnet", "testnet"):
                network = low
            elif low in ("uq", "eq"):
                bounceable = low
                bounce_explicit = True
            elif low in ("case", "cs", "--case-sensitive"):
                case_sensitive = True
            elif low.isdigit():
                val = int(low)
                if val < 0 or val > 100:
                    return None, "count должен быть от 0 (бесконечно) до 100."
                count = val
            else:
                return None, (
                    f"не понял параметр <code>{html.escape(token)}</code>.\n"
                    "допустимо: <code>[pre:..] [suf:..] [mask:..] [tg|w5|v4r2|both|all] [count] [case] [uq|eq] [mainnet|testnet] [bip39|ton24]</code>"
                )

        if version == "tg" and not bounce_explicit:
            bounceable = "uq"
        if version == "tg" and mode != "bip39":
            return None, "режим <code>tg</code> (Telegram Wallet) работает только с <code>bip39</code> (12+12 слов)."

        if mask:
            if not MASK_RE.match(mask):
                return None, "маска должна быть ровно 48 символов (base64url + <code>.</code> или <code>*</code>)."
        else:
            if prefix:
                if not B64_RE.match(prefix):
                    return None, "префикс должен содержать 1-46 символов base64url."
                if prefix[0].upper() not in ("A", "B", "C", "D"):
                    return None, "1-й символ префикса (3-й символ адреса после UQ) может быть только <code>A-D</code>."
            if suffix and not B64_RE.match(suffix):
                return None, "суффикс должен содержать 1-46 символов base64url."
            if not prefix and not suffix:
                return None, "укажи суффикс, префикс или маску."

        label = mask or (f"UQ{prefix}...{suffix}" if prefix and suffix else (f"UQ{prefix}..." if prefix else f"...{suffix}"))
        return {
            "prefix": prefix,
            "suffix": suffix,
            "mask": mask,
            "label": label,
            "mode": mode,
            "version": version,
            "network": network,
            "bounceable": bounceable,
            "case_sensitive": case_sensitive,
            "count": count,
        }, None

    async def _run_activate(self, wid: str) -> None:
        if wid in self._activating:
            await self.send(f"кошелек <code>{wid}</code> уже активируется, подожди.")
            return
        w = self.tg_wallets.get(wid)
        if not w:
            await self.send(f"не нашел кошелек <code>{html.escape(wid)}</code> в сохраненных.")
            return
        if w.get("switched"):
            await self.send(f"кошелек <code>{html.escape(w['uq'])}</code> уже переключен на 24 слова.")
            return

        self._activating.add(wid)
        try:
            await self.send(f"проверяю баланс и активирую <code>{html.escape(w['uq'])}</code> ({w['network']})...")
            res = await activate_and_rotate(
                anchor_words=w["anchor"],
                signing_words=w["signing"],
                network=w["network"],
                api_key=TONCENTER_API_KEY,
            )
            w["switched"] = True
            self._save_tg_wallets()
            full24 = " ".join(w["anchor"] + w["signing"])
            exp_prefix = "testnet." if w["network"] == "testnet" else ""
            await self.send(
                f"<b>готово ({res['status']})!</b>\n"
                f"адрес: <code>{html.escape(res['address'])}</code>\n"
                f"ключ сменен в блокчейне, старые 12 слов больше не подписывают.\n\n"
                f"теперь в Telegram -> Wallet -> Импортировать кошелек вводи эти 24 слова:\n"
                f"<pre>{html.escape(full24)}</pre>\n"
                f"https://{exp_prefix}tonviewer.com/{html.escape(res['address'])}"
            )
        except Exception as exc:
            await self.send(f"не получилось активировать <code>{wid}</code>:\n<code>{html.escape(str(exc))}</code>")
        finally:
            self._activating.discard(wid)

    async def handle_callback(self, cb: dict) -> None:
        cb_id = cb.get("id")
        data = cb.get("data", "")
        if cb_id:
            await self.api("answerCallbackQuery", {"callback_query_id": cb_id}, timeout_s=10)
        if data.startswith("activate:"):
            wid = data.split(":", 1)[1].strip()
            asyncio.create_task(self._run_activate(wid))

    async def handle_command(self, text: str) -> None:
        parts = text.strip().split()
        if not parts:
            return
        cmd = parts[0].split("@")[0].lower()
        args = parts[1:]

        if cmd in ("/start", "/help"):
            await self.send(
                "<b>TON Vanity GPU Bot</b>\n\n"
                "команды:\n"
                "<code>/find &lt;pattern&gt; [tg|w5|v4r2|both|all] [count] [case] [uq|eq] [testnet]</code>\n"
                "  <code>/find gram tg</code> - Telegram Wallet (24 слова) с концом gram\n"
                "  <code>/find Dog*GRAM tg</code> - префикс Dog (1-й символ A-D) и конец GRAM\n"
                "  <code>/find pre:Cat suf:777 tg case</code> - точный регистр\n"
                "  <code>/find lol</code> - Tonkeeper (12 слов, w5+v4r2)\n"
                "<code>/activate &lt;id&gt;</code> - задеплоить TG Wallet и сменить ключ на 24 слова\n"
                "<code>/tg</code> - инструкция как поставить адрес в Telegram Wallet\n"
                "<code>/status</code> - статус текущего поиска и скорость\n"
                "<code>/stop</code> - остановить поиск\n"
                "<code>/last [N]</code> - последние N находок из файла"
            )
            return

        if cmd == "/tg":
            await self.send(
                "<b>Как поставить красивый адрес в Telegram Wallet:</b>\n\n"
                "1. Запусти <code>/find слово tg</code> (например <code>/find gram tg</code> или <code>/find Dog*TON tg</code>).\n"
                "2. Бот выдаст адрес и <b>24 слова</b> (первые 12 дают адрес, вторые 12 станут твоим новым ключом). Запиши их.\n"
                "3. Закинь на найденный адрес <b>0.1 TON</b> (или GRAM) с любого кошелька - это нужно для оплаты газа при деплое (~0.001 TON уйдет на комиссию, остальное останется на балансе).\n"
                "4. Нажми кнопку <b>Активировать в TG Wallet</b> под сообщением. Бот задеплоит контракт и сменит ключ на 24 слова.\n"
                "5. Открой в Telegram <b>Wallet -> Настройки -> Импортировать кошелек</b> (или <b>Добавить по сид-фразе</b>) и введи эти 24 слова. Готово."
            )
            return

        if cmd == "/activate":
            if not args:
                await self.send("укажи id: <code>/activate &lt;id&gt;</code>")
                return
            asyncio.create_task(self._run_activate(args[0].strip()))
            return

        if cmd == "/status":
            job = self.current_job
            if not job:
                await self.send("сейчас ничего не ищется. запускай через <code>/find &lt;pattern&gt;</code>")
            else:
                cs = "case-sensitive" if job.case_sensitive else "ignore-case"
                cnt_s = "inf" if job.count == 0 else str(job.count)
                await self.send(
                    f"<b>идет поиск</b>\n"
                    f"шаблон: <code>{html.escape(job.label)}</code> ({cs})\n"
                    f"режим: {job.mode} | {job.version} | {job.network} | {job.bounceable} | цель: {job.found_count}/{cnt_s}\n"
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
                text_msg, markup = self.format_found_block(block.splitlines())
                await self.send(text_msg, reply_markup=markup)
            return

        if cmd == "/find":
            if self.current_job is not None:
                await self.send(
                    f"уже идет поиск (<code>{html.escape(self.current_job.label)}</code>). "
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
                "--mode", cfg["mode"],
                "--version", cfg["version"],
                "--network", cfg["network"],
                "--bounceable", cfg["bounceable"],
                "--count", str(cfg["count"]),
                "--out", str(OUT_FILE),
            ]
            if cfg["prefix"]:
                cmd_args.append(f"--prefix={cfg['prefix']}")
            if cfg["suffix"]:
                cmd_args.append(f"--suffix={cfg['suffix']}")
            if cfg["mask"]:
                cmd_args.append(f"--mask={cfg['mask']}")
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
                label=cfg["label"],
                mode=cfg["mode"],
                version=cfg["version"],
                network=cfg["network"],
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
                f"погнали искать <code>{html.escape(cfg['label'])}</code> "
                f"({cfg['mode']}, {cfg['version']}, {cfg['network']}, {cfg['bounceable']}, {cs}, цель: {cnt_s})"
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
                        {"offset": offset, "timeout": 25, "allowed_updates": ["message", "callback_query"]},
                        timeout_s=35,
                    )
                    if not data.get("ok"):
                        await asyncio.sleep(3)
                        continue

                    for upd in data.get("result", []):
                        offset = upd["update_id"] + 1
                        cb = upd.get("callback_query")
                        if cb:
                            from_id = cb.get("from", {}).get("id")
                            chat_id = cb.get("message", {}).get("chat", {}).get("id")
                            if from_id == OWNER_ID and chat_id == OWNER_ID:
                                await self.handle_callback(cb)
                            continue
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
