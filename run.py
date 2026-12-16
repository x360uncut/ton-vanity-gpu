import os
import sys
from types import SimpleNamespace

from ton_vanity import BASE64URL_CHARS, run_search


def ask_pattern() -> tuple[str, str]:
    while True:
        prefix = input("Префикс после UQ (Enter чтобы пропустить, 1-й символ только A-D): ").strip()
        if prefix:
            bad = [c for c in prefix if c not in BASE64URL_CHARS]
            if bad:
                print(f"Недопустимые символы: {''.join(bad)}")
                continue
            if prefix[0].upper() not in ("A", "B", "C", "D"):
                print("Первый символ префикса (3-й символ адреса) может быть только A, B, C или D.")
                continue
        suffix = input("Суффикс в конце адреса (Enter чтобы пропустить, например gram): ").strip()
        if suffix:
            bad = [c for c in suffix if c not in BASE64URL_CHARS]
            if bad:
                print(f"Недопустимые символы: {''.join(bad)}")
                continue
        if not prefix and not suffix:
            print("Нужно указать хотя бы префикс или суффикс.")
            continue
        return prefix, suffix


def ask_case_sensitive() -> bool:
    ans = input("Учитывать регистр букв? [y/N]: ").strip().lower()
    return ans in ("y", "yes", "д", "да")


def ask_version() -> tuple[str, str]:
    while True:
        ans = input(
            "Формат кошелька:\n"
            "  1 = Tonkeeper все (W5 + v4r2, быстрее в ~4x) [Enter]\n"
            "  2 = Tonkeeper строго W5 UQ\n"
            "  3 = Telegram Wallet (WalletTg, 24 слова с ротацией ключа)\n"
            "Выбор [1/2/3]: "
        ).strip().lower()
        if ans in ("", "1", "все", "all", "both"):
            return "both", "both"
        if ans in ("2", "w5", "w5 uq", "uq"):
            return "w5", "uq"
        if ans in ("3", "tg", "telegram"):
            return "tg", "uq"
        print("Введи 1, 2 или 3.")


def estimate_odds(prefix: str, suffix: str, case_sensitive: bool) -> int:
    odds = 1
    for i, c in enumerate(prefix):
        if i == 0:
            odds *= 4
        elif not case_sensitive and c.isalpha():
            odds *= 32
        else:
            odds *= 64
    for c in suffix:
        if not case_sensitive and c.isalpha():
            odds *= 32
        else:
            odds *= 64
    return odds


def main():
    print("TON Vanity Generator (GPU)\n")
    try:
        prefix, suffix = ask_pattern()
        case_sensitive = ask_case_sensitive()
        version, bounceable = ask_version()

        odds = estimate_odds(prefix, suffix, case_sensitive)
        if version == "both" and bounceable == "both":
            odds = max(1, odds // 4)
        print(f"\nШанс на 1 попытку: ~1 к {odds:,}. Запускаю подбор на GPU...\n", flush=True)

        args = SimpleNamespace(
            backend="auto",
            device=-1,
            mode="bip39",
            prefix=prefix,
            suffix=suffix,
            mask="",
            network="mainnet",
            case_sensitive=case_sensitive,
            version=version,
            bounceable=bounceable,
            batch=0,
            threads=os.cpu_count() or 8,
            sleep=0.0,
            count=1,
            out=os.path.join(os.path.dirname(os.path.abspath(__file__)), "found_wallets.txt"),
            test=False,
        )
        run_search(args)
    except KeyboardInterrupt:
        print("\nОстановлено пользователем.")
        sys.exit(0)


if __name__ == "__main__":
    main()
