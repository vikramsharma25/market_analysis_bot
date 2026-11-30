"""
menu.py
-------
Terminal menu: modules select karo, symbol/timeframe badlo. Selection settings.json mein save hoti hai.
Chalane ke liye: python menu.py   (CMD / PowerShell / Windows Terminal mein)
"""

from typing import Any, Dict, List, Optional

import questionary
from rich.console import Console
from rich.table import Table

import registry
from config import load_settings, save_settings

console = Console()

TIMEFRAMES = ["1m", "5m", "15m", "30m", "1h", "4h", "1d", "1w"]


# ------------------------------------------------------------------
# Selection helpers
# ------------------------------------------------------------------
def parse_selection(text: str) -> List[int]:
    """
    '1,3,5'  -> [1, 3, 5]
    '1-5'    -> [1, 2, 3, 4, 5]
    'all'    -> saare IDs
    Galat input par ValueError.
    """
    text = text.strip().lower()
    if text == "all":
        return registry.valid_ids()

    ids: List[int] = []
    for part in text.replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            ids.extend(range(int(start), int(end) + 1))
        else:
            ids.append(int(part))

    bad = [i for i in ids if i not in registry.valid_ids()]
    if bad:
        raise ValueError(f"Ye numbers menu mein nahi hain: {bad}")
    return sorted(set(ids))


def apply_selection(settings: Dict[str, Any], ids: List[int]) -> None:
    """Dependencies jodo, settings mein save karo aur user ko batao."""
    final, added = registry.resolve_dependencies(ids)
    settings["selected_modules"] = final
    save_settings(settings)
    if added:
        names = ", ".join(f"{i} ({registry.get_module(i).name})" for i in added)
        console.print(f"[yellow]Zaruri hone ki wajah se auto-add hue:[/yellow] {names}")
    console.print(f"[green]Selection save ho gayi:[/green] {final}\n")


# ------------------------------------------------------------------
# Display
# ------------------------------------------------------------------
def show_modules_table(selected: List[int]) -> None:
    """Saare modules ki table: number, naam, status, selected ya nahi."""
    table = Table(title="Modules", show_lines=False)
    table.add_column("No.", justify="right")
    table.add_column("Module")
    table.add_column("Status")
    table.add_column("Selected", justify="center")

    last_cat = None
    for m in registry.get_all():
        if m.category != last_cat:
            table.add_row("", f"[bold cyan]{m.category}[/bold cyan]", "", "")
            last_cat = m.category
        ready = registry.is_available(m.id)
        tier = "[dim]noisy[/dim]" if m.id in registry.NOISY_MODULES else "[cyan]power[/cyan]"
        table.add_row(
            str(m.id),
            f"{m.name} ({tier})",
            "[green]Ready[/green]" if ready else "[dim]coming soon[/dim]",
            "[bold green]YES[/bold green]" if m.id in selected else "-",
        )
    console.print(table)


def show_settings(settings: Dict[str, Any]) -> None:
    """Current main settings dikhao."""
    console.print(
        f"\n[bold]Source:[/bold] {settings['data_source']}  |  "
        f"[bold]Exchange:[/bold] {settings['exchange']}  |  "
        f"[bold]Symbol:[/bold] {settings['symbol']}  |  "
        f"[bold]Timeframe:[/bold] {settings['timeframe']}  |  "
        f"[bold]HTF:[/bold] {settings['htf_timeframe']}"
    )
    console.print(f"[bold]Selected modules:[/bold] {settings['selected_modules']}\n")


# ------------------------------------------------------------------
# Menu actions
# ------------------------------------------------------------------
def choose_with_checkbox(settings: Dict[str, Any]) -> None:
    """Arrow keys + Space se modules chuno, Enter se confirm."""
    selected = set(settings["selected_modules"])
    choices = []
    last_cat = None
    for m in registry.get_all():
        if m.category != last_cat:
            choices.append(questionary.Separator(f"--- {m.category} ---"))
            last_cat = m.category
        tag = "  [noisy/off]" if m.id in registry.NOISY_MODULES else ""
        if not registry.is_available(m.id):
            tag += "  (coming soon)"
        choices.append(questionary.Choice(title=f"{m.id:>2}. {m.name}{tag}", value=m.id, checked=m.id in selected))

    result = questionary.checkbox(
        "Modules chuno (Space = select/unselect, Enter = confirm):", choices=choices
    ).ask()
    if result is None:  # Ctrl+C
        console.print("[dim]Cancel kiya.[/dim]\n")
        return
    apply_selection(settings, result)


def choose_with_numbers(settings: Dict[str, Any]) -> None:
    """Numbers type karke select karo: 1,3,5 | 1-5 | all."""
    show_modules_table(settings["selected_modules"])
    text = questionary.text("Numbers likho (jaise 1,3,5 ya 1-5 ya all):").ask()
    if not text:
        return
    try:
        apply_selection(settings, parse_selection(text))
    except ValueError as e:
        console.print(f"[red]Galat input:[/red] {e}\n")


def change_market(settings: Dict[str, Any]) -> None:
    """Crypto exchange, symbol aur timeframe badlo."""
    settings["data_source"] = "ccxt"
    ex = questionary.text("Exchange (e.g. binance, bybit, okx):", default=settings.get("exchange", "binance")).ask()
    if ex:
        settings["exchange"] = ex.strip().lower()

    symbol = questionary.text("Crypto Symbol (example: BTC/USDT):", default=settings["symbol"]).ask()
    if symbol:
        settings["symbol"] = symbol.strip().upper()

    tf = questionary.select("Timeframe:", choices=TIMEFRAMES, default=settings["timeframe"]).ask()
    if tf:
        settings["timeframe"] = tf

    htf = questionary.select("Higher timeframe (HTF):", choices=TIMEFRAMES, default=settings["htf_timeframe"]).ask()
    if htf:
        settings["htf_timeframe"] = htf

    save_settings(settings)
    console.print("[green]Settings save ho gayi.[/green]")
    show_settings(settings)


def change_risk_and_exchange(settings: Dict[str, Any]) -> None:
    """Exchange, candles limit, risk management aur learned rules toggle badlo."""
    if settings.get("data_source", "ccxt") == "ccxt":
        ex_choices = ["binance", "bybit", "okx", "kucoin", "custom"]
        cur_ex = settings.get("exchange", "binance")
        ex = questionary.select(
            "Crypto exchange (ccxt):",
            choices=ex_choices,
            default=cur_ex if cur_ex in ex_choices else "custom",
        ).ask()
        if ex == "custom":
            custom_ex = questionary.text("Exchange ID likho (jaise gate, bitget):", default=cur_ex).ask()
            if custom_ex:
                settings["exchange"] = custom_ex.strip().lower()
        elif ex:
            settings["exchange"] = ex

    risk = dict(settings.get("risk", {}))
    cap = questionary.text("Capital (USD/base):", default=str(risk.get("capital", 1000.0))).ask()
    rpct = questionary.text("Risk % per trade:", default=str(risk.get("risk_pct", 1.0))).ask()
    atr_m = questionary.text("ATR SL multiplier:", default=str(risk.get("atr_sl_multiplier", 1.5))).ask()
    lim = questionary.text("Candles limit (fetch):", default=str(settings.get("candles_limit", 500))).ask()
    learned = questionary.confirm("Learner ke seekhe rules (learned_rules.json) use karein?", default=bool(settings.get("use_learned_rules", True))).ask()

    try:
        if cap:
            risk["capital"] = float(cap)
        if rpct:
            risk["risk_pct"] = float(rpct)
        if atr_m:
            risk["atr_sl_multiplier"] = float(atr_m)
        if lim:
            settings["candles_limit"] = max(100, int(lim))
    except ValueError as e:
        console.print(f"[red]Galat number:[/red] {e}\n")
        return

    settings["risk"] = risk
    if learned is not None:
        settings["use_learned_rules"] = bool(learned)
    save_settings(settings)
    console.print("[green]Risk aur exchange settings save ho gayi.[/green]")
    show_settings(settings)


# ------------------------------------------------------------------
# Main menu
# ------------------------------------------------------------------
def run_menu() -> Optional[Dict[str, Any]]:
    """
    Main menu loop.
    'Analysis chalao' par final settings return karta hai, 'Exit' par None.
    (main.py baad mein isi function ko call karega.)
    """
    settings = load_settings()
    console.print("\n[bold cyan]=== HUNT ===[/bold cyan]")
    show_settings(settings)

    options = {
        "1": "Modules chuno (arrow keys + Space)",
        "2": "Modules chuno (numbers type karke: 1,3,5 / all)",
        "3": "Power Core Preset lagao (sirf best modules)",
        "4": "Symbol / Timeframe / Data source badlo",
        "5": "Exchange / Risk / Candles / Learned rules badlo",
        "6": "Modules ki list dekho",
        "7": "Analysis chalao",
        "8": "Exit",
    }
    while True:
        choice = questionary.select("Kya karna hai?", choices=[f"{k}. {v}" for k, v in options.items()]).ask()
        if choice is None or choice.startswith("8"):
            console.print("Bye!")
            return None
        key = choice[0]
        if key == "1":
            choose_with_checkbox(settings)
        elif key == "2":
            choose_with_numbers(settings)
        elif key == "3":
            apply_selection(settings, list(registry.POWER_MODULES))
        elif key == "4":
            change_market(settings)
        elif key == "5":
            change_risk_and_exchange(settings)
        elif key == "6":
            show_modules_table(settings["selected_modules"])
            show_settings(settings)
        elif key == "7":
            return settings


if __name__ == "__main__":
    final = run_menu()
    if final:
        console.print(f"[bold green]Analysis ke liye ready:[/bold green] {final['symbol']} {final['timeframe']}")
        console.print(f"Modules: {final['selected_modules']}")
        console.print("[dim](Analysis chalane ke liye: python main.py --now)[/dim]")