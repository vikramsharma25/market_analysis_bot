# Hunt — Installation Guide (`bot_install`)

This guide explains how to install and launch **Hunt** on **Windows**, **macOS**, or **Linux**. All packages install directly into system Python 

---

## Requirements

- **Python 3.9+** (`python --version` or `python3 --version`)
- Internet connection (for installing packages and fetching live crypto market data via `ccxt`)

---

## Option 1: 1-Click Install & Start (Recommended)

### Windows
1. Open the `bot_install` folder.
2. Double-click **`start_hunt.bat`**.
3. On first run, it automatically installs all required packages from `requirements.txt` and opens the **Hunt Web Dashboard** (`http://127.0.0.1:8080`).

### macOS / Linux
Run from the project root folder:
```bash
./bot_install/start_hunt.sh
```
On first run, it installs any missing packages into system Python and launches the **Hunt Web Dashboard**.

---

## Option 2: Setup & Verify Only (Cross-Platform)

Run from the project root folder:

```bash
# Windows
python bot_install/setup_hunt.py

# macOS / Linux
python3 bot_install/setup_hunt.py
```

This script:
1. Installs all libraries listed in `requirements.txt` into system Python (automatically falls back to `--break-system-packages` on newer Linux distros if needed).
2. Runs `main.py --check` (23 offline self-checks) to verify everything is ready.

---

## Option 3: Manual `pip` Install

```bash
pip install -r requirements.txt
```

If you are on newer Ubuntu/Debian Linux and see `externally-managed-environment`:
```bash
pip3 install --break-system-packages -r requirements.txt
```

---

## Verify Installation

Run the self-check and unit tests from the project root:

```bash
python main.py --check
python -m unittest discover -s tests -v
```

Once installed, see the main [README.md](../README.md) to learn how to use **Hunt**.
