"""
bot_install/setup_hunt.py
-------------------------
Cross-platform 1-step system setup for Hunt (Windows, macOS, Linux).
Installs all dependencies from requirements.txt directly into system Python (no .venv),
and runs the offline self-check.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REQ_FILE = ROOT / "requirements.txt"


def main() -> None:
    print("\n=== Hunt System Setup (Windows / macOS / Linux) ===\n")
    print("[1/2] Installing required libraries into system Python...")
    cmd = [sys.executable, "-m", "pip", "install", "-r", str(REQ_FILE)]
    try:
        subprocess.check_call(cmd)
    except subprocess.CalledProcessError:
        subprocess.check_call(cmd + ["--break-system-packages"])

    print("[2/2] Running offline self-check...")
    subprocess.check_call([sys.executable, str(ROOT / "main.py"), "--check"])

    print("\nSetup complete! Start Hunt Web Dashboard anytime with:")
    print("  python main.py --web   (or python3 main.py --web)")


if __name__ == "__main__":
    main()
