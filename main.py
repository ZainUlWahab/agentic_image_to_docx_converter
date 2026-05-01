"""
Phase 2 entry point. Launches the Streamlit-based agentic UI.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    here = Path(__file__).parent.resolve()
    ui = here / "src" / "ui" / "streamlit_agentic.py"
    if not ui.exists():
        print(f"UI entry not found: {ui}", file=sys.stderr)
        sys.exit(1)

    env = os.environ.copy()
    env["PYTHONPATH"] = str(here) + os.pathsep + env.get("PYTHONPATH", "")

    cmd = [sys.executable, "-m", "streamlit", "run", str(ui), "--server.headless", "false"]
    subprocess.run(cmd, env=env, check=False)


if __name__ == "__main__":
    main()
