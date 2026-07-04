from __future__ import annotations

import sys
from pathlib import Path

from streamlit.web import cli as stcli


def main() -> int:
    streamlit_app = Path(__file__).resolve().parent / "apps" / "streamlit_app.py"
    sys.argv = ["streamlit", "run", str(streamlit_app)]
    return stcli.main()


if __name__ == "__main__":
    raise SystemExit(main())
