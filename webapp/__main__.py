"""Start the web app bound to localhost: `python -m webapp`.

Equivalent to running, from the project root:
    python -m streamlit run webapp/app.py --server.address 127.0.0.1 \
        --browser.gatherUsageStats false

Extra arguments are passed through to Streamlit, e.g.
`python -m webapp --server.port 8502`.
"""

import sys
from pathlib import Path

from streamlit.web import cli


def main():
    sys.argv = [
        "streamlit",
        "run",
        str(Path(__file__).resolve().parent / "app.py"),
        "--server.address",
        "127.0.0.1",
        "--browser.gatherUsageStats",
        "false",
        "--theme.base",
        "light",
        "--theme.primaryColor",
        "#1F5F8B",
        "--theme.backgroundColor",
        "#F6F7F5",
        "--theme.secondaryBackgroundColor",
        "#ECEFEC",
        "--theme.textColor",
        "#16212B",
        *sys.argv[1:],
    ]
    sys.exit(cli.main())


if __name__ == "__main__":
    main()
