"""Prepare test_4's contact cache and open the Product explorer."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

CASE = Path(__file__).resolve().parent
ROOT = CASE.parents[1]


def prepare_contacts() -> Path:
    """Materialize the bundled numeric contacts; no mesh detection or download is needed."""
    model = CASE / "model"
    cache = model / "test_4_data"
    cache.mkdir(exist_ok=True)
    contacts = json.loads((CASE / "contacts.json").read_text(encoding="utf-8"))
    for name, values in contacts.items():
        np.save(cache / name, np.asarray(values, dtype=np.float64), allow_pickle=False)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    model = prepare_contacts()
    if args.prepare_only:
        print(model)
        return
    for path in (ROOT, ROOT / "src", ROOT / "crc_diss_assembly_dataclasses" / "src"):
        sys.path.insert(0, str(path))
    import threading
    import webbrowser

    import uvicorn

    from product_explorer.server import create_app
    from product_explorer.session import ExplorerSession

    session = ExplorerSession()
    session.load(model)
    session.set_cell(ROOT / "cases" / "transformer_cell_sim.json")
    app = create_app(session, default_out_dir=ROOT / "runs" / "product_explorer")
    url = f"http://127.0.0.1:{args.port}/"
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, (url,)).start()
    print(f"Product explorer on {url} (Ctrl+C to stop)")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
