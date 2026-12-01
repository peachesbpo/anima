#!/usr/bin/env python3
"""anima CLI — init, daemon install/run, demo.

    anima init               create ./data + the presence DB, print next steps
    anima daemon install     write the systemd user unit + print enable cmds
    anima daemon run         run the resident daemon in the foreground
    anima demo               run the end-to-end demo on a synthetic DB

The install subcommand writes the unit FILE and PRINTS the enable
commands — it never enables the unit itself (the operator installs
services; the tool does not).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

UNIT_TEMPLATE = """[Unit]
Description=Anima — resident presence daemon
After=network.target

[Service]
Type=simple
ExecStart={python} -m anima.daemon
WorkingDirectory={cwd}
Restart=on-failure
RestartSec=5
Environment=ANIMA_DB={db}
Environment=PYTHONUNBUFFERED=1

[Install]
WantedBy=default.target
"""


def _default_db() -> Path:
    return Path(os.environ.get("ANIMA_DB", Path.cwd() / "data"
                               / "presence.db"))


def cmd_init(args) -> int:
    db_path = Path(args.db) if args.db else _default_db()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    # Constructing Presence runs the store's own migration path —
    # the schema is created fresh, idempotently.
    from .presence import Presence
    Presence(db_path=db_path)
    gitignore = db_path.parent / ".gitignore"
    if not gitignore.exists():
        gitignore.write_text("# Datasets never ship.\ndata/\n")
    rel = db_path.relative_to(Path.cwd()) if _under(db_path, Path.cwd()) \
        else db_path
    print(f"Initialized {rel}")
    print("")
    print("Wire the 3-call loop into your agent:")
    print("  from anima import Presence")
    print(f'  p = Presence(db_path="{rel}")')
    print('  p.record_event(source="discord", kind="conversation",')
    print('                 payload={"text": "...", "author": "..."})')
    print("  print(p.snapshot())")
    print("  for item in p.list_attention():")
    print("      if item.salience > 0.6:")
    print('          p.touch_attention(item.key, source="judged_touch")')
    print("")
    print("Resident pulse (optional):  anima daemon install")
    print("End-to-end demo:            anima demo")
    return 0


def _under(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def cmd_daemon_install(args) -> int:
    unit_dir = Path.home() / ".config" / "systemd" / "user"
    unit_dir.mkdir(parents=True, exist_ok=True)
    unit_path = unit_dir / "anima.service"
    db_path = Path(args.db) if args.db else _default_db()
    unit = UNIT_TEMPLATE.format(
        python=sys.executable, cwd=Path.cwd(), db=db_path)
    unit_path.write_text(unit)
    print(f"Wrote {unit_path}")
    print("")
    print("Install and enable (the tool does not run these for you):")
    print("  systemctl --user daemon-reload")
    print("  systemctl --user enable --now anima")
    print("")
    print("Then check the pulse:")
    print("  systemctl --user status anima")
    print("  journalctl --user -u anima -f")
    return 0


def cmd_daemon_run(args) -> int:
    from . import daemon as daemon_mod
    db_path = Path(args.db) if args.db else _default_db()
    d = daemon_mod.AnimaDaemon(db_path=db_path)
    try:
        return d.run()
    except daemon_mod.SingleInstanceError as exc:
        print(f"anima daemon: {exc}", file=sys.stderr)
        return 3


def cmd_demo(args) -> int:
    demo = Path(__file__).resolve().parent.parent.parent / "demo.py"
    if not demo.exists():
        # installed layout: the demo ships next to the package or in
        # the repo root; fall back to running it as a module path
        print("demo.py not found next to the package — run it from a "
              "clone: python3 demo.py", file=sys.stderr)
        return 1
    import runpy
    sys.argv = ["demo.py"] + (args.demo_args or [])
    runpy.run_path(str(demo), run_name="__main__")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="anima",
        description="Anima — a local-first presence suit for AI agents.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="create the presence DB")
    p_init.add_argument("--db", default=None, help="DB path override")
    p_init.set_defaults(func=cmd_init)

    p_daemon = sub.add_parser("daemon", help="the resident pulse")
    dsub = p_daemon.add_subparsers(dest="dcmd", required=True)
    p_inst = dsub.add_parser("install",
                             help="write the systemd user unit")
    p_inst.add_argument("--db", default=None, help="DB path override")
    p_inst.set_defaults(func=cmd_daemon_install)
    p_run = dsub.add_parser("run", help="run in the foreground")
    p_run.add_argument("--db", default=None, help="DB path override")
    p_run.set_defaults(func=cmd_daemon_run)

    p_demo = sub.add_parser("demo", help="run the end-to-end demo")
    p_demo.add_argument("demo_args", nargs="*", help="passed to demo.py")
    p_demo.set_defaults(func=cmd_demo)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())