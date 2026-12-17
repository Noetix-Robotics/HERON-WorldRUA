"""Serve WorldRUA's RoboTwin policy shell with XPolicyLab's websocket policy server (the policy interpreter).

    python -m robotwin.policy.serve --port P [--host 127.0.0.1] [key=value ...]

The same server RoboDojo's ``setup_policy_server.py`` starts (``client_server.ws.model_server.PolicyServer``), given
:class:`robotwin.policy.model.Model` directly instead of importing ``XPolicyLab.policy.<name>.model``, so that no
file is linked into an XPolicyLab checkout. Its interpreter needs torch and cuRobo (the controller) and
XPolicyLab's server on the path (``XPolicyLab``'s parent and ``XPolicyLab`` itself; the runner sets both).
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

TREE = Path(__file__).resolve().parents[2]
if str(TREE) not in sys.path:
    sys.path.insert(0, str(TREE))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("overrides", nargs="*", help="key=value settings over deploy.yml")
    args = parser.parse_args(argv)
    overrides = {}
    for item in args.overrides:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"bad override {item!r} (key=value)")
        overrides[key] = value
    overrides.update(host=args.host, port=args.port)
    from client_server.ws.model_server import PolicyServer, PolicyServerConfig

    from robotwin.policy.model import Model

    model = Model(overrides)
    server = PolicyServer(model, PolicyServerConfig(host=args.host, port=int(args.port)))
    print(f"[SERVER] WorldRUA RoboTwin policy on {args.host}:{args.port} (python {sys.executable})", flush=True)
    asyncio.run(server.serve_forever())


if __name__ == "__main__":
    main()
