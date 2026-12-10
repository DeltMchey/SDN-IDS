"""CLI wrapper launching ``ryu-manager`` with ``ofctl_rest`` and ``sdn_ids.controller.app``."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from typing import List, Optional, Sequence

from sdn_ids.common.config import ENV_CONFIG_PATH, SDNIDSConfig, load_config


def build_ryu_manager_command(
    config: SDNIDSConfig,
    ofp_port: Optional[int] = None,
    wsapi_host: Optional[str] = None,
    wsapi_port: Optional[int] = None,
    extra_args: Optional[Sequence[str]] = None,
    ryu_manager_bin: Optional[str] = None,
) -> List[str]:
    """Assemble the ``ryu-manager`` invocation command."""
    executable = ryu_manager_bin or shutil.which("ryu-manager") or "ryu-manager"
    effective_ofp_port = (
        config.controller.ofp_listen_port if ofp_port is None else int(ofp_port)
    )
    effective_wsapi_host = (
        config.controller.wsapi_host if wsapi_host is None else wsapi_host
    )
    effective_wsapi_port = (
        config.controller.wsapi_port if wsapi_port is None else int(wsapi_port)
    )

    cmd: List[str] = [
        executable,
        "--ofp-tcp-listen-port",
        str(effective_ofp_port),
        "--wsapi-host",
        effective_wsapi_host,
        "--wsapi-port",
        str(effective_wsapi_port),
    ]
    if extra_args:
        cmd.extend(extra_args)
    cmd.extend(["ryu.app.ofctl_rest", "sdn_ids.controller.app"])
    return cmd


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sdn-ids-controller",
        description="Launch SDN-IDS Ryu controller with ofctl_rest",
    )
    parser.add_argument(
        "--config",
        dest="config_path",
        default=None,
        help="Path to JSON config file (overrides config/default.json)",
    )
    parser.add_argument(
        "--ofp-tcp-listen-port",
        dest="ofp_port",
        type=int,
        default=None,
        help="OpenFlow TCP listen port (default from config)",
    )
    parser.add_argument(
        "--wsapi-host",
        dest="wsapi_host",
        default=None,
        help="Ryu WSAPI bind host (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--wsapi-port",
        dest="wsapi_port",
        type=int,
        default=None,
        help="Ryu WSAPI bind port (default from config)",
    )
    args, extra_args = parser.parse_known_args(argv)

    config = load_config(config_path=args.config_path)
    cmd = build_ryu_manager_command(
        config=config,
        ofp_port=args.ofp_port,
        wsapi_host=args.wsapi_host,
        wsapi_port=args.wsapi_port,
        extra_args=extra_args,
    )

    env = dict(os.environ)
    if args.config_path:
        env[ENV_CONFIG_PATH] = args.config_path

    return subprocess.call(cmd, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
