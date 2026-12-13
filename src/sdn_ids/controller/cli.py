"""CLI wrapper launching ``os-ken-manager`` / ``ryu-manager`` with ``sdn_ids.controller.app``."""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
from typing import List, Optional, Sequence

from sdn_ids.common.config import ENV_CONFIG_PATH, SDNIDSConfig, load_config
from sdn_ids.common.constants import ENV_OF_BACKEND, VALID_OF_BACKENDS


def resolve_manager_cli_bin() -> str:
    """Resolve ``MANAGER_CLI_BIN`` (``os-ken-manager`` or ``ryu-manager``) without side-effect imports."""
    mode = os.environ.get(ENV_OF_BACKEND, "auto").strip().lower() or "auto"
    if mode not in VALID_OF_BACKENDS:
        raise ValueError(
            f"Invalid {ENV_OF_BACKEND}={mode!r}; expected one of {VALID_OF_BACKENDS}"
        )

    loaded_backend = sys.modules.get("sdn_ids.controller._of_backend")
    if loaded_backend is not None and not loaded_backend._is_backend_stale():
        return str(loaded_backend.MANAGER_CLI_BIN)

    if mode == "os_ken":
        return "os-ken-manager"
    if mode == "ryu":
        return "ryu-manager"

    if sys.modules.get("os_ken") is not None:
        return "os-ken-manager"
    if "os_ken" not in sys.modules and sys.modules.get("ryu") is not None:
        return "ryu-manager"
    if "os_ken" not in sys.modules and importlib.util.find_spec("os_ken") is not None:
        return "os-ken-manager"
    if "ryu" not in sys.modules and importlib.util.find_spec("ryu") is not None:
        return "ryu-manager"
    if shutil.which("os-ken-manager"):
        return "os-ken-manager"
    if shutil.which("ryu-manager"):
        return "ryu-manager"
    return "os-ken-manager"


def build_controller_command(
    config: SDNIDSConfig,
    ofp_port: Optional[int] = None,
    extra_args: Optional[Sequence[str]] = None,
    manager_bin: Optional[str] = None,
) -> List[str]:
    """Assemble the OpenFlow manager CLI command (zero ``ofctl_rest`` / zero ``:8080``)."""
    default_bin = resolve_manager_cli_bin()
    executable = manager_bin or shutil.which(default_bin) or default_bin
    effective_ofp_port = (
        config.controller.ofp_listen_port if ofp_port is None else int(ofp_port)
    )

    if config.controller.tls_enabled:
        config.controller.validate()
        cmd: List[str] = [
            executable,
            "--ofp-ssl-listen-port",
            str(effective_ofp_port),
            "--ctl-privkey",
            config.controller.tls_privkey_path,
            "--ctl-cert",
            config.controller.tls_cert_path,
            "--ca-certs",
            config.controller.tls_ca_cert_path,
        ]
    else:
        cmd = [
            executable,
            "--ofp-tcp-listen-port",
            str(effective_ofp_port),
        ]
    if extra_args:
        cmd.extend(extra_args)
    cmd.append("sdn_ids.controller.app")
    return cmd


def build_ryu_manager_command(
    config: SDNIDSConfig,
    ofp_port: Optional[int] = None,
    extra_args: Optional[Sequence[str]] = None,
    ryu_manager_bin: Optional[str] = None,
) -> List[str]:
    """Backward-compatible alias for :func:`build_controller_command`."""
    return build_controller_command(
        config=config,
        ofp_port=ofp_port,
        extra_args=extra_args,
        manager_bin=ryu_manager_bin,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sdn-ids-controller",
        description="Launch SDN-IDS OpenFlow 1.3 controller (os-ken-manager / ryu-manager)",
    )
    parser.add_argument(
        "--config",
        dest="config_path",
        default=None,
        help="Path to JSON config file (overrides config/default.json)",
    )
    parser.add_argument(
        "--ofp-tcp-listen-port",
        "--ofp-ssl-listen-port",
        dest="ofp_port",
        type=int,
        default=None,
        help="OpenFlow TCP/SSL listen port (default from config)",
    )
    args, extra_args = parser.parse_known_args(argv)

    config = load_config(config_path=args.config_path)
    cmd = build_controller_command(
        config=config,
        ofp_port=args.ofp_port,
        extra_args=extra_args,
    )

    env = dict(os.environ)
    if args.config_path:
        env[ENV_CONFIG_PATH] = args.config_path

    return subprocess.call(cmd, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
