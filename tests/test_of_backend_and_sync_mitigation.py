"""Tests for Phase 1 OpenFlow backend abstraction (_of_backend) and zero-:8080 sync mitigation."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
import sys
import types

import pytest

from sdn_ids.common.config import load_config
from sdn_ids.common.constants import (
    ETH_TYPE_IPV4,
    FEATURE_COLUMNS,
    FLOW_PRIORITY_AI_MIN,
    FLOW_PRIORITY_NORMAL,
    IP_PROTO_ICMP,
    IP_PROTO_TCP,
)
from sdn_ids.common.model_io import ModelBundle
from sdn_ids.controller.cli import resolve_manager_cli_bin
from sdn_ids.controller.icmp_sessions import encode_icmp_cookie
from sdn_ids.inference.app import create_app


class _FakeOFPMatch:
    def __init__(self, **kwargs):
        self._fields = dict(kwargs)

    def items(self):
        return list(self._fields.items())

    def get(self, key, default=None):
        return self._fields.get(key, default)

    def __getitem__(self, key):
        return self._fields[key]

    def __contains__(self, key):
        return key in self._fields


class _FakeOFPFlowMod:
    def __init__(
        self,
        datapath,
        cookie=0,
        cookie_mask=0,
        table_id=0,
        command=0,
        idle_timeout=0,
        hard_timeout=0,
        priority=0,
        buffer_id=0xFFFFFFFF,
        out_port=0xFFFFFFFF,
        out_group=0xFFFFFFFF,
        flags=0,
        match=None,
        instructions=None,
    ):
        self.datapath = datapath
        self.cookie = cookie
        self.cookie_mask = cookie_mask
        self.table_id = table_id
        self.command = command
        self.idle_timeout = idle_timeout
        self.hard_timeout = hard_timeout
        self.priority = priority
        self.match = match if match is not None else _FakeOFPMatch()
        self.instructions = list(instructions or [])


class _FakeOFPInstructionActions:
    def __init__(self, inst_type, actions):
        self.type = inst_type
        self.actions = list(actions)


class _FakeDatapath:
    def __init__(self, dpid):
        self.id = dpid
        self.sent_msgs = []
        self.ofproto = types.SimpleNamespace(
            OFP_VERSION=4,
            OFP_NO_BUFFER=0xFFFFFFFF,
            OFPCML_NO_BUFFER=0xFFFF,
            OFPP_CONTROLLER=0xFFFFFFFD,
            OFPP_FLOOD=0xFFFFFFFB,
            OFPP_ANY=0xFFFFFFFF,
            OFPG_ANY=0xFFFFFFFF,
            OFPIT_APPLY_ACTIONS=4,
            OFPFC_ADD=0,
            OFPFC_MODIFY_STRICT=2,
            OFPFC_DELETE=3,
            OFPFC_DELETE_STRICT=4,
            OFPFF_SEND_FLOW_REM=1,
        )
        self.ofproto_parser = types.SimpleNamespace(
            OFPMatch=_FakeOFPMatch,
            OFPFlowMod=_FakeOFPFlowMod,
            OFPInstructionActions=_FakeOFPInstructionActions,
        )

    def send_msg(self, msg):
        self.sent_msgs.append(msg)


def _install_of_stub(monkeypatch, pkg_name: str, app_cls_name: str):
    """Install a complete minimal ``os_ken`` or ``ryu`` stub hierarchy in ``sys.modules``."""

    def _make_mod(name: str):
        mod = types.ModuleType(name)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    root = _make_mod(pkg_name)
    base = _make_mod(f"{pkg_name}.base")
    controller = _make_mod(f"{pkg_name}.controller")
    handler = _make_mod(f"{pkg_name}.controller.handler")
    ofproto_mod = _make_mod(f"{pkg_name}.ofproto")
    lib = _make_mod(f"{pkg_name}.lib")
    packet_mod = _make_mod(f"{pkg_name}.lib.packet")
    ethernet_mod = _make_mod(f"{pkg_name}.lib.packet.ethernet")
    ether_types_mod = _make_mod(f"{pkg_name}.lib.packet.ether_types")
    ipv4_mod = _make_mod(f"{pkg_name}.lib.packet.ipv4")
    tcp_mod = _make_mod(f"{pkg_name}.lib.packet.tcp")
    udp_mod = _make_mod(f"{pkg_name}.lib.packet.udp")
    icmp_mod = _make_mod(f"{pkg_name}.lib.packet.icmp")

    class BaseControllerApp:
        def __init__(self, *args, **kwargs):
            self.warnings = []
            self.logger = types.SimpleNamespace(
                info=lambda *a, **k: None,
                warning=lambda msg, *a, **k: self.warnings.append(str(msg)),
                error=lambda *a, **k: None,
            )

    BaseControllerApp.__name__ = app_cls_name

    class Event:
        pass

    base.app_manager = types.SimpleNamespace(**{app_cls_name: BaseControllerApp})
    controller.ofp_event = types.SimpleNamespace(
        EventOFPSwitchFeatures=Event,
        EventOFPPacketIn=Event,
        EventOFPStateChange=Event,
        EventOFPFlowStatsReply=Event,
        EventOFPErrorMsg=Event,
        EventOFPFlowRemoved=Event,
    )
    handler.MAIN_DISPATCHER = "main"
    handler.DEAD_DISPATCHER = "dead"
    handler.CONFIG_DISPATCHER = "config"
    handler.set_ev_cls = lambda *a: (lambda fn: fn)
    ofproto_mod.ofproto_v1_3 = types.SimpleNamespace(OFP_VERSION=4)
    lib.hub = types.SimpleNamespace(spawn=lambda *a, **k: None, sleep=lambda *a, **k: None)
    packet_mod.packet = types.SimpleNamespace(Packet=object)
    packet_mod.ethernet = ethernet_mod
    packet_mod.ether_types = ether_types_mod
    packet_mod.ipv4 = ipv4_mod
    packet_mod.tcp = tcp_mod
    packet_mod.udp = udp_mod
    packet_mod.icmp = icmp_mod
    icmp_mod.echo = type("EchoProto", (), {})

    root.base = base
    root.controller = controller
    root.ofproto = ofproto_mod
    root.lib = lib
    return BaseControllerApp


def _cleanup_controller_modules():
    sys.modules.pop("ids_ryu_app", None)
    sys.modules.pop("sdn_ids.controller.app", None)
    sys.modules.pop("sdn_ids.controller._of_backend", None)


def test_of_backend_prefers_os_ken_in_auto_mode(monkeypatch):
    osken_cls = _install_of_stub(monkeypatch, "os_ken", "OSKenApp")
    _install_of_stub(monkeypatch, "ryu", "RyuApp")
    monkeypatch.delenv("SDN_IDS_OF_BACKEND", raising=False)
    _cleanup_controller_modules()

    try:
        backend = importlib.import_module("sdn_ids.controller._of_backend")
        app_mod = importlib.import_module("sdn_ids.controller.app")
        assert backend.BACKEND_NAME == "os_ken"
        assert backend.MANAGER_CLI_BIN == "os-ken-manager"
        assert backend.OFControllerApp is osken_cls
        assert issubclass(app_mod.Decoupled_IDS_App, osken_cls)
        assert resolve_manager_cli_bin() == "os-ken-manager"
    finally:
        _cleanup_controller_modules()


def test_of_backend_falls_back_to_ryu_when_os_ken_unavailable(monkeypatch):
    monkeypatch.setitem(sys.modules, "os_ken", None)
    ryu_cls = _install_of_stub(monkeypatch, "ryu", "RyuApp")
    monkeypatch.setenv("SDN_IDS_OF_BACKEND", "auto")
    _cleanup_controller_modules()

    try:
        backend = importlib.import_module("sdn_ids.controller._of_backend")
        app_mod = importlib.import_module("sdn_ids.controller.app")
        assert backend.BACKEND_NAME == "ryu"
        assert backend.MANAGER_CLI_BIN == "ryu-manager"
        assert backend.OFControllerApp is ryu_cls
        assert issubclass(app_mod.Decoupled_IDS_App, ryu_cls)
        assert resolve_manager_cli_bin() == "ryu-manager"
    finally:
        _cleanup_controller_modules()


def test_of_backend_forced_os_ken_raises_when_missing_and_rejects_invalid_mode(monkeypatch):
    monkeypatch.setitem(sys.modules, "os_ken", None)
    _install_of_stub(monkeypatch, "ryu", "RyuApp")
    monkeypatch.setenv("SDN_IDS_OF_BACKEND", "os_ken")
    _cleanup_controller_modules()

    try:
        with pytest.raises(ImportError):
            importlib.import_module("sdn_ids.controller._of_backend")

        monkeypatch.setenv("SDN_IDS_OF_BACKEND", "invalid_backend")
        _cleanup_controller_modules()
        with pytest.raises(ValueError, match="SDN_IDS_OF_BACKEND"):
            importlib.import_module("sdn_ids.controller._of_backend")
    finally:
        _cleanup_controller_modules()


def test_no_direct_ryu_imports_or_print_calls_in_sdn_ids_package():
    pkg_root = Path(__file__).resolve().parents[1] / "src" / "sdn_ids"
    direct_ryu_importers = []
    print_callers = []

    for py_file in sorted(pkg_root.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "ryu" or alias.name.startswith("ryu."):
                        direct_ryu_importers.append(py_file.name)
            elif isinstance(node, ast.ImportFrom):
                if node.module and (node.module == "ryu" or node.module.startswith("ryu.")):
                    direct_ryu_importers.append(py_file.name)
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id == "print":
                    print_callers.append(f"{py_file}:{node.lineno}")

    assert set(direct_ryu_importers) <= {"_of_backend.py"}
    assert print_callers == []


def test_e2e_sync_closed_loop_flowstats_to_detect_v2_to_local_narrow_drop(monkeypatch):
    """FlowStats -> AIEngineClient (HMAC) -> /detect v2 -> local datapath.send_msg (zero :8080)."""
    _install_of_stub(monkeypatch, "os_ken", "OSKenApp")
    monkeypatch.setenv("SDN_IDS_OF_BACKEND", "os_ken")

    flask_mod = types.ModuleType("flask")
    monkeypatch.setitem(sys.modules, "flask", flask_mod)

    class FakeFlask:
        def __init__(self, import_name):
            self.import_name = import_name
            self.config = {}
            self.routes = {}

        def route(self, rule, **options):
            def decorator(fn):
                self.routes[rule] = fn
                return fn

            return decorator

    req_ns = types.SimpleNamespace(
        headers={},
        data=b"",
        json=None,
        method="POST",
        path="/detect",
        content_length=None,
    )
    flask_mod.Flask = FakeFlask
    flask_mod.request = req_ns
    flask_mod.jsonify = lambda payload: payload

    scores = [0.94]
    fake_bundle = ModelBundle(
        booster=types.SimpleNamespace(predict=lambda rows: [scores[0]]),
        manifest={"model_format": "lightgbm_text"},
        feature_columns=FEATURE_COLUMNS,
        decision_threshold=0.5,
        model_sha256="d" * 64,
        manifest_path=Path("artifacts/model/model_manifest.json"),
    )

    secret = "phase1-sync-closed-loop-hmac-secret-32b"
    cfg = load_config(
        environ={
            "SDN_IDS_SECURITY__AUTH_MODE": "hmac",
            "SDN_IDS_SECURITY__HMAC_SECRET": secret,
        }
    )
    inference_app = create_app(config=cfg, model_bundle=fake_bundle)
    assert inference_app.sdn_ids_state["ryu_client"] is None

    http_calls = []

    def fake_requests_post(url, data=None, json=None, headers=None, timeout=None):
        http_calls.append(url)
        assert ":8080" not in url
        req_ns.headers = dict(headers or {})
        req_ns.data = data if data is not None else b""
        req_ns.json = json
        req_ns.method = "POST"
        req_ns.path = "/detect"
        body, status = inference_app.routes["/detect"]()
        return types.SimpleNamespace(status_code=status, json=lambda: body)

    requests_mod = types.ModuleType("requests")
    requests_mod.post = fake_requests_post
    requests_mod.exceptions = types.SimpleNamespace(RequestException=Exception)
    monkeypatch.setitem(sys.modules, "requests", requests_mod)

    _cleanup_controller_modules()
    try:
        app_mod = importlib.import_module("sdn_ids.controller.app")
        ctrl_app = app_mod.Decoupled_IDS_App(config=cfg)
        dp = _FakeDatapath(dpid=1)
        ctrl_app.datapaths[1] = dp

        # 1) TCP malicious flood (prob=0.94 >= 0.85) -> malicious/drop -> local priority=40000 Drop
        tcp_stat = types.SimpleNamespace(
            priority=FLOW_PRIORITY_NORMAL,
            match=_FakeOFPMatch(
                eth_type=ETH_TYPE_IPV4,
                ipv4_src="10.0.0.10",
                ipv4_dst="10.0.0.20",
                ip_proto=IP_PROTO_TCP,
                tcp_dst=80,
            ),
            cookie=0,
            packet_count=250,
            byte_count=250000,
            duration_sec=2,
            duration_nsec=0,
        )
        ctrl_app._flow_stats_reply_handler(
            types.SimpleNamespace(msg=types.SimpleNamespace(datapath=dp, body=[tcp_stat]))
        )
        assert ctrl_app.ai_client.queue_size == 1
        assert ctrl_app.ai_client.process_one() is True

        assert http_calls == ["http://127.0.0.1:5000/detect"]
        assert len(dp.sent_msgs) == 1
        drop_mod = dp.sent_msgs[0]
        assert isinstance(drop_mod, _FakeOFPFlowMod)
        assert drop_mod.priority == FLOW_PRIORITY_AI_MIN == 40000
        assert drop_mod.hard_timeout == 60
        assert drop_mod.instructions[0].actions == []
        assert dict(drop_mod.match.items()) == {
            "eth_type": ETH_TYPE_IPV4,
            "ipv4_src": "10.0.0.10",
            "ipv4_dst": "10.0.0.20",
            "ip_proto": IP_PROTO_TCP,
            "tcp_dst": 80,
        }

        # 2) Fragmented ICMP suspect flow (prob=0.65 -> Poll 1 suspect_hold debounce,
        #    Poll 2 confirmed suspect -> missing out_port triggers fallback_drop + frag block)
        scores[0] = 0.65
        dp.sent_msgs.clear()
        frag_cookie = encode_icmp_cookie(8, 0, is_frag=True)
        frag_stat_1 = types.SimpleNamespace(
            priority=FLOW_PRIORITY_NORMAL,
            match=_FakeOFPMatch(
                eth_type=ETH_TYPE_IPV4,
                ipv4_src="10.0.0.11",
                ipv4_dst="10.0.0.20",
                ip_proto=IP_PROTO_ICMP,
            ),
            cookie=frag_cookie,
            packet_count=120,
            byte_count=180000,
            duration_sec=2,
            duration_nsec=0,
        )
        ctrl_app._flow_stats_reply_handler(
            types.SimpleNamespace(msg=types.SimpleNamespace(datapath=dp, body=[frag_stat_1]))
        )
        assert ctrl_app.ai_client.process_one() is True
        assert dp.sent_msgs == []

        frag_stat_2 = types.SimpleNamespace(
            priority=FLOW_PRIORITY_NORMAL,
            match=frag_stat_1.match,
            cookie=frag_cookie,
            packet_count=200,
            byte_count=300000,
            duration_sec=5,
            duration_nsec=0,
        )
        ctrl_app._flow_stats_reply_handler(
            types.SimpleNamespace(msg=types.SimpleNamespace(datapath=dp, body=[frag_stat_2]))
        )
        assert ctrl_app.ai_client.process_one() is True
        assert all(":8080" not in url for url in http_calls)
        assert (1, "10.0.0.11", "10.0.0.20", 8, 0) in ctrl_app.blocked_frag_icmp
        add_drops = [
            m
            for m in dp.sent_msgs
            if isinstance(m, _FakeOFPFlowMod) and m.command == dp.ofproto.OFPFC_ADD
        ]
        assert len(add_drops) == 1
        assert add_drops[0].priority == 40000
        assert dict(add_drops[0].match.items()) == {
            "eth_type": ETH_TYPE_IPV4,
            "ipv4_src": "10.0.0.11",
            "ipv4_dst": "10.0.0.20",
            "ip_proto": IP_PROTO_ICMP,
            "icmpv4_type": 8,
            "icmpv4_code": 0,
        }
    finally:
        _cleanup_controller_modules()


def test_defense_in_depth_rejects_tampered_broad_narrow_match_in_controller(monkeypatch):
    """Even if /detect response is tampered with broad narrow_match, controller blocks installation."""
    _install_of_stub(monkeypatch, "os_ken", "OSKenApp")
    monkeypatch.setenv("SDN_IDS_OF_BACKEND", "os_ken")

    tampered_match_holder = [{"ipv4_src": "10.0.0.2"}]

    def tampered_post(url, json=None, data=None, headers=None, timeout=None):
        return types.SimpleNamespace(
            status_code=200,
            json=lambda: {
                "status": "success",
                "schema_version": "2.0",
                "prediction": 1,
                "probability": 0.99,
                "decision_band": "malicious",
                "recommended_action": "drop",
                "narrow_match": tampered_match_holder[0],
                "drift_alert": False,
            },
        )

    requests_mod = types.ModuleType("requests")
    requests_mod.post = tampered_post
    requests_mod.exceptions = types.SimpleNamespace(RequestException=Exception)
    monkeypatch.setitem(sys.modules, "requests", requests_mod)

    _cleanup_controller_modules()
    try:
        app_mod = importlib.import_module("sdn_ids.controller.app")
        cfg = load_config(environ={"SDN_IDS_SECURITY__AUTH_MODE": "disabled"})
        ctrl_app = app_mod.Decoupled_IDS_App(config=cfg)
        dp = _FakeDatapath(dpid=1)
        ctrl_app.datapaths[1] = dp

        valid_local_match = {
            "eth_type": ETH_TYPE_IPV4,
            "ipv4_src": "10.0.0.2",
            "ipv4_dst": "10.0.0.1",
            "ip_proto": IP_PROTO_TCP,
            "tcp_dst": 443,
        }

        for broad_tampered in (
            {"ipv4_src": "10.0.0.2"},
            {},
            {"eth_type": ETH_TYPE_IPV4, "ipv4_src": "10.0.0.2", "ipv4_dst": "10.0.0.1", "ip_proto": 1},
        ):
            tampered_match_holder[0] = broad_tampered
            ctrl_app._send_to_ai_engine(
                dpid=1,
                features={col: 100.0 for col in FEATURE_COLUMNS},
                match=valid_local_match,
                is_frag=True,
            )

        assert dp.sent_msgs == []
        assert len(ctrl_app.blocked_frag_icmp) == 0
        assert len(ctrl_app.warnings) == 3
    finally:
        _cleanup_controller_modules()


def test_confused_deputy_rejects_valid_narrow_match_with_tampered_target_ip(monkeypatch):
    """Syntactically valid narrow_match targeting a different IP/port must be rejected."""
    _install_of_stub(monkeypatch, "os_ken", "OSKenApp")
    monkeypatch.setenv("SDN_IDS_OF_BACKEND", "os_ken")

    tampered_response_holder = [
        {
            "status": "success",
            "schema_version": "2.0",
            "prediction": 1,
            "probability": 0.98,
            "decision_band": "malicious",
            "recommended_action": "drop",
            "narrow_match": {
                "eth_type": ETH_TYPE_IPV4,
                "ipv4_src": "10.0.0.2",
                "ipv4_dst": "10.0.0.99",  # Tampered innocent victim IP (local is 10.0.0.1)!
                "ip_proto": IP_PROTO_TCP,
                "tcp_dst": 443,
            },
            "drift_alert": False,
        }
    ]

    def tampered_post(url, json=None, data=None, headers=None, timeout=None):
        return types.SimpleNamespace(
            status_code=200,
            json=lambda: dict(tampered_response_holder[0]),
        )

    requests_mod = types.ModuleType("requests")
    requests_mod.post = tampered_post
    requests_mod.exceptions = types.SimpleNamespace(RequestException=Exception)
    monkeypatch.setitem(sys.modules, "requests", requests_mod)

    _cleanup_controller_modules()
    try:
        app_mod = importlib.import_module("sdn_ids.controller.app")
        cfg = load_config(environ={"SDN_IDS_SECURITY__AUTH_MODE": "disabled"})
        ctrl_app = app_mod.Decoupled_IDS_App(config=cfg)
        dp = _FakeDatapath(dpid=1)
        ctrl_app.datapaths[1] = dp

        authoritative_local_match = {
            "eth_type": ETH_TYPE_IPV4,
            "ipv4_src": "10.0.0.2",
            "ipv4_dst": "10.0.0.1",
            "ip_proto": IP_PROTO_TCP,
            "tcp_dst": 443,
        }

        ctrl_app._send_to_ai_engine(
            dpid=1,
            features={col: 120.0 for col in FEATURE_COLUMNS},
            match=authoritative_local_match,
            is_frag=False,
        )

        assert dp.sent_msgs == []
        assert len(ctrl_app.warnings) == 1
        assert "narrow_match_mismatch_rejected" in ctrl_app.warnings[0]
    finally:
        _cleanup_controller_modules()


def test_phase1_stubs_do_not_leak():
    assert "os_ken" not in sys.modules
    assert "ryu" not in sys.modules
    assert "flask" not in sys.modules
