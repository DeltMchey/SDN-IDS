"""Phase 4 tests: OpenFlow 1.3 Meter state machine, WSGI single-worker guard, and Prometheus /metrics."""

from __future__ import annotations

import importlib
from pathlib import Path
import struct
import sys
import types
import urllib.error
import urllib.request

import pytest

from sdn_ids.common.config import load_config
from sdn_ids.common.constants import (
    ETH_TYPE_IPV4,
    FEATURE_COLUMNS,
    FLOW_PRIORITY_AI_MIN,
    FLOW_PRIORITY_METER,
    FLOW_PRIORITY_NORMAL,
    IP_PROTO_TCP,
)
from sdn_ids.common.metrics import PROMETHEUS_CONTENT_TYPE, MetricsRegistry
from sdn_ids.common.model_io import ModelBundle
from sdn_ids.controller.meter_manager import (
    CAP_SUPPORTED,
    CAP_UNSUPPORTED,
    OFPET_BAD_INSTRUCTION,
    OFPET_METER_MOD_FAILED,
    OFPMC_ADD,
    OFPMC_DELETE,
    OFPMC_MODIFY,
    OFPMF_BURST,
    OFPMF_KBPS,
    OFPMMFC_OUT_OF_METERS,
    OFPM_ALL,
    DispositionAndMeterManager,
)
from sdn_ids.inference.app import create_app
from sdn_ids.inference.wsgi import (
    detect_configured_worker_count,
    validate_single_worker_guard,
)


class _StubMatch:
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


class _StubActionOutput:
    def __init__(self, port, max_len=0):
        self.port = port
        self.max_len = max_len


class _StubInstructionActions:
    def __init__(self, inst_type, actions):
        self.type = inst_type
        self.actions = list(actions)


class _StubInstructionMeter:
    def __init__(self, meter_id):
        self.meter_id = meter_id


class _StubMeterBandDrop:
    def __init__(self, rate, burst_size=0):
        self.rate = rate
        self.burst_size = burst_size


class _StubMeterMod:
    def __init__(self, datapath, command=0, flags=0, meter_id=0, bands=None):
        self.datapath = datapath
        self.command = command
        self.flags = flags
        self.meter_id = meter_id
        self.bands = list(bands or [])
        self.xid = None


class _StubMeterFeaturesReq:
    def __init__(self, datapath, flags=0):
        self.datapath = datapath
        self.flags = flags


class _StubFlowMod:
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
        self.command = command
        self.idle_timeout = idle_timeout
        self.hard_timeout = hard_timeout
        self.priority = priority
        self.flags = flags
        self.match = match if match is not None else _StubMatch()
        self.instructions = list(instructions or [])


class _StubDatapath:
    def __init__(self, dpid: int = 1):
        self.id = dpid
        self.sent_msgs = []
        self._next_xid = 1000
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
            OFPR_NO_MATCH=0,
            OFPR_ACTION=1,
            OFPMPF_REPLY_MORE=1,
            OFPMC_ADD=OFPMC_ADD,
            OFPMC_MODIFY=OFPMC_MODIFY,
            OFPMC_DELETE=OFPMC_DELETE,
            OFPMF_KBPS=OFPMF_KBPS,
            OFPMF_BURST=OFPMF_BURST,
            OFPM_ALL=OFPM_ALL,
            OFPET_METER_MOD_FAILED=OFPET_METER_MOD_FAILED,
            OFPET_BAD_INSTRUCTION=OFPET_BAD_INSTRUCTION,
            OFPMMFC_OUT_OF_METERS=OFPMMFC_OUT_OF_METERS,
        )
        self.ofproto_parser = types.SimpleNamespace(
            OFPMatch=_StubMatch,
            OFPActionOutput=_StubActionOutput,
            OFPInstructionActions=_StubInstructionActions,
            OFPInstructionMeter=_StubInstructionMeter,
            OFPMeterBandDrop=_StubMeterBandDrop,
            OFPMeterMod=_StubMeterMod,
            OFPMeterFeaturesStatsRequest=_StubMeterFeaturesReq,
            OFPFlowMod=_StubFlowMod,
            OFPPacketOut=lambda **kw: types.SimpleNamespace(**kw),
            OFPSetConfig=lambda *a, **kw: types.SimpleNamespace(**kw),
        )

    def set_xid(self, msg):
        self._next_xid += 1
        msg.xid = self._next_xid
        return msg.xid

    def send_msg(self, msg):
        self.sent_msgs.append(msg)

    @property
    def meter_mods(self):
        return [m for m in self.sent_msgs if isinstance(m, _StubMeterMod)]

    @property
    def flow_mods(self):
        return [m for m in self.sent_msgs if isinstance(m, _StubFlowMod)]


@pytest.fixture
def phase4_ctrl_env(monkeypatch):
    def _make_mod(name: str):
        mod = types.ModuleType(name)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    root = _make_mod("os_ken")
    base = _make_mod("os_ken.base")
    controller = _make_mod("os_ken.controller")
    handler = _make_mod("os_ken.controller.handler")
    ofproto_mod = _make_mod("os_ken.ofproto")
    lib = _make_mod("os_ken.lib")
    packet_mod = _make_mod("os_ken.lib.packet")
    ethernet_mod = _make_mod("os_ken.lib.packet.ethernet")
    ether_types_mod = _make_mod("os_ken.lib.packet.ether_types")
    ipv4_mod = _make_mod("os_ken.lib.packet.ipv4")
    tcp_mod = _make_mod("os_ken.lib.packet.tcp")
    udp_mod = _make_mod("os_ken.lib.packet.udp")
    icmp_mod = _make_mod("os_ken.lib.packet.icmp")

    class OSKenApp:
        def __init__(self, *args, **kwargs):
            self.logger = types.SimpleNamespace(
                info=lambda *a, **k: None,
                warning=lambda *a, **k: None,
                error=lambda *a, **k: None,
            )

    class Event:
        pass

    base.app_manager = types.SimpleNamespace(OSKenApp=OSKenApp)
    controller.ofp_event = types.SimpleNamespace(
        EventOFPSwitchFeatures=Event,
        EventOFPPacketIn=Event,
        EventOFPStateChange=Event,
        EventOFPFlowStatsReply=Event,
        EventOFPErrorMsg=Event,
        EventOFPFlowRemoved=Event,
        EventOFPMeterFeaturesStatsReply=Event,
    )
    def _stub_set_ev_cls(ev_cls, dispatchers=None):
        def _decorator(fn):
            fn._ev_cls = ev_cls
            fn._dispatchers = dispatchers
            return fn

        return _decorator

    handler.MAIN_DISPATCHER = "main"
    handler.DEAD_DISPATCHER = "dead"
    handler.CONFIG_DISPATCHER = "config"
    handler.set_ev_cls = _stub_set_ev_cls
    ofproto_mod.ofproto_v1_3 = types.SimpleNamespace(OFP_VERSION=4)
    lib.hub = types.SimpleNamespace(spawn=lambda *a, **k: None, sleep=lambda *a, **k: None)
    packet_mod.packet = types.SimpleNamespace(Packet=object)
    packet_mod.ethernet = ethernet_mod
    packet_mod.ether_types = ether_types_mod
    packet_mod.ipv4 = ipv4_mod
    packet_mod.tcp = tcp_mod
    packet_mod.udp = udp_mod
    packet_mod.icmp = icmp_mod
    icmp_mod.echo = type("EchoPkt", (), {})

    root.base = base
    root.controller = controller
    root.ofproto = ofproto_mod
    root.lib = lib

    requests_mod = _make_mod("requests")
    requests_mod.exceptions = types.SimpleNamespace(RequestException=Exception)
    requests_mod.post = lambda *a, **k: types.SimpleNamespace(
        status_code=200, json=lambda: {"status": "success", "prediction": 0}
    )

    monkeypatch.setenv("SDN_IDS_OF_BACKEND", "os_ken")
    sys.modules.pop("ids_ryu_app", None)
    sys.modules.pop("sdn_ids.controller.app", None)
    sys.modules.pop("sdn_ids.controller._of_backend", None)
    app_mod = importlib.import_module("sdn_ids.controller.app")

    try:
        yield types.SimpleNamespace(app_mod=app_mod, requests=requests_mod)
    finally:
        sys.modules.pop("ids_ryu_app", None)
        sys.modules.pop("sdn_ids.controller.app", None)
        sys.modules.pop("sdn_ids.controller._of_backend", None)


def test_meter_lifecycle_debounce_rate_limit_escalation_and_recycling(
    phase4_ctrl_env, monkeypatch
):
    cfg = load_config(environ={"SDN_IDS_SECURITY__AUTH_MODE": "disabled"})
    app = phase4_ctrl_env.app_mod.Decoupled_IDS_App(config=cfg)
    dp = _StubDatapath(dpid=1)
    app.datapaths[1] = dp

    # 1) SwitchFeatures clears stale meters (OFPM_ALL) and sends OFPMeterFeaturesStatsRequest
    app.switch_features_handler(types.SimpleNamespace(msg=types.SimpleNamespace(datapath=dp)))
    assert len(dp.meter_mods) == 1
    assert dp.meter_mods[0].command == OFPMC_DELETE
    assert dp.meter_mods[0].meter_id == OFPM_ALL
    assert any(isinstance(m, _StubMeterFeaturesReq) for m in dp.sent_msgs)

    app._meter_features_stats_reply_handler(
        types.SimpleNamespace(
            msg=types.SimpleNamespace(
                datapath=dp, body=[types.SimpleNamespace(max_meter=256)]
            )
        )
    )
    assert app.meter_manager.switch_meter_capability[1] == CAP_SUPPORTED
    dp.sent_msgs.clear()

    attack_match = {
        "eth_type": ETH_TYPE_IPV4,
        "ipv4_src": "10.0.0.50",
        "ipv4_dst": "10.0.0.10",
        "ip_proto": IP_PROTO_TCP,
        "tcp_dst": 80,
    }
    monkeypatch.setattr(
        phase4_ctrl_env.requests,
        "post",
        lambda *a, **k: types.SimpleNamespace(
            status_code=200,
            json=lambda: {
                "status": "success",
                "schema_version": "2.0",
                "prediction": 1,
                "probability": 0.68,
                "decision_band": "suspect",
                "recommended_action": "rate_limit",
                "narrow_match": attack_match,
                "drift_alert": False,
            },
        ),
    )

    def _make_tcp_stat(prio: int, pkts: int, dur: int):
        return types.SimpleNamespace(
            priority=prio,
            match=_StubMatch(**attack_match),
            cookie=0,
            packet_count=pkts,
            byte_count=pkts * 200,
            duration_sec=dur,
            duration_nsec=0,
            instructions=[
                _StubInstructionActions(
                    dp.ofproto.OFPIT_APPLY_ACTIONS, [_StubActionOutput(port=2)]
                )
            ],
        )

    # Poll 1 (streak=1): debounce hold -> zero MeterMod, zero FlowMod
    app._flow_stats_reply_handler(
        types.SimpleNamespace(
            msg=types.SimpleNamespace(datapath=dp, body=[_make_tcp_stat(FLOW_PRIORITY_NORMAL, 30, 3)])
        )
    )
    assert app.ai_client.process_one() is True
    assert dp.sent_msgs == []
    assert app.meter_manager.active_meter_count(1) == 0

    # Poll 2 (streak=2): installs OFPMeterMod(ADD, id=1, 512kbps) + OFPFlowMod(prio=30000, hard_timeout=30)
    app._flow_stats_reply_handler(
        types.SimpleNamespace(
            msg=types.SimpleNamespace(datapath=dp, body=[_make_tcp_stat(FLOW_PRIORITY_NORMAL, 60, 6)])
        )
    )
    assert app.ai_client.process_one() is True
    assert app.meter_manager.active_meter_count(1) == 1
    assert len(dp.meter_mods) == 1
    m_add = dp.meter_mods[0]
    assert m_add.command == OFPMC_ADD
    assert m_add.meter_id == 1
    assert m_add.flags == (OFPMF_KBPS | OFPMF_BURST)
    assert m_add.bands[0].rate == 512
    assert m_add.bands[0].burst_size == 128

    assert len(dp.flow_mods) == 1
    fm_meter = dp.flow_mods[0]
    assert fm_meter.priority == FLOW_PRIORITY_METER == 30000
    assert fm_meter.hard_timeout == 30
    assert fm_meter.flags == dp.ofproto.OFPFF_SEND_FLOW_REM
    assert isinstance(fm_meter.instructions[0], _StubInstructionMeter)
    assert fm_meter.instructions[0].meter_id == 1
    assert fm_meter.instructions[1].actions[0].port == 2
    dp.sent_msgs.clear()

    # Shadowed priority=10 FlowRemoved must NOT prematurely recycle active priority=30000 meter lease!
    app._flow_removed_handler(
        types.SimpleNamespace(
            msg=types.SimpleNamespace(
                datapath=dp, priority=FLOW_PRIORITY_NORMAL, match=_StubMatch(**attack_match)
            )
        )
    )
    assert app.meter_manager.active_meter_count(1) == 1

    # Poll 3 (streak=3, both shadowed prio=10 and active prio=30000 present): deduplicated -> 1 MODIFY
    app._flow_stats_reply_handler(
        types.SimpleNamespace(
            msg=types.SimpleNamespace(
                datapath=dp,
                body=[
                    _make_tcp_stat(FLOW_PRIORITY_NORMAL, 60, 9),
                    _make_tcp_stat(FLOW_PRIORITY_METER, 40, 3),
                ],
            )
        )
    )
    assert app.ai_client.queue_size == 1
    assert app.ai_client.process_one() is True
    assert len(dp.meter_mods) == 1
    assert dp.meter_mods[0].command == OFPMC_MODIFY
    assert dp.meter_mods[0].meter_id == 1
    dp.sent_msgs.clear()

    # Poll 4 (streak=4 >= escalate_to_drop_polls): escalates to prio=40000 Drop (60s),
    # deletes prio=30000 metered flow, and recycles Meter ID 1 via OFPMeterMod(DELETE)!
    app._flow_stats_reply_handler(
        types.SimpleNamespace(
            msg=types.SimpleNamespace(
                datapath=dp, body=[_make_tcp_stat(FLOW_PRIORITY_METER, 85, 6)]
            )
        )
    )
    assert app.ai_client.process_one() is True
    assert app.meter_manager.active_meter_count(1) == 0
    assert len(dp.meter_mods) == 1
    assert dp.meter_mods[0].command == OFPMC_DELETE
    assert dp.meter_mods[0].meter_id == 1

    del_30000 = [
        m for m in dp.flow_mods if m.command == dp.ofproto.OFPFC_DELETE_STRICT and m.priority == 30000
    ]
    add_40000 = [
        m for m in dp.flow_mods if m.command == dp.ofproto.OFPFC_ADD and m.priority == 40000
    ]
    assert len(del_30000) == 1
    assert len(add_40000) == 1
    assert add_40000[0].hard_timeout == 60
    assert add_40000[0].instructions[0].actions == []


def test_meter_error_downgrade_out_of_meters_flow_removed_ttl_and_skip_mode(
    phase4_ctrl_env, monkeypatch
):
    cfg = load_config(environ={"SDN_IDS_SECURITY__AUTH_MODE": "disabled"})
    app = phase4_ctrl_env.app_mod.Decoupled_IDS_App(config=cfg)
    dp = _StubDatapath(dpid=1)
    app.datapaths[1] = dp

    match_a = {
        "eth_type": ETH_TYPE_IPV4,
        "ipv4_src": "10.0.0.61",
        "ipv4_dst": "10.0.0.10",
        "ip_proto": IP_PROTO_TCP,
        "tcp_dst": 443,
    }
    match_b = {
        "eth_type": ETH_TYPE_IPV4,
        "ipv4_src": "10.0.0.62",
        "ipv4_dst": "10.0.0.10",
        "ip_proto": IP_PROTO_TCP,
        "tcp_dst": 443,
    }

    def _suspect_result(nm):
        return {
            "status": "success",
            "schema_version": "2.0",
            "prediction": 1,
            "probability": 0.70,
            "decision_band": "suspect",
            "recommended_action": "rate_limit",
            "narrow_match": nm,
            "drift_alert": False,
        }

    # Drive match_a to streak=2 -> allocates meter_id=1
    app._handle_ai_detection_result(1, match_a, False, _suspect_result(match_a), out_port=2)
    app._handle_ai_detection_result(1, match_a, False, _suspect_result(match_a), out_port=2)
    assert app.meter_manager.active_meter_count(1) == 1
    meter_xid = dp.meter_mods[-1].xid
    dp.sent_msgs.clear()

    # 1) OFPMMFC_OUT_OF_METERS (code=10) via xid: recycles meter_id=1 & installs 30s fallback Drop
    #    for match_a ONLY, WITHOUT latching CAP_UNSUPPORTED on dpid=1!
    app._error_msg_handler(
        types.SimpleNamespace(
            msg=types.SimpleNamespace(
                datapath=dp,
                xid=meter_xid,
                type=OFPET_METER_MOD_FAILED,
                code=OFPMMFC_OUT_OF_METERS,
                data=b"",
            )
        )
    )
    assert app.meter_manager.active_meter_count(1) == 0
    assert app.meter_manager.switch_meter_capability.get(1) != CAP_UNSUPPORTED
    assert any(m.priority == FLOW_PRIORITY_AI_MIN and m.hard_timeout == 30 for m in dp.flow_mods)
    dp.sent_msgs.clear()

    # 2) Allocate meter_id=1 for match_b, then trigger unsupported OFPET_METER_MOD_FAILED (code=1)
    #    matched via raw big-endian msg.data[12:16] -> latches CAP_UNSUPPORTED!
    app._handle_ai_detection_result(1, match_b, False, _suspect_result(match_b), out_port=3)
    app._handle_ai_detection_result(1, match_b, False, _suspect_result(match_b), out_port=3)
    assert app.meter_manager.active_meter_count(1) == 1
    dp.sent_msgs.clear()

    raw_ofp_meter_mod = b"\x04\x1d\x00\x10\x00\x00\x00\x00\x00\x00\x00\x01" + struct.pack("!I", 1)
    app._error_msg_handler(
        types.SimpleNamespace(
            msg=types.SimpleNamespace(
                datapath=dp,
                xid=999999,
                type=OFPET_METER_MOD_FAILED,
                code=1,
                data=raw_ofp_meter_mod,
            )
        )
    )
    assert app.meter_manager.switch_meter_capability[1] == CAP_UNSUPPORTED
    assert app.meter_manager.active_meter_count(1) == 0
    assert any(m.priority == FLOW_PRIORITY_AI_MIN and m.hard_timeout == 30 for m in dp.flow_mods)

    # 3) Unit test FlowRemoved(priority=30000), TTL expiry, and skip_meter mode directly
    clock = [100.0]
    skip_mgr = DispositionAndMeterManager(
        meter_fallback_action="skip_meter", clock_fn=lambda: clock[0]
    )
    skip_mgr.switch_meter_capability[2] = CAP_UNSUPPORTED
    p1 = skip_mgr.evaluate_and_plan(2, match_a, "suspect", "rate_limit", out_port=1)
    p2 = skip_mgr.evaluate_and_plan(2, match_a, "suspect", "rate_limit", out_port=1)
    p3 = skip_mgr.evaluate_and_plan(2, match_a, "suspect", "rate_limit", out_port=1)
    p4 = skip_mgr.evaluate_and_plan(2, match_a, "suspect", "rate_limit", out_port=1)
    assert (p1.action, p2.action, p3.action, p4.action) == (
        "suspect_hold",
        "fallback_skip",
        "fallback_skip",
        "meter_escalated_drop",
    )

    ttl_mgr = DispositionAndMeterManager(
        meter_hard_timeout_sec=30, clock_fn=lambda: clock[0]
    )
    ttl_mgr.evaluate_and_plan(3, match_a, "suspect", "rate_limit", out_port=1)
    plan_m = ttl_mgr.evaluate_and_plan(3, match_a, "suspect", "rate_limit", out_port=1)
    assert plan_m.action == "meter" and plan_m.meter_id == 1
    assert ttl_mgr.on_flow_removed(3, FLOW_PRIORITY_METER, match_a) == 1
    assert ttl_mgr.active_meter_count(3) == 0

    # Re-allocate and expire via TTL sweeper
    ttl_mgr.evaluate_and_plan(3, match_a, "suspect", "rate_limit", out_port=1)
    assert ttl_mgr.active_meter_count(3) == 1
    clock[0] = 135.0
    assert ttl_mgr.expire_leases() == [(3, 1)]
    assert ttl_mgr.active_meter_count(3) == 0


def test_wsgi_single_worker_guard_fails_fast_under_hmac(monkeypatch):
    hmac_cfg = load_config(
        environ={
            "SDN_IDS_SECURITY__AUTH_MODE": "hmac",
            "SDN_IDS_SECURITY__HMAC_SECRET": "a" * 64,
        }
    )

    assert detect_configured_worker_count({}) == 1
    assert validate_single_worker_guard(hmac_cfg, environ={"WEB_CONCURRENCY": "1"}) == 1

    for bad_env in (
        {"WEB_CONCURRENCY": "4"},
        {"GUNICORN_CMD_ARGS": "--workers=2 --threads=4"},
        {"GUNICORN_CMD_ARGS": "-w 3"},
        {"GUNICORN_CMD_ARGS": "-w4"},
    ):
        with pytest.raises(RuntimeError, match="workers="):
            validate_single_worker_guard(hmac_cfg, environ=bad_env)

    # Explicit override allow_unsafe_multi_worker=True permits startup
    override_cfg = load_config(
        environ={
            "SDN_IDS_SECURITY__AUTH_MODE": "hmac",
            "SDN_IDS_SECURITY__HMAC_SECRET": "a" * 64,
            "SDN_IDS_ALLOW_UNSAFE_MULTI_WORKER": "true",
        }
    )
    assert validate_single_worker_guard(override_cfg, environ={"WEB_CONCURRENCY": "4"}) == 4

    # create_app enforces guard automatically
    flask_mod = types.ModuleType("flask")
    monkeypatch.setitem(sys.modules, "flask", flask_mod)
    flask_mod.Flask = type("FakeFlask", (), {"__init__": lambda self, n: setattr(self, "config", {}), "route": lambda self, *a, **k: (lambda fn: fn)})
    flask_mod.request = types.SimpleNamespace()
    flask_mod.jsonify = lambda p: p

    with pytest.raises(RuntimeError, match="workers=2"):
        create_app(config=hmac_cfg, environ={"WEB_CONCURRENCY": "2"})


def test_prometheus_registry_inference_metrics_and_readonly_controller_server(
    phase4_ctrl_env, monkeypatch
):
    # 1) MetricsRegistry Prometheus 0.0.4 formatting, label escaping, and cumulative histogram
    reg = MetricsRegistry()
    c = reg.counter("sdn_test_events_total", "Test counter", label_names=("note",))
    g = reg.gauge("sdn_test_gauge", "Test gauge")
    h = reg.histogram("sdn_test_latency_seconds", "Test histogram", buckets=(0.01, 0.1))

    c.inc(2.0, note='quote"slash\\newline\nend')
    g.set(42.5)
    h.observe(0.005)
    h.observe(0.05)
    h.observe(0.5)

    prom_txt = reg.render_prometheus()
    assert '# TYPE sdn_test_events_total counter' in prom_txt
    assert r'sdn_test_events_total{note="quote\"slash\\newline\nend"} 2' in prom_txt
    assert 'sdn_test_gauge 42.5' in prom_txt
    assert 'sdn_test_latency_seconds_bucket{le="0.01"} 1' in prom_txt
    assert 'sdn_test_latency_seconds_bucket{le="0.1"} 2' in prom_txt
    assert 'sdn_test_latency_seconds_bucket{le="+Inf"} 3' in prom_txt
    assert 'sdn_test_latency_seconds_count 3' in prom_txt

    # 2) Inference GET /metrics route exposes all 10 required metrics without requiring HMAC header
    flask_mod = types.ModuleType("flask")
    monkeypatch.setitem(sys.modules, "flask", flask_mod)

    class FakeFlask:
        def __init__(self, import_name):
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
    flask_mod.jsonify = lambda p: p

    secret = "metrics-test-hmac-secret-0123456789"
    inf_cfg = load_config(
        environ={
            "SDN_IDS_SECURITY__AUTH_MODE": "hmac",
            "SDN_IDS_SECURITY__HMAC_SECRET": secret,
        }
    )
    bundle = ModelBundle(
        booster=types.SimpleNamespace(predict=lambda rows: [0.91]),
        manifest={"model_format": "lightgbm_text"},
        feature_columns=FEATURE_COLUMNS,
        decision_threshold=0.50,
        model_sha256="f" * 64,
        manifest_path=Path("artifacts/model/model_manifest.json"),
    )
    inf_app = create_app(config=inf_cfg, model_bundle=bundle)

    # Trigger one 401 auth failure on /detect, then scrape unauthenticated GET /metrics
    _, st_401 = inf_app.routes["/detect"]()
    assert st_401 == 401

    m_body, m_status, m_headers = inf_app.routes["/metrics"]()
    assert m_status == 200
    assert m_headers["Content-Type"] == PROMETHEUS_CONTENT_TYPE
    for expected_metric in (
        "sdn_ids_inference_requests_total",
        'sdn_ids_inference_auth_failures_total{reason="missing_auth_headers"} 1',
        "sdn_ids_inference_decisions_total",
        "sdn_ids_inference_latency_seconds_bucket",
        "sdn_ids_drift_max_psi",
        "sdn_ids_drift_positive_rate",
        "sdn_ids_drift_state",
        "sdn_ids_drift_alerts_total",
        f'sdn_ids_model_loaded_info{{model_sha256="{"f" * 64}",schema_version="2.0"}} 1',
    ):
        assert expected_metric in m_body

    # 3) Controller read-only ControllerMetricsServer over real loopback HTTP (ephemeral port=0)
    ctrl_cfg = load_config(environ={"SDN_IDS_SECURITY__AUTH_MODE": "disabled"})
    ctrl_app = phase4_ctrl_env.app_mod.Decoupled_IDS_App(config=ctrl_cfg)
    dp = _StubDatapath(dpid=7)
    ctrl_app.datapaths[7] = dp
    ctrl_app.watermark_manager.update(7, 512)
    ctrl_app.silent_flows_skipped_count = 3

    bound_port = ctrl_app.start_metrics_server(host="127.0.0.1", port=0)
    assert isinstance(bound_port, int) and bound_port > 0
    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{bound_port}/metrics", timeout=3
        ) as resp:
            assert resp.status == 200
            assert resp.headers.get("Content-Type") == PROMETHEUS_CONTENT_TYPE
            ctrl_metrics_txt = resp.read().decode("utf-8")

        for ctrl_metric in (
            "sdn_ids_controller_ai_queue_depth",
            "sdn_ids_controller_ai_queue_dropped_total",
            "sdn_ids_controller_ai_circuit_breaker_state",
            "sdn_ids_controller_ai_requests_total",
            "sdn_ids_controller_silent_flows_skipped_total 3",
            'sdn_ids_controller_active_meters{dpid="7"} 0',
            'sdn_ids_controller_switch_active_flows{dpid="7"} 512',
            'sdn_ids_controller_switch_flow_utilization_ratio{dpid="7"}',
            'sdn_ids_controller_switch_watermark_state{dpid="7"} 0',
            'sdn_ids_controller_switch_effective_idle_timeout_seconds{dpid="7"} 10',
            "sdn_ids_controller_icmp_reorder_settled_total",
        ):
            assert ctrl_metric in ctrl_metrics_txt

        # POST /metrics must be rejected with HTTP 405 Method Not Allowed (strictly read-only!)
        post_req = urllib.request.Request(
            f"http://127.0.0.1:{bound_port}/metrics", data=b"{}", method="POST"
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(post_req, timeout=3)
        assert exc_info.value.code == 405
        exc_info.value.close()

        # Unknown GET path -> HTTP 404
        with pytest.raises(urllib.error.HTTPError) as exc_404:
            urllib.request.urlopen(
                f"http://127.0.0.1:{bound_port}/stats/flowentry/add", timeout=3
            )
        assert exc_404.value.code == 404
        exc_404.value.close()
    finally:
        ctrl_app.stop_metrics_server()


def test_meter_features_reply_handled_in_config_dispatcher_and_minor_guards(phase4_ctrl_env):
    """CONFIG_DISPATCHER handshake MeterFeaturesReply updates capability; FlowRemoved(30000) preserves base history."""
    app_mod = phase4_ctrl_env.app_mod
    cfg = load_config(
        environ={
            "SDN_IDS_SECURITY__AUTH_MODE": "disabled",
            "SDN_IDS_CONTROLLER__MAX_SWITCH_FLOWS": "64",
        }
    )
    ctrl_app = app_mod.Decoupled_IDS_App(config=cfg)

    # 1) Verify _meter_features_stats_reply_handler listens on BOTH CONFIG_DISPATCHER and MAIN_DISPATCHER
    registered_dispatchers = getattr(
        app_mod.Decoupled_IDS_App._meter_features_stats_reply_handler,
        "_dispatchers",
        None,
    )
    assert registered_dispatchers == [
        app_mod.CONFIG_DISPATCHER,
        app_mod.MAIN_DISPATCHER,
    ]

    # Simulate SwitchFeatures + early OFPMeterFeaturesStatsReply BEFORE datapath enters MAIN_DISPATCHER
    dp_early = _StubDatapath(dpid=11)
    assert dp_early.id not in ctrl_app.datapaths  # Still in CONFIG_DISPATCHER!
    ctrl_app.switch_features_handler(
        types.SimpleNamespace(msg=types.SimpleNamespace(datapath=dp_early))
    )
    ctrl_app._meter_features_stats_reply_handler(
        types.SimpleNamespace(
            msg=types.SimpleNamespace(
                datapath=dp_early,
                body=[types.SimpleNamespace(max_meter=256)],
            )
        )
    )
    assert ctrl_app.meter_manager.switch_meter_capability[11] == CAP_SUPPORTED

    # Zero max_meter during CONFIG_DISPATCHER marks switch CAP_UNSUPPORTED
    dp_nometer = _StubDatapath(dpid=12)
    ctrl_app.switch_features_handler(
        types.SimpleNamespace(msg=types.SimpleNamespace(datapath=dp_nometer))
    )
    ctrl_app._meter_features_stats_reply_handler(
        types.SimpleNamespace(
            msg=types.SimpleNamespace(
                datapath=dp_nometer,
                body=[types.SimpleNamespace(max_meter=0)],
            )
        )
    )
    assert ctrl_app.meter_manager.switch_meter_capability[12] == CAP_UNSUPPORTED

    # 2) FlowRemoved(priority=30000) cleans meter history key without wiping base priority=10 flow_history
    ctrl_app.datapaths[11] = dp_early
    base_match = {
        "eth_type": ETH_TYPE_IPV4,
        "ipv4_src": "10.0.0.50",
        "ipv4_dst": "10.0.0.60",
        "ip_proto": IP_PROTO_TCP,
        "tcp_dst": 8080,
    }
    base_flow_id, _, _, _ = ctrl_app.flow_extractor.extract_biflow(
        dpid=11,
        match=base_match,
        fwd_byte_count=5000,
        fwd_packet_count=50,
        fwd_duration_sec=2,
        fwd_duration_nsec=0,
    )
    meter_hist_key = (11, FLOW_PRIORITY_METER, base_flow_id[1])
    ctrl_app.flow_extractor.extract_biflow(
        dpid=11,
        match=base_match,
        fwd_byte_count=8000,
        fwd_packet_count=80,
        fwd_duration_sec=4,
        fwd_duration_nsec=0,
        history_key=meter_hist_key,
    )
    assert base_flow_id in ctrl_app.flow_history
    assert meter_hist_key in ctrl_app.flow_history

    ctrl_app._flow_removed_handler(
        types.SimpleNamespace(
            msg=types.SimpleNamespace(
                datapath=dp_early,
                priority=FLOW_PRIORITY_METER,
                match=_StubMatch(**base_match),
            )
        )
    )
    assert meter_hist_key not in ctrl_app.flow_history
    assert base_flow_id in ctrl_app.flow_history

    # 3) Multipart FlowStatsReply overflow beyond max(max_switch_flows*2, 16384) drops xid safely
    huge_part_1 = [object() for _ in range(10000)]
    huge_part_2 = [object() for _ in range(7000)]
    tail_part_3 = [object() for _ in range(10)]
    assert (
        ctrl_app._reassemble_multipart_flow_stats(
            11,
            types.SimpleNamespace(xid=555, flags=1, body=huge_part_1),
            dp_early.ofproto,
        )
        is None
    )
    assert (
        ctrl_app._reassemble_multipart_flow_stats(
            11,
            types.SimpleNamespace(xid=555, flags=1, body=huge_part_2),
            dp_early.ofproto,
        )
        is None
    )
    assert 11 not in ctrl_app._multipart_flow_stats
    # Trailing final fragment of dropped xid=555 must also be ignored
    assert (
        ctrl_app._reassemble_multipart_flow_stats(
            11,
            types.SimpleNamespace(xid=555, flags=0, body=tail_part_3),
            dp_early.ofproto,
        )
        is None
    )


def test_phase4_stubs_do_not_leak():
    assert "os_ken" not in sys.modules
    assert "ryu" not in sys.modules
    assert "flask" not in sys.modules
