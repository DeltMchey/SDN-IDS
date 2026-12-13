"""Unit & lifecycle tests for Phase A controller modularization.

Covers:
- DEAD_DISPATCHER full per-datapath state cleanup
- Bounded LRU+TTL Tier 1 scan/sweep trackers & Tier 2 slow-stealth heuristic
- Bounded FlowFeatureExtractor LRU eviction, differential rates, and cleanup
- CLI ryu-manager command assembly
"""

from __future__ import annotations

import importlib
import sys
import types

import pytest

from sdn_ids.common.config import load_config
from sdn_ids.controller.cli import build_controller_command, build_ryu_manager_command
from sdn_ids.controller.flow_stats import FlowFeatureExtractor
from sdn_ids.controller.heuristics import HeuristicDefense
from sdn_ids.controller.icmp_sessions import EchoPacket, ICMPSessionTable


def test_heuristics_bounded_lru_and_ttl_and_tier2():
    defense = HeuristicDefense(
        scan_window_sec=10.0,
        sweep_dst_ip_threshold=1,
        scan_port_threshold=3,
        max_tracker_entries=3,
        tier2_slow_duration_sec=30.0,
        tier2_slow_avg_pkt_len=60.0,
        tier2_slow_max_pkts_per_sec=10.0,
    )

    # Insert 5 distinct sources -> strictly bounded at 3 (LRU evicted)
    for i in range(5):
        triggered = defense.record_scan_packet(
            f"10.0.0.{i + 1}", "10.0.1.1", 80, now=100.0 + i
        )
        assert triggered is False
    assert len(defense.scan_tracker) == 3
    assert len(defense.sweep_tracker) == 3
    assert "10.0.0.1" not in defense.scan_tracker
    assert "10.0.0.2" not in defense.scan_tracker
    assert "10.0.0.5" in defense.scan_tracker

    # TTL window reset prevents false positive across > scan_window_sec gap
    assert defense.record_scan_packet("10.0.0.5", "10.0.1.2", 81, now=120.0) is False

    # Horizontal sweep (> 1 distinct dst IP within window) triggers drop & clears source
    assert defense.record_scan_packet("10.0.0.9", "10.0.1.1", 80, now=200.0) is False
    assert defense.record_scan_packet("10.0.0.9", "10.0.1.2", 80, now=201.0) is True
    assert "10.0.0.9" not in defense.sweep_tracker
    assert "10.0.0.9" not in defense.scan_tracker

    # Vertical port scan (> 3 distinct ports within window) triggers drop
    for port in (21, 22, 23):
        assert defense.record_scan_packet("10.0.0.10", "10.0.1.1", port, now=300.0) is False
    assert defense.record_scan_packet("10.0.0.10", "10.0.1.1", 24, now=301.0) is True

    # Tier 2 slow-stealth boundaries
    assert defense.is_slow_stealth_flow(duration_sec=31.0, avg_pkt_len=50.0, flow_pkts_s=5.0) is True
    assert defense.is_slow_stealth_flow(duration_sec=30.0, avg_pkt_len=50.0, flow_pkts_s=5.0) is False
    assert defense.is_slow_stealth_flow(duration_sec=40.0, avg_pkt_len=60.0, flow_pkts_s=5.0) is False
    assert defense.is_slow_stealth_flow(duration_sec=40.0, avg_pkt_len=50.0, flow_pkts_s=0.0) is False
    assert defense.is_slow_stealth_flow(duration_sec=40.0, avg_pkt_len=50.0, flow_pkts_s=10.0) is False


def test_flow_feature_extractor_bounded_lru_and_differential_and_cleanup():
    extractor = FlowFeatureExtractor(max_entries=3)

    # First observation computes average rate
    fid1, feat1 = extractor.extract(
        dpid=1,
        match={"ipv4_src": "10.0.0.1", "ipv4_dst": "10.0.0.2"},
        byte_count=1000,
        packet_count=20,
        duration_sec=10,
        duration_nsec=0,
    )
    assert feat1["Flow Duration"] == pytest.approx(10_000_000.0)
    assert feat1["Flow Byts/s"] == pytest.approx(100.0)
    assert feat1["Flow Pkts/s"] == pytest.approx(2.0)
    assert feat1["Pkt Len Mean"] == pytest.approx(50.0)

    # Second observation computes differential rate
    _, feat2 = extractor.extract(
        dpid=1,
        match={"ipv4_src": "10.0.0.1", "ipv4_dst": "10.0.0.2"},
        byte_count=2000,
        packet_count=40,
        duration_sec=12,
        duration_nsec=0,
    )
    assert feat2["Flow Byts/s"] == pytest.approx(500.0)
    assert feat2["Flow Pkts/s"] == pytest.approx(10.0)

    # Counter reset (packet_count < prev_pkts) falls back to cumulative average
    _, feat3 = extractor.extract(
        dpid=1,
        match={"ipv4_src": "10.0.0.1", "ipv4_dst": "10.0.0.2"},
        byte_count=500,
        packet_count=10,
        duration_sec=5,
        duration_nsec=0,
    )
    assert feat3["Flow Byts/s"] == pytest.approx(100.0)
    assert feat3["Flow Pkts/s"] == pytest.approx(2.0)

    # LRU bound eviction at max_entries=3
    extractor.extract(1, {"ipv4_src": "10.0.0.2"}, 100, 10, 1, 0)
    extractor.extract(2, {"ipv4_src": "10.0.0.3"}, 100, 10, 1, 0)
    extractor.extract(2, {"ipv4_src": "10.0.0.4"}, 100, 10, 1, 0)
    assert len(extractor.flow_history) == 3
    assert fid1 not in extractor.flow_history

    # clear_datapath removes only dpid=2 entries
    removed = extractor.clear_datapath(2)
    assert removed == 2
    assert len(extractor.flow_history) == 1


def test_icmp_session_table_clear_datapath_isolates_dpids():
    table = ICMPSessionTable(reorder_window_sec=0.05)

    # Populate dpid=1 and dpid=2 across all 6 internal caches
    for dpid in (1, 2):
        table.observe_request(EchoPacket(dpid, "10.0.0.1", "10.0.0.2", 1, 1, b"abc"), now=10.0)
        table.classify_reply(EchoPacket(dpid, "10.0.0.2", "10.0.0.1", 1, 1, b"abc"), now=10.01)
        # Pending reply
        table.classify_reply(EchoPacket(dpid, "10.0.0.9", "10.0.0.1", 9, 9, b"forged"), now=10.02)
        # Another expired pending reply -> populates _confirmed_violations
        table.classify_reply(EchoPacket(dpid, "10.0.0.8", "10.0.0.1", 8, 8, b"exp"), now=10.02)
    table.settle_expired_pending_replies(now=10.10)
    # Add a fresh pending reply for both dpids
    for dpid in (1, 2):
        table.classify_reply(EchoPacket(dpid, "10.0.0.7", "10.0.0.1", 7, 7, b"pend"), now=10.11)

    removed = table.clear_datapath(1)
    assert removed > 0

    assert all(k[0] == 2 for k in table._sessions)
    assert all(k[0] == 2 for k in table._pending_replies)
    assert all(k.dpid == 2 for k in table._verified_flows)
    assert all(k[0] == 2 for k in table._untyped_revoked)
    assert all(k.dpid == 2 for k in table._flow_metadata)
    assert all(k[0] == 2 for k in table._confirmed_violations)
    assert table.session_count == 1
    assert table.pending_reply_count == 1


def test_dead_dispatcher_cleans_all_state_for_disconnected_dpid(monkeypatch):
    def _make_module(name):
        mod = types.ModuleType(name)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    ryu = _make_module("ryu")
    base = _make_module("ryu.base")
    controller = _make_module("ryu.controller")
    handler = _make_module("ryu.controller.handler")
    ofproto_mod = _make_module("ryu.ofproto")
    lib = _make_module("ryu.lib")
    packet_mod = _make_module("ryu.lib.packet")
    ethernet_mod = _make_module("ryu.lib.packet.ethernet")
    ether_types_mod = _make_module("ryu.lib.packet.ether_types")
    ipv4_mod = _make_module("ryu.lib.packet.ipv4")
    tcp_mod = _make_module("ryu.lib.packet.tcp")
    udp_mod = _make_module("ryu.lib.packet.udp")
    icmp_mod = _make_module("ryu.lib.packet.icmp")
    requests_mod = _make_module("requests")

    class RyuApp:
        def __init__(self, *args, **kwargs):
            self.logger = types.SimpleNamespace(
                info=lambda *a, **k: None,
                warning=lambda *a, **k: None,
                error=lambda *a, **k: None,
            )

    class Event:
        pass

    base.app_manager = types.SimpleNamespace(RyuApp=RyuApp)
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
    ryu.base = base
    ryu.controller = controller
    ryu.ofproto = ofproto_mod
    ryu.lib = lib
    requests_mod.exceptions = types.SimpleNamespace(RequestException=Exception)
    requests_mod.post = lambda *a, **k: None

    monkeypatch.delitem(sys.modules, "sdn_ids.controller._of_backend", raising=False)
    monkeypatch.delitem(sys.modules, "sdn_ids.controller.app", raising=False)
    app_mod = importlib.import_module("sdn_ids.controller.app")

    try:
        cfg = load_config(
            environ={
                "SDN_IDS_SECURITY__AUTH_MODE": "disabled",
                "SDN_IDS_CONTROLLER__AI_QUEUE_MAX": "2",
            }
        )
        app = app_mod.Decoupled_IDS_App(config=cfg)
        dp1 = types.SimpleNamespace(id=1)
        dp2 = types.SimpleNamespace(id=2)

        # Verify bounded ai_client backpressure queue is wired in controller
        assert app._enqueue_ai_detection(1, {}, {"ipv4_src": "10.0.0.1"}) is True
        assert app._enqueue_ai_detection(1, {}, {"ipv4_src": "10.0.0.2"}) is True
        assert app._enqueue_ai_detection(1, {}, {"ipv4_src": "10.0.0.3"}) is False
        assert app.ai_client.dropped_count == 1
        assert app.ai_client.queue_size == 2

        app._state_change_handler(types.SimpleNamespace(datapath=dp1, state="main"))
        app._state_change_handler(types.SimpleNamespace(datapath=dp2, state="main"))
        assert set(app.datapaths.keys()) == {1, 2}

        # Populate state for both dpid=1 and dpid=2
        for dpid in (1, 2):
            app.mac_to_port[dpid] = {"00:00:00:00:00:01": 1}
            app.flow_extractor.extract(dpid, {"ipv4_src": "10.0.0.1"}, 100, 10, 1, 0)
            app.blocked_frag_icmp[(dpid, "10.0.0.1", "10.0.0.2", 8, 0)] = 999.0
            app.allowed_frag_ids[(dpid, "10.0.0.1", "10.0.0.2", 42)] = 999.0
            app._active_frag_flows[(dpid, "10.0.0.1", "10.0.0.2")] = ({}, 8, 0, 1)
            app._active_reply_tap_flows[(dpid, "10.0.0.2", "10.0.0.1")] = ({}, (dpid, ()), 2, 10, 1)
            app._tap_violation_counts[(dpid, (("ipv4_src", "10.0.0.1"),))] = 3
            app._tap_stripped_flows[(dpid, (("ipv4_src", "10.0.0.1"),))] = True
            app.icmp_sessions.observe_request(
                EchoPacket(dpid, "10.0.0.1", "10.0.0.2", 1, 1, b"p"), now=10.0
            )

        # Disconnect dpid=1 -> full cleanup of dpid=1, zero impact on dpid=2
        app._state_change_handler(types.SimpleNamespace(datapath=dp1, state="dead"))

        assert 1 not in app.datapaths
        assert 2 in app.datapaths
        assert 1 not in app.mac_to_port
        assert 2 in app.mac_to_port
        assert all(k[0] == 2 for k in app.flow_history)
        assert all(k[0] == 2 for k in app.blocked_frag_icmp)
        assert all(k[0] == 2 for k in app.allowed_frag_ids)
        assert all(k[0] == 2 for k in app._active_frag_flows)
        assert all(k[0] == 2 for k in app._active_reply_tap_flows)
        assert all(k[0] == 2 for k in app._tap_violation_counts)
        assert all(k[0] == 2 for k in app._tap_stripped_flows)
        assert app.icmp_sessions.session_count == 1
        assert all(k[0] == 2 for k in app.icmp_sessions._sessions)
    finally:
        sys.modules.pop("sdn_ids.controller.app", None)
        sys.modules.pop("sdn_ids.controller._of_backend", None)


def test_dead_dispatcher_with_none_dpid_is_noop_and_preserves_state(monkeypatch):
    def _make_module(name):
        mod = types.ModuleType(name)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    ryu = _make_module("ryu")
    base = _make_module("ryu.base")
    controller = _make_module("ryu.controller")
    handler = _make_module("ryu.controller.handler")
    ofproto_mod = _make_module("ryu.ofproto")
    lib = _make_module("ryu.lib")
    packet_mod = _make_module("ryu.lib.packet")
    ethernet_mod = _make_module("ryu.lib.packet.ethernet")
    ether_types_mod = _make_module("ryu.lib.packet.ether_types")
    ipv4_mod = _make_module("ryu.lib.packet.ipv4")
    tcp_mod = _make_module("ryu.lib.packet.tcp")
    udp_mod = _make_module("ryu.lib.packet.udp")
    icmp_mod = _make_module("ryu.lib.packet.icmp")
    requests_mod = _make_module("requests")

    class RyuApp:
        def __init__(self, *args, **kwargs):
            self.logger = types.SimpleNamespace(
                info=lambda *a, **k: None,
                warning=lambda *a, **k: None,
                error=lambda *a, **k: None,
            )

    class Event:
        pass

    base.app_manager = types.SimpleNamespace(RyuApp=RyuApp)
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
    ryu.base = base
    ryu.controller = controller
    ryu.ofproto = ofproto_mod
    ryu.lib = lib
    requests_mod.exceptions = types.SimpleNamespace(RequestException=Exception)
    requests_mod.post = lambda *a, **k: None

    monkeypatch.delitem(sys.modules, "sdn_ids.controller._of_backend", raising=False)
    monkeypatch.delitem(sys.modules, "sdn_ids.controller.app", raising=False)
    app_mod = importlib.import_module("sdn_ids.controller.app")

    try:
        cfg = load_config(environ={"SDN_IDS_SECURITY__AUTH_MODE": "disabled"})
        app = app_mod.Decoupled_IDS_App(config=cfg)
        dp1 = types.SimpleNamespace(id=1)

        app._state_change_handler(types.SimpleNamespace(datapath=dp1, state="main"))
        app.mac_to_port[1] = {"00:00:00:00:00:01": 1}
        app.flow_extractor.extract(1, {"ipv4_src": "10.0.0.1"}, 100, 10, 1, 0)
        app.meter_manager.on_meter_features_reply(1, types.SimpleNamespace(max_meter=16))

        # Pre-handshake disconnect with datapath.id = None must not raise TypeError or mutate state
        dp_none = types.SimpleNamespace(id=None)
        app._state_change_handler(types.SimpleNamespace(datapath=dp_none, state="dead"))

        assert set(app.datapaths.keys()) == {1}
        assert app.mac_to_port[1] == {"00:00:00:00:00:01": 1}
        assert len(app.flow_history) == 1
        assert app.meter_manager.switch_meter_capability[1] == "supported"
    finally:
        sys.modules.pop("sdn_ids.controller.app", None)
        sys.modules.pop("sdn_ids.controller._of_backend", None)


def test_cli_builds_controller_command_without_ofctl_rest_or_wsapi(monkeypatch):
    cfg = load_config(environ={})

    monkeypatch.setenv("SDN_IDS_OF_BACKEND", "os_ken")
    cmd_osken = build_controller_command(
        config=cfg,
        ofp_port=6654,
        extra_args=["--verbose"],
        manager_bin="os-ken-manager",
    )
    assert cmd_osken == [
        "os-ken-manager",
        "--ofp-tcp-listen-port",
        "6654",
        "--verbose",
        "sdn_ids.controller.app",
    ]
    assert "ryu.app.ofctl_rest" not in cmd_osken
    assert "--wsapi-host" not in cmd_osken
    assert "--wsapi-port" not in cmd_osken

    monkeypatch.setenv("SDN_IDS_OF_BACKEND", "ryu")
    cmd_ryu = build_ryu_manager_command(
        config=cfg,
        ofp_port=6654,
        extra_args=["--verbose"],
        ryu_manager_bin="ryu-manager",
    )
    assert cmd_ryu == [
        "ryu-manager",
        "--ofp-tcp-listen-port",
        "6654",
        "--verbose",
        "sdn_ids.controller.app",
    ]
