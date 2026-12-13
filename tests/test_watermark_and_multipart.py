"""Tests for Phase 2 southbound OVS hardening, hysteresis watermark, and multipart FlowStats."""

from __future__ import annotations

import importlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import types

import pytest

from sdn_ids.common.config import load_config
from sdn_ids.common.constants import (
    ETH_TYPE_ARP,
    ETH_TYPE_IPV4,
    ETH_TYPE_IPV6,
    FLOW_PRIORITY_NORMAL,
    FLOW_PRIORITY_TABLE_MISS,
    IP_PROTO_ICMP,
    IP_PROTO_TCP,
    OFPMPF_REPLY_MORE,
)
from sdn_ids.common.logging import configure_logging
from sdn_ids.controller.cli import build_controller_command
from sdn_ids.controller.watermark import (
    WATERMARK_CRITICAL,
    WATERMARK_HIGH,
    WATERMARK_NORMAL,
    SwitchWatermarkManager,
)


def test_switch_watermark_manager_three_bands_hysteresis_and_logging():
    log_buf = io.StringIO()
    logger = configure_logging(
        level="INFO", fmt="json", logger_name="sdn_ids.test.watermark", stream=log_buf
    )
    clock = [100.0]
    mgr = SwitchWatermarkManager(
        max_switch_flows=100,
        high_ratio=0.70,
        critical_ratio=0.90,
        hysteresis=0.05,
        base_ipv4_idle=10,
        high_ipv4_idle=5,
        min_ipv4_idle=2,
        base_l2_idle=30,
        high_l2_idle=15,
        min_l2_idle=5,
        warn_interval_sec=10.0,
        clock_fn=lambda: clock[0],
        logger=logger,
    )

    # 69% -> NORMAL (10s / 30s)
    s1 = mgr.update(dpid=1, active_flows=69)
    assert (s1.state, s1.ipv4_idle_timeout, s1.l2_idle_timeout, s1.transitioned) == (
        WATERMARK_NORMAL,
        10,
        30,
        False,
    )

    # 70% -> escalates to HIGH (5s / 15s)
    s2 = mgr.update(dpid=1, active_flows=70)
    assert (s2.state, s2.ipv4_idle_timeout, s2.l2_idle_timeout, s2.transitioned) == (
        WATERMARK_HIGH,
        5,
        15,
        True,
    )

    # 66% (>= 65% hysteresis floor) -> stays HIGH, rate-limited (no duplicate warn at +1s)
    clock[0] = 101.0
    s3 = mgr.update(dpid=1, active_flows=66)
    assert (s3.state, s3.ipv4_idle_timeout, s3.l2_idle_timeout, s3.transitioned) == (
        WATERMARK_HIGH,
        5,
        15,
        False,
    )

    # 64% (< 65%) -> recovers to NORMAL (10s / 30s)
    clock[0] = 102.0
    s4 = mgr.update(dpid=1, active_flows=64)
    assert (s4.state, s4.ipv4_idle_timeout, s4.l2_idle_timeout, s4.transitioned) == (
        WATERMARK_NORMAL,
        10,
        30,
        True,
    )

    # 90% -> jumps to CRITICAL (2s / 5s)
    clock[0] = 103.0
    s5 = mgr.update(dpid=1, active_flows=90)
    assert (s5.state, s5.ipv4_idle_timeout, s5.l2_idle_timeout, s5.transitioned) == (
        WATERMARK_CRITICAL,
        2,
        5,
        True,
    )

    # 86% and exact 85% (>= 85% hysteresis floor) -> stay CRITICAL (no IEEE-754 float drift)
    clock[0] = 104.0
    s6 = mgr.update(dpid=1, active_flows=86)
    assert (s6.state, s6.transitioned) == (WATERMARK_CRITICAL, False)
    s6b = mgr.update(dpid=1, active_flows=85)
    assert (s6b.state, s6b.transitioned) == (WATERMARK_CRITICAL, False)

    # 84% (< 85%, >= 65%) -> steps down to HIGH (5s / 15s)
    clock[0] = 105.0
    s7 = mgr.update(dpid=1, active_flows=84)
    assert (s7.state, s7.ipv4_idle_timeout, s7.l2_idle_timeout, s7.transitioned) == (
        WATERMARK_HIGH,
        5,
        15,
        True,
    )

    # clear_datapath resets dpid=1 back to NORMAL without affecting dpid=2
    mgr.update(dpid=2, active_flows=95)
    mgr.clear_datapath(1)
    assert mgr.get_state(1) == WATERMARK_NORMAL
    assert mgr.get_timeouts(1) == (10, 30)
    assert mgr.get_state(2) == WATERMARK_CRITICAL

    events = [
        json.loads(line).get("event")
        for line in log_buf.getvalue().splitlines()
        if line.strip()
    ]
    assert "switch_watermark_high" in events
    assert "switch_watermark_recovered" in events
    assert "switch_watermark_critical" in events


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
        self.cookie = cookie
        self.command = command
        self.idle_timeout = idle_timeout
        self.hard_timeout = hard_timeout
        self.priority = priority
        self.flags = flags
        self.match = match if match is not None else _StubMatch()
        self.instructions = list(instructions or [])


class _StubPacketOut:
    def __init__(self, datapath, buffer_id=0xFFFFFFFF, in_port=0, actions=None, data=None):
        self.datapath = datapath
        self.in_port = in_port
        self.actions = list(actions or [])


class _StubSetConfig:
    def __init__(self, datapath, flags=0, miss_send_len=0):
        self.datapath = datapath
        self.flags = flags


class _StubDatapath:
    def __init__(self, dpid: int):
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
            OFPR_NO_MATCH=0,
            OFPR_ACTION=1,
            OFPMPF_REPLY_MORE=OFPMPF_REPLY_MORE,
        )
        self.ofproto_parser = types.SimpleNamespace(
            OFPMatch=_StubMatch,
            OFPActionOutput=_StubActionOutput,
            OFPInstructionActions=_StubInstructionActions,
            OFPFlowMod=_StubFlowMod,
            OFPPacketOut=_StubPacketOut,
            OFPSetConfig=_StubSetConfig,
        )

    def send_msg(self, msg):
        self.sent_msgs.append(msg)

    @property
    def flow_mods(self):
        return [m for m in self.sent_msgs if isinstance(m, _StubFlowMod)]


@pytest.fixture
def phase2_ctrl_env(monkeypatch):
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

    class EthPkt:
        def __init__(self, src, dst, ethertype):
            self.src = src
            self.dst = dst
            self.ethertype = ethertype

    class IPv4Pkt:
        def __init__(self, src, dst, proto, flags=0, offset=0, identification=1):
            self.src = src
            self.dst = dst
            self.proto = proto
            self.flags = flags
            self.offset = offset
            self.identification = identification

    class TCPPkt:
        def __init__(self, src_port=12345, dst_port=80, bits=0x10):
            self.src_port = src_port
            self.dst_port = dst_port
            self.bits = bits

    class EchoPkt:
        def __init__(self, identifier, sequence, data=b"ping"):
            self.id = identifier
            self.seq = sequence
            self.data = data

    class ICMPPkt:
        def __init__(self, icmp_type=8, code=0, data=None):
            self.type = icmp_type
            self.code = code
            self.data = EchoPkt(1, 1) if data is None else data

    class FakePacket:
        def __init__(self, data):
            self._map = data if isinstance(data, dict) else {}

        def get_protocol(self, cls):
            return self._map.get(cls)

    base.app_manager = types.SimpleNamespace(OSKenApp=OSKenApp)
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
    packet_mod.packet = types.SimpleNamespace(Packet=FakePacket)
    packet_mod.ethernet = ethernet_mod
    packet_mod.ether_types = ether_types_mod
    packet_mod.ipv4 = ipv4_mod
    packet_mod.tcp = tcp_mod
    packet_mod.udp = udp_mod
    packet_mod.icmp = icmp_mod
    ethernet_mod.ethernet = EthPkt
    ether_types_mod.ETH_TYPE_LLDP = 0x88CC
    ipv4_mod.ipv4 = IPv4Pkt
    tcp_mod.tcp = TCPPkt
    udp_mod.udp = type("UDPPkt", (), {})
    icmp_mod.icmp = ICMPPkt
    icmp_mod.echo = EchoPkt

    root.base = base
    root.controller = controller
    root.ofproto = ofproto_mod
    root.lib = lib

    requests_mod = _make_mod("requests")
    requests_mod.post = lambda *a, **k: types.SimpleNamespace(
        status_code=200, json=lambda: {"status": "success", "prediction": 0}
    )
    requests_mod.exceptions = types.SimpleNamespace(RequestException=Exception)

    monkeypatch.setenv("SDN_IDS_OF_BACKEND", "os_ken")
    sys.modules.pop("ids_ryu_app", None)
    sys.modules.pop("sdn_ids.controller.app", None)
    sys.modules.pop("sdn_ids.controller._of_backend", None)
    app_mod = importlib.import_module("sdn_ids.controller.app")

    try:
        yield types.SimpleNamespace(
            app_mod=app_mod,
            Eth=EthPkt,
            IPv4=IPv4Pkt,
            TCP=TCPPkt,
            ICMP=ICMPPkt,
        )
    finally:
        sys.modules.pop("ids_ryu_app", None)
        sys.modules.pop("sdn_ids.controller.app", None)
        sys.modules.pop("sdn_ids.controller._of_backend", None)


def _make_stat(idx: int, pkt_count: int = 5):
    return types.SimpleNamespace(
        priority=FLOW_PRIORITY_NORMAL,
        match=_StubMatch(
            eth_type=ETH_TYPE_IPV4,
            ipv4_src=f"10.0.{idx // 250}.{(idx % 250) + 1}",
            ipv4_dst="10.9.0.1",
            ip_proto=IP_PROTO_TCP,
            tcp_dst=80,
        ),
        cookie=0,
        packet_count=pkt_count,
        byte_count=pkt_count * 128,
        duration_sec=2,
        duration_nsec=0,
    )


def test_multipart_flow_stats_reassembly_stale_xid_override_and_dead_cleanup(phase2_ctrl_env):
    cfg = load_config(
        environ={
            "SDN_IDS_SECURITY__AUTH_MODE": "disabled",
            "SDN_IDS_CONTROLLER__MAX_SWITCH_FLOWS": "10",
        }
    )
    app = phase2_ctrl_env.app_mod.Decoupled_IDS_App(config=cfg)
    dp1 = _StubDatapath(dpid=1)
    dp2 = _StubDatapath(dpid=2)
    app._state_change_handler(types.SimpleNamespace(datapath=dp1, state="main"))
    app._state_change_handler(types.SimpleNamespace(datapath=dp2, state="main"))

    # 1) Stale unfinished xid=100 (5 flows, flags=OFPMPF_REPLY_MORE) must NOT update watermark yet
    part_stale = [_make_stat(i, pkt_count=5) for i in range(5)]
    app._flow_stats_reply_handler(
        types.SimpleNamespace(
            msg=types.SimpleNamespace(
                datapath=dp1, xid=100, flags=OFPMPF_REPLY_MORE, body=part_stale
            )
        )
    )
    assert app.watermark_manager.get_state(1) == WATERMARK_NORMAL
    assert 1 in app._multipart_flow_stats
    assert app.ai_client.queue_size == 0

    # 2) New xid=200 arrives (part 1: 4 flows with 30 pkts, flags=MORE; part 2: 4 flows with 30 pkts, flags=0)
    # Must discard stale xid=100, combine 4 + 4 = 8 flows (8/10 = 80% -> HIGH), and enqueue 8 flows!
    part1 = [_make_stat(10 + i, pkt_count=30) for i in range(4)]
    part2 = [_make_stat(20 + i, pkt_count=30) for i in range(4)]
    app._flow_stats_reply_handler(
        types.SimpleNamespace(
            msg=types.SimpleNamespace(
                datapath=dp1, xid=200, flags=OFPMPF_REPLY_MORE, body=part1
            )
        )
    )
    assert app.watermark_manager.get_state(1) == WATERMARK_NORMAL
    assert app.ai_client.queue_size == 0

    app._flow_stats_reply_handler(
        types.SimpleNamespace(
            msg=types.SimpleNamespace(datapath=dp1, xid=200, flags=0, body=part2)
        )
    )
    assert 1 not in app._multipart_flow_stats
    assert app.watermark_manager.get_state(1) == WATERMARK_HIGH
    assert app.watermark_manager.get_timeouts(1) == (5, 15)
    assert app.ai_client.queue_size == 8

    # 3) Buffer unfinished xid=300 on dp1 and set dp2 to CRITICAL, then disconnect dp1 -> full cleanup
    app._flow_stats_reply_handler(
        types.SimpleNamespace(
            msg=types.SimpleNamespace(
                datapath=dp1, xid=300, flags=OFPMPF_REPLY_MORE, body=part1
            )
        )
    )
    app.watermark_manager.update(2, 9)
    assert 1 in app._multipart_flow_stats
    app._state_change_handler(types.SimpleNamespace(datapath=dp1, state="dead"))
    assert 1 not in app._multipart_flow_stats
    assert app.watermark_manager.get_state(1) == WATERMARK_NORMAL
    assert app.watermark_manager.get_state(2) == WATERMARK_CRITICAL


def test_adaptive_idle_timeout_for_ipv4_icmp_and_non_ipv4_l2_with_zero_permanent_l2(
    phase2_ctrl_env,
):
    cfg = load_config(
        environ={
            "SDN_IDS_SECURITY__AUTH_MODE": "disabled",
            "SDN_IDS_CONTROLLER__MAX_SWITCH_FLOWS": "10",
        }
    )
    app = phase2_ctrl_env.app_mod.Decoupled_IDS_App(config=cfg)
    dp = _StubDatapath(dpid=1)
    app.datapaths[1] = dp
    mac_src = "00:00:00:00:00:01"
    mac_dst = "00:00:00:00:00:02"
    app.mac_to_port[1] = {mac_src: 1, mac_dst: 2}

    # Table-miss rule remains priority=0, idle_timeout=0
    app.switch_features_handler(types.SimpleNamespace(msg=types.SimpleNamespace(datapath=dp)))
    assert dp.flow_mods[0].priority == FLOW_PRIORITY_TABLE_MISS
    assert dp.flow_mods[0].idle_timeout == 0

    def _send_pkt_in(ethertype: int, ip_obj=None, tcp_obj=None, icmp_obj=None):
        before = len(dp.flow_mods)
        data = {phase2_ctrl_env.Eth: phase2_ctrl_env.Eth(mac_src, mac_dst, ethertype)}
        if ip_obj is not None:
            data[phase2_ctrl_env.IPv4] = ip_obj
        if tcp_obj is not None:
            data[phase2_ctrl_env.TCP] = tcp_obj
        if icmp_obj is not None:
            data[phase2_ctrl_env.ICMP] = icmp_obj
        msg = types.SimpleNamespace(
            datapath=dp,
            buffer_id=dp.ofproto.OFP_NO_BUFFER,
            reason=dp.ofproto.OFPR_NO_MATCH,
            match=_StubMatch(in_port=1),
            data=data,
        )
        app._packet_in_handler(types.SimpleNamespace(msg=msg))
        assert len(dp.flow_mods) == before + 1
        return dp.flow_mods[-1]

    # NORMAL (<70%): ARP/IPv6 L2 -> 30s (never 0!), IPv4 TCP -> 10s, IPv4 ICMP -> 10s
    arp_mod_norm = _send_pkt_in(ETH_TYPE_ARP)
    ipv6_mod_norm = _send_pkt_in(ETH_TYPE_IPV6)
    tcp_mod_norm = _send_pkt_in(
        ETH_TYPE_IPV4,
        ip_obj=phase2_ctrl_env.IPv4("10.0.0.1", "10.0.0.2", IP_PROTO_TCP),
        tcp_obj=phase2_ctrl_env.TCP(dst_port=443),
    )
    icmp_mod_norm = _send_pkt_in(
        ETH_TYPE_IPV4,
        ip_obj=phase2_ctrl_env.IPv4("10.0.0.1", "10.0.0.2", IP_PROTO_ICMP),
        icmp_obj=phase2_ctrl_env.ICMP(icmp_type=8, code=0),
    )
    assert arp_mod_norm.idle_timeout == 30
    assert ipv6_mod_norm.idle_timeout == 30
    assert tcp_mod_norm.idle_timeout == 10
    assert icmp_mod_norm.idle_timeout == 10

    # HIGH (70%-89%): L2 -> 15s, IPv4 TCP & ICMP -> 5s
    app.watermark_manager.update(1, 8)
    arp_mod_high = _send_pkt_in(ETH_TYPE_ARP)
    tcp_mod_high = _send_pkt_in(
        ETH_TYPE_IPV4,
        ip_obj=phase2_ctrl_env.IPv4("10.0.0.1", "10.0.0.2", IP_PROTO_TCP),
        tcp_obj=phase2_ctrl_env.TCP(dst_port=8080),
    )
    icmp_mod_high = _send_pkt_in(
        ETH_TYPE_IPV4,
        ip_obj=phase2_ctrl_env.IPv4("10.0.0.1", "10.0.0.2", IP_PROTO_ICMP),
        icmp_obj=phase2_ctrl_env.ICMP(icmp_type=8, code=0),
    )
    assert arp_mod_high.idle_timeout == 15
    assert tcp_mod_high.idle_timeout == 5
    assert icmp_mod_high.idle_timeout == 5

    # CRITICAL (>=90%): L2 -> 5s, IPv4 TCP & ICMP -> 2s
    app.watermark_manager.update(1, 9)
    arp_mod_crit = _send_pkt_in(ETH_TYPE_ARP)
    tcp_mod_crit = _send_pkt_in(
        ETH_TYPE_IPV4,
        ip_obj=phase2_ctrl_env.IPv4("10.0.0.1", "10.0.0.2", IP_PROTO_TCP),
        tcp_obj=phase2_ctrl_env.TCP(dst_port=8443),
    )
    icmp_mod_crit = _send_pkt_in(
        ETH_TYPE_IPV4,
        ip_obj=phase2_ctrl_env.IPv4("10.0.0.1", "10.0.0.2", IP_PROTO_ICMP),
        icmp_obj=phase2_ctrl_env.ICMP(icmp_type=8, code=0),
    )
    assert arp_mod_crit.idle_timeout == 5
    assert tcp_mod_crit.idle_timeout == 2
    assert icmp_mod_crit.idle_timeout == 2

    # Every non-Table-Miss forwarding flow has strictly positive finite idle_timeout
    non_table_miss = [m for m in dp.flow_mods if m.priority != FLOW_PRIORITY_TABLE_MISS]
    assert len(non_table_miss) >= 10
    assert all(m.idle_timeout > 0 for m in non_table_miss)


def test_tls_config_fail_fast_and_cli_ssl_command_assembly():
    # Missing any of the 3 certificate paths when tls_enabled=True -> fail-fast ValueError
    for incomplete_env in (
        {"SDN_IDS_TLS_ENABLED": "true"},
        {
            "SDN_IDS_TLS_ENABLED": "true",
            "SDN_IDS_TLS_PRIVKEY_PATH": "/etc/sdn-ids/pki/ctl-privkey.pem",
            "SDN_IDS_TLS_CERT_PATH": "/etc/sdn-ids/pki/ctl-cert.pem",
        },
        {
            "SDN_IDS_TLS_ENABLED": "true",
            "SDN_IDS_TLS_PRIVKEY_PATH": "   ",
            "SDN_IDS_TLS_CERT_PATH": "/etc/sdn-ids/pki/ctl-cert.pem",
            "SDN_IDS_TLS_CA_CERT_PATH": "/etc/sdn-ids/pki/ca-cert.pem",
        },
    ):
        with pytest.raises(ValueError, match="tls_"):
            load_config(environ=incomplete_env)

    tls_cfg = load_config(
        environ={
            "SDN_IDS_TLS_ENABLED": "true",
            "SDN_IDS_TLS_PRIVKEY_PATH": "/etc/sdn-ids/pki/ctl-privkey.pem",
            "SDN_IDS_TLS_CERT_PATH": "/etc/sdn-ids/pki/ctl-cert.pem",
            "SDN_IDS_TLS_CA_CERT_PATH": "/etc/sdn-ids/pki/ca-cert.pem",
        }
    )
    cmd = build_controller_command(
        config=tls_cfg,
        ofp_port=6653,
        manager_bin="os-ken-manager",
    )
    assert cmd == [
        "os-ken-manager",
        "--ofp-ssl-listen-port",
        "6653",
        "--ctl-privkey",
        "/etc/sdn-ids/pki/ctl-privkey.pem",
        "--ctl-cert",
        "/etc/sdn-ids/pki/ctl-cert.pem",
        "--ca-certs",
        "/etc/sdn-ids/pki/ca-cert.pem",
        "sdn_ids.controller.app",
    ]
    assert "--ofp-tcp-listen-port" not in cmd


def test_harden_ovs_script_lf_shebang_strict_mode_and_dry_run():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "harden_ovs.sh"
    assert script_path.is_file()

    raw_bytes = script_path.read_bytes()
    assert b"\r" not in raw_bytes, "scripts/harden_ovs.sh must use strict LF line endings"

    text = raw_bytes.decode("utf-8")
    lines = text.splitlines()
    assert lines[0] == "#!/usr/bin/env bash"
    assert "set -euo pipefail" in lines[:5]
    assert "--if-exists get Bridge" in text
    assert 'NXM_OF_IN_PORT[]' in text
    assert "controller_rate_limit=" in text
    assert "controller_burst_limit=" in text
    assert "chmod 600" in text
    assert "ovs-vsctl set-ssl" in text

    bash_bin = shutil.which("bash")
    win_git_bash = Path(r"C:\Program Files\Git\bin\bash.exe")
    if win_git_bash.is_file():
        bash_bin = str(win_git_bash)
    if bash_bin:
        syntax_res = subprocess.run(
            [bash_bin, "-n", str(script_path)], capture_output=True, text=True
        )
        if syntax_res.returncode == 0:
            dry_res = subprocess.run(
                [
                    bash_bin,
                    str(script_path),
                    "--bridge",
                    "s1",
                    "--rate-limit",
                    "1000",
                    "--burst-limit",
                    "200",
                    "--flow-limit",
                    "4096",
                    "--enable-tls",
                    "--controller-ip",
                    "127.0.0.1",
                    "--port",
                    "6653",
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
            )
            assert dry_res.returncode == 0
            assert "flow_limit=4096" in dry_res.stdout
            assert "ssl:127.0.0.1:6653" in dry_res.stdout

            # Parameter lower-bound validation (--rate-limit < 100 rejected)
            bad_rate = subprocess.run(
                [bash_bin, str(script_path), "--bridge", "s1", "--rate-limit", "50", "--dry-run"],
                capture_output=True,
                text=True,
            )
            assert bad_rate.returncode != 0

            # Refuses --init-pki inside the repository Git worktree
            in_repo_pki = script_path.parent / "_forbidden_pki"
            bad_pki = subprocess.run(
                [bash_bin, str(script_path), "--init-pki", str(in_repo_pki), "--dry-run"],
                capture_output=True,
                text=True,
            )
            assert bad_pki.returncode != 0
            assert not in_repo_pki.exists()


def test_phase2_stubs_do_not_leak():
    assert "os_ken" not in sys.modules
    assert "ryu" not in sys.modules
    assert "flask" not in sys.modules
