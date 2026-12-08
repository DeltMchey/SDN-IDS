from collections.abc import Mapping
import importlib
import sys
import types

import pytest

from icmp_sessions import (
    ETH_TYPE_IPV4,
    ICMPSessionTable,
    IP_PROTO_ICMP,
    build_narrow_drop_match,
    decode_icmp_cookie,
    encode_icmp_cookie,
)


DPID = 1
ATTACKER = "10.0.0.1"
VICTIM = "10.0.0.2"
FLOODER = "10.0.0.99"
MAC_A = "00:00:00:00:00:01"
MAC_B = "00:00:00:00:00:02"
PAYLOAD = b"A" * 60000


class FakeOFPMatch:
    """Simulate Ryu 4.34 OFPMatch: exposes items/get/__getitem__/__contains__, not Mapping."""

    def __init__(self, **kwargs):
        self._fields = list(kwargs.items())

    def items(self):
        return list(self._fields)

    def get(self, key, default=None):
        for k, v in self._fields:
            if k == key:
                return v
        return default

    def __getitem__(self, key):
        for k, v in self._fields:
            if k == key:
                return v
        raise KeyError(key)

    def __contains__(self, key):
        return any(k == key for k, _ in self._fields)

    def __repr__(self):
        return f"FakeOFPMatch({dict(self._fields)!r})"


class FakeOFPActionOutput:
    def __init__(self, port, max_len=0):
        self.port = port
        self.max_len = max_len


class FakeOFPInstructionActions:
    def __init__(self, inst_type, actions):
        self.type = inst_type
        self.actions = list(actions)


class FakeOFPSetConfig:
    def __init__(self, datapath, flags=0, miss_send_len=0):
        self.datapath = datapath
        self.flags = flags
        self.miss_send_len = miss_send_len


class FakeOFPFlowMod:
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
        self.buffer_id = buffer_id
        self.out_port = out_port
        self.out_group = out_group
        self.flags = flags
        self.match = match if match is not None else FakeOFPMatch()
        self.instructions = list(instructions or [])


class FakeOFPPacketOut:
    def __init__(self, datapath, buffer_id=0xFFFFFFFF, in_port=0, actions=None, data=None):
        self.datapath = datapath
        self.buffer_id = buffer_id
        self.in_port = in_port
        self.actions = list(actions or [])
        self.data = data


class FakeOFPFlowStatsRequest:
    def __init__(self, datapath):
        self.datapath = datapath


class FakeFlowEntry:
    def __init__(self, mod):
        self.priority = mod.priority
        self.match = FakeOFPMatch(**dict(mod.match.items()))
        self.cookie = mod.cookie
        self.idle_timeout = mod.idle_timeout
        self.hard_timeout = mod.hard_timeout
        self.flags = mod.flags
        self.actions = []
        for inst in mod.instructions:
            self.actions.extend(inst.actions)


class FakeDatapath:
    def __init__(self, dpid, ofproto, parser):
        self.id = dpid
        self.ofproto = ofproto
        self.ofproto_parser = parser
        self.sent_msgs = []
        self.flow_table = []

    def send_msg(self, msg):
        self.sent_msgs.append(msg)
        if isinstance(msg, FakeOFPFlowMod):
            self._apply_flow_mod(msg)

    def _apply_flow_mod(self, mod):
        cmd = mod.command
        match_dict = dict(mod.match.items())
        if cmd == self.ofproto.OFPFC_ADD:
            self.flow_table = [
                f
                for f in self.flow_table
                if not (f.priority == mod.priority and dict(f.match.items()) == match_dict)
            ]
            self.flow_table.append(FakeFlowEntry(mod))
        elif cmd == self.ofproto.OFPFC_MODIFY_STRICT:
            for entry in self.flow_table:
                if entry.priority == mod.priority and dict(entry.match.items()) == match_dict:
                    if mod.cookie_mask == 0 or (
                        (entry.cookie & mod.cookie_mask) == (mod.cookie & mod.cookie_mask)
                    ):
                        new_actions = []
                        for inst in mod.instructions:
                            new_actions.extend(inst.actions)
                        entry.actions = new_actions
        elif cmd == self.ofproto.OFPFC_DELETE_STRICT:
            self.flow_table = [
                f
                for f in self.flow_table
                if not (f.priority == mod.priority and dict(f.match.items()) == match_dict)
            ]
        elif cmd == self.ofproto.OFPFC_DELETE:
            self.flow_table = [
                f
                for f in self.flow_table
                if not all(f.match.get(k) == v for k, v in match_dict.items())
            ]

    def match_packet(self, fields):
        candidates = [
            f
            for f in self.flow_table
            if all(k in fields and fields[k] == v for k, v in f.match.items())
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda f: f.priority)

    @property
    def flow_mods(self):
        return [m for m in self.sent_msgs if isinstance(m, FakeOFPFlowMod)]

    @property
    def packet_outs(self):
        return [m for m in self.sent_msgs if isinstance(m, FakeOFPPacketOut)]

    @property
    def set_configs(self):
        return [m for m in self.sent_msgs if isinstance(m, FakeOFPSetConfig)]


@pytest.fixture
def controller_env(monkeypatch):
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

    class RyuApp:
        def __init__(self, *args, **kwargs):
            self.logger = types.SimpleNamespace(
                info=lambda *a, **k: None,
                warning=lambda *a, **k: None,
                error=lambda *a, **k: None,
            )

    class Event:
        pass

    class EthernetProto:
        def __init__(self, src=MAC_A, dst=MAC_B, ethertype=0x0800):
            self.src = src
            self.dst = dst
            self.ethertype = ethertype

    class IPv4Proto:
        def __init__(
            self,
            src=ATTACKER,
            dst=VICTIM,
            proto=1,
            flags=0,
            offset=0,
            identification=1,
        ):
            self.src = src
            self.dst = dst
            self.proto = proto
            self.flags = flags
            self.offset = offset
            self.identification = identification

    class TCPProto:
        def __init__(self, src_port=12345, dst_port=80, bits=0x02):
            self.src_port = src_port
            self.dst_port = dst_port
            self.bits = bits

    class UDPProto:
        def __init__(self, src_port=12345, dst_port=53):
            self.src_port = src_port
            self.dst_port = dst_port

    class EchoProto:
        def __init__(self, identifier, sequence, payload):
            self.id = identifier
            self.seq = sequence
            self.data = payload

    class ICMPProto:
        def __init__(self, icmp_type, data, code=0):
            self.type = icmp_type
            self.code = code
            self.data = data

    class FakePacket:
        def __init__(self, data):
            self._protocols = data if isinstance(data, dict) else {}

        def get_protocol(self, cls):
            return self._protocols.get(cls)

    def set_ev_cls(*args):
        def decorate(fn):
            return fn
        return decorate

    ofproto_ns = types.SimpleNamespace(
        OFP_VERSION=4,
        OFP_NO_BUFFER=0xFFFFFFFF,
        OFPCML_NO_BUFFER=0xFFFF,
        OFPP_CONTROLLER=0xFFFFFFFD,
        OFPP_FLOOD=0xFFFFFFFB,
        OFPP_ANY=0xFFFFFFFF,
        OFPG_ANY=0xFFFFFFFF,
        OFPIT_APPLY_ACTIONS=4,
        OFPFC_ADD=0,
        OFPFC_MODIFY=1,
        OFPFC_MODIFY_STRICT=2,
        OFPFC_DELETE=3,
        OFPFC_DELETE_STRICT=4,
        OFPFF_SEND_FLOW_REM=1,
        OFPR_NO_MATCH=0,
        OFPR_ACTION=1,
        OFPET_SWITCH_CONFIG_FAILED=10,
        OFPC_FRAG_NX_MATCH=3,
    )
    parser_ns = types.SimpleNamespace(
        OFPMatch=FakeOFPMatch,
        OFPActionOutput=FakeOFPActionOutput,
        OFPInstructionActions=FakeOFPInstructionActions,
        OFPSetConfig=FakeOFPSetConfig,
        OFPFlowMod=FakeOFPFlowMod,
        OFPPacketOut=FakeOFPPacketOut,
        OFPFlowStatsRequest=FakeOFPFlowStatsRequest,
    )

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
    handler.set_ev_cls = set_ev_cls
    ofproto_mod.ofproto_v1_3 = ofproto_ns
    lib.hub = types.SimpleNamespace(spawn=lambda *a, **k: None, sleep=lambda *a, **k: None)
    packet_mod.packet = types.SimpleNamespace(Packet=FakePacket)
    packet_mod.ethernet = ethernet_mod
    packet_mod.ether_types = ether_types_mod
    packet_mod.ipv4 = ipv4_mod
    packet_mod.tcp = tcp_mod
    packet_mod.udp = udp_mod
    packet_mod.icmp = icmp_mod
    ethernet_mod.ethernet = EthernetProto
    ether_types_mod.ETH_TYPE_LLDP = 0x88CC
    ether_types_mod.ETH_TYPE_IP = 0x0800
    ipv4_mod.ipv4 = IPv4Proto
    tcp_mod.tcp = TCPProto
    udp_mod.udp = UDPProto
    icmp_mod.icmp = ICMPProto
    icmp_mod.echo = EchoProto
    ryu.base = base
    ryu.controller = controller
    ryu.ofproto = ofproto_mod
    ryu.lib = lib

    requests_mod = _make_module("requests")
    requests_mod.exceptions = types.SimpleNamespace(RequestException=Exception)
    requests_mod.post = lambda *a, **k: types.SimpleNamespace(
        status_code=200, json=lambda: {"status": "success", "prediction": 0}
    )

    monkeypatch.delitem(sys.modules, "ids_ryu_app", raising=False)
    ctrl_mod = importlib.import_module("ids_ryu_app")

    def _make_app(session_table=None):
        app = ctrl_mod.Decoupled_IDS_App()
        if session_table is not None:
            app.icmp_sessions = session_table
        dp = FakeDatapath(DPID, ofproto_ns, parser_ns)
        app.datapaths[DPID] = dp
        app.mac_to_port[DPID] = {MAC_A: 1, MAC_B: 2}
        return app, dp

    def _packet_in(
        app,
        dp,
        eth_src,
        eth_dst,
        in_port,
        ip_pkt=None,
        icmp_pkt=None,
        tcp_pkt=None,
        udp_pkt=None,
        reason=None,
    ):
        proto_map = {
            EthernetProto: EthernetProto(src=eth_src, dst=eth_dst, ethertype=0x0800),
        }
        if ip_pkt is not None:
            proto_map[IPv4Proto] = ip_pkt
        if icmp_pkt is not None:
            proto_map[ICMPProto] = icmp_pkt
        if tcp_pkt is not None:
            proto_map[TCPProto] = tcp_pkt
        if udp_pkt is not None:
            proto_map[UDPProto] = udp_pkt

        msg = types.SimpleNamespace(
            datapath=dp,
            buffer_id=ofproto_ns.OFP_NO_BUFFER,
            in_port=in_port,
            reason=ofproto_ns.OFPR_NO_MATCH if reason is None else reason,
            match=FakeOFPMatch(in_port=in_port),
            data=proto_map,
        )
        app._packet_in_handler(types.SimpleNamespace(msg=msg))

    def _send_packet(
        app,
        dp,
        eth_src,
        eth_dst,
        in_port,
        ip_pkt=None,
        icmp_pkt=None,
        tcp_pkt=None,
        udp_pkt=None,
    ):
        """Simulate realistic OVS OFPC_FRAG_NX_MATCH pipeline into controller."""
        fields = {
            "in_port": in_port,
            "eth_src": eth_src,
            "eth_dst": eth_dst,
            "eth_type": 0x0800,
        }
        if ip_pkt is not None:
            fields["ipv4_src"] = ip_pkt.src
            fields["ipv4_dst"] = ip_pkt.dst
            fields["ip_proto"] = ip_pkt.proto
            if (getattr(ip_pkt, "offset", 0) or 0) == 0:
                if icmp_pkt is not None:
                    fields["icmpv4_type"] = icmp_pkt.type
                    fields["icmpv4_code"] = icmp_pkt.code
                if tcp_pkt is not None:
                    fields["tcp_dst"] = tcp_pkt.dst_port
                if udp_pkt is not None:
                    fields["udp_dst"] = udp_pkt.dst_port

        matched = dp.match_packet(fields)
        if matched is None or matched.priority == 0:
            _packet_in(
                app,
                dp,
                eth_src,
                eth_dst,
                in_port,
                ip_pkt=ip_pkt,
                icmp_pkt=icmp_pkt,
                tcp_pkt=tcp_pkt,
                udp_pkt=udp_pkt,
                reason=ofproto_ns.OFPR_NO_MATCH,
            )
            return "OFPR_NO_MATCH"
        if not matched.actions:
            return "DROPPED"
        if any(a.port == ofproto_ns.OFPP_CONTROLLER for a in matched.actions):
            _packet_in(
                app,
                dp,
                eth_src,
                eth_dst,
                in_port,
                ip_pkt=ip_pkt,
                icmp_pkt=icmp_pkt,
                tcp_pkt=tcp_pkt,
                udp_pkt=udp_pkt,
                reason=ofproto_ns.OFPR_ACTION,
            )
            return "OFPR_ACTION"
        return "FORWARDED"

    def _stats_reply(app, dp, stats):
        ev = types.SimpleNamespace(
            msg=types.SimpleNamespace(datapath=dp, body=stats)
        )
        app._flow_stats_reply_handler(ev)

    try:
        yield types.SimpleNamespace(
            module=ctrl_mod,
            ofproto=ofproto_ns,
            parser=parser_ns,
            Ethernet=EthernetProto,
            IPv4=IPv4Proto,
            TCP=TCPProto,
            UDP=UDPProto,
            ICMP=ICMPProto,
            Echo=EchoProto,
            make_app=_make_app,
            packet_in=_packet_in,
            send_packet=_send_packet,
            stats_reply=_stats_reply,
            requests=requests_mod,
        )
    finally:
        sys.modules.pop("ids_ryu_app", None)


def _has_controller_tap(actions, ofproto):
    return any(a.port == ofproto.OFPP_CONTROLLER for a in actions)


def test_sys_modules_stubs_do_not_leak_outside_fixture():
    assert "ryu" not in sys.modules
    assert "ids_ryu_app" not in sys.modules


def test_switch_features_negotiates_frag_nx_match_and_handles_error_gracefully(controller_env):
    app, dp = controller_env.make_app()
    warnings = []
    app.logger = types.SimpleNamespace(
        info=lambda *a: None,
        warning=lambda msg, *a: warnings.append(msg),
        error=lambda *a: None,
    )

    app.switch_features_handler(types.SimpleNamespace(msg=types.SimpleNamespace(datapath=dp)))
    assert len(dp.flow_mods) == 1
    assert dp.flow_mods[0].priority == 0
    assert dp.flow_mods[0].flags == 0
    assert len(dp.set_configs) == 1
    assert dp.set_configs[0].flags == 3
    assert dp.set_configs[0].miss_send_len == controller_env.ofproto.OFPCML_NO_BUFFER

    err_ev = types.SimpleNamespace(
        msg=types.SimpleNamespace(
            datapath=dp,
            type=controller_env.ofproto.OFPET_SWITCH_CONFIG_FAILED,
            code=1,
        )
    )
    app._error_msg_handler(err_ev)
    assert any("OFPC_FRAG_NX_MATCH" in w for w in warnings)


def test_60kb_fragmented_ping_end_to_end_and_blocked_frag_icmp(controller_env, monkeypatch):
    app, dp = controller_env.make_app()
    spawned = []
    monkeypatch.setattr(
        controller_env.module.hub,
        "spawn",
        lambda fn, *args: spawned.append((fn, args)),
    )

    # 1) Attacker A -> Victim B: 60KB fragmented Echo Request (Frag 1 + Frag 2)
    frag1_req_ip = controller_env.IPv4(
        src=ATTACKER, dst=VICTIM, proto=1, flags=0x1, offset=0, identification=1001
    )
    frag1_req_icmp = controller_env.ICMP(
        8, controller_env.Echo(0x3456, 1, PAYLOAD[:1472]), code=0
    )
    assert (
        controller_env.send_packet(
            app, dp, MAC_A, MAC_B, 1, ip_pkt=frag1_req_ip, icmp_pkt=frag1_req_icmp
        )
        == "OFPR_NO_MATCH"
    )

    req_flow = dp.match_packet(
        {"eth_type": ETH_TYPE_IPV4, "ipv4_src": ATTACKER, "ipv4_dst": VICTIM, "ip_proto": 1}
    )
    assert req_flow is not None
    assert req_flow.priority == 10
    assert dict(req_flow.match.items()) == {
        "eth_type": ETH_TYPE_IPV4,
        "ipv4_src": ATTACKER,
        "ipv4_dst": VICTIM,
        "ip_proto": 1,
    }
    assert decode_icmp_cookie(req_flow.cookie) == (8, 0, True)
    assert _has_controller_tap(req_flow.actions, controller_env.ofproto)
    assert (DPID, ATTACKER, VICTIM, 1001) in app.allowed_frag_ids

    # Frag 2 hits wildcard fragmented flow -> OFPR_ACTION returns immediately without flow/PacketOut.
    mods_before_frag2 = len(dp.flow_mods)
    outs_before_frag2 = len(dp.packet_outs)
    frag2_req_ip = controller_env.IPv4(
        src=ATTACKER, dst=VICTIM, proto=1, flags=0x0, offset=185, identification=1001
    )
    assert (
        controller_env.send_packet(app, dp, MAC_A, MAC_B, 1, ip_pkt=frag2_req_ip, icmp_pkt=None)
        == "OFPR_ACTION"
    )
    assert len(dp.flow_mods) == mods_before_frag2
    assert len(dp.packet_outs) == outs_before_frag2

    # Orphan Frag 2 (unknown ip_id) arriving as OFPR_NO_MATCH on an unknown flow is gated & dropped.
    orphan_frag2 = controller_env.IPv4(
        src="10.0.0.88", dst=VICTIM, proto=1, flags=0x0, offset=185, identification=9999
    )
    assert (
        controller_env.send_packet(app, dp, MAC_A, MAC_B, 1, ip_pkt=orphan_frag2, icmp_pkt=None)
        == "OFPR_NO_MATCH"
    )
    assert len(dp.flow_mods) == mods_before_frag2
    assert len(dp.packet_outs) == outs_before_frag2

    # 2) Victim B -> Attacker A: valid 60KB fragmented Echo Reply
    frag1_rep_ip = controller_env.IPv4(
        src=VICTIM, dst=ATTACKER, proto=1, flags=0x1, offset=0, identification=2002
    )
    frag1_rep_icmp = controller_env.ICMP(
        0, controller_env.Echo(0x3456, 1, PAYLOAD[:1472]), code=0
    )
    assert (
        controller_env.send_packet(
            app, dp, MAC_B, MAC_A, 2, ip_pkt=frag1_rep_ip, icmp_pkt=frag1_rep_icmp
        )
        == "OFPR_NO_MATCH"
    )
    rep_flow = dp.match_packet(
        {"eth_type": ETH_TYPE_IPV4, "ipv4_src": VICTIM, "ipv4_dst": ATTACKER, "ip_proto": 1}
    )
    assert rep_flow is not None
    assert decode_icmp_cookie(rep_flow.cookie) == (0, 0, True)

    # 3) FlowStats polls both fragmented flows: only attacker request goes to AI.
    stats = [
        types.SimpleNamespace(
            priority=req_flow.priority,
            match=req_flow.match,
            cookie=req_flow.cookie,
            packet_count=500,
            byte_count=750000,
            duration_sec=5,
            duration_nsec=0,
        ),
        types.SimpleNamespace(
            priority=rep_flow.priority,
            match=rep_flow.match,
            cookie=rep_flow.cookie,
            packet_count=500,
            byte_count=750000,
            duration_sec=5,
            duration_nsec=0,
        ),
    ]
    controller_env.stats_reply(app, dp, stats)
    assert len(spawned) == 1
    fn, args = spawned[0]
    assert args[0] == DPID
    assert args[2]["ipv4_src"] == ATTACKER
    assert args[2]["icmpv4_type"] == 8
    assert args[2]["icmpv4_code"] == 0
    assert args[3] is True

    # 4) AI predicts 1 -> writes blocked_frag_icmp (60s) and deletes fragmented priority=10 flow.
    monkeypatch.setattr(
        controller_env.requests,
        "post",
        lambda *a, **k: types.SimpleNamespace(
            status_code=200, json=lambda: {"status": "success", "prediction": 1}
        ),
    )
    fn(*args)
    assert (DPID, ATTACKER, VICTIM, 8, 0) in app.blocked_frag_icmp
    assert (
        dp.match_packet(
            {"eth_type": ETH_TYPE_IPV4, "ipv4_src": ATTACKER, "ipv4_dst": VICTIM, "ip_proto": 1}
        )
        is None
    )
    assert (
        dp.match_packet(
            {"eth_type": ETH_TYPE_IPV4, "ipv4_src": VICTIM, "ipv4_dst": ATTACKER, "ip_proto": 1}
        )
        is not None
    )

    # 5) Subsequent fragmented attack packets from A -> B are dropped at PacketIn.
    mods_after_block = len(dp.flow_mods)
    outs_after_block = len(dp.packet_outs)
    blocked_frag1 = controller_env.IPv4(
        src=ATTACKER, dst=VICTIM, proto=1, flags=0x1, offset=0, identification=1002
    )
    controller_env.send_packet(
        app, dp, MAC_A, MAC_B, 1, ip_pkt=blocked_frag1, icmp_pkt=frag1_req_icmp
    )
    blocked_frag2 = controller_env.IPv4(
        src=ATTACKER, dst=VICTIM, proto=1, flags=0x0, offset=185, identification=1002
    )
    controller_env.send_packet(
        app, dp, MAC_A, MAC_B, 1, ip_pkt=blocked_frag2, icmp_pkt=None
    )
    assert (DPID, ATTACKER, VICTIM, 1002) not in app.allowed_frag_ids
    assert len(dp.flow_mods) == mods_after_block
    assert len(dp.packet_outs) == outs_after_block


def test_unfragmented_to_fragmented_ping_to_60kb_via_ovs_routing(controller_env, monkeypatch):
    """Normal ping within 10s followed by ping -s 60000 transitions cleanly via OFPR_ACTION."""
    app, dp = controller_env.make_app()
    spawned = []
    monkeypatch.setattr(
        controller_env.module.hub,
        "spawn",
        lambda fn, *args: spawned.append((fn, args)),
    )

    # Step 1: Normal unfragmented ping (A -> B request, B -> A reply)
    assert (
        controller_env.send_packet(
            app,
            dp,
            MAC_A,
            MAC_B,
            1,
            ip_pkt=controller_env.IPv4(src=ATTACKER, dst=VICTIM, proto=1),
            icmp_pkt=controller_env.ICMP(8, controller_env.Echo(0x2222, 1, b"small"), code=0),
        )
        == "OFPR_NO_MATCH"
    )
    assert (
        controller_env.send_packet(
            app,
            dp,
            MAC_B,
            MAC_A,
            2,
            ip_pkt=controller_env.IPv4(src=VICTIM, dst=ATTACKER, proto=1),
            icmp_pkt=controller_env.ICMP(0, controller_env.Echo(0x2222, 1, b"small"), code=0),
        )
        == "OFPR_NO_MATCH"
    )
    assert any(
        f.priority == 10 and f.match.get("icmpv4_type") == 8 for f in dp.flow_table
    )

    # Step 2: Within 10s, A -> B launches ping -s 60000!
    # Under OFPC_FRAG_NX_MATCH, Frag 1 hits the exact priority=10 (8, 0) flow -> OFPR_ACTION!
    outs_before_frag1 = len(dp.packet_outs)
    frag1_ip = controller_env.IPv4(
        src=ATTACKER, dst=VICTIM, proto=1, flags=0x1, offset=0, identification=5001
    )
    frag1_icmp = controller_env.ICMP(
        8, controller_env.Echo(0x2222, 2, PAYLOAD[:1472]), code=0
    )
    assert (
        controller_env.send_packet(app, dp, MAC_A, MAC_B, 1, ip_pkt=frag1_ip, icmp_pkt=frag1_icmp)
        == "OFPR_ACTION"
    )
    # Must NOT emit PacketOut on OFPR_ACTION, MUST register allowed_frag_ids and switch flow table!
    assert len(dp.packet_outs) == outs_before_frag1
    assert (DPID, ATTACKER, VICTIM, 5001) in app.allowed_frag_ids
    assert not any(
        f.priority == 10 and f.match.get("ipv4_src") == ATTACKER and "icmpv4_type" in f.match
        for f in dp.flow_table
    )
    switched_flow = dp.match_packet(
        {"eth_type": ETH_TYPE_IPV4, "ipv4_src": ATTACKER, "ipv4_dst": VICTIM, "ip_proto": 1}
    )
    assert switched_flow is not None
    assert switched_flow.priority == 10
    assert "icmpv4_type" not in switched_flow.match
    assert decode_icmp_cookie(switched_flow.cookie) == (8, 0, True)

    # Step 3: Frag 2..N now match the newly installed wildcard fragmented flow (not dropped!).
    frag2_ip = controller_env.IPv4(
        src=ATTACKER, dst=VICTIM, proto=1, flags=0x0, offset=185, identification=5001
    )
    assert (
        controller_env.send_packet(app, dp, MAC_A, MAC_B, 1, ip_pkt=frag2_ip, icmp_pkt=None)
        == "OFPR_ACTION"
    )
    assert len(dp.packet_outs) == outs_before_frag1

    # Step 4: Blocked Frag 1 arriving via OFPR_ACTION on a residual exact flow deletes exact flow & drops.
    app.blocked_frag_icmp[(DPID, "10.0.0.77", VICTIM, 8, 0)] = 999999999.0
    controller_env.send_packet(
        app,
        dp,
        MAC_A,
        MAC_B,
        1,
        ip_pkt=controller_env.IPv4(src="10.0.0.77", dst=VICTIM, proto=1),
        icmp_pkt=controller_env.ICMP(8, controller_env.Echo(0x3333, 1, b"small"), code=0),
    )
    outs_before_blocked_frag1 = len(dp.packet_outs)
    assert (
        controller_env.send_packet(
            app,
            dp,
            MAC_A,
            MAC_B,
            1,
            ip_pkt=controller_env.IPv4(
                src="10.0.0.77", dst=VICTIM, proto=1, flags=0x1, offset=0, identification=6001
            ),
            icmp_pkt=controller_env.ICMP(8, controller_env.Echo(0x3333, 2, PAYLOAD[:1472]), code=0),
        )
        == "OFPR_ACTION"
    )
    assert (DPID, "10.0.0.77", VICTIM, 6001) not in app.allowed_frag_ids
    assert len(dp.packet_outs) == outs_before_blocked_frag1
    assert (
        dp.match_packet(
            {
                "eth_type": ETH_TYPE_IPV4,
                "ipv4_src": "10.0.0.77",
                "ipv4_dst": VICTIM,
                "ip_proto": 1,
                "icmpv4_type": 8,
                "icmpv4_code": 0,
            }
        )
        is None
    )


def test_fragmented_to_unfragmented_tap_stripping_and_mixed_type_split(
    controller_env, monkeypatch
):
    """Verify OFPFC_MODIFY_STRICT hits active wildcard frag flow and mixed unfrag splits safely."""
    clock = [100.0]
    monkeypatch.setattr(controller_env.module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr("icmp_sessions.time.monotonic", lambda: clock[0])

    app, dp = controller_env.make_app()
    spawned = []
    monkeypatch.setattr(
        controller_env.module.hub,
        "spawn",
        lambda fn, *args: spawned.append((fn, args)),
    )

    # Part 1: Fragmented forged reply -> 4 unfragmented replies hit wildcard frag flow via OFPR_ACTION
    # -> after reorder window (>20ms) settles all 5 violations, OFPFC_MODIFY_STRICT targets wildcard
    # frag_match -> 6th unfragmented reply is FORWARDED!
    frag1_forged = controller_env.IPv4(
        src=VICTIM, dst=ATTACKER, proto=1, flags=0x1, offset=0, identification=7001
    )
    rep_icmp = controller_env.ICMP(0, controller_env.Echo(0x9999, 1, b"forged"), code=0)
    assert (
        controller_env.send_packet(
            app, dp, MAC_B, MAC_A, 2, ip_pkt=frag1_forged, icmp_pkt=rep_icmp
        )
        == "OFPR_NO_MATCH"
    )
    frag_flow = dp.match_packet(
        {"eth_type": ETH_TYPE_IPV4, "ipv4_src": VICTIM, "ipv4_dst": ATTACKER, "ip_proto": 1}
    )
    assert frag_flow is not None
    assert _has_controller_tap(frag_flow.actions, controller_env.ofproto)
    assert [a.port for a in frag_flow.actions] == [controller_env.ofproto.OFPP_CONTROLLER, 1]

    outs_before = len(dp.packet_outs)
    for seq in range(2, 6):
        clock[0] += 0.001
        res = controller_env.send_packet(
            app,
            dp,
            MAC_B,
            MAC_A,
            2,
            ip_pkt=controller_env.IPv4(src=VICTIM, dst=ATTACKER, proto=1),
            icmp_pkt=controller_env.ICMP(0, controller_env.Echo(0x9999, seq, b"forged"), code=0),
        )
        assert res == "OFPR_ACTION"
    assert len(dp.packet_outs) == outs_before

    # Advance past 20 ms reorder window and settle pending violations -> tap stripped on wildcard frag flow.
    clock[0] += 0.025
    app._flush_pending_icmp_violations(dp, clock[0])

    # Tap must be stripped on the actual wildcard frag flow, so next packet is FORWARDED directly!
    assert not _has_controller_tap(frag_flow.actions, controller_env.ofproto)
    assert (DPID, VICTIM, ATTACKER) not in app._active_reply_tap_flows
    assert (
        controller_env.send_packet(
            app,
            dp,
            MAC_B,
            MAC_A,
            2,
            ip_pkt=controller_env.IPv4(src=VICTIM, dst=ATTACKER, proto=1),
            icmp_pkt=controller_env.ICMP(0, controller_env.Echo(0x9999, 6, b"forged"), code=0),
        )
        == "FORWARDED"
    )

    # Part 2: Fragmented verified type=0 flow followed by unfragmented type=8 splits cleanly.
    app2, dp2 = controller_env.make_app()
    monkeypatch.setattr(
        controller_env.module.hub,
        "spawn",
        lambda fn, *args: spawned.append((fn, args)),
    )
    spawned.clear()
    controller_env.send_packet(
        app2,
        dp2,
        MAC_A,
        MAC_B,
        1,
        ip_pkt=controller_env.IPv4(src=ATTACKER, dst=VICTIM, proto=1),
        icmp_pkt=controller_env.ICMP(8, controller_env.Echo(0x1111, 1, PAYLOAD), code=0),
    )
    controller_env.send_packet(
        app2,
        dp2,
        MAC_B,
        MAC_A,
        2,
        ip_pkt=controller_env.IPv4(
            src=VICTIM, dst=ATTACKER, proto=1, flags=0x1, offset=0, identification=8001
        ),
        icmp_pkt=controller_env.ICMP(0, controller_env.Echo(0x1111, 1, PAYLOAD[:1472]), code=0),
    )
    outs2_before = len(dp2.packet_outs)
    # B sends unfragmented type=8 -> hits wildcard frag flow via OFPR_ACTION -> split & revoke!
    assert (
        controller_env.send_packet(
            app2,
            dp2,
            MAC_B,
            MAC_A,
            2,
            ip_pkt=controller_env.IPv4(src=VICTIM, dst=ATTACKER, proto=1),
            icmp_pkt=controller_env.ICMP(8, controller_env.Echo(0x2222, 1, b"rev"), code=0),
        )
        == "OFPR_ACTION"
    )
    assert len(dp2.packet_outs) == outs2_before
    # Wildcard frag flow must be deleted; exact type=8 flow must exist; untyped B->A must not be exempt!
    assert not any(
        f.priority == 10 and f.match.get("ipv4_src") == VICTIM and "icmpv4_type" not in f.match
        for f in dp2.flow_table
    )
    exact_type8 = dp2.match_packet(
        {
            "eth_type": ETH_TYPE_IPV4,
            "ipv4_src": VICTIM,
            "ipv4_dst": ATTACKER,
            "ip_proto": 1,
            "icmpv4_type": 8,
            "icmpv4_code": 0,
        }
    )
    assert exact_type8 is not None
    assert decode_icmp_cookie(exact_type8.cookie) == (8, 0, False)
    assert app2.icmp_sessions.should_send_flow_to_ai(
        DPID,
        {"eth_type": ETH_TYPE_IPV4, "ipv4_src": VICTIM, "ipv4_dst": ATTACKER, "ip_proto": 1},
    )


def test_unfragmented_excess_reply_ofpr_action_nonrenewal_and_tap_stripping(
    controller_env, monkeypatch
):
    clock = [100.0]
    monkeypatch.setattr(controller_env.module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr("icmp_sessions.time.monotonic", lambda: clock[0])

    app, dp = controller_env.make_app(ICMPSessionTable(verified_flow_ttl=15.0))
    spawned = []
    monkeypatch.setattr(
        controller_env.module.hub,
        "spawn",
        lambda fn, *args: spawned.append((fn, args)),
    )

    # A -> B request, B -> A legitimate reply (VERIFIED_RESPONSE)
    req_ip = controller_env.IPv4(src=ATTACKER, dst=VICTIM, proto=1)
    req_icmp = controller_env.ICMP(8, controller_env.Echo(0x1234, 1, PAYLOAD), code=0)
    controller_env.send_packet(app, dp, MAC_A, MAC_B, 1, ip_pkt=req_ip, icmp_pkt=req_icmp)

    clock[0] = 100.5
    rep_ip = controller_env.IPv4(src=VICTIM, dst=ATTACKER, proto=1)
    rep_icmp = controller_env.ICMP(0, controller_env.Echo(0x1234, 1, PAYLOAD), code=0)
    controller_env.send_packet(app, dp, MAC_B, MAC_A, 2, ip_pkt=rep_ip, icmp_pkt=rep_icmp)

    rep_flow = dp.match_packet(
        {
            "eth_type": ETH_TYPE_IPV4,
            "ipv4_src": VICTIM,
            "ipv4_dst": ATTACKER,
            "ip_proto": 1,
            "icmpv4_type": 0,
            "icmpv4_code": 0,
        }
    )
    assert rep_flow is not None
    assert rep_flow.priority == 10
    assert decode_icmp_cookie(rep_flow.cookie) == (0, 0, False)
    assert _has_controller_tap(rep_flow.actions, controller_env.ofproto)

    # Continuous FlowStats polls for 14.5s must NOT extend verified_flow_ttl (15s).
    for t in (104.0, 108.0, 112.0, 115.0):
        clock[0] = t
        controller_env.stats_reply(
            app,
            dp,
            [
                types.SimpleNamespace(
                    priority=10,
                    match=rep_flow.match,
                    cookie=rep_flow.cookie,
                    packet_count=50,
                    byte_count=3000000,
                    duration_sec=int(t - 100),
                    duration_nsec=0,
                )
            ],
        )
        assert spawned == []

    # At t=115.5 (> 100.5 + 15.0 = 115.5), exemption expires and Stats sends to AI.
    clock[0] = 115.5
    controller_env.stats_reply(
        app,
        dp,
        [
            types.SimpleNamespace(
                priority=10,
                match=rep_flow.match,
                cookie=rep_flow.cookie,
                packet_count=60,
                byte_count=3600000,
                duration_sec=16,
                duration_nsec=0,
            )
        ],
    )
    assert len(spawned) == 1
    spawned.clear()

    # Re-establish verified response, then send 5 excess replies via OFPR_ACTION.
    clock[0] = 120.0
    controller_env.send_packet(
        app,
        dp,
        MAC_A,
        MAC_B,
        1,
        ip_pkt=req_ip,
        icmp_pkt=controller_env.ICMP(8, controller_env.Echo(0x1234, 2, PAYLOAD), code=0),
    )
    clock[0] = 120.1
    controller_env.send_packet(
        app,
        dp,
        MAC_B,
        MAC_A,
        2,
        ip_pkt=rep_ip,
        icmp_pkt=controller_env.ICMP(0, controller_env.Echo(0x1234, 2, PAYLOAD), code=0),
    )
    assert not app.icmp_sessions.should_send_flow_to_ai(DPID, rep_flow.match, now=120.2)

    mac_snapshot = dict(app.mac_to_port[DPID])
    outs_before = len(dp.packet_outs)
    for i in range(1, 6):
        clock[0] = 120.2 + i * 0.1
        res = controller_env.send_packet(
            app,
            dp,
            MAC_B,
            MAC_A,
            2,
            ip_pkt=rep_ip,
            icmp_pkt=controller_env.ICMP(0, controller_env.Echo(0x1234, 2, PAYLOAD), code=0),
        )
        assert res == "OFPR_ACTION"
        if i == 1:
            assert app.icmp_sessions.should_send_flow_to_ai(DPID, rep_flow.match, now=clock[0])
        if i < 5:
            assert _has_controller_tap(rep_flow.actions, controller_env.ofproto)

    assert app.mac_to_port[DPID] == mac_snapshot
    assert len(dp.packet_outs) == outs_before
    modify_mods = [
        m for m in dp.flow_mods if m.command == controller_env.ofproto.OFPFC_MODIFY_STRICT
    ]
    assert len(modify_mods) == 1
    assert modify_mods[0].cookie_mask == 0
    assert not _has_controller_tap(rep_flow.actions, controller_env.ofproto)
    assert [a.port for a in rep_flow.actions] == [1]
    assert (
        controller_env.send_packet(
            app,
            dp,
            MAC_B,
            MAC_A,
            2,
            ip_pkt=rep_ip,
            icmp_pkt=controller_env.ICMP(0, controller_env.Echo(0x1234, 2, PAYLOAD), code=0),
        )
        == "FORWARDED"
    )


def test_echo_request_backlog_128_strips_controller_tap(controller_env):
    app, dp = controller_env.make_app()
    req_ip = controller_env.IPv4(src=ATTACKER, dst=VICTIM, proto=1)

    assert (
        controller_env.send_packet(
            app,
            dp,
            MAC_A,
            MAC_B,
            1,
            ip_pkt=req_ip,
            icmp_pkt=controller_env.ICMP(8, controller_env.Echo(0x4444, 1, b"P" * 64), code=0),
        )
        == "OFPR_NO_MATCH"
    )
    req_flow = dp.match_packet(
        {
            "eth_type": ETH_TYPE_IPV4,
            "ipv4_src": ATTACKER,
            "ipv4_dst": VICTIM,
            "ip_proto": 1,
            "icmpv4_type": 8,
            "icmpv4_code": 0,
        }
    )
    assert _has_controller_tap(req_flow.actions, controller_env.ofproto)

    for seq in range(2, 129):
        assert (
            controller_env.send_packet(
                app,
                dp,
                MAC_A,
                MAC_B,
                1,
                ip_pkt=req_ip,
                icmp_pkt=controller_env.ICMP(8, controller_env.Echo(0x4444, seq, b"P" * 64), code=0),
            )
            == "OFPR_ACTION"
        )

    assert not _has_controller_tap(req_flow.actions, controller_env.ofproto)
    assert [a.port for a in req_flow.actions] == [2]
    assert (
        controller_env.send_packet(
            app,
            dp,
            MAC_A,
            MAC_B,
            1,
            ip_pkt=req_ip,
            icmp_pkt=controller_env.ICMP(8, controller_env.Echo(0x4444, 129, b"P" * 64), code=0),
        )
        == "FORWARDED"
    )


def test_role_reversal_and_tcp_flood_are_never_exempt(controller_env, monkeypatch):
    app, dp = controller_env.make_app()
    spawned = []
    monkeypatch.setattr(
        controller_env.module.hub,
        "spawn",
        lambda fn, *args: spawned.append((fn, args)),
    )

    controller_env.send_packet(
        app,
        dp,
        MAC_A,
        MAC_B,
        1,
        ip_pkt=controller_env.IPv4(src=ATTACKER, dst=VICTIM, proto=1),
        icmp_pkt=controller_env.ICMP(8, controller_env.Echo(0x1111, 1, PAYLOAD), code=0),
    )
    controller_env.send_packet(
        app,
        dp,
        MAC_B,
        MAC_A,
        2,
        ip_pkt=controller_env.IPv4(src=VICTIM, dst=ATTACKER, proto=1),
        icmp_pkt=controller_env.ICMP(0, controller_env.Echo(0x1111, 1, PAYLOAD), code=0),
    )

    controller_env.send_packet(
        app,
        dp,
        MAC_B,
        MAC_A,
        2,
        ip_pkt=controller_env.IPv4(src=VICTIM, dst=ATTACKER, proto=1),
        icmp_pkt=controller_env.ICMP(8, controller_env.Echo(0x2222, 1, PAYLOAD), code=0),
    )
    controller_env.send_packet(
        app,
        dp,
        MAC_B,
        MAC_A,
        2,
        ip_pkt=controller_env.IPv4(src=VICTIM, dst=ATTACKER, proto=6),
        tcp_pkt=controller_env.TCP(src_port=5555, dst_port=80, bits=0x02),
    )

    stats = [
        types.SimpleNamespace(
            priority=10,
            match=controller_env.parser.OFPMatch(
                eth_type=ETH_TYPE_IPV4, ipv4_src=VICTIM, ipv4_dst=ATTACKER, ip_proto=1
            ),
            cookie=encode_icmp_cookie(0, 0, is_frag=True),
            packet_count=200,
            byte_count=12000000,
            duration_sec=5,
            duration_nsec=0,
        ),
        types.SimpleNamespace(
            priority=10,
            match=controller_env.parser.OFPMatch(
                eth_type=ETH_TYPE_IPV4,
                ipv4_src=VICTIM,
                ipv4_dst=ATTACKER,
                ip_proto=1,
                icmpv4_type=8,
                icmpv4_code=0,
            ),
            cookie=encode_icmp_cookie(8, 0, is_frag=False),
            packet_count=200,
            byte_count=12000000,
            duration_sec=5,
            duration_nsec=0,
        ),
        types.SimpleNamespace(
            priority=10,
            match=controller_env.parser.OFPMatch(
                eth_type=ETH_TYPE_IPV4,
                ipv4_src=VICTIM,
                ipv4_dst=ATTACKER,
                ip_proto=6,
                tcp_dst=80,
            ),
            cookie=0,
            packet_count=200,
            byte_count=12000,
            duration_sec=5,
            duration_nsec=0,
        ),
    ]
    controller_env.stats_reply(app, dp, stats)
    assert len(spawned) == 3


def test_2050_random_dst_ips_and_malformed_echo_keep_metadata_and_drop_valid(
    controller_env, monkeypatch
):
    app, dp = controller_env.make_app()
    spawned = []
    monkeypatch.setattr(
        controller_env.module.hub,
        "spawn",
        lambda fn, *args: spawned.append((fn, args)),
    )

    controller_env.send_packet(
        app,
        dp,
        MAC_A,
        MAC_B,
        1,
        ip_pkt=controller_env.IPv4(src=ATTACKER, dst=VICTIM, proto=1),
        icmp_pkt=controller_env.ICMP(8, controller_env.Echo(0x7777, 1, PAYLOAD), code=0),
    )
    for i in range(2050):
        dst_ip = f"10.{(i >> 8) & 0xFF}.{i & 0xFF}.9"
        app.icmp_sessions.observe_request(
            controller_env.module.EchoPacket(
                DPID, FLOODER, dst_ip, 0x8888, i, b"Z" * 32
            ),
            now=10.0 + i * 0.001,
        )

    controller_env.send_packet(
        app,
        dp,
        MAC_B,
        MAC_A,
        2,
        ip_pkt=controller_env.IPv4(src=VICTIM, dst=ATTACKER, proto=1),
        icmp_pkt=controller_env.ICMP(0, controller_env.Echo(0x7777, 1, PAYLOAD), code=0),
    )
    assert not app.icmp_sessions.should_send_flow_to_ai(
        DPID,
        {
            "eth_type": ETH_TYPE_IPV4,
            "ipv4_src": VICTIM,
            "ipv4_dst": ATTACKER,
            "ip_proto": 1,
            "icmpv4_type": 0,
            "icmpv4_code": 0,
        },
    )

    # Malformed Echo 1: type=0, code=0, non-echo payload (revokes B -> A type=0 exemption!)
    controller_env.send_packet(
        app,
        dp,
        MAC_B,
        MAC_A,
        2,
        ip_pkt=controller_env.IPv4(src=VICTIM, dst=ATTACKER, proto=1),
        icmp_pkt=controller_env.ICMP(0, b"malformed-raw-payload", code=0),
    )
    malformed_flow = dp.match_packet(
        {
            "eth_type": ETH_TYPE_IPV4,
            "ipv4_src": VICTIM,
            "ipv4_dst": ATTACKER,
            "ip_proto": 1,
            "icmpv4_type": 0,
            "icmpv4_code": 0,
        }
    )
    assert malformed_flow is not None
    assert decode_icmp_cookie(malformed_flow.cookie) == (0, 0, False)

    # Malformed Echo 2: type=0, code=5
    controller_env.send_packet(
        app,
        dp,
        MAC_B,
        MAC_A,
        2,
        ip_pkt=controller_env.IPv4(src=VICTIM, dst=ATTACKER, proto=1),
        icmp_pkt=controller_env.ICMP(0, controller_env.Echo(0x7777, 2, b"bad"), code=5),
    )
    malformed_code_flow = dp.match_packet(
        {
            "eth_type": ETH_TYPE_IPV4,
            "ipv4_src": VICTIM,
            "ipv4_dst": ATTACKER,
            "ip_proto": 1,
            "icmpv4_type": 0,
            "icmpv4_code": 5,
        }
    )
    assert malformed_code_flow is not None
    assert malformed_code_flow.priority == 15
    assert decode_icmp_cookie(malformed_code_flow.cookie) == (0, 5, False)

    controller_env.stats_reply(
        app,
        dp,
        [
            types.SimpleNamespace(
                priority=malformed_flow.priority,
                match=malformed_flow.match,
                cookie=malformed_flow.cookie,
                packet_count=50,
                byte_count=5000,
                duration_sec=5,
                duration_nsec=0,
            ),
            types.SimpleNamespace(
                priority=malformed_code_flow.priority,
                match=malformed_code_flow.match,
                cookie=malformed_code_flow.cookie,
                packet_count=50,
                byte_count=5000,
                duration_sec=5,
                duration_nsec=0,
            ),
        ],
    )
    assert len(spawned) == 2
    for _, args in spawned:
        assert build_narrow_drop_match(args[2]) is not None


def test_type3_and_type11_use_priority_15_and_are_not_blocked_by_echo_drop(
    controller_env, monkeypatch
):
    app, dp = controller_env.make_app()
    spawned = []
    monkeypatch.setattr(
        controller_env.module.hub,
        "spawn",
        lambda fn, *args: spawned.append((fn, args)),
    )

    for icmp_type, icmp_code in ((3, 1), (11, 0)):
        controller_env.send_packet(
            app,
            dp,
            MAC_A,
            MAC_B,
            1,
            ip_pkt=controller_env.IPv4(src=ATTACKER, dst=VICTIM, proto=1),
            icmp_pkt=controller_env.ICMP(icmp_type, b"err-payload", code=icmp_code),
        )
        flow = dp.match_packet(
            {
                "eth_type": ETH_TYPE_IPV4,
                "ipv4_src": ATTACKER,
                "ipv4_dst": VICTIM,
                "ip_proto": 1,
                "icmpv4_type": icmp_type,
                "icmpv4_code": icmp_code,
            }
        )
        assert flow is not None
        assert flow.priority == 15
        assert decode_icmp_cookie(flow.cookie) == (icmp_type, icmp_code, False)
        assert not _has_controller_tap(flow.actions, controller_env.ofproto)

    dp.send_msg(
        controller_env.parser.OFPFlowMod(
            datapath=dp,
            priority=40000,
            hard_timeout=60,
            match=controller_env.parser.OFPMatch(
                eth_type=ETH_TYPE_IPV4,
                ipv4_src=ATTACKER,
                ipv4_dst=VICTIM,
                ip_proto=1,
                icmpv4_type=8,
                icmpv4_code=0,
            ),
            instructions=[
                controller_env.parser.OFPInstructionActions(
                    controller_env.ofproto.OFPIT_APPLY_ACTIONS, []
                )
            ],
        )
    )
    assert (
        controller_env.send_packet(
            app,
            dp,
            MAC_A,
            MAC_B,
            1,
            ip_pkt=controller_env.IPv4(src=ATTACKER, dst=VICTIM, proto=1),
            icmp_pkt=controller_env.ICMP(3, b"err-payload", code=1),
        )
        == "FORWARDED"
    )
    assert (
        controller_env.send_packet(
            app,
            dp,
            MAC_A,
            MAC_B,
            1,
            ip_pkt=controller_env.IPv4(src=ATTACKER, dst=VICTIM, proto=1),
            icmp_pkt=controller_env.ICMP(11, b"err-payload", code=0),
        )
        == "FORWARDED"
    )

    controller_env.stats_reply(
        app,
        dp,
        [
            types.SimpleNamespace(
                priority=15,
                match=controller_env.parser.OFPMatch(
                    eth_type=ETH_TYPE_IPV4,
                    ipv4_src=ATTACKER,
                    ipv4_dst=VICTIM,
                    ip_proto=1,
                    icmpv4_type=3,
                    icmpv4_code=1,
                ),
                cookie=encode_icmp_cookie(3, 1, False),
                packet_count=30,
                byte_count=3000,
                duration_sec=5,
                duration_nsec=0,
            ),
            types.SimpleNamespace(
                priority=15,
                match=controller_env.parser.OFPMatch(
                    eth_type=ETH_TYPE_IPV4,
                    ipv4_src=ATTACKER,
                    ipv4_dst=VICTIM,
                    ip_proto=1,
                    icmpv4_type=11,
                    icmpv4_code=0,
                ),
                cookie=encode_icmp_cookie(11, 0, False),
                packet_count=30,
                byte_count=3000,
                duration_sec=5,
                duration_nsec=0,
            ),
        ],
    )
    assert len(spawned) == 2


def test_tier2_slow_icmp_narrow_drop_frag_block_cookie_failclosed_and_flow_removed(
    controller_env, monkeypatch
):
    app, dp = controller_env.make_app()
    spawned = []
    monkeypatch.setattr(
        controller_env.module.hub,
        "spawn",
        lambda fn, *args: spawned.append((fn, args)),
    )

    # 1) Unfragmented -> Frag 1 installs fragmented priority=10 flow and removes exact (8,0) rule.
    controller_env.send_packet(
        app,
        dp,
        MAC_A,
        MAC_B,
        1,
        ip_pkt=controller_env.IPv4(src=ATTACKER, dst=VICTIM, proto=1),
        icmp_pkt=controller_env.ICMP(8, controller_env.Echo(0x1, 1, b"abc"), code=0),
    )
    assert any(
        f.priority == 10 and f.match.get("icmpv4_type") == 8 for f in dp.flow_table
    )
    controller_env.send_packet(
        app,
        dp,
        MAC_A,
        MAC_B,
        1,
        ip_pkt=controller_env.IPv4(
            src=ATTACKER, dst=VICTIM, proto=1, flags=0x1, offset=0, identification=77
        ),
        icmp_pkt=controller_env.ICMP(8, controller_env.Echo(0x1, 2, b"abc"), code=0),
    )
    assert not any(
        f.priority == 10 and f.match.get("icmpv4_type") == 8 for f in dp.flow_table
    )
    assert any(
        f.priority == 10 and "icmpv4_type" not in f.match for f in dp.flow_table
    )

    # 2) _is_flow_exempt_from_ai must fail closed when cookie=0 and ICMP type/code are absent!
    app.icmp_sessions.observe_request(
        controller_env.module.EchoPacket(DPID, ATTACKER, "10.0.0.55", 0x9, 1, b"x"),
        now=1.0,
    )
    app.icmp_sessions.classify_reply(
        controller_env.module.EchoPacket(DPID, "10.0.0.55", ATTACKER, 0x9, 1, b"x"),
        now=1.1,
    )
    slow_match_with_cookie = controller_env.parser.OFPMatch(
        eth_type=ETH_TYPE_IPV4, ipv4_src=ATTACKER, ipv4_dst=VICTIM, ip_proto=1
    )
    slow_match_missing_meta = controller_env.parser.OFPMatch(
        eth_type=ETH_TYPE_IPV4, ipv4_src="10.0.0.55", ipv4_dst=ATTACKER, ip_proto=1
    )
    assert not app._is_flow_exempt_from_ai(DPID, slow_match_missing_meta, None, now=1.2)

    # 3) Tier 2 slow fragmented ICMP emits priority=45000 narrow Drop AND blocks/deletes frag flow!
    controller_env.stats_reply(
        app,
        dp,
        [
            types.SimpleNamespace(
                priority=10,
                match=slow_match_with_cookie,
                cookie=encode_icmp_cookie(8, 0, True),
                packet_count=40,
                byte_count=1600,
                duration_sec=40,
                duration_nsec=0,
            ),
            types.SimpleNamespace(
                priority=10,
                match=slow_match_missing_meta,
                cookie=0,
                packet_count=40,
                byte_count=1600,
                duration_sec=40,
                duration_nsec=0,
            ),
        ],
    )
    drops_45000 = [m for m in dp.flow_mods if m.priority == 45000]
    assert len(drops_45000) == 1
    assert dict(drops_45000[0].match.items()) == {
        "eth_type": ETH_TYPE_IPV4,
        "ipv4_src": ATTACKER,
        "ipv4_dst": VICTIM,
        "ip_proto": 1,
        "icmpv4_type": 8,
        "icmpv4_code": 0,
    }
    assert (DPID, ATTACKER, VICTIM, 8, 0) in app.blocked_frag_icmp
    assert (
        dp.match_packet(
            {
                "eth_type": ETH_TYPE_IPV4,
                "ipv4_src": ATTACKER,
                "ipv4_dst": VICTIM,
                "ip_proto": 1,
            }
        )
        is None
    )
    # Subsequent Frag 2..N from ATTACKER -> VICTIM must be dropped, not forwarded!
    outs_before_frag2 = len(dp.packet_outs)
    controller_env.send_packet(
        app,
        dp,
        MAC_A,
        MAC_B,
        1,
        ip_pkt=controller_env.IPv4(
            src=ATTACKER, dst=VICTIM, proto=1, flags=0x0, offset=185, identification=78
        ),
        icmp_pkt=None,
    )
    assert len(dp.packet_outs) == outs_before_frag2

    # 4) Re-installing a tapped flow resets stale _tap_violation_counts.
    tap_match = controller_env.parser.OFPMatch(
        eth_type=ETH_TYPE_IPV4,
        ipv4_src=VICTIM,
        ipv4_dst=ATTACKER,
        ip_proto=1,
        icmpv4_type=0,
        icmpv4_code=0,
    )
    tap_flow_id = (DPID, tuple(sorted(tap_match.items())))
    app._tap_violation_counts[tap_flow_id] = 3
    app._install_icmp_flow(
        dp,
        10,
        tap_match,
        tap_flow_id,
        1,
        encode_icmp_cookie(0, 0, False),
        wants_tap=True,
        strip_now=False,
        reset_violations=True,
    )
    assert tap_flow_id not in app._tap_violation_counts

    # 5) EventOFPFlowRemoved cleans flow_history, _tap_violation_counts, and _active_frag_flows.
    frag_flow_id = (DPID, tuple(sorted(slow_match_with_cookie.items())))
    app.flow_history[frag_flow_id] = (1600, 40, 40.0)
    app._tap_violation_counts[frag_flow_id] = 3
    app._tap_stripped_flows[frag_flow_id] = True
    app._active_frag_flows[(DPID, ATTACKER, VICTIM)] = (
        slow_match_with_cookie,
        8,
        0,
        encode_icmp_cookie(8, 0, True),
    )
    app._flow_removed_handler(
        types.SimpleNamespace(
            msg=types.SimpleNamespace(datapath=dp, match=slow_match_with_cookie)
        )
    )
    assert frag_flow_id not in app.flow_history
    assert frag_flow_id not in app._tap_violation_counts
    assert frag_flow_id not in app._tap_stripped_flows
    assert (DPID, ATTACKER, VICTIM) not in app._active_frag_flows


def test_non_mapping_ofpmatch_stats_reply_exempts_verified_reply_flows(
    controller_env, monkeypatch
):
    """Simulate real Ryu 4.34 OFPMatch (non-Mapping) through _flow_stats_reply_handler."""
    assert not isinstance(controller_env.parser.OFPMatch(), Mapping)

    app, dp = controller_env.make_app()
    spawned = []
    monkeypatch.setattr(
        controller_env.module.hub,
        "spawn",
        lambda fn, *args: spawned.append((fn, args)),
    )

    # 1) Unfragmented ping: request + verified reply -> exact (0, 0) reply flow
    controller_env.send_packet(
        app,
        dp,
        MAC_A,
        MAC_B,
        1,
        ip_pkt=controller_env.IPv4(src=ATTACKER, dst=VICTIM, proto=1),
        icmp_pkt=controller_env.ICMP(8, controller_env.Echo(0x5151, 1, b"small-ping"), code=0),
    )
    controller_env.send_packet(
        app,
        dp,
        MAC_B,
        MAC_A,
        2,
        ip_pkt=controller_env.IPv4(src=VICTIM, dst=ATTACKER, proto=1),
        icmp_pkt=controller_env.ICMP(0, controller_env.Echo(0x5151, 1, b"small-ping"), code=0),
    )
    unfrag_req_flow = dp.match_packet(
        {
            "eth_type": ETH_TYPE_IPV4,
            "ipv4_src": ATTACKER,
            "ipv4_dst": VICTIM,
            "ip_proto": 1,
            "icmpv4_type": 8,
            "icmpv4_code": 0,
        }
    )
    unfrag_rep_flow = dp.match_packet(
        {
            "eth_type": ETH_TYPE_IPV4,
            "ipv4_src": VICTIM,
            "ipv4_dst": ATTACKER,
            "ip_proto": 1,
            "icmpv4_type": 0,
            "icmpv4_code": 0,
        }
    )
    assert unfrag_req_flow is not None and not isinstance(unfrag_req_flow.match, Mapping)
    assert unfrag_rep_flow is not None and not isinstance(unfrag_rep_flow.match, Mapping)

    # Direct _is_flow_exempt_from_ai call with raw non-Mapping OFPMatch also exempts reply.
    import time as _time
    assert app._is_flow_exempt_from_ai(
        DPID, unfrag_rep_flow.match, decode_icmp_cookie(unfrag_rep_flow.cookie), now=_time.monotonic()
    )
    assert not app._is_flow_exempt_from_ai(
        DPID, unfrag_rep_flow.match, decode_icmp_cookie(unfrag_rep_flow.cookie), now=1e12
    )

    controller_env.stats_reply(
        app,
        dp,
        [
            types.SimpleNamespace(
                priority=unfrag_req_flow.priority,
                match=unfrag_req_flow.match,
                cookie=unfrag_req_flow.cookie,
                packet_count=50,
                byte_count=5000,
                duration_sec=5,
                duration_nsec=0,
            ),
            types.SimpleNamespace(
                priority=unfrag_rep_flow.priority,
                match=unfrag_rep_flow.match,
                cookie=unfrag_rep_flow.cookie,
                packet_count=50,
                byte_count=5000,
                duration_sec=5,
                duration_nsec=0,
            ),
        ],
    )
    assert len(spawned) == 1
    assert type(spawned[0][1][2]) is dict
    assert spawned[0][1][2]["ipv4_src"] == ATTACKER
    assert spawned[0][1][2]["icmpv4_type"] == 8

    # 2) Fragmented 60KB ping: reply flow has no type/code in FakeOFPMatch, is_frag=True cookie
    app2, dp2 = controller_env.make_app()
    spawned.clear()
    controller_env.send_packet(
        app2,
        dp2,
        MAC_A,
        MAC_B,
        1,
        ip_pkt=controller_env.IPv4(
            src=ATTACKER, dst=VICTIM, proto=1, flags=0x1, offset=0, identification=3003
        ),
        icmp_pkt=controller_env.ICMP(8, controller_env.Echo(0x6161, 1, PAYLOAD[:1472]), code=0),
    )
    controller_env.send_packet(
        app2,
        dp2,
        MAC_B,
        MAC_A,
        2,
        ip_pkt=controller_env.IPv4(
            src=VICTIM, dst=ATTACKER, proto=1, flags=0x1, offset=0, identification=4004
        ),
        icmp_pkt=controller_env.ICMP(0, controller_env.Echo(0x6161, 1, PAYLOAD[:1472]), code=0),
    )
    frag_req_flow = dp2.match_packet(
        {"eth_type": ETH_TYPE_IPV4, "ipv4_src": ATTACKER, "ipv4_dst": VICTIM, "ip_proto": 1}
    )
    frag_rep_flow = dp2.match_packet(
        {"eth_type": ETH_TYPE_IPV4, "ipv4_src": VICTIM, "ipv4_dst": ATTACKER, "ip_proto": 1}
    )
    assert frag_req_flow is not None and not isinstance(frag_req_flow.match, Mapping)
    assert frag_rep_flow is not None and not isinstance(frag_rep_flow.match, Mapping)
    assert "icmpv4_type" not in frag_rep_flow.match

    controller_env.stats_reply(
        app2,
        dp2,
        [
            types.SimpleNamespace(
                priority=frag_req_flow.priority,
                match=frag_req_flow.match,
                cookie=frag_req_flow.cookie,
                packet_count=50,
                byte_count=75000,
                duration_sec=5,
                duration_nsec=0,
            ),
            types.SimpleNamespace(
                priority=frag_rep_flow.priority,
                match=frag_rep_flow.match,
                cookie=frag_rep_flow.cookie,
                packet_count=50,
                byte_count=75000,
                duration_sec=5,
                duration_nsec=0,
            ),
        ],
    )
    assert len(spawned) == 1
    assert type(spawned[0][1][2]) is dict
    assert spawned[0][1][2]["ipv4_src"] == ATTACKER
    assert spawned[0][1][2]["icmpv4_type"] == 8


# === Scheme A + Scheme B: OVS upcall reorder resilience & Fail-Closed settlement tests ===


def test_controller_tap_action_order_puts_controller_before_out_port(controller_env):
    """Scheme B: tapped ICMP flows MUST emit [CONTROLLER:1600, OUTPUT(out_port)]."""
    app, dp = controller_env.make_app()
    ofproto = controller_env.ofproto

    # 1) Unfragmented Request (A -> B, out_port=2) & Reply (B -> A, out_port=1)
    controller_env.send_packet(
        app,
        dp,
        MAC_A,
        MAC_B,
        1,
        ip_pkt=controller_env.IPv4(src=ATTACKER, dst=VICTIM, proto=1),
        icmp_pkt=controller_env.ICMP(8, controller_env.Echo(0x1010, 1, b"small"), code=0),
    )
    controller_env.send_packet(
        app,
        dp,
        MAC_B,
        MAC_A,
        2,
        ip_pkt=controller_env.IPv4(src=VICTIM, dst=ATTACKER, proto=1),
        icmp_pkt=controller_env.ICMP(0, controller_env.Echo(0x1010, 1, b"small"), code=0),
    )
    req_flow = dp.match_packet(
        {
            "eth_type": ETH_TYPE_IPV4,
            "ipv4_src": ATTACKER,
            "ipv4_dst": VICTIM,
            "ip_proto": 1,
            "icmpv4_type": 8,
            "icmpv4_code": 0,
        }
    )
    rep_flow = dp.match_packet(
        {
            "eth_type": ETH_TYPE_IPV4,
            "ipv4_src": VICTIM,
            "ipv4_dst": ATTACKER,
            "ip_proto": 1,
            "icmpv4_type": 0,
            "icmpv4_code": 0,
        }
    )
    assert [(a.port, a.max_len) for a in req_flow.actions] == [
        (ofproto.OFPP_CONTROLLER, 1600),
        (2, 0),
    ]
    assert [(a.port, a.max_len) for a in rep_flow.actions] == [
        (ofproto.OFPP_CONTROLLER, 1600),
        (1, 0),
    ]

    # 2) Fragmented Request & Reply flows also keep [CONTROLLER:1600, OUTPUT(out_port)]
    app2, dp2 = controller_env.make_app()
    controller_env.send_packet(
        app2,
        dp2,
        MAC_A,
        MAC_B,
        1,
        ip_pkt=controller_env.IPv4(
            src=ATTACKER, dst=VICTIM, proto=1, flags=0x1, offset=0, identification=9001
        ),
        icmp_pkt=controller_env.ICMP(8, controller_env.Echo(0x2020, 1, PAYLOAD[:1472]), code=0),
    )
    controller_env.send_packet(
        app2,
        dp2,
        MAC_B,
        MAC_A,
        2,
        ip_pkt=controller_env.IPv4(
            src=VICTIM, dst=ATTACKER, proto=1, flags=0x1, offset=0, identification=9002
        ),
        icmp_pkt=controller_env.ICMP(0, controller_env.Echo(0x2020, 1, PAYLOAD[:1472]), code=0),
    )
    frag_req = dp2.match_packet(
        {"eth_type": ETH_TYPE_IPV4, "ipv4_src": ATTACKER, "ipv4_dst": VICTIM, "ip_proto": 1}
    )
    frag_rep = dp2.match_packet(
        {"eth_type": ETH_TYPE_IPV4, "ipv4_src": VICTIM, "ipv4_dst": ATTACKER, "ip_proto": 1}
    )
    assert [(a.port, a.max_len) for a in frag_req.actions] == [
        (ofproto.OFPP_CONTROLLER, 1600),
        (2, 0),
    ]
    assert [(a.port, a.max_len) for a in frag_rep.actions] == [
        (ofproto.OFPP_CONTROLLER, 1600),
        (1, 0),
    ]


def test_ovs_reordered_hping3_role_reversal_zero_false_positive_and_zero_backlog_leak(
    controller_env, monkeypatch
):
    """Simulate 50 unfragmented hping3 pairs (with role reversal) and 10 early-reply races (0.2ms)."""
    clock = [500.0]
    monkeypatch.setattr(controller_env.module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr("icmp_sessions.time.monotonic", lambda: clock[0])

    app, dp = controller_env.make_app()
    spawned = []
    monkeypatch.setattr(
        controller_env.module.hub,
        "spawn",
        lambda fn, *args: spawned.append((fn, args)),
    )

    # Role reversal setup: Victim B also sends Echo Requests (B -> A type=8) concurrently.
    controller_env.send_packet(
        app,
        dp,
        MAC_B,
        MAC_A,
        2,
        ip_pkt=controller_env.IPv4(src=VICTIM, dst=ATTACKER, proto=1),
        icmp_pkt=controller_env.ICMP(8, controller_env.Echo(0xBBBB, 1, b"rev-req"), code=0),
    )
    clock[0] += 0.001
    controller_env.send_packet(
        app,
        dp,
        MAC_A,
        MAC_B,
        1,
        ip_pkt=controller_env.IPv4(src=ATTACKER, dst=VICTIM, proto=1),
        icmp_pkt=controller_env.ICMP(0, controller_env.Echo(0xBBBB, 1, b"rev-req"), code=0),
    )

    # 50 pairs of unfragmented hping3 A -> B (type=8) and B -> A (type=0) at ~100 pps (10 ms spacing).
    # 10 pairs (every 5th) arrive reordered: Reply hits Ryu 0.2 ms BEFORE Request!
    reordered_seqs = {seq for seq in range(1, 51) if seq % 5 == 0}
    assert len(reordered_seqs) == 10

    for seq in range(1, 51):
        clock[0] += 0.010
        payload = f"hping3-pkt-{seq}".encode("ascii")
        req_ip = controller_env.IPv4(src=ATTACKER, dst=VICTIM, proto=1)
        req_icmp = controller_env.ICMP(8, controller_env.Echo(0xAAAA, seq, payload), code=0)
        rep_ip = controller_env.IPv4(src=VICTIM, dst=ATTACKER, proto=1)
        rep_icmp = controller_env.ICMP(0, controller_env.Echo(0xAAAA, seq, payload), code=0)

        if seq in reordered_seqs:
            # Reply arrives 0.2 ms before Request (matches real OVS 2.13.8 s3_ofp.pcap race).
            controller_env.send_packet(app, dp, MAC_B, MAC_A, 2, ip_pkt=rep_ip, icmp_pkt=rep_icmp)
            clock[0] += 0.0002
            controller_env.send_packet(app, dp, MAC_A, MAC_B, 1, ip_pkt=req_ip, icmp_pkt=req_icmp)
        else:
            controller_env.send_packet(app, dp, MAC_A, MAC_B, 1, ip_pkt=req_ip, icmp_pkt=req_icmp)
            clock[0] += 0.0002
            controller_env.send_packet(app, dp, MAC_B, MAC_A, 2, ip_pkt=rep_ip, icmp_pkt=rep_icmp)

    # Zero tap stripping, zero session backlog leak, zero pending replies left.
    modify_mods = [
        m for m in dp.flow_mods if m.command == controller_env.ofproto.OFPFC_MODIFY_STRICT
    ]
    assert modify_mods == []
    assert app.icmp_sessions.active_unanswered_count(DPID, ATTACKER, VICTIM, now=clock[0]) == 0
    assert app.icmp_sessions.pending_reply_count == 0

    req_flow = dp.match_packet(
        {
            "eth_type": ETH_TYPE_IPV4,
            "ipv4_src": ATTACKER,
            "ipv4_dst": VICTIM,
            "ip_proto": 1,
            "icmpv4_type": 8,
            "icmpv4_code": 0,
        }
    )
    rep_flow = dp.match_packet(
        {
            "eth_type": ETH_TYPE_IPV4,
            "ipv4_src": VICTIM,
            "ipv4_dst": ATTACKER,
            "ip_proto": 1,
            "icmpv4_type": 0,
            "icmpv4_code": 0,
        }
    )
    assert req_flow is not None and _has_controller_tap(req_flow.actions, controller_env.ofproto)
    assert rep_flow is not None and _has_controller_tap(rep_flow.actions, controller_env.ofproto)
    assert app._tap_violation_counts == {}

    # FlowStats poll: Attacker type=8 goes to AI; Victim exact type=0 stays exempt (zero false block!).
    clock[0] += 0.050
    controller_env.stats_reply(
        app,
        dp,
        [
            types.SimpleNamespace(
                priority=req_flow.priority,
                match=req_flow.match,
                cookie=req_flow.cookie,
                packet_count=50,
                byte_count=5000,
                duration_sec=1,
                duration_nsec=0,
            ),
            types.SimpleNamespace(
                priority=rep_flow.priority,
                match=rep_flow.match,
                cookie=rep_flow.cookie,
                packet_count=50,
                byte_count=5000,
                duration_sec=1,
                duration_nsec=0,
            ),
        ],
    )
    assert len(spawned) == 1
    assert spawned[0][1][2]["ipv4_src"] == ATTACKER
    assert spawned[0][1][2]["icmpv4_type"] == 8


def test_forged_replies_silent_burst_wrong_id_seq_and_excess_reply_strip_tap_and_send_to_ai(
    controller_env, monkeypatch
):
    """Verify silent 5-pkt forged burst, wrong id/seq, and excess replies strip tap & hit /detect."""
    clock = [200.0]
    monkeypatch.setattr(controller_env.module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr("icmp_sessions.time.monotonic", lambda: clock[0])

    # (a) 5 forged replies with NO request, then complete silence -> _monitor settles & strips tap!
    app, dp = controller_env.make_app()
    spawned = []
    monkeypatch.setattr(
        controller_env.module.hub,
        "spawn",
        lambda fn, *args: spawned.append((fn, args)),
    )

    rep_ip = controller_env.IPv4(src=VICTIM, dst=ATTACKER, proto=1)
    for seq in range(1, 6):
        clock[0] += 0.0005
        controller_env.send_packet(
            app,
            dp,
            MAC_B,
            MAC_A,
            2,
            ip_pkt=rep_ip,
            icmp_pkt=controller_env.ICMP(0, controller_env.Echo(0x7001, seq, b"forged"), code=0),
        )

    rep_flow = dp.match_packet(
        {
            "eth_type": ETH_TYPE_IPV4,
            "ipv4_src": VICTIM,
            "ipv4_dst": ATTACKER,
            "ip_proto": 1,
            "icmpv4_type": 0,
            "icmpv4_code": 0,
        }
    )
    assert rep_flow is not None
    assert _has_controller_tap(rep_flow.actions, controller_env.ofproto)
    assert (DPID, VICTIM, ATTACKER) in app._active_reply_tap_flows

    # Advance > 20 ms while attacker stays silent, simulate one _monitor tick.
    clock[0] += 0.025
    monkeypatch.setattr(
        controller_env.module.hub,
        "sleep",
        lambda _sec: (_ for _ in ()).throw(StopIteration()),
    )
    with pytest.raises(StopIteration):
        app._monitor()

    assert not _has_controller_tap(rep_flow.actions, controller_env.ofproto)
    assert [a.port for a in rep_flow.actions] == [1]
    assert (DPID, VICTIM, ATTACKER) not in app._active_reply_tap_flows
    assert any(m.command == controller_env.ofproto.OFPFC_MODIFY_STRICT for m in dp.flow_mods)

    # Flow entry & counters are preserved -> FlowStats sends forged reply flow to /detect.
    controller_env.stats_reply(
        app,
        dp,
        [
            types.SimpleNamespace(
                priority=rep_flow.priority,
                match=rep_flow.match,
                cookie=rep_flow.cookie,
                packet_count=30,
                byte_count=3000,
                duration_sec=3,
                duration_nsec=0,
            )
        ],
    )
    assert len(spawned) == 1
    assert spawned[0][1][2]["ipv4_src"] == VICTIM
    assert spawned[0][1][2]["icmpv4_type"] == 0

    # (b) Wrong id/seq 5-pkt burst -> settled via _flow_stats_reply_handler, strips tap & sends to AI.
    app2, dp2 = controller_env.make_app()
    spawned.clear()
    clock[0] = 300.0
    controller_env.send_packet(
        app2,
        dp2,
        MAC_A,
        MAC_B,
        1,
        ip_pkt=controller_env.IPv4(src=ATTACKER, dst=VICTIM, proto=1),
        icmp_pkt=controller_env.ICMP(8, controller_env.Echo(0x8001, 1, b"real"), code=0),
    )
    for seq in range(10, 15):
        clock[0] += 0.0005
        controller_env.send_packet(
            app2,
            dp2,
            MAC_B,
            MAC_A,
            2,
            ip_pkt=rep_ip,
            icmp_pkt=controller_env.ICMP(0, controller_env.Echo(0x8002, seq, b"wrong-id"), code=0),
        )
    rep_flow2 = dp2.match_packet(
        {
            "eth_type": ETH_TYPE_IPV4,
            "ipv4_src": VICTIM,
            "ipv4_dst": ATTACKER,
            "ip_proto": 1,
            "icmpv4_type": 0,
            "icmpv4_code": 0,
        }
    )
    assert _has_controller_tap(rep_flow2.actions, controller_env.ofproto)
    clock[0] += 0.025
    controller_env.stats_reply(
        app2,
        dp2,
        [
            types.SimpleNamespace(
                priority=rep_flow2.priority,
                match=rep_flow2.match,
                cookie=rep_flow2.cookie,
                packet_count=30,
                byte_count=3000,
                duration_sec=3,
                duration_nsec=0,
            )
        ],
    )
    assert not _has_controller_tap(rep_flow2.actions, controller_env.ofproto)
    assert len(spawned) == 1
    assert spawned[0][1][2]["ipv4_src"] == VICTIM

    # (c) 5 EXCESS_REPLY packets strip tap immediately with ZERO delay (within 1 ms) and hit AI.
    app3, dp3 = controller_env.make_app()
    spawned.clear()
    clock[0] = 400.0
    controller_env.send_packet(
        app3,
        dp3,
        MAC_A,
        MAC_B,
        1,
        ip_pkt=controller_env.IPv4(src=ATTACKER, dst=VICTIM, proto=1),
        icmp_pkt=controller_env.ICMP(8, controller_env.Echo(0x9001, 1, b"once"), code=0),
    )
    clock[0] += 0.0001
    controller_env.send_packet(
        app3,
        dp3,
        MAC_B,
        MAC_A,
        2,
        ip_pkt=rep_ip,
        icmp_pkt=controller_env.ICMP(0, controller_env.Echo(0x9001, 1, b"once"), code=0),
    )
    rep_flow3 = dp3.match_packet(
        {
            "eth_type": ETH_TYPE_IPV4,
            "ipv4_src": VICTIM,
            "ipv4_dst": ATTACKER,
            "ip_proto": 1,
            "icmpv4_type": 0,
            "icmpv4_code": 0,
        }
    )
    assert _has_controller_tap(rep_flow3.actions, controller_env.ofproto)
    for _ in range(5):
        clock[0] += 0.0001
        controller_env.send_packet(
            app3,
            dp3,
            MAC_B,
            MAC_A,
            2,
            ip_pkt=rep_ip,
            icmp_pkt=controller_env.ICMP(0, controller_env.Echo(0x9001, 1, b"once"), code=0),
        )
    # Stripped immediately within < 1 ms (no 20 ms wait!)
    assert not _has_controller_tap(rep_flow3.actions, controller_env.ofproto)
    assert (DPID, VICTIM, ATTACKER) not in app3._active_reply_tap_flows
    controller_env.stats_reply(
        app3,
        dp3,
        [
            types.SimpleNamespace(
                priority=rep_flow3.priority,
                match=rep_flow3.match,
                cookie=rep_flow3.cookie,
                packet_count=30,
                byte_count=3000,
                duration_sec=3,
                duration_nsec=0,
            )
        ],
    )
    assert len(spawned) == 1
    assert spawned[0][1][2]["ipv4_src"] == VICTIM

    # (d) Cleanup of _active_reply_tap_flows on delete_flow and EventOFPFlowRemoved.
    app4, dp4 = controller_env.make_app()
    controller_env.send_packet(
        app4,
        dp4,
        MAC_B,
        MAC_A,
        2,
        ip_pkt=rep_ip,
        icmp_pkt=controller_env.ICMP(0, controller_env.Echo(0x9010, 1, b"x"), code=0),
    )
    assert (DPID, VICTIM, ATTACKER) in app4._active_reply_tap_flows
    rep_match4 = app4._active_reply_tap_flows[(DPID, VICTIM, ATTACKER)][0]
    app4.delete_flow(dp4, 10, rep_match4, strict=True)
    assert (DPID, VICTIM, ATTACKER) not in app4._active_reply_tap_flows

    controller_env.send_packet(
        app4,
        dp4,
        MAC_B,
        MAC_A,
        2,
        ip_pkt=rep_ip,
        icmp_pkt=controller_env.ICMP(0, controller_env.Echo(0x9010, 2, b"x"), code=0),
    )
    assert (DPID, VICTIM, ATTACKER) in app4._active_reply_tap_flows
    rep_match4 = app4._active_reply_tap_flows[(DPID, VICTIM, ATTACKER)][0]
    app4._flow_removed_handler(
        types.SimpleNamespace(msg=types.SimpleNamespace(datapath=dp4, match=rep_match4))
    )
    assert (DPID, VICTIM, ATTACKER) not in app4._active_reply_tap_flows
