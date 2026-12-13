"""Phase 3 tests: InSDN unidirectional canonicalization, 13-dim Biflow, silent gate, PSI drift, and robustness CLI."""

from __future__ import annotations

import importlib
import io
import json
from pathlib import Path
import sys
import threading
import types

import pytest

from sdn_ids.common.config import TrainingConfig, load_config
from sdn_ids.common.constants import (
    ETH_TYPE_IPV4,
    FEATURE_COLUMNS,
    FLOW_PRIORITY_NORMAL,
    IP_PROTO_TCP,
    IP_PROTO_UDP,
    MAX_TCP_PAYLOAD_BYTES,
)
from sdn_ids.common.logging import configure_logging
from sdn_ids.common.model_io import ModelBundle, load_model_bundle
from sdn_ids.controller.flow_stats import (
    ROLE_INITIATOR,
    ROLE_RESPONDER,
    BiflowCorrelator,
    match_flow_id,
)
from sdn_ids.inference.app import create_app
from sdn_ids.inference.drift import (
    DRIFT_STATE_ALERT,
    DRIFT_STATE_NONE,
    OnlineDriftDetector,
)


def test_insdn_unidirectional_inversion_canonicalization():
    """Verify Tot Fwd Pkts==0 and Tot Bwd Pkts>0 rows swap Fwd<->Bwd in-place and zero Down/Up Ratio."""
    import pandas as pd

    from sdn_ids.training.dataset import clean_insdn_dataframe

    raw = pd.DataFrame(
        [
            # Row 0: CICFlowMeter v3 inverted unidirectional flood (Fwd=0, Bwd=150)
            {
                "Flow Duration": 2_000_000.0,
                "Tot Fwd Pkts": 0.0,
                "TotLen Fwd Pkts": 0.0,
                "Flow Byts/s": 30000.0,
                "Flow Pkts/s": 75.0,
                "Pkt Len Mean": 400.0,
                "Tot Bwd Pkts": 150.0,
                "TotLen Bwd Pkts": 60000.0,
                "Fwd Pkt Len Mean": 0.0,
                "Bwd Pkt Len Mean": 400.0,
                "Fwd Pkts/s": 0.0,
                "Bwd Pkts/s": 75.0,
                "Down/Up Ratio": 99.0,
                "Label": "DDoS",
            },
            # Row 1: Normal bidirectional flow (Fwd=10, Bwd=20) -> must NOT be swapped
            {
                "Flow Duration": 1_000_000.0,
                "Tot Fwd Pkts": 10.0,
                "TotLen Fwd Pkts": 1000.0,
                "Flow Byts/s": 5000.0,
                "Flow Pkts/s": 30.0,
                "Pkt Len Mean": 166.67,
                "Tot Bwd Pkts": 20.0,
                "TotLen Bwd Pkts": 4000.0,
                "Fwd Pkt Len Mean": 100.0,
                "Bwd Pkt Len Mean": 200.0,
                "Fwd Pkts/s": 10.0,
                "Bwd Pkts/s": 20.0,
                "Down/Up Ratio": 2.0,
                "Label": "Normal",
            },
        ]
    )

    cleaned = clean_insdn_dataframe(raw)
    assert cleaned.attrs["unidirectional_canonicalized_rows"] == 1
    assert len(cleaned) == 2

    r0 = cleaned.iloc[0]
    assert r0["Tot Fwd Pkts"] == pytest.approx(150.0)
    assert r0["Tot Bwd Pkts"] == pytest.approx(0.0)
    assert r0["TotLen Fwd Pkts"] == pytest.approx(60000.0)
    assert r0["TotLen Bwd Pkts"] == pytest.approx(0.0)
    assert r0["Fwd Pkt Len Mean"] == pytest.approx(400.0)
    assert r0["Bwd Pkt Len Mean"] == pytest.approx(0.0)
    assert r0["Fwd Pkts/s"] == pytest.approx(75.0)
    assert r0["Bwd Pkts/s"] == pytest.approx(0.0)
    assert r0["Down/Up Ratio"] == pytest.approx(0.0)
    assert r0["Label"] == 1

    r1 = cleaned.iloc[1]
    assert r1["Tot Fwd Pkts"] == pytest.approx(10.0)
    assert r1["Tot Bwd Pkts"] == pytest.approx(20.0)
    assert r1["Down/Up Ratio"] == pytest.approx(2.0)
    assert r1["Label"] == 0


def _write_13dim_synthetic_insdn(data_dir: Path) -> None:
    import numpy as np
    import pandas as pd

    rng = np.random.RandomState(123)

    def _build_normal(n: int) -> pd.DataFrame:
        dur_us = rng.uniform(5_000_000.0, 25_000_000.0, size=n)
        dur_s = dur_us / 1e6
        p_fwd = np.floor(rng.uniform(15.0, 60.0, size=n))
        p_bwd = np.floor(p_fwd * rng.uniform(1.0, 3.0, size=n))
        fwd_mean = rng.uniform(150.0, 700.0, size=n)
        bwd_mean = rng.uniform(300.0, 1100.0, size=n)
        b_fwd = p_fwd * fwd_mean
        b_bwd = p_bwd * bwd_mean
        tot_p = p_fwd + p_bwd
        tot_b = b_fwd + b_bwd
        return pd.DataFrame(
            {
                "Flow Duration": dur_us,
                "Tot Fwd Pkts": p_fwd,
                "TotLen Fwd Pkts": b_fwd,
                "Flow Byts/s": tot_b / dur_s,
                "Flow Pkts/s": tot_p / dur_s,
                "Pkt Len Mean": tot_b / tot_p,
                "Tot Bwd Pkts": p_bwd,
                "TotLen Bwd Pkts": b_bwd,
                "Fwd Pkt Len Mean": fwd_mean,
                "Bwd Pkt Len Mean": bwd_mean,
                "Fwd Pkts/s": p_fwd / dur_s,
                "Bwd Pkts/s": p_bwd / dur_s,
                "Down/Up Ratio": np.floor(p_bwd / p_fwd),
                "Label": ["Normal"] * n,
            }
        )

    def _build_attack(n: int, label_name: str, invert_half: bool = False) -> pd.DataFrame:
        # Small-packet high-rate unidirectional flood (when stretched 10x by beta_pace,
        # duration > 30s, pkt_len < 60B, and rate drops into (0, 10) pps -> caught by Tier 2!)
        dur_us = rng.uniform(4_000_000.0, 6_000_000.0, size=n)
        dur_s = dur_us / 1e6
        p_atk = np.floor(rng.uniform(220.0, 350.0, size=n))
        atk_mean = rng.uniform(10.0, 35.0, size=n)
        b_atk = p_atk * atk_mean
        df = pd.DataFrame(
            {
                "Flow Duration": dur_us,
                "Tot Fwd Pkts": p_atk,
                "TotLen Fwd Pkts": b_atk,
                "Flow Byts/s": b_atk / dur_s,
                "Flow Pkts/s": p_atk / dur_s,
                "Pkt Len Mean": atk_mean,
                "Tot Bwd Pkts": np.zeros(n),
                "TotLen Bwd Pkts": np.zeros(n),
                "Fwd Pkt Len Mean": atk_mean,
                "Bwd Pkt Len Mean": np.zeros(n),
                "Fwd Pkts/s": p_atk / dur_s,
                "Bwd Pkts/s": np.zeros(n),
                "Down/Up Ratio": np.zeros(n),
                "Label": [label_name] * n,
            }
        )
        if invert_half:
            half = n // 2
            df.loc[: half - 1, "Tot Bwd Pkts"] = df.loc[: half - 1, "Tot Fwd Pkts"]
            df.loc[: half - 1, "TotLen Bwd Pkts"] = df.loc[: half - 1, "TotLen Fwd Pkts"]
            df.loc[: half - 1, "Bwd Pkt Len Mean"] = df.loc[: half - 1, "Fwd Pkt Len Mean"]
            df.loc[: half - 1, "Bwd Pkts/s"] = df.loc[: half - 1, "Fwd Pkts/s"]
            df.loc[: half - 1, "Tot Fwd Pkts"] = 0.0
            df.loc[: half - 1, "TotLen Fwd Pkts"] = 0.0
            df.loc[: half - 1, "Fwd Pkt Len Mean"] = 0.0
            df.loc[: half - 1, "Fwd Pkts/s"] = 0.0
        return df

    data_dir.mkdir(parents=True, exist_ok=True)
    _build_normal(80).to_csv(data_dir / "Normal_data.csv", index=False)
    _build_attack(80, "DDoS", invert_half=True).to_csv(data_dir / "OVS.csv", index=False)
    _build_attack(80, "Probe", invert_half=False).to_csv(
        data_dir / "metasploitable-2.csv", index=False
    )


def test_13dim_v2_training_drift_baseline_equivalence_plots_and_robustness(tmp_path):
    from sdn_ids.tools.evaluate_plots import evaluate_bundle_and_plot
    from sdn_ids.tools.robustness import evaluate_adversarial_robustness
    from sdn_ids.tools.robustness import main as robustness_cli_main
    from sdn_ids.training.artifacts import (
        export_model_artifacts,
        verify_booster_equivalence,
    )
    from sdn_ids.training.dataset import load_insdn_dataset
    from sdn_ids.training.pipeline import train_and_evaluate

    data_dir = tmp_path / "insdn"
    model_dir = tmp_path / "model"
    plot_dir = tmp_path / "plots"
    rob_dir = tmp_path / "robustness"

    _write_13dim_synthetic_insdn(data_dir)
    df = load_insdn_dataset(data_dir)
    assert len(df) == 240
    assert df.attrs["unidirectional_canonicalized_rows"] == 40
    assert int((df["Tot Fwd Pkts"] == 0).sum()) == 0

    train_cfg = TrainingConfig(random_state=42, n_estimators=40, learning_rate=0.1)
    result = train_and_evaluate(df, config=train_cfg)
    model_path, manifest_path = export_model_artifacts(result, model_dir)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "2.0"
    assert manifest["feature_columns"] == list(FEATURE_COLUMNS)
    assert manifest["threshold_suspect"] == pytest.approx(0.50)
    assert manifest["threshold_block"] == pytest.approx(0.85)
    assert manifest["dataset"]["unidirectional_canonicalized_rows"] == 40
    assert isinstance(manifest["drift_baseline"], dict)
    assert set(manifest["drift_baseline"]["features"].keys()) == set(FEATURE_COLUMNS)
    # Pre-SMOTE sample_count must match 70% of 240 = 168 (not resampled count!)
    assert manifest["drift_baseline"]["sample_count"] == 168

    max_diff = verify_booster_equivalence(
        result.classifier, manifest_path, result.splits.X_test, atol=1e-12
    )
    assert max_diff <= 1e-12

    plot_report = evaluate_bundle_and_plot(
        manifest_path=manifest_path,
        data_dir=data_dir,
        output_dir=plot_dir,
    )
    assert len(plot_report["plots"]) == 3
    for png in plot_report["plots"]:
        assert Path(png).is_file()

    # Run sdn-ids-robustness CLI & verify physical constraints + Tier 2 net evasion reduction
    rc = robustness_cli_main(
        [
            "--manifest",
            str(manifest_path),
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(rob_dir),
        ]
    )
    assert rc == 0
    rob_json = rob_dir / "robustness_report.json"
    rob_md = rob_dir / "robustness_report.md"
    assert rob_json.is_file()
    assert rob_md.is_file()

    rob_data = json.loads(rob_json.read_text(encoding="utf-8"))
    assert len(rob_data["grid_results"]) == 25
    for cell in rob_data["grid_results"]:
        # Physical payload ceiling (<= 1460 B/pkt) always respected, even at alpha_pad=512
        assert cell["max_fwd_pkt_len_mean"] <= MAX_TCP_PAYLOAD_BYTES + 1e-9
        assert cell["system_defense_evasion_rate"] <= cell["model_only_evasion_rate"] + 1e-12

    # At alpha_pad=0, beta_pace=10.0 (slow small-packet stretch: duration 40-60s > 30s, len < 60B, pps < 10),
    # Tier 2 slow-stealth heuristic intercepts stretched flows!
    slow_cell = next(
        c
        for c in rob_data["grid_results"]
        if c["alpha_pad"] == 0.0 and c["beta_pace"] == 10.0
    )
    assert slow_cell["tier2_intercept_rate"] > 0.5

    # Also test direct API with large base packet lengths (1300B + 512B -> clamped strictly to 1460B)
    bundle = load_model_bundle(manifest_path)
    assert bundle.schema_version == "2.0"
    assert bundle.drift_baseline is not None
    direct_report = evaluate_adversarial_robustness(
        manifest_path=manifest_path,
        data_dir=data_dir,
        output_dir=rob_dir,
        alpha_pad_grid=(0.0, 512.0, 2000.0),
        beta_pace_grid=(1.0, 10.0),
    )
    assert all(
        c["max_fwd_pkt_len_mean"] <= MAX_TCP_PAYLOAD_BYTES
        for c in direct_report["grid_results"]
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


class _StubDatapath:
    def __init__(self, dpid: int = 1):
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
            OFPMPF_REPLY_MORE=1,
        )
        self.ofproto_parser = types.SimpleNamespace(
            OFPMatch=_StubMatch,
            OFPActionOutput=lambda port, max_len=0: types.SimpleNamespace(
                port=port, max_len=max_len
            ),
            OFPInstructionActions=lambda t, a: types.SimpleNamespace(type=t, actions=list(a)),
            OFPFlowMod=lambda **kw: types.SimpleNamespace(**kw),
            OFPPacketOut=lambda **kw: types.SimpleNamespace(**kw),
            OFPSetConfig=lambda *a, **kw: types.SimpleNamespace(**kw),
        )

    def send_msg(self, msg):
        self.sent_msgs.append(msg)


@pytest.fixture
def phase3_ctrl_env(monkeypatch):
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
        def __init__(self, src, dst, ethertype=ETH_TYPE_IPV4):
            self.src = src
            self.dst = dst
            self.ethertype = ethertype

    class IPv4Pkt:
        def __init__(self, src, dst, proto):
            self.src = src
            self.dst = dst
            self.proto = proto

    class TCPPkt:
        def __init__(self, src_port, dst_port, bits):
            self.src_port = src_port
            self.dst_port = dst_port
            self.bits = bits

    class UDPPkt:
        def __init__(self, src_port, dst_port):
            self.src_port = src_port
            self.dst_port = dst_port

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
    udp_mod.udp = UDPPkt
    icmp_mod.icmp = type("ICMPPkt", (), {})
    icmp_mod.echo = type("EchoPkt", (), {})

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
            UDP=UDPPkt,
        )
    finally:
        sys.modules.pop("ids_ryu_app", None)
        sys.modules.pop("sdn_ids.controller.app", None)
        sys.modules.pop("sdn_ids.controller._of_backend", None)


def test_biflow_correlator_4tuple_pairing_l4_alignment_responder_exemption_and_fail_closed(
    phase3_ctrl_env,
):
    cfg = load_config(environ={"SDN_IDS_SECURITY__AUTH_MODE": "disabled"})
    app = phase3_ctrl_env.app_mod.Decoupled_IDS_App(config=cfg)
    dp = _StubDatapath(dpid=1)
    app.datapaths[1] = dp
    mac_a = "00:00:00:00:00:01"
    mac_b = "00:00:00:00:00:02"
    app.mac_to_port[1] = {mac_a: 1, mac_b: 2}

    enqueued = []
    app._enqueue_ai_detection = lambda dpid, feat, match, is_frag=False: (
        enqueued.append((dpid, feat, match, is_frag)) or True
    )

    # 1) TCP SYN from client 10.0.0.1:50001 -> server 10.0.0.2:80, then SYN+ACK reply from server
    app._packet_in_handler(
        types.SimpleNamespace(
            msg=types.SimpleNamespace(
                datapath=dp,
                buffer_id=dp.ofproto.OFP_NO_BUFFER,
                reason=0,
                match=_StubMatch(in_port=1),
                data={
                    phase3_ctrl_env.Eth: phase3_ctrl_env.Eth(mac_a, mac_b),
                    phase3_ctrl_env.IPv4: phase3_ctrl_env.IPv4("10.0.0.1", "10.0.0.2", IP_PROTO_TCP),
                    phase3_ctrl_env.TCP: phase3_ctrl_env.TCP(50001, 80, 0x02),
                },
            )
        )
    )
    app._packet_in_handler(
        types.SimpleNamespace(
            msg=types.SimpleNamespace(
                datapath=dp,
                buffer_id=dp.ofproto.OFP_NO_BUFFER,
                reason=0,
                match=_StubMatch(in_port=2),
                data={
                    phase3_ctrl_env.Eth: phase3_ctrl_env.Eth(mac_b, mac_a),
                    phase3_ctrl_env.IPv4: phase3_ctrl_env.IPv4("10.0.0.2", "10.0.0.1", IP_PROTO_TCP),
                    phase3_ctrl_env.TCP: phase3_ctrl_env.TCP(80, 50001, 0x12),
                },
            )
        )
    )

    # Verify installed OpenFlow rules remain strictly 4-tuple (NO tcp_src!)
    flow_mods = [m for m in dp.sent_msgs if hasattr(m, "priority")]
    assert len(flow_mods) == 2
    for fm in flow_mods:
        assert "tcp_src" not in fm.match

    fwd_match = _StubMatch(
        eth_type=ETH_TYPE_IPV4,
        ipv4_src="10.0.0.1",
        ipv4_dst="10.0.0.2",
        ip_proto=IP_PROTO_TCP,
        tcp_dst=80,
    )
    rev_match = _StubMatch(
        eth_type=ETH_TYPE_IPV4,
        ipv4_src="10.0.0.2",
        ipv4_dst="10.0.0.1",
        ip_proto=IP_PROTO_TCP,
        tcp_dst=50001,
    )
    rev_fid = match_flow_id(1, rev_match)
    assert app.biflow_correlator.is_linked_responder(rev_fid) is True

    # 2) FlowStatsReply: Fwd has 20 pkts * 154B (payload = 20 * (154-54) = 2000B),
    #    Rev has 55 pkts * 254B (payload = 55 * (254-54) = 11000B).
    #    Down/Up Ratio must be float(int(55 // 20)) == 2.0 (truncated integer division),
    #    and server responder flow must NOT be submitted independently!
    fwd_stat = types.SimpleNamespace(
        priority=FLOW_PRIORITY_NORMAL,
        match=fwd_match,
        cookie=0,
        packet_count=20,
        byte_count=20 * 154,
        duration_sec=2,
        duration_nsec=0,
    )
    rev_stat = types.SimpleNamespace(
        priority=FLOW_PRIORITY_NORMAL,
        match=rev_match,
        cookie=0,
        packet_count=55,
        byte_count=55 * 254,
        duration_sec=2,
        duration_nsec=0,
    )
    app._flow_stats_reply_handler(
        types.SimpleNamespace(
            msg=types.SimpleNamespace(datapath=dp, body=[rev_stat, fwd_stat])
        )
    )
    assert len(enqueued) == 1
    _, feat, submitted_match, _ = enqueued[0]
    assert submitted_match["ipv4_src"] == "10.0.0.1"
    assert feat["Tot Fwd Pkts"] == pytest.approx(20.0)
    assert feat["TotLen Fwd Pkts"] == pytest.approx(2000.0)
    assert feat["Tot Bwd Pkts"] == pytest.approx(55.0)
    assert feat["TotLen Bwd Pkts"] == pytest.approx(11000.0)
    assert feat["Fwd Pkt Len Mean"] == pytest.approx(100.0)
    assert feat["Bwd Pkt Len Mean"] == pytest.approx(200.0)
    assert feat["Pkt Len Mean"] == pytest.approx(13000.0 / 75.0)
    assert feat["Down/Up Ratio"] == pytest.approx(2.0)

    # 3) Parent FlowRemoved -> child responder immediately unlinks and reverts to Fail-Closed!
    enqueued.clear()
    app._flow_removed_handler(
        types.SimpleNamespace(msg=types.SimpleNamespace(datapath=dp, match=fwd_match))
    )
    assert app.biflow_correlator.is_linked_responder(rev_fid) is False

    rev_stat_after = types.SimpleNamespace(
        priority=FLOW_PRIORITY_NORMAL,
        match=rev_match,
        cookie=0,
        packet_count=80,
        byte_count=80 * 254,
        duration_sec=4,
        duration_nsec=0,
    )
    app._flow_stats_reply_handler(
        types.SimpleNamespace(
            msg=types.SimpleNamespace(datapath=dp, body=[rev_stat_after])
        )
    )
    assert len(enqueued) == 1
    assert enqueued[0][2]["ipv4_src"] == "10.0.0.2"
    assert enqueued[0][1]["Tot Bwd Pkts"] == pytest.approx(0.0)

    # 4) Direct UDP correlator test (initiator + responder + L4 42B subtraction)
    corr = BiflowCorrelator(max_entries=8)
    u_fwd = match_flow_id(1, {"ipv4_src": "10.0.0.5", "ipv4_dst": "10.0.0.9", "ip_proto": IP_PROTO_UDP, "udp_dst": 53})
    u_rev = match_flow_id(1, {"ipv4_src": "10.0.0.9", "ipv4_dst": "10.0.0.5", "ip_proto": IP_PROTO_UDP, "udp_dst": 53000})
    assert corr.observe_packet(1, u_fwd, "10.0.0.5", "10.0.0.9", IP_PROTO_UDP, 53000, 53) == ROLE_INITIATOR
    assert corr.observe_packet(1, u_rev, "10.0.0.9", "10.0.0.5", IP_PROTO_UDP, 53, 53000) == ROLE_RESPONDER
    assert corr.get_parent_flow_id(u_rev) == u_fwd


def test_active_delta_gate_skips_silent_aging_flows(phase3_ctrl_env):
    cfg = load_config(environ={"SDN_IDS_SECURITY__AUTH_MODE": "disabled"})
    app = phase3_ctrl_env.app_mod.Decoupled_IDS_App(config=cfg)
    dp = _StubDatapath(dpid=1)
    app.datapaths[1] = dp

    enqueued = []
    app._enqueue_ai_detection = lambda dpid, feat, match, is_frag=False: (
        enqueued.append((dpid, feat, match)) or True
    )

    udp_match = _StubMatch(
        eth_type=ETH_TYPE_IPV4,
        ipv4_src="10.0.0.3",
        ipv4_dst="10.0.0.4",
        ip_proto=IP_PROTO_UDP,
        udp_dst=53,
    )

    # Poll 1: First observation (30 pkts at t=3s) -> sent to /detect
    app._flow_stats_reply_handler(
        types.SimpleNamespace(
            msg=types.SimpleNamespace(
                datapath=dp,
                body=[
                    types.SimpleNamespace(
                        priority=FLOW_PRIORITY_NORMAL,
                        match=udp_match,
                        cookie=0,
                        packet_count=30,
                        byte_count=30 * 142,
                        duration_sec=3,
                        duration_nsec=0,
                    )
                ],
            )
        )
    )
    assert len(enqueued) == 1
    assert app.silent_flows_skipped_count == 0

    # Poll 2 & Poll 3: Traffic stopped (still 30 pkts at t=6s and t=9s awaiting idle_timeout)
    # -> 100% skipped by Active-Delta Gate!
    for dur in (6, 9):
        app._flow_stats_reply_handler(
            types.SimpleNamespace(
                msg=types.SimpleNamespace(
                    datapath=dp,
                    body=[
                        types.SimpleNamespace(
                            priority=FLOW_PRIORITY_NORMAL,
                            match=udp_match,
                            cookie=0,
                            packet_count=30,
                            byte_count=30 * 142,
                            duration_sec=dur,
                            duration_nsec=0,
                        )
                    ],
                )
            )
        )
    assert len(enqueued) == 1
    assert app.silent_flows_skipped_count == 2

    # Poll 4: New burst arrives (45 pkts at t=12s, delta=15 > 0) -> sent to /detect!
    app._flow_stats_reply_handler(
        types.SimpleNamespace(
            msg=types.SimpleNamespace(
                datapath=dp,
                body=[
                    types.SimpleNamespace(
                        priority=FLOW_PRIORITY_NORMAL,
                        match=udp_match,
                        cookie=0,
                        packet_count=45,
                        byte_count=45 * 142,
                        duration_sec=12,
                        duration_nsec=0,
                    )
                ],
            )
        )
    )
    assert len(enqueued) == 2


def test_online_drift_detector_stable_vs_shifted_thread_safety_and_detect_route(monkeypatch):
    baseline = {
        "version": "1.0",
        "laplace_eps": 1e-4,
        "baseline_positive_rate": 0.20,
        "features": {
            col: {
                "bin_edges": [10.0, 20.0, 30.0, 40.0],
                "expected_ratios": [0.20, 0.20, 0.20, 0.20, 0.20],
            }
            for col in FEATURE_COLUMNS
        },
    }
    log_buf = io.StringIO()
    logger = configure_logging(
        level="WARNING", fmt="json", logger_name="sdn_ids.test.drift", stream=log_buf
    )
    detector = OnlineDriftDetector(
        drift_baseline=baseline,
        window_size=200,
        min_samples=50,
        warn_psi=0.10,
        alert_psi=0.25,
        pos_rate_delta_alert=0.35,
        logger=logger,
    )

    # 1) Balanced in-distribution stream (100 samples evenly across 5 bins, 20% positive) -> state=0
    bin_reps = [5.0, 15.0, 25.0, 35.0, 50.0]
    for idx in range(100):
        val = bin_reps[idx % 5]
        status = detector.observe(
            {col: val for col in FEATURE_COLUMNS},
            is_positive=(idx % 5 == 0),
        )
    assert status.state == DRIFT_STATE_NONE
    assert status.alert is False
    assert status.max_psi < 0.05

    # 2) Heavy distribution shift into top bin (>40.0) across 200 samples -> state=2, alert=True
    for _ in range(200):
        status = detector.observe({col: 999.0 for col in FEATURE_COLUMNS}, is_positive=True)
    assert status.state == DRIFT_STATE_ALERT
    assert status.alert is True
    assert status.max_psi >= 0.25
    assert "concept_drift_alert" in log_buf.getvalue()

    # 3) Multi-threaded thread-safety check (16 threads * 50 updates = 800 > window_size=200)
    mt_detector = OnlineDriftDetector(
        drift_baseline=baseline, window_size=200, min_samples=50
    )
    barrier = threading.Barrier(16)
    errors = []

    def _worker(tid: int):
        try:
            barrier.wait()
            for step in range(50):
                val = bin_reps[(tid + step) % 5]
                mt_detector.observe({col: val for col in FEATURE_COLUMNS}, is_positive=False)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    mt_status = mt_detector.status()
    assert mt_status.sample_count == 200
    for counts in mt_detector._bin_counts:
        assert sum(counts) == 200

    # 4) End-to-end /detect route sets drift_alert=True when detector enters ALERT state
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
    flask_mod.jsonify = lambda payload: payload

    bundle = ModelBundle(
        booster=types.SimpleNamespace(predict=lambda rows: [0.92]),
        manifest={"model_format": "lightgbm_text"},
        feature_columns=FEATURE_COLUMNS,
        decision_threshold=0.50,
        model_sha256="e" * 64,
        manifest_path=Path("artifacts/model/model_manifest.json"),
        drift_baseline=baseline,
    )
    route_detector = OnlineDriftDetector(
        drift_baseline=baseline, window_size=50, min_samples=10
    )
    app = create_app(
        config=load_config(environ={"SDN_IDS_SECURITY__AUTH_MODE": "disabled"}),
        model_bundle=bundle,
        drift_detector=route_detector,
    )
    shifted_payload = {
        "dpid": 1,
        "features": {col: 9999.0 for col in FEATURE_COLUMNS},
        "match": {
            "eth_type": ETH_TYPE_IPV4,
            "ipv4_src": "10.0.0.1",
            "ipv4_dst": "10.0.0.2",
            "ip_proto": IP_PROTO_TCP,
            "tcp_dst": 80,
        },
    }
    req_ns.data = json.dumps(shifted_payload).encode("utf-8")
    last_body = None
    for _ in range(12):
        last_body, status_code = app.routes["/detect"]()
        assert status_code == 200
    assert last_body is not None
    assert last_body["drift_alert"] is True


def test_phase3_stubs_do_not_leak():
    assert "os_ken" not in sys.modules
    assert "ryu" not in sys.modules
    assert "flask" not in sys.modules
