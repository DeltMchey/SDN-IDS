from collections.abc import Mapping

import pytest

from icmp_sessions import (
    ETH_TYPE_IPV4,
    EchoPacket,
    ICMPFlowKey,
    ICMPSessionTable,
    IP_PROTO_ICMP,
    ReplyDisposition,
    build_narrow_drop_match,
    classify_echo_reply,
    decode_icmp_cookie,
    encode_icmp_cookie,
    flow_key_from_match,
)


DPID = 1
ATTACKER = "10.0.0.1"
VICTIM = "10.0.0.2"
IDENTIFIER = 0x3456
LARGE_PAYLOAD = b"A" * 60000


def make_echo(src, dst, identifier=IDENTIFIER, sequence=1, payload=LARGE_PAYLOAD):
    return EchoPacket(
        dpid=DPID,
        ipv4_src=src,
        ipv4_dst=dst,
        identifier=identifier,
        sequence=sequence,
        payload=payload,
    )


def make_request(**overrides):
    return make_echo(ATTACKER, VICTIM, **overrides)


def make_reply(**overrides):
    return make_echo(VICTIM, ATTACKER, **overrides)


def make_match(echo, icmp_type=None, icmp_code=0):
    match = {
        "eth_type": 0x0800,
        "ipv4_src": echo.ipv4_src,
        "ipv4_dst": echo.ipv4_dst,
        "ip_proto": 1,
    }
    if icmp_type is not None:
        match["icmpv4_type"] = icmp_type
        if icmp_code is not None:
            match["icmpv4_code"] = icmp_code
    elif icmp_code is not None and "icmpv4_type" in match:
        match["icmpv4_code"] = icmp_code
    return match


def test_real_large_echo_reply_is_verified_and_only_reply_flow_is_exempt():
    table = ICMPSessionTable()
    request = make_request()
    reply = make_reply()
    table.observe_request(request, now=100.0)

    assert table.classify_reply(reply, now=100.1) == ReplyDisposition.VERIFIED_RESPONSE
    assert not table.should_send_flow_to_ai(DPID, make_match(reply, 0), now=101.0)
    assert table.should_send_flow_to_ai(DPID, make_match(request, 8), now=101.0)


def test_pure_reply_classifier_does_not_consume_outstanding_request():
    table = ICMPSessionTable()
    session = table.observe_request(make_request(), now=1.0)
    reply = make_reply()

    assert classify_echo_reply(session, reply, now=1.1) == ReplyDisposition.VERIFIED_RESPONSE
    assert classify_echo_reply(session, reply, now=1.2) == ReplyDisposition.VERIFIED_RESPONSE
    assert session.outstanding_count == 1


def test_forged_reply_without_request_is_not_exempt():
    table = ICMPSessionTable()
    reply = make_reply()

    assert table.classify_reply(reply, now=1.0) == ReplyDisposition.PENDING_REORDER
    assert table.should_send_flow_to_ai(DPID, make_match(reply, 0), now=1.005)
    assert table.should_send_flow_to_ai(DPID, make_match(reply), now=1.005)
    assert table.should_send_flow_to_ai(DPID, make_match(reply, 0), now=1.1)
    assert table.should_send_flow_to_ai(DPID, make_match(reply), now=1.1)
    assert table.drain_confirmed_violations(now=1.1) == {(DPID, VICTIM, ATTACKER): 1}


@pytest.mark.parametrize(
    "mismatch",
    [{"identifier": IDENTIFIER + 1}, {"sequence": 2}],
    ids=["identifier", "sequence"],
)
def test_identifier_or_sequence_mismatch_is_not_exempt(mismatch):
    table = ICMPSessionTable()
    table.observe_request(make_request(), now=1.0)
    forged_reply = make_reply(**mismatch)

    assert table.classify_reply(forged_reply, now=1.1) == ReplyDisposition.PENDING_REORDER
    assert table.should_send_flow_to_ai(DPID, make_match(forged_reply, 0), now=1.105)
    assert table.should_send_flow_to_ai(DPID, make_match(forged_reply, 0), now=1.2)
    assert table.drain_confirmed_violations(now=1.2) == {(DPID, VICTIM, ATTACKER): 1}


def test_same_length_payload_mismatch_is_not_exempt():
    table = ICMPSessionTable()
    table.observe_request(make_request(), now=1.0)
    forged_reply = make_reply(payload=b"B" * 60000)

    assert table.classify_reply(forged_reply, now=1.1) == ReplyDisposition.UNMATCHED
    assert table.should_send_flow_to_ai(DPID, make_match(forged_reply, 0), now=1.2)


def test_excess_reply_revokes_exemption_and_returns_to_ai():
    table = ICMPSessionTable()
    table.observe_request(make_request(), now=1.0)
    reply = make_reply()

    assert table.classify_reply(reply, now=1.1) == ReplyDisposition.VERIFIED_RESPONSE
    assert not table.should_send_flow_to_ai(DPID, make_match(reply, 0), now=1.2)
    assert table.classify_reply(reply, now=1.3) == ReplyDisposition.EXCESS_REPLY
    assert table.should_send_flow_to_ai(DPID, make_match(reply, 0), now=1.4)


def test_retransmitted_request_allows_two_replies_but_not_a_third():
    table = ICMPSessionTable()
    request = make_request()
    table.observe_request(request, now=1.0)
    table.observe_request(request, now=1.1)
    reply = make_reply()

    assert table.classify_reply(reply, now=1.2) == ReplyDisposition.VERIFIED_RESPONSE
    assert table.classify_reply(reply, now=1.3) == ReplyDisposition.VERIFIED_RESPONSE
    assert table.classify_reply(reply, now=1.4) == ReplyDisposition.EXCESS_REPLY


def test_large_attack_request_stays_ai_eligible_and_drop_is_directional():
    table = ICMPSessionTable()
    request = make_request()
    table.observe_request(request, now=1.0)
    fragment_safe_match = make_match(request)

    assert table.should_send_flow_to_ai(DPID, fragment_safe_match, now=1.1)
    ai_match = table.match_with_icmp_metadata(DPID, fragment_safe_match, now=1.1)
    assert build_narrow_drop_match(ai_match) == {
        "eth_type": 0x0800,
        "ipv4_src": ATTACKER,
        "ipv4_dst": VICTIM,
        "ip_proto": 1,
        "icmpv4_type": 8,
        "icmpv4_code": 0,
    }


def test_expired_request_is_not_verified_at_ttl_boundary():
    table = ICMPSessionTable(session_ttl=10.0)
    table.observe_request(make_request(), now=100.0)
    reply = make_reply()

    assert table.classify_reply(reply, now=110.0) == ReplyDisposition.EXPIRED_SESSION
    assert table.session_count == 0
    assert table.should_send_flow_to_ai(DPID, make_match(reply, 0), now=110.1)


def test_capacity_limit_evicts_oldest_session():
    table = ICMPSessionTable(max_sessions=2)
    first = make_request(sequence=1)
    second = make_request(sequence=2)
    third = make_request(sequence=3)
    table.observe_request(first, now=1.0)
    table.observe_request(second, now=2.0)
    table.observe_request(third, now=3.0)

    assert table.session_count == 2
    assert table.classify_reply(make_reply(sequence=1), now=3.1) == ReplyDisposition.PENDING_REORDER
    assert table.settle_expired_pending_replies(now=3.15) == {(DPID, VICTIM, ATTACKER): 1}
    assert table.classify_reply(make_reply(sequence=2), now=3.2) == ReplyDisposition.VERIFIED_RESPONSE
    assert table.classify_reply(make_reply(sequence=3), now=3.3) == ReplyDisposition.VERIFIED_RESPONSE


def test_capacity_eviction_uses_recent_activity_not_only_insertion_order():
    table = ICMPSessionTable(max_sessions=2)
    first = make_request(sequence=1)
    second = make_request(sequence=2)
    table.observe_request(first, now=1.0)
    table.observe_request(second, now=2.0)
    table.observe_request(first, now=3.0)
    table.observe_request(make_request(sequence=3), now=4.0)

    assert table.classify_reply(make_reply(sequence=2), now=4.1) == ReplyDisposition.PENDING_REORDER
    assert table.settle_expired_pending_replies(now=4.15) == {(DPID, VICTIM, ATTACKER): 1}
    assert table.classify_reply(make_reply(sequence=1), now=4.2) == ReplyDisposition.VERIFIED_RESPONSE


def test_verified_flow_marker_expires_without_stats_refresh():
    table = ICMPSessionTable(verified_flow_ttl=5.0)
    table.observe_request(make_request(), now=1.0)
    reply = make_reply()
    table.classify_reply(reply, now=1.1)
    reply_match = make_match(reply, 0)

    assert not table.should_send_flow_to_ai(DPID, reply_match, now=2.0)
    assert table.should_send_flow_to_ai(DPID, reply_match, now=7.0)


def test_fragmented_reply_flow_without_type_code_keeps_verified_exemption():
    table = ICMPSessionTable()
    table.observe_request(make_request(), now=1.0)
    reply = make_reply()
    table.classify_reply(reply, now=1.1)
    later_fragment_aggregate_match = make_match(reply)

    assert not table.should_send_flow_to_ai(
        DPID, later_fragment_aggregate_match, now=1.2
    )


def test_drop_builder_rejects_broad_or_untyped_ipv4_matches():
    assert build_narrow_drop_match({"ipv4_src": ATTACKER}) is None
    assert build_narrow_drop_match({
        "ipv4_src": ATTACKER,
        "ipv4_dst": VICTIM,
        "ip_proto": 1,
    }) is None


def test_tcp_drop_builder_preserves_direction_protocol_and_destination_port():
    match = {
        "eth_type": 0x0800,
        "ipv4_src": ATTACKER,
        "ipv4_dst": VICTIM,
        "ip_proto": 6,
        "tcp_dst": 80,
    }

    assert build_narrow_drop_match(match) == match


def test_flow_metadata_is_bounded_and_evicts_least_recently_used():
    table = ICMPSessionTable(max_flow_metadata=1)
    first = make_request()
    second = make_echo(ATTACKER, "10.0.0.3")
    table.observe_request(first, now=1.0)
    table.observe_request(second, now=2.0)

    assert table.flow_metadata_count == 1
    first_ai_match = table.match_with_icmp_metadata(DPID, make_match(first), now=2.1)
    second_ai_match = table.match_with_icmp_metadata(DPID, make_match(second), now=2.1)
    assert "icmpv4_type" not in first_ai_match
    assert second_ai_match["icmpv4_type"] == 8
    assert second_ai_match["icmpv4_code"] == 0


# === New hardening & regression tests ===

def test_flow_key_preserves_type_code_and_partial_match_fails_closed():
    table = ICMPSessionTable()
    table.observe_request(make_request(), now=1.0)
    reply = make_reply()
    assert table.classify_reply(reply, now=1.1) == ReplyDisposition.VERIFIED_RESPONSE

    partial_type_only = {
        "eth_type": ETH_TYPE_IPV4,
        "ipv4_src": VICTIM,
        "ipv4_dst": ATTACKER,
        "ip_proto": IP_PROTO_ICMP,
        "icmpv4_type": 0,
    }
    partial_code_only = {
        "eth_type": ETH_TYPE_IPV4,
        "ipv4_src": VICTIM,
        "ipv4_dst": ATTACKER,
        "ip_proto": IP_PROTO_ICMP,
        "icmpv4_code": 0,
    }
    key_type_only = flow_key_from_match(DPID, partial_type_only)
    key_code_only = flow_key_from_match(DPID, partial_code_only)
    key_verified = ICMPFlowKey(DPID, VICTIM, ATTACKER, IP_PROTO_ICMP, 0, 0)

    assert key_type_only == ICMPFlowKey(DPID, VICTIM, ATTACKER, IP_PROTO_ICMP, 0, None)
    assert key_code_only == ICMPFlowKey(DPID, VICTIM, ATTACKER, IP_PROTO_ICMP, None, 0)
    assert key_type_only != key_verified
    assert key_code_only != key_verified
    assert table.should_send_flow_to_ai(DPID, partial_type_only, now=1.2)
    assert table.should_send_flow_to_ai(DPID, partial_code_only, now=1.2)
    assert table.should_send_flow_to_ai(DPID, make_match(reply, 8, 0), now=1.2)
    assert table.should_send_flow_to_ai(DPID, make_match(reply, 3, 0), now=1.2)
    assert table.should_send_flow_to_ai(DPID, make_match(reply, 11, 0), now=1.2)
    assert table.should_send_flow_to_ai(DPID, make_match(reply, 0, 1), now=1.2)
    assert flow_key_from_match(DPID, {"ipv4_src": VICTIM, "ipv4_dst": ATTACKER, "ip_proto": True}) is None


def test_stats_polling_does_not_renew_verified_flow_ttl():
    table = ICMPSessionTable(verified_flow_ttl=15.0)
    table.observe_request(make_request(), now=10.0)
    reply = make_reply()
    assert table.classify_reply(reply, now=10.0) == ReplyDisposition.VERIFIED_RESPONSE

    reply_match = make_match(reply, 0)
    for poll_time in (13.0, 16.0, 19.0, 22.0, 24.9):
        assert not table.should_send_flow_to_ai(DPID, reply_match, now=poll_time)

    # Expires cleanly at 10.0 + 15.0 = 25.0 without ever having been renewed by Stats.
    assert table.should_send_flow_to_ai(DPID, reply_match, now=25.0)
    assert table.should_send_flow_to_ai(DPID, reply_match, now=30.0)


def test_role_reversal_taints_untyped_aggregate_but_keeps_typed_isolated_until_explicit_revoke():
    table = ICMPSessionTable(verified_flow_ttl=15.0)
    table.observe_request(make_request(), now=1.0)
    reply = make_reply()
    assert table.classify_reply(reply, now=1.1) == ReplyDisposition.VERIFIED_RESPONSE

    # Victim (B -> A) starts sending Echo Requests (type=8).
    reverse_req = make_echo(VICTIM, ATTACKER, sequence=99)
    table.observe_request(reverse_req, now=2.0)

    # Untyped aggregate (B -> A) must NOT stay exempt because it could carry type=8 fragments.
    assert table.should_send_flow_to_ai(DPID, make_match(reply), now=2.1)
    # Explicit type=8 flow is sent to AI.
    assert table.should_send_flow_to_ai(DPID, make_match(reverse_req, 8, 0), now=2.1)
    # Explicit type=0, code=0 flow remains isolated until explicit type0 revocation or TTL expiry.
    assert not table.should_send_flow_to_ai(DPID, make_match(reply, 0, 0), now=2.1)

    table.revoke_direction(DPID, VICTIM, ATTACKER, include_verified_type0=True, now=2.2)
    assert table.should_send_flow_to_ai(DPID, make_match(reply, 0, 0), now=2.3)


def test_malformed_type0_metadata_revokes_verified_type0_as_well():
    table = ICMPSessionTable()
    table.observe_request(make_request(), now=1.0)
    reply = make_reply()
    assert table.classify_reply(reply, now=1.1) == ReplyDisposition.VERIFIED_RESPONSE

    table.observe_flow_metadata(DPID, VICTIM, ATTACKER, 0, 2, now=1.2)
    assert table.should_send_flow_to_ai(DPID, make_match(reply, 0, 0), now=1.3)
    assert table.should_send_flow_to_ai(DPID, make_match(reply), now=1.3)


def test_2050_random_dst_ips_do_not_evict_legitimate_session():
    table = ICMPSessionTable(max_sessions=1024, max_sessions_per_requester=128)
    legitimate_req = make_request(sequence=42)
    table.observe_request(legitimate_req, now=1.0)

    flooder = "10.0.0.99"
    for i in range(2050):
        dst_ip = f"10.{(i >> 8) & 0xFF}.{i & 0xFF}.10"
        table.observe_request(
            make_echo(flooder, dst_ip, identifier=0x9000, sequence=i, payload=b"X" * 64),
            now=2.0 + i * 0.001,
        )

    assert table.session_count <= 1024
    flooder_sessions = [
        s for s in table._sessions.values() if s.requester_ip == flooder
    ]
    assert len(flooder_sessions) == 128
    assert table.classify_reply(make_reply(sequence=42), now=5.0) == ReplyDisposition.VERIFIED_RESPONSE


def test_per_requester_quota_prefers_evicting_completed_sessions_and_tracks_backlog():
    table = ICMPSessionTable(max_sessions=100, max_sessions_per_requester=2)
    req1 = make_request(sequence=1)
    req2 = make_request(sequence=2)
    req3 = make_request(sequence=3)
    table.observe_request(req1, now=1.0)
    assert table.classify_reply(make_reply(sequence=1), now=1.1) == ReplyDisposition.VERIFIED_RESPONSE
    table.observe_request(req2, now=1.2)
    assert table.active_unanswered_count(DPID, ATTACKER, VICTIM, now=1.3) == 1

    # Adding req3 evicts completed req1 first, keeping active unanswered req2 intact.
    table.observe_request(req3, now=1.4)
    assert table.active_unanswered_count(DPID, ATTACKER, VICTIM, now=1.5) == 2
    assert table.classify_reply(make_reply(sequence=2), now=1.6) == ReplyDisposition.VERIFIED_RESPONSE
    assert table.classify_reply(make_reply(sequence=3), now=1.7) == ReplyDisposition.VERIFIED_RESPONSE


@pytest.mark.parametrize(
    "bad_match",
    [
        {},
        {"eth_src": "00:11:22:33:44:55"},
        {"eth_src": "00:11:22:33:44:55", "ipv4_src": ATTACKER},
        {"ipv4_src": "", "ipv4_dst": VICTIM, "ip_proto": 6},
        {"ipv4_src": "   ", "ipv4_dst": VICTIM, "ip_proto": 6},
        {"eth_type": 0x86DD, "ipv4_src": ATTACKER, "ipv4_dst": VICTIM, "ip_proto": 6},
        {"eth_type": None, "ipv4_src": ATTACKER, "ipv4_dst": VICTIM, "ip_proto": 6},
        {"eth_type": True, "ipv4_src": ATTACKER, "ipv4_dst": VICTIM, "ip_proto": 6},
        {"ipv4_src": ATTACKER, "ipv4_dst": VICTIM, "ip_proto": True},
        {"ipv4_src": ATTACKER, "ipv4_dst": VICTIM, "ip_proto": 256},
        {"ipv4_src": ATTACKER, "ipv4_dst": VICTIM, "ip_proto": 1, "icmpv4_type": 8},
        {"ipv4_src": ATTACKER, "ipv4_dst": VICTIM, "ip_proto": 1, "icmpv4_code": 0},
        {"ipv4_src": ATTACKER, "ipv4_dst": VICTIM, "ip_proto": 1, "icmpv4_type": True, "icmpv4_code": 0},
        {"ipv4_src": ATTACKER, "ipv4_dst": VICTIM, "ip_proto": 1, "icmpv4_type": 8, "icmpv4_code": 256},
        {"ipv4_src": ATTACKER, "ipv4_dst": VICTIM, "ip_proto": 6, "tcp_dst": True},
        {"ipv4_src": ATTACKER, "ipv4_dst": VICTIM, "ip_proto": 6, "tcp_dst": 65536},
        {"ipv4_src": ATTACKER, "ipv4_dst": VICTIM, "ip_proto": 17, "udp_dst": -1},
        {"ipv4_src": ATTACKER, "ipv4_dst": VICTIM, "ip_proto": 17, "udp_dst": "53"},
        None,
        ["not-a-mapping"],
    ],
)
def test_build_narrow_drop_match_strictly_rejects_broad_or_invalid_inputs(bad_match):
    assert build_narrow_drop_match(bad_match) is None


def test_udp_drop_builder_and_cookie_roundtrip():
    udp_match = {
        "ipv4_src": ATTACKER,
        "ipv4_dst": VICTIM,
        "ip_proto": 17,
        "udp_dst": 53,
    }
    assert build_narrow_drop_match(udp_match) == {
        "eth_type": ETH_TYPE_IPV4,
        "ipv4_src": ATTACKER,
        "ipv4_dst": VICTIM,
        "ip_proto": 17,
        "udp_dst": 53,
    }

    cookie_unfrag = encode_icmp_cookie(8, 0, False)
    cookie_frag = encode_icmp_cookie(0, 0, True)
    cookie_err = encode_icmp_cookie(3, 1, False)
    assert (cookie_unfrag >> 32) == 0x49434D50
    assert decode_icmp_cookie(cookie_unfrag) == (8, 0, False)
    assert decode_icmp_cookie(cookie_frag) == (0, 0, True)
    assert decode_icmp_cookie(cookie_err) == (3, 1, False)
    assert decode_icmp_cookie(0) is None
    assert decode_icmp_cookie(cookie_unfrag & ~(1 << 16)) is None
    assert decode_icmp_cookie(cookie_unfrag | (1 << 20)) is None
    assert decode_icmp_cookie(-1) is None
    assert decode_icmp_cookie(True) is None


def test_untyped_revoked_lru_eviction_does_not_fail_open_verified_flow():
    table = ICMPSessionTable(max_sessions=64, max_verified_flows=4, verified_flow_ttl=15.0)
    # Step 1: Establish verified response B -> A.
    table.observe_request(make_request(sequence=1), now=1.0)
    reply = make_reply(sequence=1)
    assert table.classify_reply(reply, now=1.1) == ReplyDisposition.VERIFIED_RESPONSE

    # Step 2: Contaminate direction B -> A via type=8 request (include_verified_type0=False).
    table.observe_request(make_echo(VICTIM, ATTACKER, sequence=10), now=1.2)
    assert table.should_send_flow_to_ai(DPID, make_match(reply), now=1.3)

    # Step 3: Evict (DPID, VICTIM, ATTACKER) from _untyped_revoked with unrelated directions.
    for i in range(10):
        table.observe_request(
            make_echo(f"10.1.0.{i + 1}", f"10.2.0.{i + 1}", sequence=i),
            now=1.4 + i * 0.01,
        )
    assert (DPID, VICTIM, ATTACKER) not in table._untyped_revoked

    # Step 4: Even after _untyped_revoked eviction, untyped match MUST remain fail-closed!
    assert table.should_send_flow_to_ai(DPID, make_match(reply), now=2.0)

    # Step 5: Another VERIFIED_RESPONSE refresh within TTL keeps untyped_allowed=False.
    table.observe_request(make_request(sequence=2), now=2.1)
    assert table.classify_reply(make_reply(sequence=2), now=2.2) == ReplyDisposition.VERIFIED_RESPONSE
    assert table.should_send_flow_to_ai(DPID, make_match(reply), now=2.3)
    # Typed (0, 0) remains isolated.
    assert not table.should_send_flow_to_ai(DPID, make_match(reply, 0, 0), now=2.3)


def test_observe_flow_metadata_taint_survives_untyped_revoked_eviction():
    table = ICMPSessionTable(max_sessions=64, max_verified_flows=3, verified_flow_ttl=15.0)
    table.observe_request(make_request(sequence=1), now=1.0)
    reply = make_reply(sequence=1)
    assert table.classify_reply(reply, now=1.1) == ReplyDisposition.VERIFIED_RESPONSE

    table.observe_flow_metadata(DPID, VICTIM, ATTACKER, 3, 0, now=1.2)
    for i in range(8):
        table.observe_flow_metadata(DPID, f"10.3.0.{i + 1}", ATTACKER, 8, 0, now=1.3 + i * 0.01)

    assert (DPID, VICTIM, ATTACKER) not in table._untyped_revoked
    assert table.should_send_flow_to_ai(DPID, make_match(reply), now=2.0)


class NonMappingOFPMatch:
    """Minimal Ryu-like OFPMatch that does NOT inherit collections.abc.Mapping."""

    def __init__(self, **fields):
        self._fields = list(fields.items())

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


def test_non_mapping_ofpmatch_reply_exemption_and_fail_closed_paths():
    sample = NonMappingOFPMatch(
        eth_type=ETH_TYPE_IPV4,
        ipv4_src=VICTIM,
        ipv4_dst=ATTACKER,
        ip_proto=IP_PROTO_ICMP,
    )
    assert not isinstance(sample, Mapping)

    table = ICMPSessionTable()
    request = make_request()
    reply = make_reply()
    table.observe_request(request, now=10.0)
    assert table.classify_reply(reply, now=10.1) == ReplyDisposition.VERIFIED_RESPONSE

    # Both untyped fragmented aggregate and exact (0, 0) NonMappingOFPMatch are exempt.
    assert not table.should_send_flow_to_ai(
        DPID,
        NonMappingOFPMatch(
            eth_type=ETH_TYPE_IPV4,
            ipv4_src=VICTIM,
            ipv4_dst=ATTACKER,
            ip_proto=IP_PROTO_ICMP,
        ),
        now=10.2,
    )
    assert not table.should_send_flow_to_ai(
        DPID,
        NonMappingOFPMatch(
            eth_type=ETH_TYPE_IPV4,
            ipv4_src=VICTIM,
            ipv4_dst=ATTACKER,
            ip_proto=IP_PROTO_ICMP,
            icmpv4_type=0,
            icmpv4_code=0,
        ),
        now=10.2,
    )

    # Attacker request, unverified responder, partial match, and non-(0,0) stay AI-eligible.
    assert table.should_send_flow_to_ai(
        DPID,
        NonMappingOFPMatch(
            eth_type=ETH_TYPE_IPV4,
            ipv4_src=ATTACKER,
            ipv4_dst=VICTIM,
            ip_proto=IP_PROTO_ICMP,
            icmpv4_type=8,
            icmpv4_code=0,
        ),
        now=10.2,
    )
    assert table.should_send_flow_to_ai(
        DPID,
        NonMappingOFPMatch(
            eth_type=ETH_TYPE_IPV4,
            ipv4_src="10.0.0.99",
            ipv4_dst=ATTACKER,
            ip_proto=IP_PROTO_ICMP,
            icmpv4_type=0,
            icmpv4_code=0,
        ),
        now=10.2,
    )
    assert table.should_send_flow_to_ai(
        DPID,
        NonMappingOFPMatch(
            eth_type=ETH_TYPE_IPV4,
            ipv4_src=VICTIM,
            ipv4_dst=ATTACKER,
            ip_proto=IP_PROTO_ICMP,
            icmpv4_type=0,
        ),
        now=10.2,
    )
    assert table.should_send_flow_to_ai(
        DPID,
        NonMappingOFPMatch(
            eth_type=ETH_TYPE_IPV4,
            ipv4_src=VICTIM,
            ipv4_dst=ATTACKER,
            ip_proto=IP_PROTO_ICMP,
            icmpv4_type=3,
            icmpv4_code=1,
        ),
        now=10.2,
    )
    assert table.should_send_flow_to_ai(
        DPID,
        NonMappingOFPMatch(
            eth_type=ETH_TYPE_IPV4,
            ipv4_src=VICTIM,
            ipv4_dst=ATTACKER,
            ip_proto=IP_PROTO_ICMP,
            icmpv4_type=0,
            icmpv4_code=1,
        ),
        now=10.2,
    )

    enriched = table.match_with_icmp_metadata(
        DPID,
        NonMappingOFPMatch(
            eth_type=ETH_TYPE_IPV4,
            ipv4_src=ATTACKER,
            ipv4_dst=VICTIM,
            ip_proto=IP_PROTO_ICMP,
        ),
        now=10.2,
    )
    assert build_narrow_drop_match(
        NonMappingOFPMatch(**enriched)
    ) == {
        "eth_type": ETH_TYPE_IPV4,
        "ipv4_src": ATTACKER,
        "ipv4_dst": VICTIM,
        "ip_proto": IP_PROTO_ICMP,
        "icmpv4_type": 8,
        "icmpv4_code": 0,
    }


def test_non_mapping_coercion_rejects_malformed_items_and_scalars():
    class BadItemsValue:
        def items(self):
            return "ab"

    class BadItemsError:
        def items(self):
            raise ValueError("broken")

    class NonCallableItems:
        items = [("ipv4_src", ATTACKER)]

    for bad in (None, 123, "str", b"bytes", ["list"], BadItemsValue(), BadItemsError(), NonCallableItems()):
        assert flow_key_from_match(DPID, bad) is None
        assert build_narrow_drop_match(bad) is None


# === Scheme A: bounded pending-reply reorder buffer tests ===


def test_reordered_reply_within_window_reconciles_with_zero_backlog_and_exempts_reply():
    table = ICMPSessionTable(reorder_window_sec=0.02)
    reply = make_reply(sequence=10, payload=b"ovs-reorder")
    request = make_request(sequence=10, payload=b"ovs-reorder")

    # Reply arrives 0.4 ms ahead of Request.
    assert table.classify_reply(reply, now=100.0000) == ReplyDisposition.PENDING_REORDER
    assert table.pending_reply_count == 1
    # Fail-closed before Request arrives: no exemption yet.
    assert table.should_send_flow_to_ai(DPID, make_match(reply, 0, 0), now=100.0002)

    # Matching Request arrives 0.4 ms later -> reconciles with outstanding_count == 0.
    session = table.observe_request(request, now=100.0004)
    assert session.outstanding_count == 0
    assert table.pending_reply_count == 0
    assert table.active_unanswered_count(DPID, ATTACKER, VICTIM, now=100.0005) == 0
    assert not table.should_send_flow_to_ai(DPID, make_match(reply, 0, 0), now=100.001)
    assert table.should_send_flow_to_ai(DPID, make_match(request, 8, 0), now=100.001)
    assert table.drain_confirmed_violations(now=100.05) == {}


def test_reorder_reconciliation_preserves_untyped_revoked_fail_closed():
    table = ICMPSessionTable(reorder_window_sec=0.02, verified_flow_ttl=15.0)
    # Victim previously sent a Request (B -> A), tainting untyped aggregate B -> A.
    table.observe_request(make_echo(VICTIM, ATTACKER, sequence=1, payload=b"rev"), now=10.0)

    # Now A -> B pings B and B -> A reply arrives 0.3 ms early.
    reply = make_reply(sequence=2, payload=b"early")
    request = make_request(sequence=2, payload=b"early")
    assert table.classify_reply(reply, now=11.0000) == ReplyDisposition.PENDING_REORDER
    table.observe_request(request, now=11.0003)

    # Typed (0, 0) is exempt, but untyped aggregate MUST stay Fail-Closed (untyped_allowed=False).
    assert not table.should_send_flow_to_ai(DPID, make_match(reply, 0, 0), now=11.001)
    assert table.should_send_flow_to_ai(DPID, make_match(reply), now=11.001)


def test_excess_reply_after_reorder_reconciliation_fails_closed_immediately():
    table = ICMPSessionTable(reorder_window_sec=0.02)
    reply = make_reply(sequence=7, payload=b"once")
    request = make_request(sequence=7, payload=b"once")

    assert table.classify_reply(reply, now=10.0000) == ReplyDisposition.PENDING_REORDER
    session = table.observe_request(request, now=10.0003)
    assert session.outstanding_count == 0
    assert not table.should_send_flow_to_ai(DPID, make_match(reply, 0, 0), now=10.0004)

    # Second Reply for the same reconciled (id, seq) triggers EXCESS_REPLY with zero delay.
    assert table.classify_reply(reply, now=10.0005) == ReplyDisposition.EXCESS_REPLY
    assert table.pending_reply_count == 0
    assert table.should_send_flow_to_ai(DPID, make_match(reply, 0, 0), now=10.0006)


def test_same_length_payload_tampering_on_existing_id_seq_has_zero_delay():
    table = ICMPSessionTable(reorder_window_sec=0.02)
    # Establish verified exemption first.
    table.observe_request(make_request(sequence=1, payload=b"A" * 64), now=1.0)
    assert table.classify_reply(make_reply(sequence=1, payload=b"A" * 64), now=1.001) == (
        ReplyDisposition.VERIFIED_RESPONSE
    )
    assert not table.should_send_flow_to_ai(DPID, make_match(make_reply(), 0, 0), now=1.002)

    # New Request arrives, then Reply with same (id, seq) but tampered equal-length payload.
    table.observe_request(make_request(sequence=2, payload=b"A" * 64), now=2.0)
    assert table.classify_reply(make_reply(sequence=2, payload=b"B" * 64), now=2.001) == (
        ReplyDisposition.UNMATCHED
    )
    assert table.pending_reply_count == 0
    assert table.should_send_flow_to_ai(DPID, make_match(make_reply(), 0, 0), now=2.002)


def test_forged_reply_settles_after_reorder_window_revokes_and_preserves_counts():
    table = ICMPSessionTable(reorder_window_sec=0.02)
    table.observe_request(make_request(sequence=1), now=1.0)
    assert table.classify_reply(make_reply(sequence=1), now=1.001) == (
        ReplyDisposition.VERIFIED_RESPONSE
    )
    reply_match = make_match(make_reply(), 0, 0)
    assert not table.should_send_flow_to_ai(DPID, reply_match, now=1.002)

    # Forged unmatched reply enters pending buffer without immediate revocation.
    assert table.classify_reply(make_reply(sequence=99), now=2.000) == (
        ReplyDisposition.PENDING_REORDER
    )
    assert not table.should_send_flow_to_ai(DPID, reply_match, now=2.010)

    # After > 20 ms, even an unrelated observe_request triggers settlement without swallowing count.
    table.observe_request(make_echo("10.0.0.50", "10.0.0.51", sequence=1), now=2.025)
    assert table.pending_reply_count == 0
    assert table.should_send_flow_to_ai(DPID, reply_match, now=2.025)
    assert table.drain_confirmed_violations(now=2.025) == {(DPID, VICTIM, ATTACKER): 1}
    assert table.drain_confirmed_violations(now=2.026) == {}

    # Direct settle_expired_pending_replies also returns per-direction counts and revokes.
    table.observe_request(make_request(sequence=2), now=3.0)
    assert table.classify_reply(make_reply(sequence=2), now=3.001) == (
        ReplyDisposition.VERIFIED_RESPONSE
    )
    assert table.classify_reply(make_reply(sequence=100), now=4.000) == (
        ReplyDisposition.PENDING_REORDER
    )
    assert table.classify_reply(make_reply(sequence=101), now=4.001) == (
        ReplyDisposition.PENDING_REORDER
    )
    assert table.settle_expired_pending_replies(now=4.025) == {(DPID, VICTIM, ATTACKER): 2}
    assert table.should_send_flow_to_ai(DPID, reply_match, now=4.025)
    assert table.drain_confirmed_violations(now=4.025) == {(DPID, VICTIM, ATTACKER): 2}


def test_duplicate_pending_reply_and_overflow_fail_closed_immediately():
    table = ICMPSessionTable(
        reorder_window_sec=0.02,
        max_pending_replies=64,
        max_pending_replies_per_direction=32,
    )
    reply_match = make_match(make_reply(), 0, 0)
    table.observe_request(make_request(sequence=1), now=1.0)
    assert table.classify_reply(make_reply(sequence=1), now=1.001) == (
        ReplyDisposition.VERIFIED_RESPONSE
    )
    assert not table.should_send_flow_to_ai(DPID, reply_match, now=1.002)

    # Duplicate exact 6-tuple pending reply fails closed immediately and taints reconciliation.
    dup = make_reply(sequence=500, payload=b"dup")
    assert table.classify_reply(dup, now=2.000) == ReplyDisposition.PENDING_REORDER
    assert table.classify_reply(dup, now=2.001) == ReplyDisposition.UNMATCHED
    assert table.should_send_flow_to_ai(DPID, reply_match, now=2.002)
    # Late Request still consumes pending entry with outstanding_count=0 but does NOT re-exempt.
    sess = table.observe_request(make_request(sequence=500, payload=b"dup"), now=2.003)
    assert sess.outstanding_count == 0
    assert table.should_send_flow_to_ai(DPID, reply_match, now=2.004)

    # Per-direction overflow (> 32) evicts oldest and settles immediately as Fail-Closed.
    table.observe_request(make_request(sequence=2), now=3.0)
    assert table.classify_reply(make_reply(sequence=2), now=3.001) == (
        ReplyDisposition.VERIFIED_RESPONSE
    )
    assert not table.should_send_flow_to_ai(DPID, reply_match, now=3.002)
    for seq in range(1, 33):
        assert table.classify_reply(
            make_reply(sequence=1000 + seq, payload=b"flood"), now=4.000 + seq * 1e-5
        ) == ReplyDisposition.PENDING_REORDER
    assert table.pending_reply_count == 32
    assert table.drain_confirmed_violations(now=4.001) == {}
    assert not table.should_send_flow_to_ai(DPID, reply_match, now=4.001)

    # 33rd forged reply overflows per-direction quota -> evicts oldest, revokes immediately.
    assert table.classify_reply(
        make_reply(sequence=1033, payload=b"flood"), now=4.002
    ) == ReplyDisposition.PENDING_REORDER
    assert table.pending_reply_count == 32
    assert table.should_send_flow_to_ai(DPID, reply_match, now=4.002)
    assert table.drain_confirmed_violations(now=4.002) == {(DPID, VICTIM, ATTACKER): 1}

    # Global overflow credits evicted attacker direction without penalizing innocent victim.
    small = ICMPSessionTable(
        reorder_window_sec=0.02,
        max_pending_replies=4,
        max_pending_replies_per_direction=4,
    )
    for seq in range(1, 5):
        assert small.classify_reply(
            make_echo("10.0.0.99", "10.0.0.1", sequence=seq, payload=b"att"),
            now=10.000 + seq * 1e-4,
        ) == ReplyDisposition.PENDING_REORDER
    assert small.classify_reply(
        make_reply(sequence=77, payload=b"legit"), now=10.001
    ) == ReplyDisposition.PENDING_REORDER
    assert small.drain_confirmed_violations(now=10.001) == {(DPID, "10.0.0.99", "10.0.0.1"): 1}
    small.observe_request(make_request(sequence=77, payload=b"legit"), now=10.0012)
    assert not small.should_send_flow_to_ai(DPID, reply_match, now=10.002)


def test_strict_zero_reorder_window_and_invalid_reorder_parameters():
    strict_table = ICMPSessionTable(reorder_window_sec=0.0)
    strict_table.observe_request(make_request(sequence=1), now=1.0)
    assert strict_table.classify_reply(make_reply(sequence=1), now=1.1) == (
        ReplyDisposition.VERIFIED_RESPONSE
    )
    reply_match = make_match(make_reply(), 0, 0)
    assert not strict_table.should_send_flow_to_ai(DPID, reply_match, now=1.2)

    # With reorder_window_sec=0.0, unmatched reply is immediately UNMATCHED and revokes.
    assert strict_table.classify_reply(make_reply(sequence=999), now=1.3) == (
        ReplyDisposition.UNMATCHED
    )
    assert strict_table.pending_reply_count == 0
    assert strict_table.should_send_flow_to_ai(DPID, reply_match, now=1.3)

    for bad_kwargs in (
        {"reorder_window_sec": -0.001},
        {"reorder_window_sec": float("nan")},
        {"reorder_window_sec": float("inf")},
        {"reorder_window_sec": True},
        {"max_pending_replies": 0},
        {"max_pending_replies": -5},
        {"max_pending_replies": True},
        {"max_pending_replies_per_direction": 0},
        {"max_pending_replies_per_direction": -1},
        {"max_pending_replies_per_direction": False},
    ):
        with pytest.raises(ValueError):
            ICMPSessionTable(**bad_kwargs)
