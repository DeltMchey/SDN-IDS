"""Unified JSON + ENV dataclass configuration model with fail-fast validation."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Type

from sdn_ids.common.constants import (
    DEFAULT_MAX_FLOW_HISTORY_ENTRIES,
    DEFAULT_MAX_SCAN_TRACKER_ENTRIES,
    DROP_HARD_TIMEOUT_SEC,
    FLOW_IDLE_TIMEOUT_SEC,
    FLOW_PRIORITY_AI_MIN,
    SCAN_PORT_THRESHOLD,
    SCAN_WINDOW_SEC,
    STATS_MIN_PACKET_COUNT,
    STATS_POLL_INTERVAL_SEC,
    SWEEP_DST_IP_THRESHOLD,
    TIER2_SLOW_AVG_PKT_LEN,
    TIER2_SLOW_DURATION_SEC,
    TIER2_SLOW_MAX_PKTS_PER_SEC,
)

ENV_CONFIG_PATH = "SDN_IDS_CONFIG"
ENV_PREFIX = "SDN_IDS_"

VALID_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
VALID_LOG_FORMATS = ("json", "text")

# Convenient flat environment variable aliases -> (section, field_name)
_FLAT_ENV_ALIASES: Dict[str, Tuple[str, str]] = {
    "SDN_IDS_AI_ENGINE_URL": ("controller", "ai_engine_url"),
    "SDN_IDS_AI_URL": ("controller", "ai_engine_url"),
    "SDN_IDS_OFP_LISTEN_PORT": ("controller", "ofp_listen_port"),
    "SDN_IDS_OF_PORT": ("controller", "ofp_listen_port"),
    "SDN_IDS_WSAPI_HOST": ("controller", "wsapi_host"),
    "SDN_IDS_WSAPI_PORT": ("controller", "wsapi_port"),
    "SDN_IDS_FAIL_POLICY": ("controller", "ai_fail_policy"),
    "SDN_IDS_DATA_COLLECTION": ("controller", "data_collection_mode"),
    "SDN_IDS_COLLECTION_CSV": ("controller", "csv_filepath"),
    "SDN_IDS_AI_HOST": ("inference", "host"),
    "SDN_IDS_AI_PORT": ("inference", "port"),
    "SDN_IDS_RYU_REST_API": ("inference", "ryu_rest_api"),
    "SDN_IDS_RYU_REST_URL": ("inference", "ryu_rest_api"),
    "SDN_IDS_MODEL_MANIFEST": ("inference", "model_manifest_path"),
    "SDN_IDS_HMAC_SECRET": ("security", "hmac_secret"),
    "SDN_IDS_AUTH_MODE": ("security", "auth_mode"),
    "SDN_IDS_HMAC_MAX_SKEW_SEC": ("security", "timestamp_skew_sec"),
    "SDN_IDS_MAX_CONTENT_LENGTH": ("security", "max_content_length"),
    "SDN_IDS_RATE_LIMIT_RPS": ("security", "rate_limit_rps"),
    "SDN_IDS_LOG_LEVEL": ("logging", "level"),
    "SDN_IDS_LOG_FORMAT": ("logging", "format"),
}


def _is_nonbool_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _validate_port(name: str, value: Any) -> None:
    if not _is_nonbool_int(value) or not (1 <= value <= 65535):
        raise ValueError(f"{name} must be an integer in 1..65535, got {value!r}")


def _validate_positive_int(name: str, value: Any) -> None:
    if not _is_nonbool_int(value) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def _validate_non_negative_int(name: str, value: Any) -> None:
    if not _is_nonbool_int(value) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")


def _validate_positive_float(name: str, value: Any) -> None:
    if not _is_finite_number(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")


def _validate_http_url(name: str, value: Any) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty HTTP(S) URL")
    lowered = value.strip().lower()
    if not (lowered.startswith("http://") or lowered.startswith("https://")):
        raise ValueError(f"{name} must start with http:// or https://, got {value!r}")


def _validate_nonempty_str(name: str, value: Any) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")


@dataclass
class ControllerConfig:
    ofp_listen_port: int = 6653
    wsapi_host: str = "127.0.0.1"
    wsapi_port: int = 8080
    ai_engine_url: str = "http://127.0.0.1:5000/detect"
    ai_request_timeout_sec: float = 1.0
    ai_queue_max: int = 256
    ai_max_workers: int = 4
    ai_cb_fail_threshold: int = 5
    ai_cb_cooldown_sec: float = 15.0
    ai_retry_backoff_sec: float = 0.1
    ai_fail_policy: str = "fail_open"
    stats_poll_interval_sec: float = STATS_POLL_INTERVAL_SEC
    stats_min_packet_count: int = STATS_MIN_PACKET_COUNT
    flow_idle_timeout_sec: int = FLOW_IDLE_TIMEOUT_SEC
    drop_hard_timeout_sec: int = DROP_HARD_TIMEOUT_SEC
    scan_window_sec: float = SCAN_WINDOW_SEC
    sweep_dst_ip_threshold: int = SWEEP_DST_IP_THRESHOLD
    scan_port_threshold: int = SCAN_PORT_THRESHOLD
    max_scan_tracker_entries: int = DEFAULT_MAX_SCAN_TRACKER_ENTRIES
    max_flow_history_entries: int = DEFAULT_MAX_FLOW_HISTORY_ENTRIES
    tier2_slow_duration_sec: float = TIER2_SLOW_DURATION_SEC
    tier2_slow_avg_pkt_len: float = TIER2_SLOW_AVG_PKT_LEN
    tier2_slow_max_pkts_per_sec: float = TIER2_SLOW_MAX_PKTS_PER_SEC
    enable_fragment_gating: bool = True
    data_collection_mode: bool = False
    traffic_label: int = 0
    csv_filepath: str = "collected_flows.csv"

    def validate(self) -> None:
        _validate_port("controller.ofp_listen_port", self.ofp_listen_port)
        _validate_nonempty_str("controller.wsapi_host", self.wsapi_host)
        _validate_port("controller.wsapi_port", self.wsapi_port)
        _validate_http_url("controller.ai_engine_url", self.ai_engine_url)
        _validate_positive_float("controller.ai_request_timeout_sec", self.ai_request_timeout_sec)
        _validate_positive_int("controller.ai_queue_max", self.ai_queue_max)
        _validate_positive_int("controller.ai_max_workers", self.ai_max_workers)
        _validate_positive_int("controller.ai_cb_fail_threshold", self.ai_cb_fail_threshold)
        _validate_positive_float("controller.ai_cb_cooldown_sec", self.ai_cb_cooldown_sec)
        _validate_positive_float("controller.ai_retry_backoff_sec", self.ai_retry_backoff_sec)
        if self.ai_fail_policy not in ("fail_open", "fail_closed"):
            raise ValueError(
                f"controller.ai_fail_policy must be 'fail_open' or 'fail_closed', got {self.ai_fail_policy!r}"
            )
        _validate_positive_float("controller.stats_poll_interval_sec", self.stats_poll_interval_sec)
        _validate_positive_int("controller.stats_min_packet_count", self.stats_min_packet_count)
        _validate_non_negative_int("controller.flow_idle_timeout_sec", self.flow_idle_timeout_sec)
        _validate_positive_int("controller.drop_hard_timeout_sec", self.drop_hard_timeout_sec)
        _validate_positive_float("controller.scan_window_sec", self.scan_window_sec)
        _validate_positive_int("controller.sweep_dst_ip_threshold", self.sweep_dst_ip_threshold)
        _validate_positive_int("controller.scan_port_threshold", self.scan_port_threshold)
        _validate_positive_int("controller.max_scan_tracker_entries", self.max_scan_tracker_entries)
        _validate_positive_int("controller.max_flow_history_entries", self.max_flow_history_entries)
        _validate_positive_float("controller.tier2_slow_duration_sec", self.tier2_slow_duration_sec)
        _validate_positive_float("controller.tier2_slow_avg_pkt_len", self.tier2_slow_avg_pkt_len)
        _validate_positive_float(
            "controller.tier2_slow_max_pkts_per_sec", self.tier2_slow_max_pkts_per_sec
        )
        if not isinstance(self.enable_fragment_gating, bool):
            raise ValueError("controller.enable_fragment_gating must be a bool")
        if not isinstance(self.data_collection_mode, bool):
            raise ValueError("controller.data_collection_mode must be a bool")
        if not _is_nonbool_int(self.traffic_label) or self.traffic_label not in (0, 1):
            raise ValueError(
                f"controller.traffic_label must be 0 or 1, got {self.traffic_label!r}"
            )
        _validate_nonempty_str("controller.csv_filepath", self.csv_filepath)


@dataclass
class InferenceConfig:
    host: str = "127.0.0.1"
    port: int = 5000
    model_manifest_path: str = "artifacts/model/model_manifest.json"
    ryu_rest_api: str = "http://127.0.0.1:8080/stats/flowentry/add"
    ryu_request_timeout_sec: float = 2.0
    drop_priority: int = FLOW_PRIORITY_AI_MIN
    drop_hard_timeout_sec: int = DROP_HARD_TIMEOUT_SEC

    def validate(self) -> None:
        _validate_nonempty_str("inference.host", self.host)
        _validate_port("inference.port", self.port)
        _validate_nonempty_str("inference.model_manifest_path", self.model_manifest_path)
        _validate_http_url("inference.ryu_rest_api", self.ryu_rest_api)
        _validate_positive_float("inference.ryu_request_timeout_sec", self.ryu_request_timeout_sec)
        _validate_positive_int("inference.drop_priority", self.drop_priority)
        if self.drop_priority > 65535:
            raise ValueError(
                f"inference.drop_priority must be <= 65535, got {self.drop_priority!r}"
            )
        _validate_positive_int("inference.drop_hard_timeout_sec", self.drop_hard_timeout_sec)


@dataclass
class SecurityConfig:
    auth_mode: str = "hmac"
    hmac_secret: str = ""
    signature_header: str = "X-SDN-IDS-Signature"
    timestamp_skew_sec: float = 30.0
    max_nonces: int = 10000
    mtls_verify_header: str = "X-Client-Cert-Verify"
    mtls_verify_value: str = "SUCCESS"
    allow_insecure_bind: bool = False
    max_content_length: int = 16384
    rate_limit_rps: float = 100.0
    rate_limit_burst: int = 200

    def validate(self) -> None:
        if not isinstance(self.auth_mode, str) or self.auth_mode not in ("hmac", "mtls", "disabled"):
            raise ValueError(
                f"security.auth_mode must be 'hmac', 'mtls', or 'disabled', got {self.auth_mode!r}"
            )
        if not isinstance(self.hmac_secret, str):
            raise ValueError("security.hmac_secret must be a string")
        _validate_nonempty_str("security.signature_header", self.signature_header)
        _validate_positive_float("security.timestamp_skew_sec", self.timestamp_skew_sec)
        _validate_positive_int("security.max_nonces", self.max_nonces)
        _validate_nonempty_str("security.mtls_verify_header", self.mtls_verify_header)
        _validate_nonempty_str("security.mtls_verify_value", self.mtls_verify_value)
        if not isinstance(self.allow_insecure_bind, bool):
            raise ValueError("security.allow_insecure_bind must be a bool")
        _validate_positive_int("security.max_content_length", self.max_content_length)
        _validate_positive_float("security.rate_limit_rps", self.rate_limit_rps)
        _validate_positive_int("security.rate_limit_burst", self.rate_limit_burst)


@dataclass
class TrainingConfig:
    random_state: int = 42
    n_estimators: int = 200
    learning_rate: float = 0.05
    output_dir: str = "artifacts/model"

    def validate(self) -> None:
        _validate_non_negative_int("training.random_state", self.random_state)
        _validate_positive_int("training.n_estimators", self.n_estimators)
        _validate_positive_float("training.learning_rate", self.learning_rate)
        _validate_nonempty_str("training.output_dir", self.output_dir)


@dataclass
class LoggingConfig:
    level: str = "INFO"
    format: str = "json"

    def validate(self) -> None:
        if not isinstance(self.level, str) or self.level.upper() not in VALID_LOG_LEVELS:
            raise ValueError(
                f"logging.level must be one of {VALID_LOG_LEVELS}, got {self.level!r}"
            )
        self.level = self.level.upper()
        if not isinstance(self.format, str) or self.format.lower() not in VALID_LOG_FORMATS:
            raise ValueError(
                f"logging.format must be one of {VALID_LOG_FORMATS}, got {self.format!r}"
            )
        self.format = self.format.lower()


@dataclass
class SDNIDSConfig:
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    security: SecurityConfig = field(default_factory=SecurityConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    def validate(self) -> None:
        self.controller.validate()
        self.inference.validate()
        self.security.validate()
        self.training.validate()
        self.logging.validate()


_SECTION_TYPES: Dict[str, Type[Any]] = {
    "controller": ControllerConfig,
    "inference": InferenceConfig,
    "security": SecurityConfig,
    "training": TrainingConfig,
    "logging": LoggingConfig,
}


def default_config_path() -> Path:
    """Return the repository-level ``config/default.json`` path."""
    return Path(__file__).resolve().parents[3] / "config" / "default.json"


def _parse_bool(raw: str, key: str) -> bool:
    lowered = raw.strip().lower()
    if lowered in ("1", "true", "yes", "on"):
        return True
    if lowered in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean value for {key}: {raw!r}")


def _coerce_env_value(raw: str, default_value: Any, key: str) -> Any:
    if isinstance(default_value, bool):
        return _parse_bool(raw, key)
    if isinstance(default_value, int):
        try:
            return int(raw.strip())
        except ValueError as exc:
            raise ValueError(f"Invalid integer value for {key}: {raw!r}") from exc
    if isinstance(default_value, float):
        try:
            return float(raw.strip())
        except ValueError as exc:
            raise ValueError(f"Invalid float value for {key}: {raw!r}") from exc
    return raw


def _read_json_file(path: Path) -> Dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except OSError as exc:
        raise ValueError(f"Failed to read config file {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in config file {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Config file {path} must contain a JSON object at top level")
    return data


def _merge_section_dict(
    target: Dict[str, Dict[str, Any]], incoming: Mapping[str, Any], source: str
) -> None:
    for section, values in incoming.items():
        if section not in _SECTION_TYPES:
            raise ValueError(f"Unknown config section {section!r} in {source}")
        if not isinstance(values, Mapping):
            raise ValueError(f"Config section {section!r} in {source} must be an object")
        valid_fields = {f.name for f in fields(_SECTION_TYPES[section])}
        for key, value in values.items():
            if key not in valid_fields:
                raise ValueError(f"Unknown config key '{section}.{key}' in {source}")
            target[section][key] = value


def _apply_env_overrides(
    merged: Dict[str, Dict[str, Any]], environ: Mapping[str, str]
) -> None:
    defaults = {sec: cls() for sec, cls in _SECTION_TYPES.items()}
    valid_fields_by_section = {
        sec: {f.name for f in fields(cls)} for sec, cls in _SECTION_TYPES.items()
    }

    # 1) Flat aliases first
    for env_key, (section, field_name) in _FLAT_ENV_ALIASES.items():
        if env_key in environ:
            default_val = getattr(defaults[section], field_name)
            merged[section][field_name] = _coerce_env_value(
                environ[env_key], default_val, env_key
            )

    # 2) Structured SDN_IDS_<SECTION>__<FIELD> overrides take precedence over flat aliases
    for env_key, raw_val in environ.items():
        if not env_key.startswith(ENV_PREFIX) or env_key == ENV_CONFIG_PATH:
            continue
        if env_key in _FLAT_ENV_ALIASES:
            continue
        remainder = env_key[len(ENV_PREFIX) :]
        if "__" not in remainder:
            continue
        section_raw, field_raw = remainder.split("__", 1)
        section = section_raw.lower()
        field_name = field_raw.lower()
        if section not in _SECTION_TYPES:
            raise ValueError(f"Unknown config section {section!r} in environment variable {env_key}")
        if field_name not in valid_fields_by_section[section]:
            raise ValueError(
                f"Unknown config key '{section}.{field_name}' in environment variable {env_key}"
            )
        default_val = getattr(defaults[section], field_name)
        merged[section][field_name] = _coerce_env_value(raw_val, default_val, env_key)


def load_config(
    config_path: Optional[Any] = None,
    environ: Optional[Mapping[str, str]] = None,
    use_default_file: bool = True,
) -> SDNIDSConfig:
    """Load configuration with precedence: defaults < default.json < explicit/ENV file < SDN_IDS_* env."""
    env = os.environ if environ is None else environ
    merged: Dict[str, Dict[str, Any]] = {sec: {} for sec in _SECTION_TYPES}

    if use_default_file:
        default_file = default_config_path()
        if default_file.is_file():
            _merge_section_dict(merged, _read_json_file(default_file), str(default_file))

    explicit_path = config_path if config_path is not None else env.get(ENV_CONFIG_PATH)
    if explicit_path:
        path_obj = Path(explicit_path)
        _merge_section_dict(merged, _read_json_file(path_obj), str(path_obj))

    _apply_env_overrides(merged, env)

    config = SDNIDSConfig(
        controller=ControllerConfig(**merged["controller"]),
        inference=InferenceConfig(**merged["inference"]),
        security=SecurityConfig(**merged["security"]),
        training=TrainingConfig(**merged["training"]),
        logging=LoggingConfig(**merged["logging"]),
    )
    config.validate()
    return config
