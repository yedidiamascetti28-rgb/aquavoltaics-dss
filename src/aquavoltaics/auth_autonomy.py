"""Operator authentication (PIN / 3x3 pattern), custom pond specs, and Autonomy Levels 1-3."""

from __future__ import annotations

import hashlib
import hmac
import secrets
from dataclasses import dataclass
from typing import Any

import pandas as pd

from aquavoltaics.config import PondConfig

DEFAULT_POND_ID = "default_sim"

DEFAULT_POND_SPEC: dict[str, Any] = {
    "id": DEFAULT_POND_ID,
    "name_en": "Default Simulation Profile",
    "name_he": "תצורת סימולציה (ברירת מחדל)",
    "is_default": True,
    "surface_area_m2": 400.0,
    "avg_depth_m": 1.25,
    "volume_m3": 500.0,
    "direct_volume_override": False,
    "shading_pct": 75,
    "nominal_recirculation_m3_hr": 45.0,
    "mullet_biomass_kg": 2500,
    "prawn_biomass_kg": 350,
    "salinity_ppt": 2.5,
}

VECTOR_ICON_IDS = (
    "water",
    "solar",
    "filter",
    "oxygen",
    "controller",
    "lab",
    "telemetry",
    "system",
)


@dataclass(frozen=True)
class SafetyLimits:
    """Bounded operational limits for Autonomy Level 3 + hard PLC safety cutoff."""

    feed_min_pct: int = 0
    feed_max_pct: int = 100
    recirc_min_pct: int = 80
    recirc_max_pct: int = 140
    plc_do_cutoff_mg_l: float = 4.0


def pond_differs_from_default(spec: dict[str, Any]) -> bool:
    """Return True if pond dimensions or biological parameters differ from default simulation."""
    checks = [
        abs(float(spec.get("surface_area_m2", 400.0)) - 400.0) > 1e-3,
        abs(float(spec.get("avg_depth_m", 1.25)) - 1.25) > 1e-3,
        abs(float(spec.get("volume_m3", 500.0)) - 500.0) > 1e-3,
        abs(float(spec.get("shading_pct", 75)) - 75.0) > 1e-3,
        abs(float(spec.get("nominal_recirculation_m3_hr", 45.0)) - 45.0) > 1e-3,
        abs(float(spec.get("mullet_biomass_kg", 2500)) - 2500.0) > 1e-3,
        abs(float(spec.get("prawn_biomass_kg", 350)) - 350.0) > 1e-3,
        abs(float(spec.get("salinity_ppt", 2.5)) - 2.5) > 1e-3,
    ]
    return any(checks)


def validate_custom_pond_name(name: str, spec: dict[str, Any]) -> bool:
    """Require a non-empty pond name whenever saving a custom pond or non-default dimensions."""
    cleaned = name.strip()
    if cleaned:
        return True
    return not pond_differs_from_default(spec)


def has_saved_operator_profile(profile: dict[str, Any] | None) -> bool:
    """Return True when an operator profile has both a saved name and a configured PIN/3x3 code."""
    if not isinstance(profile, dict):
        return False
    name = str(profile.get("name", "")).strip()
    auth_mode = str(profile.get("auth_mode", "")).strip()
    auth_hash = str(profile.get("auth_hash", "")).strip()
    auth_salt = str(profile.get("auth_salt", "")).strip()
    return bool(name and auth_mode in ("pin", "pattern") and auth_hash and auth_salt)


def can_save_custom_pond(
    spec: dict[str, Any],
    is_authenticated: bool,
    operator_profile: dict[str, Any] | None,
) -> bool:
    """Require a saved and authenticated operator profile to persist non-default custom pond dimensions."""
    if not pond_differs_from_default(spec):
        return True
    return bool(is_authenticated) and has_saved_operator_profile(operator_profile)


def pond_spec_to_config(
    spec: dict[str, Any],
    shading_override: float | None = None,
    salinity_override: float | None = None,
    mullet_override: float | None = None,
    prawn_override: float | None = None,
) -> PondConfig:
    """Convert a saved/custom pond dictionary into a physical PondConfig."""
    is_def = bool(spec.get("is_default", False))
    area = float(spec.get("surface_area_m2", 400.0))
    depth = float(spec.get("avg_depth_m", 1.25))
    vol = float(spec.get("volume_m3", area * depth))
    return PondConfig(
        volume_m3=vol,
        surface_area_m2=None if is_def else area,
        mullet_biomass_kg=float(
            mullet_override if mullet_override is not None else spec.get("mullet_biomass_kg", 2500.0)
        ),
        prawn_biomass_kg=float(
            prawn_override if prawn_override is not None else spec.get("prawn_biomass_kg", 350.0)
        ),
        shading_pct=float(
            shading_override if shading_override is not None else spec.get("shading_pct", 75.0)
        ),
        salinity_ppt=float(
            salinity_override if salinity_override is not None else spec.get("salinity_ppt", 2.5)
        ),
        nominal_recirculation_m3_hr=float(spec.get("nominal_recirculation_m3_hr", 45.0)),
    )


def validate_pin_code(pin: str) -> bool:
    """Return True if candidate is an exact 4-digit numeric PIN."""
    cleaned = str(pin).strip()
    return len(cleaned) == 4 and all("0" <= ch <= "9" for ch in cleaned)


def normalize_pattern_code(raw: str | list[int] | tuple[int, ...]) -> list[int]:
    """Normalize a 3x3 grid pattern ('0-1-4-7' or [0, 1, 4, 7]) into integer node indices."""
    if isinstance(raw, (list, tuple)):
        items = list(raw)
    else:
        text = str(raw).strip()
        if not text:
            return []
        sep = "-" if "-" in text else ","
        items = [part.strip() for part in text.split(sep) if part.strip()]
    nodes: list[int] = []
    for item in items:
        try:
            idx = int(item)
        except (TypeError, ValueError):
            return []
        nodes.append(idx)
    return nodes


def validate_pattern_code(raw: str | list[int] | tuple[int, ...]) -> bool:
    """Require at least 4 distinct grid nodes in [0..8] for the 3x3 glide pattern."""
    nodes = normalize_pattern_code(raw)
    if len(nodes) < 4:
        return False
    if any(n < 0 or n > 8 for n in nodes):
        return False
    return len(set(nodes)) == len(nodes)


def canonicalize_secret(mode: str, secret: str | list[int] | tuple[int, ...]) -> str:
    """Convert PIN or 3x3 pattern to canonical string representation."""
    if mode == "pin":
        return str(secret).strip()
    if mode == "pattern":
        nodes = normalize_pattern_code(secret)
        return "-".join(str(n) for n in nodes)
    return ""


def generate_salt() -> str:
    return secrets.token_hex(16)


def hash_access_secret(mode: str, secret: str | list[int] | tuple[int, ...], salt: str) -> str:
    """Compute SHA-256 salted hash for PIN or 3x3 pattern (never stored in plaintext)."""
    canonical = canonicalize_secret(mode, secret)
    payload = f"{salt}:{mode}:{canonical}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def verify_access_secret(
    mode: str,
    candidate: str | list[int] | tuple[int, ...],
    stored_hash: str,
    salt: str,
) -> bool:
    """Verify candidate PIN or 3x3 pattern against stored salted hash."""
    if not stored_hash or not salt:
        return False
    if mode == "pin" and not validate_pin_code(str(candidate)):
        return False
    if mode == "pattern" and not validate_pattern_code(candidate):
        return False
    expected_hash = hash_access_secret(mode, candidate, salt)
    return hmac.compare_digest(expected_hash, stored_hash)


def resolve_autonomy_control(
    autonomy_level: int,
    is_authenticated: bool,
    emergency_override: bool,
    recommended_decision: dict[str, Any],
    current_row: dict[str, Any] | pd.Series,
    config: PondConfig,
    safety_limits: SafetyLimits | None = None,
    approved_setpoints: dict[str, Any] | None = None,
    approve_clicked: bool = False,
) -> dict[str, Any]:
    """Evaluate effective actuator setpoints under Autonomy Levels 1-3 + Hard PLC safety rules."""
    limits = safety_limits or SafetyLimits()
    do_val = float(current_row["do_mg_l"])
    plc_interlock = do_val < limits.plc_do_cutoff_mg_l

    rec_feed_pct = int(recommended_decision["feed_multiplier_pct"])
    rec_feed_kg = float(recommended_decision["recommended_daily_feed_kg"])
    baseline_feed_kg = float(recommended_decision["baseline_daily_feed_kg"])
    rec_recirc_pct = int(recommended_decision["recirc_multiplier_pct"])
    rec_recirc_m3 = float(recommended_decision["recommended_recirc_m3_hr"])

    result: dict[str, Any] = {
        "autonomy_level": int(autonomy_level),
        "plc_interlock_active": plc_interlock,
        "emergency_override": bool(emergency_override),
        "command_dispatched": False,
        "auth_rejected": False,
        "action_status": "advisory",
        "applied_feed_pct": None,
        "applied_feed_kg": None,
        "applied_recirc_pct": None,
        "applied_recirc_m3_hr": None,
        "hmi_feed_pct": rec_feed_pct,
        "hmi_feed_kg": rec_feed_kg,
        "hmi_recirc_pct": rec_recirc_pct,
        "hmi_recirc_m3_hr": rec_recirc_m3,
    }

    if emergency_override:
        safe_recirc_pct = max(rec_recirc_pct, 115) if plc_interlock else 100
        safe_recirc_m3 = round(config.nominal_recirculation_m3_hr * (safe_recirc_pct / 100.0), 1)
        result.update(
            {
                "command_dispatched": True,
                "action_status": "manual_override",
                "applied_feed_pct": 0,
                "applied_feed_kg": 0.0,
                "applied_recirc_pct": safe_recirc_pct,
                "applied_recirc_m3_hr": safe_recirc_m3,
                "hmi_feed_pct": 0,
                "hmi_feed_kg": 0.0,
                "hmi_recirc_pct": safe_recirc_pct,
                "hmi_recirc_m3_hr": safe_recirc_m3,
            }
        )
        return result

    if plc_interlock:
        plc_recirc_pct = max(rec_recirc_pct, 115)
        plc_recirc_m3 = round(config.nominal_recirculation_m3_hr * (plc_recirc_pct / 100.0), 1)
        result.update(
            {
                "command_dispatched": True,
                "action_status": "plc_interlock",
                "applied_feed_pct": 0,
                "applied_feed_kg": 0.0,
                "applied_recirc_pct": plc_recirc_pct,
                "applied_recirc_m3_hr": plc_recirc_m3,
                "hmi_feed_pct": 0,
                "hmi_feed_kg": 0.0,
                "hmi_recirc_pct": plc_recirc_pct,
                "hmi_recirc_m3_hr": plc_recirc_m3,
            }
        )
        return result

    if autonomy_level == 1:
        return result

    if autonomy_level == 2:
        if approve_clicked:
            if is_authenticated:
                result.update(
                    {
                        "command_dispatched": True,
                        "action_status": "operator_approved",
                        "applied_feed_pct": rec_feed_pct,
                        "applied_feed_kg": rec_feed_kg,
                        "applied_recirc_pct": rec_recirc_pct,
                        "applied_recirc_m3_hr": rec_recirc_m3,
                    }
                )
            else:
                result["auth_rejected"] = True
                if approved_setpoints:
                    result.update(
                        {
                            "action_status": "held_prior",
                            "applied_feed_pct": approved_setpoints.get("feed_pct"),
                            "applied_feed_kg": approved_setpoints.get("feed_kg"),
                            "applied_recirc_pct": approved_setpoints.get("recirc_pct"),
                            "applied_recirc_m3_hr": approved_setpoints.get("recirc_m3_hr"),
                        }
                    )
        elif approved_setpoints:
            result.update(
                {
                    "action_status": "operator_approved",
                    "applied_feed_pct": approved_setpoints.get("feed_pct"),
                    "applied_feed_kg": approved_setpoints.get("feed_kg"),
                    "applied_recirc_pct": approved_setpoints.get("recirc_pct"),
                    "applied_recirc_m3_hr": approved_setpoints.get("recirc_m3_hr"),
                    "hmi_feed_pct": int(approved_setpoints.get("feed_pct", rec_feed_pct)),
                    "hmi_feed_kg": float(approved_setpoints.get("feed_kg", rec_feed_kg)),
                    "hmi_recirc_pct": int(approved_setpoints.get("recirc_pct", rec_recirc_pct)),
                    "hmi_recirc_m3_hr": float(approved_setpoints.get("recirc_m3_hr", rec_recirc_m3)),
                }
            )
        return result

    # Autonomy Level 3: Autonomous Closed-Loop Within Safety Bounds
    bounded_feed_pct = int(
        max(limits.feed_min_pct, min(limits.feed_max_pct, rec_feed_pct))
    )
    bounded_recirc_pct = int(
        max(limits.recirc_min_pct, min(limits.recirc_max_pct, rec_recirc_pct))
    )
    bounded_feed_kg = round(baseline_feed_kg * (bounded_feed_pct / 100.0), 2)
    bounded_recirc_m3 = round(config.nominal_recirculation_m3_hr * (bounded_recirc_pct / 100.0), 1)
    result.update(
        {
            "command_dispatched": True,
            "action_status": "autonomous",
            "applied_feed_pct": bounded_feed_pct,
            "applied_feed_kg": bounded_feed_kg,
            "applied_recirc_pct": bounded_recirc_pct,
            "applied_recirc_m3_hr": bounded_recirc_m3,
            "hmi_feed_pct": bounded_feed_pct,
            "hmi_feed_kg": bounded_feed_kg,
            "hmi_recirc_pct": bounded_recirc_pct,
            "hmi_recirc_m3_hr": bounded_recirc_m3,
        }
    )
    return result


def build_command_log_record(
    timestamp: Any,
    pond_name: str,
    operator_name: str,
    autonomy_level: int,
    severity: str,
    finding: str,
    action: str,
) -> dict[str, Any]:
    """Create a normalized formal SCADA command/alarm log record."""
    ts_str = (
        pd.Timestamp(timestamp).strftime("%Y-%m-%d %H:%M")
        if timestamp is not None
        else "--:--"
    )
    return {
        "timestamp": ts_str,
        "pond_name": pond_name,
        "operator_name": operator_name,
        "autonomy_level": int(autonomy_level),
        "severity": severity,
        "finding": finding,
        "action": action,
    }
