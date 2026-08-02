"""Active restaurant profile selection.

A second restaurant is added by writing one new module (facts as data, like
``luma_bistro.py``) and one dict entry below — a plain lookup, not a plugin
registry.
"""

from __future__ import annotations

from voice_agent.core.config import settings
from voice_agent.restaurant.luma_bistro import LUMA_BISTRO
from voice_agent.restaurant.profile import (
    DateResolutionError,
    PhoneValidationError,
    RestaurantProfile,
    ValidationResult,
    mask_confirmation_code,
    mask_phone,
    mask_pii_in_text,
    normalize_phone,
    resolve_date,
    validate_reservation_request,
)

_PROFILES: dict[str, RestaurantProfile] = {
    "luma_bistro": LUMA_BISTRO,
}


def get_restaurant(profile_key: str | None = None) -> RestaurantProfile:
    """Return the active restaurant profile.

    Looks up ``profile_key`` (default: ``settings.restaurant_profile``, env
    var ``RESTAURANT_PROFILE``, default ``"luma_bistro"``) in a plain dict.
    """
    key = profile_key or settings.restaurant_profile
    try:
        return _PROFILES[key]
    except KeyError as exc:
        raise KeyError(f"Unknown restaurant profile {key!r}. Known: {sorted(_PROFILES)}") from exc


__all__ = [
    "DateResolutionError",
    "PhoneValidationError",
    "RestaurantProfile",
    "ValidationResult",
    "get_restaurant",
    "mask_confirmation_code",
    "mask_phone",
    "mask_pii_in_text",
    "normalize_phone",
    "resolve_date",
    "validate_reservation_request",
]
