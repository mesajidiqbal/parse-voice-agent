"""Luma Bistro's facts, as data. No logic lives in this module."""

from __future__ import annotations

from voice_agent.restaurant.profile import RestaurantProfile

LUMA_BISTRO = RestaurantProfile(
    name="Luma Bistro",
    timezone="America/Los_Angeles",
    closed_weekdays=frozenset({0}),  # Monday
    hours_open="17:00",
    hours_close="22:00",
    slot_minutes=30,
    max_party=8,
)
