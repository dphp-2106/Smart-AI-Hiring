"""
Location scoring feature.
The JD prefers Pune/Noida; accepts Delhi NCR, Hyderabad, Mumbai.
India is strongly preferred; outside India is lower priority.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Tuple

from src import config
from src.utils import clamp

logger = logging.getLogger(__name__)


def compute_location_penalty(candidate: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
    """
    Compute a location penalty multiplier based on JD location preferences (R4).

    Tiers:
        Tier 1 (1.0): Pune, Noida, Delhi NCR, Mumbai, Hyderabad, Bengaluru
        Tier 2 (0.95): Other India cities
        Tier 3 (0.80 / 0.75): Outside India (0.80 if willing to relocate, 0.75 if not)
    """
    profile = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})

    location: str = profile.get("location", "").strip().lower()
    country: str = profile.get("country", "").strip()
    willing_to_relocate: bool = signals.get("willing_to_relocate", False)

    is_india = country.strip().lower() in {"india", "in"}

    tier1_cities = {"pune", "noida", "gurgaon", "gurugram", "delhi", "new delhi", "ncr",
                    "hyderabad", "mumbai", "bengaluru", "bangalore"}

    if any(city in location for city in tier1_cities):
        multiplier = config.PENALTY_LOCATION_TIER_1
        location_tier = "tier1_metro"
    elif is_india:
        multiplier = config.PENALTY_LOCATION_TIER_2
        location_tier = "tier2_india_other"
    else:
        multiplier = config.PENALTY_LOCATION_TIER_3 if willing_to_relocate else 0.75
        location_tier = "tier3_abroad"

    return multiplier, {
        "location": profile.get("location", ""),
        "country": country,
        "willing_to_relocate": willing_to_relocate,
        "location_tier": location_tier,
        "location_multiplier": multiplier,
    }
