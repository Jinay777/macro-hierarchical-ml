"""Official inflation targets (mid-points, % y/y) by country and year: INFTEFF_NSA proxy.

These targets are announced before they apply, so they are point-in-time. Values are the
mid-point of the announced range for the calendar year. Where a central bank has no
numerical target, a fixed reference rate is used (noted below). Pre-1999 years reuse the
earliest value; they only serve the z-score warm-up.

Sources: central-bank publications (RBA, BoC, SNB, ECB, BoE, BoJ, Riksbank, Fed, BoK,
BNM, MAS, BoT, BCB/CMN, CBRT, SARB, Banxico, NBP). Values are compiled from those
announcements and should be spot-checked before publication of results; see DIFFERENCES.md.

JPMaQS' INFTEFF is an *effective* target, which adjusts official targets that lack
credibility. We use official targets only, a simplification that matters most for TRY.
"""
from __future__ import annotations

import pandas as pd

# {cid: {first_year: target}}; each value applies until the next key
TARGETS: dict[str, dict[int, float]] = {
    "AUD": {1990: 2.5},
    "CAD": {1990: 3.0, 1995: 2.0},
    "CHF": {1990: 1.0},                       # SNB price stability = 0-2%
    "EUR": {1990: 1.9, 2021: 2.0},            # "below but close to 2%", symmetric 2% from 2021
    "GBP": {1990: 2.5, 2004: 2.0},            # RPIX 2.5% -> CPI 2% (Dec-2003)
    "JPY": {1990: 1.0, 2013: 2.0},            # no target before 2012 (1% "goal" 2012); 2% from Jan-2013
    "SEK": {1990: 2.0},
    "USD": {1990: 2.0},                       # implicit before Jan-2012, explicit after
    "KRW": {1990: 3.0, 1998: 9.0, 1999: 3.0, 2000: 2.5, 2001: 3.0, 2004: 3.0, 2007: 3.0,
            2010: 3.0, 2013: 3.0, 2016: 2.0},
    "MYR": {1990: 2.5},                       # no numerical target (reference rate)
    "SGD": {1990: 2.0},                       # no numerical target; MAS core ~2% reference
    "THB": {1990: 1.75, 2015: 2.5, 2020: 2.0},  # core 0-3.5 / 0.5-3; headline 2.5+-1.5; 1-3
    "TWD": {1990: 2.0},                       # no numerical target (not in universe)
    "BRL": {1990: 8.0, 2000: 6.0, 2001: 4.0, 2002: 3.5, 2003: 4.0, 2004: 5.5, 2005: 4.5,
            2019: 4.25, 2020: 4.0, 2021: 3.75, 2022: 3.5, 2023: 3.25, 2024: 3.0},
    "TRY": {1990: 35.0, 2003: 20.0, 2004: 12.0, 2005: 8.0, 2006: 5.0, 2007: 4.0, 2009: 7.5,
            2010: 6.5, 2011: 5.5, 2012: 5.0, 2024: 38.0, 2025: 14.0, 2026: 9.0},  # 2024+ interim targets
    "ZAR": {1990: 4.5, 2026: 3.0},            # 3-6% band mid-point; 3% target from 2026
    "MXN": {1990: 13.0, 2000: 10.0, 2001: 6.5, 2002: 4.5, 2003: 3.0},
    "PLN": {1990: 7.2, 2000: 6.1, 2001: 7.0, 2002: 5.0, 2003: 3.0, 2004: 2.5},
}


def target_series(cid: str, start="1990-01-01", end=None) -> pd.Series:
    """Daily (business-day) target for one country."""
    end = end or pd.Timestamp.today().normalize()
    days = pd.bdate_range(start, end)
    t = TARGETS[cid]
    years = sorted(t)
    vals = [t[max([y for y in years if y <= d.year] or [years[0]])] for d in days]
    return pd.Series(vals, index=days, name=cid)
