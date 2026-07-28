"""
generate_data.py
-----------------
Generates a SYNTHETIC dataset that mirrors the schema and statistical
properties of the real Kaggle "Google Analytics Customer Revenue
Prediction" dataset (train.csv is ~24GB and requires a Kaggle login to
download, so it can't be bundled with this project).

The synthetic data:
  - has the same raw columns as the real export, including JSON-encoded
    'device', 'geoNetwork', 'totals', 'trafficSource' fields
  - reproduces the extreme class imbalance (~1-3% of visits convert)
  - bakes in a hidden "engagement" signal that drives purchase
    probability and revenue, so that when we train models on it,
    features like hits / pageviews / timeOnSite / newVisits genuinely
    come out as important -- same as in the original project.

Nothing here is real user data.
"""
import json
import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

RNG_SEED = 42

CHANNELS = ["Organic Search", "Direct", "Referral", "Social", "Paid Search", "Affiliates", "Display"]
CHANNEL_W = [0.42, 0.18, 0.15, 0.12, 0.07, 0.04, 0.02]

BROWSERS = ["Chrome", "Safari", "Firefox", "Edge", "Internet Explorer", "Opera"]
BROWSER_W = [0.62, 0.19, 0.08, 0.06, 0.03, 0.02]

OS_LIST = ["Windows", "Macintosh", "Android", "iOS", "Linux", "Chrome OS"]
OS_W = [0.36, 0.20, 0.19, 0.13, 0.07, 0.05]

DEVICE_CATEGORY = ["desktop", "mobile", "tablet"]
DEVICE_W = [0.62, 0.32, 0.06]

COUNTRIES = ["United States", "India", "United Kingdom", "Canada", "Germany",
             "France", "Japan", "Brazil", "Australia", "Mexico", "Vietnam",
             "Turkey", "Netherlands", "Indonesia", "Other"]
COUNTRY_W = [0.42, 0.09, 0.07, 0.06, 0.05, 0.05, 0.04, 0.04, 0.03, 0.03, 0.02, 0.02, 0.02, 0.02, 0.04]

CONTINENT_MAP = {
    "United States": "Americas", "Canada": "Americas", "Brazil": "Americas", "Mexico": "Americas",
    "United Kingdom": "Europe", "Germany": "Europe", "France": "Europe", "Netherlands": "Europe", "Turkey": "Europe",
    "India": "Asia", "Japan": "Asia", "Vietnam": "Asia", "Indonesia": "Asia",
    "Australia": "Oceania", "Other": "Other",
}

TRAFFIC_SOURCE = ["google", "youtube.com", "(direct)", "facebook.com", "mail.google.com", "bing", "other"]
TRAFFIC_MEDIUM = ["organic", "referral", "cpc", "(none)", "affiliate"]


def _weighted_choice(rng, options, weights, n):
    return rng.choice(options, size=n, p=weights)


def generate_raw_visits(n_visits: int = 25_000, seed: int = RNG_SEED) -> pd.DataFrame:
    """Generate n_visits raw visit-level rows spanning Aug 2016 - Jan 2018,
    matching the real competition's train.csv date range, with the same
    raw / JSON-nested column layout."""
    rng = np.random.default_rng(seed)
    py_rng = random.Random(seed)

    # ~1 customer generates ~2.3 visits on average (matches "many visits, few customers")
    n_customers = max(500, int(n_visits / 2.3))
    customer_ids = [f"{py_rng.getrandbits(60):020d}" for _ in range(n_customers)]

    # Hidden per-customer "engagement propensity" (drives purchase probability)
    engagement = rng.beta(a=1.4, b=9.0, size=n_customers)  # right-skewed, most customers low-engagement

    start_date = datetime(2016, 8, 1)
    end_date = datetime(2018, 1, 31)
    span_days = (end_date - start_date).days

    rows = []
    visit_counter = {}
    for i in range(n_visits):
        cust_idx = rng.integers(0, n_customers)
        cust_id = customer_ids[cust_idx]
        eng = engagement[cust_idx]

        visit_counter[cust_id] = visit_counter.get(cust_id, 0) + 1
        visit_number = visit_counter[cust_id]

        day_offset = rng.integers(0, span_days)
        visit_dt = start_date + timedelta(days=int(day_offset), seconds=int(rng.integers(0, 86400)))
        date_str = visit_dt.strftime("%Y%m%d")
        visit_start_time = int(visit_dt.timestamp())

        channel = _weighted_choice(rng, CHANNELS, CHANNEL_W, 1)[0]
        browser = _weighted_choice(rng, BROWSERS, BROWSER_W, 1)[0]
        os_ = _weighted_choice(rng, OS_LIST, OS_W, 1)[0]
        device_cat = _weighted_choice(rng, DEVICE_CATEGORY, DEVICE_W, 1)[0]
        is_mobile = device_cat in ("mobile", "tablet")
        country = _weighted_choice(rng, COUNTRIES, COUNTRY_W, 1)[0]
        continent = CONTINENT_MAP.get(country, "Other")
        src = _weighted_choice(rng, TRAFFIC_SOURCE, [0.5, 0.08, 0.22, 0.08, 0.05, 0.05, 0.02], 1)[0]
        medium = _weighted_choice(rng, TRAFFIC_MEDIUM, [0.5, 0.2, 0.15, 0.1, 0.05], 1)[0]

        # engagement drives hits / pageviews / time-on-site (with noise)
        hits = max(1, int(rng.poisson(lam=1 + eng * 45)))
        pageviews = max(1, min(hits, int(rng.poisson(lam=1 + eng * 30))))
        time_on_site = max(0, int(rng.normal(loc=eng * 900, scale=120)))
        bounce = 1 if hits <= 1 else 0
        new_visit = 1 if visit_number == 1 else 0

        # purchase probability rises steeply with engagement -> realistic <2% conversion
        purchase_logit = -5.2 + 9.0 * eng + 0.015 * hits + 0.01 * pageviews
        purchase_prob = 1 / (1 + np.exp(-purchase_logit))
        purchased = rng.random() < purchase_prob

        revenue = 0.0
        if purchased:
            # revenue in micros like the real dataset (transactionRevenue is *1e6)
            base_value = rng.lognormal(mean=3.8, sigma=0.9) * (1 + eng)
            revenue = round(base_value, 2)

        totals = {
            "hits": hits,
            "pageviews": pageviews,
            "timeOnSite": time_on_site,
            "bounces": bounce,
            "newVisits": new_visit,
            "transactionRevenue": int(revenue * 1_000_000) if purchased else None,
        }
        device = {
            "browser": browser,
            "operatingSystem": os_,
            "isMobile": bool(is_mobile),
            "deviceCategory": device_cat,
        }
        geo = {
            "continent": continent,
            "country": country,
        }
        traffic = {
            "source": src,
            "medium": medium,
            "campaign": "(not set)",
        }

        rows.append({
            "fullVisitorId": cust_id,
            "channelGrouping": channel,
            "date": date_str,
            "sessionId": f"{cust_id}_{visit_start_time}",
            "socialEngagementType": "Not Socially Engaged",
            "visitId": visit_start_time,
            "visitNumber": visit_number,
            "visitStartTime": visit_start_time,
            "device": json.dumps(device),
            "geoNetwork": json.dumps(geo),
            "totals": json.dumps(totals),
            "trafficSource": json.dumps(traffic),
        })

    df = pd.DataFrame(rows)
    return df


if __name__ == "__main__":
    df = generate_raw_visits(25_000)
    df.to_csv("synthetic_raw_visits.csv", index=False)
    print(df.shape)
    print(df.head(3))
