"""
Aggregate review analytics and statistical summary.

Computes derived metrics from raw scraped review data including
helpfulness ratios, controversy scores, review velocity, rating
distribution analysis, and reviewer demographics.

Formulas and interpretations are documented inline.
"""

import calendar
import math
import re
import statistics
from collections import Counter
from datetime import date, datetime, timedelta


def _safe_int(val):
    """
    Safely convert a value to int, returning 0 on failure.

    Handles comma-formatted numbers like "1,234" common in scraped data.
    Also handles string floats like "5.0".
    Rejects booleans, None, and non-finite values (NaN/Inf).
    """
    if val is None or isinstance(val, bool):
        return 0
    try:
        f = float(str(val).replace(",", "").strip())
        if not math.isfinite(f):
            return 0
        return int(f)
    except (ValueError, TypeError, OverflowError):
        return 0


def _safe_float(val):
    """Safely convert a value to float, returning 0.0 on failure."""
    if val is None or isinstance(val, bool):
        return 0.0
    try:
        f = float(str(val).replace(",", "").strip())
        return f if math.isfinite(f) else 0.0
    except (ValueError, TypeError):
        return 0.0


def _parse_score(val):
    """
    Parse a review star score in [1.0, 5.0] without truncating floats.

    Returns int for whole numbers (e.g. "5", "4.0" -> 4), float for fractional
    scores in [1.0, 5.0] (e.g. "4.7" -> 4.7), or None if invalid/out-of-range.
    """
    if val is None or isinstance(val, bool):
        return None
    s = str(val).replace(",", "").strip()
    if not s:
        return None
    try:
        f = float(s)
    except (ValueError, TypeError):
        return None
    if not math.isfinite(f) or f < 1.0 or f > 5.0:
        return None
    return int(f) if f.is_integer() else f


def _round_percentages_to_100(counts_map):
    """Round bucket counts to 1-decimal percentages summing to 100.0 via Largest Remainder."""
    total = sum(counts_map.values())
    if total <= 0:
        return {k: 0.0 for k in counts_map}

    tenths = {}
    remainders = []
    for idx, (key, count) in enumerate(counts_map.items()):
        exact = (count / total) * 1000.0
        floored = math.floor(exact)
        tenths[key] = floored
        remainders.append((exact - floored, count, -idx, key))

    missing = 1000 - sum(tenths.values())
    remainders.sort(reverse=True)
    for i in range(max(0, missing)):
        tenths[remainders[i][3]] += 1

    return {k: round(v / 10.0, 1) for k, v in tenths.items()}


def _subtract_months(dt, months):
    """Subtract calendar months from a datetime, clamping day for short months and leap years."""
    total_months = (dt.year * 12 + (dt.month - 1)) - months
    if total_months < 0:
        return None
    target_year, month_idx = divmod(total_months, 12)
    if target_year < 1:
        return None
    target_month = month_idx + 1
    max_day = calendar.monthrange(target_year, target_month)[1]
    return dt.replace(year=target_year, month=target_month, day=min(dt.day, max_day))


def _parse_date(date_str):
    """
    Parse Flipkart review dates into approximate datetime objects.

    Handles multiple formats:
    1. Natural/relative: "today", "yesterday", "a month ago", "5 months ago", "3 days ago"
    2. Absolute day-month-year / month-day-year: "15 Jan, 2024", "Jan 15, 2024"
    3. Absolute month-year: "Jan, 2024", "October 2023"
    4. ISO: "2024-01-15"

    Future dates (> now) and invalid calendar/leap-year dates return None.

    Returns:
        datetime or None if parsing fails.
    """
    now = datetime.now()
    if isinstance(date_str, datetime):
        return date_str if date_str <= now else None
    if isinstance(date_str, date):
        dt = datetime(date_str.year, date_str.month, date_str.day)
        return dt if dt <= now else None
    if not date_str or not isinstance(date_str, str):
        return None

    cleaned = re.sub(r"\s+", " ", date_str.strip())
    if not cleaned:
        return None

    lower = cleaned.lower()
    if lower in ("today", "just now", "now"):
        return now
    if lower == "yesterday":
        return now - timedelta(days=1)

    # 1. Relative dates: "N unit(s) ago" or "a/an unit ago"
    rel_match = re.match(
        r"^(\d+|a|an)\s+(second|sec|minute|min|hour|hr|day|week|wk|month|mo|year|yr)s?\s+ago$",
        lower,
    )
    if rel_match:
        raw_amount = rel_match.group(1)
        amount = 1 if raw_amount in ("a", "an") else int(raw_amount)
        unit = rel_match.group(2)
        try:
            if unit in ("second", "sec"):
                return now - timedelta(seconds=amount)
            elif unit in ("minute", "min"):
                return now - timedelta(minutes=amount)
            elif unit in ("hour", "hr"):
                return now - timedelta(hours=amount)
            elif unit == "day":
                return now - timedelta(days=amount)
            elif unit in ("week", "wk"):
                return now - timedelta(weeks=amount)
            elif unit in ("month", "mo"):
                return _subtract_months(now, amount)
            elif unit in ("year", "yr"):
                return _subtract_months(now, amount * 12)
        except (ValueError, OverflowError):
            return None

    def _norm_month(token):
        return "Sep" if token.lower() == "sept" else token

    # 2a. "15 Jan, 2024" or "15 January 2024"
    full_match = re.match(
        r"^(\d{1,2})\s+([A-Za-z]+),?\s+(\d{4})$",
        cleaned,
    )
    if full_match:
        day_part, mon_part, year_part = full_match.group(1), _norm_month(full_match.group(2)), full_match.group(3)
        for fmt in ("%d %b %Y", "%d %B %Y"):
            try:
                dt = datetime.strptime(f"{day_part} {mon_part} {year_part}", fmt)
                return dt if dt <= now else None
            except ValueError:
                continue

    # 2b. "Jan 15, 2024" or "January 15, 2024"
    mdy_match = re.match(
        r"^([A-Za-z]+)\s+(\d{1,2}),?\s+(\d{4})$",
        cleaned,
    )
    if mdy_match:
        mon_part, day_part, year_part = _norm_month(mdy_match.group(1)), mdy_match.group(2), mdy_match.group(3)
        for fmt in ("%b %d %Y", "%B %d %Y"):
            try:
                dt = datetime.strptime(f"{mon_part} {day_part} {year_part}", fmt)
                return dt if dt <= now else None
            except ValueError:
                continue

    # 3. "Jan, 2024" or "January 2024"
    month_year_match = re.match(
        r"^([A-Za-z]+),?\s+(\d{4})$",
        cleaned,
    )
    if month_year_match:
        mon_part, year_part = _norm_month(month_year_match.group(1)), month_year_match.group(2)
        for fmt in ("%b %Y", "%B %Y"):
            try:
                dt = datetime.strptime(f"{mon_part} {year_part}", fmt)
                return dt if dt <= now else None
            except ValueError:
                continue

    # 4. ISO format "2024-01-15" (or ISO timestamp prefix "2024-01-15T...")
    iso_match = re.match(r"^(\d{4})-(\d{2})-(\d{2})(?:$|[T\s])", cleaned)
    if iso_match:
        try:
            dt = datetime(
                int(iso_match.group(1)),
                int(iso_match.group(2)),
                int(iso_match.group(3)),
            )
            return dt if dt <= now else None
        except ValueError:
            pass

    return None


def compute_summary(reviews, summary_data=None):
    """
    Compute comprehensive analytics summary from review data.

    Args:
        reviews: list of individual review dicts (with review_score, upvote, etc.).
        summary_data: optional dict with aggregate metadata from scraper
                      (avg_rating, total_ratings, star distribution, etc.).

    Returns:
        dict with computed analytics metrics.

    Key formulas:
        avg_rating      = mean(valid scores)          [excludes missing/invalid]
        median_rating   = median(valid scores)
        std_deviation   = sample std dev of scores    [requires ≥2 observations]
        controversy     = normalized (std_dev/2) * (0.5 + extreme_ratio*0.5)
                          where extreme_ratio = (5-star + 1-star) / total_scored
                          clamped to [0, 1]
        helpfulness     = upvotes / (upvotes + downvotes) per review, averaged
        certified_pct   = certified_buyers / total_reviews * 100
    """
    reviews = [r for r in (reviews or []) if isinstance(r, dict)]
    if not reviews:
        return {"total_reviews": 0, "message": "No reviews to analyze"}

    # --- Valid scores only (1.0–5.0 range, no float truncation) ---
    # BUG FIX A2: Use 'total_reviews' key (not 'error') for empty case.
    # BUG FIX: Exclude 0/invalid/out-of-range scores from rating calculations
    # while preserving exact float scores (e.g. "4.7") without truncating to 4.
    parsed_scores = [_parse_score(r.get("review_score")) for r in reviews]
    scores = [s for s in parsed_scores if s is not None]
    star_buckets = [int(math.floor(s + 0.5)) for s in scores]

    upvotes = [max(0, _safe_int(r.get("upvote", 0))) for r in reviews]
    downvotes = [max(0, _safe_int(r.get("downvote", 0))) for r in reviews]

    # --- Basic Rating Stats ---
    avg_rating = round(statistics.mean(scores), 2) if scores else None
    median_rating = round(statistics.median(scores), 2) if scores else None
    rating_std_dev = round(statistics.stdev(scores), 2) if len(scores) > 1 else 0.0

    # Rating distribution from sampled reviews (percentages guaranteed to sum to 100.0)
    rating_dist = Counter(star_buckets)
    total_scored = len(scores)
    star_counts = {star: rating_dist.get(star, 0) for star in range(5, 0, -1)}
    star_pcts = _round_percentages_to_100(star_counts) if total_scored else {star: 0.0 for star in range(5, 0, -1)}
    rating_distribution = {}
    for star in range(5, 0, -1):
        rating_distribution[f"{star}_star"] = {
            "count": star_counts[star],
            "percentage": star_pcts[star],
        }

    # --- Positive/Negative review percentages ---
    # Positive = 4 or 5 stars; Negative = 1 or 2 stars; Neutral = 3 stars
    positive_reviews = sum(1 for b in star_buckets if b >= 4)
    negative_reviews = sum(1 for b in star_buckets if b <= 2)
    neutral_reviews = sum(1 for b in star_buckets if b == 3)
    polarity_pcts = (
        _round_percentages_to_100({
            "pos": positive_reviews,
            "neg": negative_reviews,
            "neu": neutral_reviews,
        })
        if total_scored
        else {"pos": 0.0, "neg": 0.0, "neu": 0.0}
    )
    positive_pct = polarity_pcts["pos"]
    negative_pct = polarity_pcts["neg"]

    # --- Controversy Score ---
    # Formula: controversy = min(1, (std_dev/2) * (0.5 + extreme_ratio*0.5))
    # Interpretation:
    #   extreme_ratio = proportion of 1-star or 5-star reviews (bimodal signal)
    #   std_dev/2 normalizes std_dev (max ~2 for 1-5 scale) to 0-1
    #   Higher score = more polarized opinion
    # Range: [0, 1]. Labels: ≥0.6 HIGHLY_POLARIZING, ≥0.35 MODERATELY_POLARIZING
    if total_scored > 1:
        extreme_count = rating_dist.get(5, 0) + rating_dist.get(1, 0)
        extreme_ratio = extreme_count / total_scored
        # Normalize std_dev: max theoretical std on 1-5 scale ≈ 2.0
        normalized_std = min(1.0, rating_std_dev / 2.0)
        controversy_score = round(
            min(1.0, normalized_std * (0.5 + extreme_ratio * 0.5)), 2
        )
    else:
        controversy_score = 0.0

    if controversy_score >= 0.6:
        controversy_label = "HIGHLY_POLARIZING"
    elif controversy_score >= 0.35:
        controversy_label = "MODERATELY_POLARIZING"
    else:
        controversy_label = "CONSENSUS"

    # --- Helpfulness Analysis ---
    # Formula: helpfulness_ratio = upvotes / (upvotes + downvotes) per review
    # Only computed for reviews with at least one vote.
    # avg_helpfulness_ratio = mean of per-review ratios (not global sum ratio)
    helpfulness_ratios = []
    for i, r in enumerate(reviews):
        up = upvotes[i]
        down = downvotes[i]
        total_votes = up + down
        if total_votes > 0:
            helpfulness_ratios.append(up / total_votes)

    avg_helpfulness = (
        round(statistics.mean(helpfulness_ratios), 4) if helpfulness_ratios else None
    )
    total_upvotes = sum(upvotes)
    total_downvotes = sum(downvotes)

    # --- Review Quality Metrics ---
    content_lengths = [
        len(str(r.get("review_content") or "")) for r in reviews
    ]
    avg_review_length = round(statistics.mean(content_lengths)) if content_lengths else 0
    median_review_length = int(statistics.median(content_lengths)) if content_lengths else 0

    # Short review: < 20 chars (likely a single word or emoji)
    # Detailed review: > 200 chars
    short_reviews = sum(1 for l in content_lengths if l < 20)
    detailed_reviews = sum(1 for l in content_lengths if l > 200)

    # --- Certified Buyer Analysis ---
    # BUG FIX: Only count True boolean values, not truthy strings.
    certified_count = sum(
        1 for r in reviews if r.get("certified_buyer") is True
    )
    certified_pct = round(certified_count / len(reviews) * 100, 1) if reviews else 0.0

    # --- Time / Velocity Analysis ---
    # Formula: reviews_per_day = count_of_dated_reviews / date_range_days
    # Only computed when ≥2 reviews have parseable dates.
    # NOTE: Absolute dates from Flipkart (e.g. "Jan, 2024") are approximate;
    # velocity figures should be interpreted as estimates.
    dates = []
    for r in reviews:
        dt = _parse_date(r.get("reviewer_date", ""))
        if dt:
            dates.append(dt)

    velocity = {}
    if len(dates) >= 2:
        dates_sorted = sorted(dates)
        date_range = (dates_sorted[-1] - dates_sorted[0]).days
        if date_range > 0:
            velocity = {
                "reviews_per_day": round(len(dates) / date_range, 2),
                "reviews_per_week": round(len(dates) / date_range * 7, 2),
                "date_range_days": date_range,
                "earliest_date": dates_sorted[0].strftime("%Y-%m-%d"),
                "latest_date": dates_sorted[-1].strftime("%Y-%m-%d"),
            }

    # --- Compose Result ---
    result = {
        "total_reviews_analyzed": len(reviews),
        "reviews_with_valid_scores": total_scored,
        "rating_stats": {
            "avg_rating": avg_rating,
            "median_rating": median_rating,
            "std_deviation": rating_std_dev,
            "distribution": rating_distribution,
            "positive_reviews_pct": positive_pct,
            "negative_reviews_pct": negative_pct,
        },
        "controversy": {
            "score": controversy_score,
            "label": controversy_label,
        },
        "helpfulness": {
            "avg_helpfulness_ratio": avg_helpfulness,
            "total_upvotes": total_upvotes,
            "total_downvotes": total_downvotes,
            "reviews_with_votes": len(helpfulness_ratios),
        },
        "review_quality": {
            "avg_length_chars": avg_review_length,
            "median_length_chars": median_review_length,
            "short_reviews_count": short_reviews,
            "short_reviews_pct": (
                round(short_reviews / len(reviews) * 100, 1) if reviews else 0.0
            ),
            "detailed_reviews_count": detailed_reviews,
            "detailed_reviews_pct": (
                round(detailed_reviews / len(reviews) * 100, 1) if reviews else 0.0
            ),
        },
        "certified_buyers": {
            "count": certified_count,
            "percentage": certified_pct,
        },
    }

    if velocity:
        result["review_velocity"] = velocity

    # Include scraper summary data if available
    if isinstance(summary_data, dict) and summary_data:
        raw_tr = summary_data.get("total_ratings")
        raw_tv = summary_data.get("total_reviews")
        total_ratings = re.sub(r"\s+", " ", str(raw_tr if raw_tr is not None else "").replace("&", "")).strip()
        total_reviews = re.sub(r"\s+", " ", str(raw_tv if raw_tv is not None else "").replace("&", "")).strip()
        if total_ratings and not total_ratings.lower().endswith(("rating", "ratings")):
            total_ratings = f"{total_ratings} Ratings"
        if total_reviews and not total_reviews.lower().endswith(("review", "reviews")):
            total_reviews = f"{total_reviews} Reviews"
        result["product_summary"] = {
            "title": str(summary_data.get("review_title") or ""),
            "avg_rating_flipkart": str(summary_data.get("avg_rating") if summary_data.get("avg_rating") is not None else ""),
            "total_ratings": total_ratings,
            "total_reviews": total_reviews,
            "star_distribution_flipkart": {
                "5": summary_data.get("5", ""),
                "4": summary_data.get("4", ""),
                "3": summary_data.get("3", ""),
                "2": summary_data.get("2", ""),
                "1": summary_data.get("1", ""),
            },
        }

    return result


def compute_geo_analysis(reviews):
    """
    Analyze review distribution and sentiment by geographic location.

    Args:
        reviews: list of review dicts with 'reviewer_location' field.

    Returns:
        dict with by_state and by_city breakdowns.

    Note:
        Location data comes directly from scraped content. Only locations
        explicitly provided by reviewers are included. No location data
        is inferred or fabricated.
    """
    reviews = [r for r in (reviews or []) if isinstance(r, dict)]
    state_data = {}
    city_data = {}
    reviews_with_location = 0

    for review in reviews:
        raw_loc = review.get("reviewer_location")
        if not isinstance(raw_loc, str):
            continue

        parts = [re.sub(r"\s+", " ", p).strip() for p in raw_loc.split(",") if p.strip()]
        if not parts:
            continue
        reviews_with_location += 1

        # Strip optional trailing country segment (e.g. "Bengaluru, Karnataka, India")
        if len(parts) >= 2 and parts[-1].casefold() in ("india", "bharat"):
            parts = parts[:-1]

        # Handle 1, 2, or 3+ comma segments (e.g. "Neighborhood, City, State")
        state = parts[-1] if len(parts) >= 1 else ""
        city = parts[-2] if len(parts) >= 2 else ""

        valid_score = _parse_score(review.get("review_score"))

        if state:
            state_key = state.casefold()
            if state_key not in state_data:
                state_data[state_key] = {"name": state, "scores": [], "count": 0}
            elif state_data[state_key]["name"].islower() and not state.islower():
                state_data[state_key]["name"] = state
            state_data[state_key]["count"] += 1
            if valid_score is not None:
                state_data[state_key]["scores"].append(valid_score)

        if city:
            city_key = city.casefold()
            if city_key not in city_data:
                city_data[city_key] = {"name": city, "scores": [], "count": 0}
            elif city_data[city_key]["name"].islower() and not city.islower():
                city_data[city_key]["name"] = city
            city_data[city_key]["count"] += 1
            if valid_score is not None:
                city_data[city_key]["scores"].append(valid_score)

    # Build sorted results
    by_state = []
    for _, data in sorted(
        state_data.items(), key=lambda x: (-x[1]["count"], x[1]["name"])
    ):
        entry = {
            "state": data["name"],
            "review_count": data["count"],
            "share_of_reviews": round(data["count"] / len(reviews) * 100, 1) if reviews else 0.0,
        }
        if data["scores"]:
            entry["avg_rating"] = round(statistics.mean(data["scores"]), 2)
        by_state.append(entry)

    by_city = []
    for _, data in sorted(
        city_data.items(), key=lambda x: (-x[1]["count"], x[1]["name"])
    )[:30]:
        entry = {
            "city": data["name"],
            "review_count": data["count"],
            "share_of_reviews": round(data["count"] / len(reviews) * 100, 1) if reviews else 0.0,
        }
        if data["scores"]:
            entry["avg_rating"] = round(statistics.mean(data["scores"]), 2)
        by_city.append(entry)

    return {
        "total_locations": len(state_data),
        "total_reviews": len(reviews),
        "reviews_with_location": reviews_with_location,
        "by_state": by_state,
        "top_cities": by_city,
    }
