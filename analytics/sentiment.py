"""
Sentiment analysis for Flipkart product reviews.

Uses VADER (Valence Aware Dictionary and sEntiment Reasoner) which is
specifically tuned for social media and user-generated content — making it
ideal for product reviews without needing large model downloads.

Notes on accuracy:
  - VADER works well for English-language social media text.
  - Code-mixed Indic-English reviews will have reduced accuracy.
  - Sarcasm and complex irony are NOT reliably detected; this is documented
    as a known limitation.
  - Rating–text mismatch detection is a heuristic flag, not a classification.
"""

import copy
import html
import math
import re
import statistics
import threading

from nltk.sentiment.vader import SentimentIntensityAnalyzer

# Lazy-initialized singleton to avoid repeated setup cost (guarded by lock for gthread safety)
_analyzer = None
_analyzer_lock = threading.Lock()


# Domain-specific lexicon enhancements for e-commerce and electronics product reviews
_DOMAIN_LEXICON = {
    # Defect and product complaints (not present or neutral in standard VADER)
    "issue": -1.6,
    "issues": -1.6,
    "heating": -1.8,
    "overheating": -2.6,
    "overheats": -2.5,
    "defect": -2.4,
    "defective": -2.5,
    "drain": -1.6,
    "draining": -1.8,
    "drains": -1.7,
    "lag": -1.6,
    "lagging": -1.8,
    "lags": -1.7,
    "hang": -1.6,
    "hanging": -1.8,
    "hangs": -1.8,
    "crash": -2.2,
    "crashing": -2.4,
    "crashes": -2.3,
    "faulty": -2.3,
    "scam": -3.2,
    "fake": -3.0,
    "useless": -2.6,
    "waste": -2.6,
    "disappointed": -2.4,
    "disappointing": -2.4,
    "cheap": -1.4,
    "blurry": -1.5,
    "stuck": -1.6,
    "damage": -2.0,
    "damaged": -2.3,
    # High-signal positive review terms
    "top-notch": 2.6,
    "topnotch": 2.6,
    "superb": 2.6,
    "worth": 1.9,
    "flawless": 2.7,
    "seamless": 2.2,
    "premium": 2.0,
    "stunning": 2.6,
}


def _get_analyzer():
    """Return a cached, thread-safe VADER SentimentIntensityAnalyzer instance with domain lexicon."""
    global _analyzer
    if _analyzer is None:
        with _analyzer_lock:
            if _analyzer is None:
                try:
                    sia = SentimentIntensityAnalyzer()
                except LookupError:
                    import nltk
                    # Download VADER lexicon lazily if not already present (silent, one-time)
                    nltk.download("vader_lexicon", quiet=True)
                    sia = SentimentIntensityAnalyzer()
                sia.lexicon.update(_DOMAIN_LEXICON)
                _analyzer = sia
    return _analyzer


def _parse_score(val):
    """Parse a star rating in [1.0, 5.0], rejecting booleans, NaN/Inf, and out-of-range floats."""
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


def _clean_text(text):
    """Normalize review text for sentiment analysis without destroying contractions."""
    if text is None or isinstance(text, bool):
        return ""
    text = html.unescape(str(text))
    if not text:
        return ""
    # Normalize curly apostrophes/quotes to ASCII so contractions like "don’t" stay intact
    text = re.sub(r"[\u2018\u2019\u02bc`]", "'", text)
    text = re.sub(r"[\u201c\u201d]", '"', text)
    # Remove any unparsed/malformed HTML entities
    text = re.sub(r"&[a-zA-Z0-9#]+;", " ", text)
    # Remove emojis and special unicode characters (keep basic punctuation)
    text = re.sub(
        r"[^\w\s.,!?;:'\"-]", " ", text, flags=re.UNICODE
    )
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def analyze_single(review_text, review_title=""):
    """
    Analyze sentiment of a single review.

    Args:
        review_text: The main review body text.
        review_title: The review title/headline (optional).

    Returns:
        dict with keys: label, compound, positive, neutral, negative

    Note:
        VADER's compound score thresholds:
          >= 0.05  → POSITIVE
          <= -0.05 → NEGATIVE
          else     → NEUTRAL
        These are standard VADER thresholds and suitable for review text.
    """
    sia = _get_analyzer()

    title_str = "" if (review_title is None or isinstance(review_title, bool)) else str(review_title).strip()
    text_str = "" if (review_text is None or isinstance(review_text, bool)) else str(review_text).strip()

    # Combine title and text for full context (title carries strong signal)
    if title_str and text_str:
        combined = f"{title_str}. {text_str}"
    else:
        combined = title_str or text_str
    combined = _clean_text(combined)

    if not combined:
        return {
            "label": "NEUTRAL",
            "compound": 0.0,
            "positive": 0.0,
            "neutral": 1.0,
            "negative": 0.0,
        }

    scores = sia.polarity_scores(combined)

    # Classify using VADER compound thresholds
    compound = scores["compound"]
    if compound >= 0.05:
        label = "POSITIVE"
    elif compound <= -0.05:
        label = "NEGATIVE"
    else:
        label = "NEUTRAL"

    return {
        "label": label,
        "compound": round(compound, 4),
        "positive": round(scores["pos"], 4),
        "neutral": round(scores["neu"], 4),
        "negative": round(scores["neg"], 4),
    }


def detect_score_text_mismatch(review_score, sentiment_label):
    """
    Detect when a review's star rating contradicts its text sentiment.

    Examples of mismatches:
      - 5-star review with NEGATIVE sentiment text
      - 1-star review with POSITIVE sentiment text

    This is a heuristic flag. It does not reclassify the review's sentiment;
    it only signals that the rating and text are in disagreement.

    Args:
        review_score: Integer star rating (1-5), or string representation.
        sentiment_label: One of "POSITIVE", "NEGATIVE", "NEUTRAL".

    Returns:
        bool — True if there is a mismatch.
    """
    score = _parse_score(review_score)
    if score is None:
        return False

    label = sentiment_label.strip().upper() if isinstance(sentiment_label, str) else ""
    if score >= 4 and label == "NEGATIVE":
        return True
    if score <= 2 and label == "POSITIVE":
        return True
    return False


def analyze_batch(reviews):
    """
    Analyze sentiment for a list of review dicts.

    Each review dict should have at minimum:
      - review_content (str)
      - review_title (str, optional)
      - review_score (str or int, optional)

    Returns:
        list of enriched review dicts with added sentiment fields.
    """
    if not reviews:
        return []

    results = []
    for review in reviews:
        if not isinstance(review, dict):
            continue
        content = review.get("review_content") or ""
        title = review.get("review_title") or ""
        score = review.get("review_score", "")

        sentiment = analyze_single(content, title)
        mismatch = detect_score_text_mismatch(score, sentiment["label"])

        enriched = copy.deepcopy(review)
        enriched.update({
            "sentiment_label": sentiment["label"],
            "sentiment_score": sentiment["compound"],
            "sentiment_positive": sentiment["positive"],
            "sentiment_neutral": sentiment["neutral"],
            "sentiment_negative": sentiment["negative"],
            "score_text_mismatch": mismatch,
        })
        results.append(enriched)

    return results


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


def _safe_compound(val):
    """Extract a finite float compound score in [-1.0, 1.0], defaulting to 0.0."""
    if val is None or isinstance(val, bool):
        return 0.0
    try:
        f = float(val)
    except (ValueError, TypeError):
        return 0.0
    if not math.isfinite(f):
        return 0.0
    return max(-1.0, min(1.0, f))


def aggregate_sentiment(analyzed_reviews):
    """
    Compute aggregate sentiment statistics across all analyzed reviews.

    Sentiment percentages are guaranteed to sum to exactly 100.0 via the
    Largest Remainder Method.

    Args:
        analyzed_reviews: list of dicts from analyze_batch().

    Returns:
        dict with overall sentiment summary.
    """
    valid_reviews = [r for r in (analyzed_reviews or []) if isinstance(r, dict)]
    if not valid_reviews:
        return {
            "total_reviews_analyzed": 0,
            "avg_sentiment_score": 0.0,
            "median_sentiment_score": 0.0,
            "sentiment_std_dev": 0.0,
            "sentiment_distribution": {"POSITIVE": 0, "NEGATIVE": 0, "NEUTRAL": 0},
            "positive_pct": 0.0,
            "negative_pct": 0.0,
            "neutral_pct": 0.0,
            "mismatch_count": 0,
            "mismatch_percentage": 0.0,
        }

    compounds = [_safe_compound(r.get("sentiment_score", 0.0)) for r in valid_reviews]
    labels = []
    for r in valid_reviews:
        raw_lbl = r.get("sentiment_label")
        norm_lbl = raw_lbl.strip().upper() if isinstance(raw_lbl, str) else "NEUTRAL"
        labels.append(norm_lbl if norm_lbl in ("POSITIVE", "NEGATIVE", "NEUTRAL") else "NEUTRAL")
    mismatches = [r for r in valid_reviews if r.get("score_text_mismatch") is True]

    distribution = {
        "POSITIVE": labels.count("POSITIVE"),
        "NEGATIVE": labels.count("NEGATIVE"),
        "NEUTRAL": labels.count("NEUTRAL"),
    }

    total = len(valid_reviews)
    pcts = _round_percentages_to_100(distribution)

    return {
        "total_reviews_analyzed": total,
        "avg_sentiment_score": round(statistics.mean(compounds), 4),
        "median_sentiment_score": round(statistics.median(compounds), 4),
        "sentiment_std_dev": round(statistics.stdev(compounds), 4) if total > 1 else 0.0,
        "sentiment_distribution": distribution,
        "positive_pct": pcts["POSITIVE"],
        "negative_pct": pcts["NEGATIVE"],
        "neutral_pct": pcts["NEUTRAL"],
        "mismatch_count": len(mismatches),
        "mismatch_percentage": round(len(mismatches) / total * 100, 1),
    }
