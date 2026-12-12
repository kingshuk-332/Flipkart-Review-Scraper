"""
Export utilities for review data and analytics results.

Supports CSV export and structured JSON report generation.
"""

import copy
import csv
import io
import json
import math
import re
from datetime import datetime

STANDARD_REVIEW_FIELDS = [
    "review_id",
    "review_score",
    "review_title",
    "review_content",
    "reviewer_name",
    "reviewer_location",
    "reviewer_date",
    "permalink",
    "certified_buyer",
    "upvote",
    "downvote",
]

_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
_LEADING_WS_AND_CTRL_RE = re.compile(r"^[\s\x00-\x1f\x7f-\x9f\ufeff\u200b-\u200f]+")


def sanitize_spreadsheet_cell(value):
    """
    Neutralise spreadsheet formula injection on string and nested cells.

    Prefixes string values starting with =, +, -, @, tab, or CR — including
    when preceded by leading whitespace, newlines, BOM/zero-width chars, or
    ASCII/C1 control characters ([\\x00-\\x1f\\x7f-\\x9f]) — with a single quote
    while leaving numeric, boolean, and None values intact.
    Recursively sanitises nested dicts, lists, and tuples without mutating input.
    """
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            return f"'{value}" if str(value).startswith(_FORMULA_PREFIXES) else str(value)
        return value
    if isinstance(value, str):
        stripped = _LEADING_WS_AND_CTRL_RE.sub("", value)
        if value.startswith(_FORMULA_PREFIXES) or stripped.startswith(_FORMULA_PREFIXES):
            return f"'{value}"
        return value
    if isinstance(value, dict):
        return {k: sanitize_spreadsheet_cell(v) for k, v in value.items()}
    if isinstance(value, list):
        return [sanitize_spreadsheet_cell(v) for v in value]
    if isinstance(value, tuple):
        return tuple(sanitize_spreadsheet_cell(v) for v in value)
    return value


def sanitize_review_row(review):
    """Return a copy of a review dict with string and nested cells sanitised for spreadsheet export."""
    if not isinstance(review, dict):
        return {}
    return {k: sanitize_spreadsheet_cell(v) for k, v in review.items()}


def reviews_to_csv(reviews):
    """
    Convert a list of review dicts to CSV format.

    Args:
        reviews: list of review dicts.

    Returns:
        str — CSV-formatted string (header row using STANDARD_REVIEW_FIELDS when empty).
    """
    valid_reviews = [r for r in (reviews or []) if isinstance(r, dict)]
    if not valid_reviews:
        fieldnames = list(STANDARD_REVIEW_FIELDS)
    else:
        # Collect all possible fields across all reviews
        fieldnames = []
        seen = set()
        for review in valid_reviews:
            for key in review.keys():
                if key not in seen:
                    fieldnames.append(key)
                    seen.add(key)
        if not fieldnames:
            fieldnames = list(STANDARD_REVIEW_FIELDS)

    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=fieldnames, extrasaction="ignore")
    writer.writerow({fn: sanitize_spreadsheet_cell(str(fn)) for fn in fieldnames})
    for review in valid_reviews:
        writer.writerow(sanitize_review_row(review))

    return output.getvalue()


def generate_report(reviews, summary_data=None, include_sentiment=True, include_topics=True, verified_only=True):
    """
    Generate a comprehensive JSON analytics report.

    Combines scraping results with analytics into a single structured report.

    Args:
        reviews: list of individual review dicts.
        summary_data: optional product summary dict from scraper.
        include_sentiment: whether to run sentiment analysis.
        include_topics: whether to extract topics.
        verified_only: whether verified-only filtering was applied.

    Returns:
        dict — Complete analytics report.
    """
    from analytics.sentiment import aggregate_sentiment, analyze_batch
    from analytics.summary import compute_geo_analysis, compute_summary
    from analytics.topics import extract_ngrams, extract_topics_with_sentiment

    valid_reviews = [r for r in (reviews or []) if isinstance(r, dict)]

    report = {
        "report_generated_at": datetime.now().isoformat(),
        "data_source": "Flipkart Review Scraper",
        "total_reviews": len(valid_reviews),
        "verified_only": verified_only,
    }

    # Statistical summary
    report["summary"] = compute_summary(valid_reviews, summary_data)

    # Sentiment analysis
    if include_sentiment:
        analyzed = analyze_batch(valid_reviews) if valid_reviews else []
        report["sentiment"] = aggregate_sentiment(analyzed)

        # All mismatched reviews sorted by contradiction strength (consistent with mismatch_count)
        mismatches = sorted(
            (r for r in analyzed if r.get("score_text_mismatch") is True),
            key=lambda r: abs(r.get("sentiment_score") or 0.0),
            reverse=True,
        )
        report["score_text_mismatches"] = [
            {
                "review_title": str(r.get("review_title") or ""),
                "review_score": r.get("review_score", "") if r.get("review_score") is not None else "",
                "sentiment_label": str(r.get("sentiment_label") or ""),
                "sentiment_score": r.get("sentiment_score", 0.0),
                "review_content": str(r.get("review_content") or "")[:200],
            }
            for r in mismatches
        ]
    else:
        analyzed = [copy.deepcopy(r) for r in valid_reviews]

    # Topic extraction
    if include_topics:
        if valid_reviews:
            report["topics"] = extract_topics_with_sentiment(valid_reviews, analyzed)
            pos_ng = extract_ngrams(valid_reviews, n=2, top_k=10, filter_sentiment="positive")
            neg_ng = extract_ngrams(valid_reviews, n=2, top_k=10, filter_sentiment="negative")
        else:
            report["topics"] = []
            pos_ng = []
            neg_ng = []
        report["positive_ngrams"] = pos_ng
        report["negative_ngrams"] = neg_ng
        report["positive_bigrams"] = [dict(item) for item in pos_ng]
        report["negative_bigrams"] = [dict(item) for item in neg_ng]

    # Geographic analysis
    report["geographic"] = compute_geo_analysis(valid_reviews)

    # Scraped and sentiment-annotated reviews
    report["reviews"] = analyzed

    return report
