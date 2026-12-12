"""
Keyword and topic extraction from Flipkart product reviews.

Uses TF-IDF (Term Frequency–Inverse Document Frequency) to identify
the most distinctive terms in review text, with optional sentiment
scoring per topic. No heavy ML models required.
"""

import html
import math
import re
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer

# Common stop words for review text (English + e-commerce specific)
_STOP_WORDS = {
    # Standard English stop words
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
    "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she", "her",
    "hers", "herself", "it", "its", "itself", "they", "them", "their", "theirs",
    "themselves", "what", "which", "who", "whom", "this", "that", "these", "those",
    "am", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "having", "do", "does", "did", "doing", "a", "an", "the", "and", "but", "if",
    "or", "because", "as", "until", "while", "of", "at", "by", "for", "with",
    "about", "against", "between", "through", "during", "before", "after", "above",
    "below", "to", "from", "up", "down", "in", "out", "on", "off", "over", "under",
    "again", "further", "then", "once", "here", "there", "when", "where", "why",
    "how", "all", "both", "each", "few", "more", "most", "other", "some", "such",
    "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very", "s",
    "t", "can", "will", "just", "don", "should", "now", "d", "ll", "m", "o", "re",
    "ve", "y", "ain", "aren", "couldn", "didn", "doesn", "hadn", "hasn", "haven",
    "isn", "ma", "mightn", "mustn", "needn", "shan", "shouldn", "wasn", "weren",
    "won", "wouldn",
    # E-commerce / review specific filler words
    "product", "buy", "bought", "purchase", "purchased", "flipkart", "amazon",
    "online", "delivery", "delivered", "order", "ordered", "customer", "review",
    "star", "stars", "rating", "rated", "recommend", "recommended", "overall",
    "also", "like", "one", "got", "get", "use", "used", "using", "would", "could",
    "really", "much", "even", "thing", "things", "lot", "bit", "well", "still",
    "every", "make", "made", "day", "days", "month", "months", "week", "time",
    "first", "second", "last", "new", "old", "good", "bad", "best", "worst",
    "nice", "great", "awesome", "excellent", "amazing", "fabulous", "super",
    "wonderful", "fantastic", "terrible", "horrible", "awful", "poor", "phone",
    "mobile", "guys", "guy", "reason", "giving", "gives", "give", "advertisement",
    "ad", "highly", "please", "anyone", "everyone", "someone", "observed",
    "noticeable", "persists", "there", "mins", "minutes", "said", "say", "saying",
    "think", "thought", "look", "looks", "seem", "seems", "going", "goes", "went",
}

# Strong domain indicators for sentiment phrase categorization
_CRITICAL_INDICATORS = {
    "issue", "issues", "heating", "overheating", "overheats", "heat", "problem", "problems",
    "drain", "draining", "drains", "drainage", "lag", "lagging", "lags", "hang", "hanging", "hangs",
    "crash", "crashing", "crashes", "defect", "defective", "faulty", "scam", "fake",
    "waste", "useless", "disappointed", "disappointing", "damage", "damaged", "broken",
    "poor", "bad", "worst", "terrible", "horrible", "awful", "slow", "blurry", "stuck",
    "fail", "failed", "failing", "glitch", "noise", "hot", "flimsy", "cheap", "drainage",
    "cracked", "delay", "delayed", "struggle", "disgusting", "flicker", "flickering",
    "below average",
}

_PRAISE_INDICATORS = {
    "good", "great", "excellent", "awesome", "super", "superb", "best", "perfect",
    "love", "loved", "top", "notch", "worth", "nice", "crystal", "clear", "smooth",
    "fast", "premium", "stunning", "fantastic", "wonderful", "flawless", "impressive",
    "mindblowing", "delightful", "satisfying", "value", "fabulous", "brilliant",
}

_JUNK_WORDS = {
    "phone", "mobile", "device", "handset", "flipkart", "amazon", "online", "product",
    "guys", "guy", "reason", "giving", "gives", "give", "advertisement", "ad", "highly",
    "bought", "buy", "purchase", "purchased", "ordered", "order", "delivery", "delivered",
    "seller", "day", "days", "month", "months", "week", "weeks", "time", "times",
    "customer", "review", "reviews", "star", "stars", "rating", "ratings",
    "moto", "motorola", "edge", "fusion", "vivo", "realme", "samsung", "oppo", "poco",
    "oneplus", "xiaomi", "redmi", "iqoo", "apple", "iphone", "pantone", "pro", "lite",
    "said", "say", "saying", "think", "thought", "mins", "minutes", "hours", "there",
    "also", "even", "got", "get", "use", "used", "using", "well", "thing", "things", "segment",
}

_FEATURE_WORDS = {
    "battery", "camera", "display", "performance", "charging", "sound", "screen", "build",
    "quality", "design", "backup", "life", "weight", "value", "money", "look", "looks",
    "speaker", "processor", "gaming", "fingerprint", "sensor", "refresh", "rate",
}


def _safe_int(val):
    """
    Safely convert a value to int, returning 0 on failure.

    BUG FIX A3: Uses str().replace(",", "") to handle comma-formatted
    numbers like "1,234" that are common in scraped Flipkart data.
    Also handles string floats like "5.0", while rejecting booleans and NaN/Inf.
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


def _parse_score(val):
    """Parse a valid star rating in [1.0, 5.0] without float truncation."""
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


def _clean_for_tfidf(text):
    """Preprocess text for TF-IDF extraction."""
    if text is None or isinstance(text, bool):
        return ""
    text = html.unescape(str(text))
    if not text:
        return ""
    # Remove any unparsed/malformed HTML entities
    text = re.sub(r"&[a-zA-Z0-9#]+;", " ", text)
    # Remove special characters (keep alphanumerics and spaces; treat underscores as separators)
    text = re.sub(r"[^\w\s]|_", " ", text, flags=re.UNICODE)
    # Lowercase and collapse whitespace
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def _expand_contraction_negations(text):
    """Expand negated contractions (e.g. isn't -> is not) so negation tokens survive cleaning."""
    if not text:
        return ""
    text = html.unescape(str(text))
    text = re.sub(r"[\u2018\u2019\u02bc`]", "'", text)
    text = re.sub(r"\bwon't\b", "will not", text, flags=re.IGNORECASE)
    text = re.sub(r"\bcan't\b|\bcannot\b", "can not", text, flags=re.IGNORECASE)
    text = re.sub(r"\bshan't\b", "shall not", text, flags=re.IGNORECASE)
    text = re.sub(r"\bain't\b", "is not", text, flags=re.IGNORECASE)
    text = re.sub(r"n't\b", " not", text, flags=re.IGNORECASE)
    return text


def _count_ngram_occurrences(texts, ngram):
    """
    BUG FIX A4: Count actual bigram/ngram occurrences rather than summing
    component word frequencies.

    Uses (?<!\\w)...(?!\\w) boundaries instead of \\b...\\b so terms starting or
    ending with non-word characters (e.g. "c++", ".net") still match accurately.
    """
    if not ngram or not isinstance(ngram, str):
        return 0
    target = ngram.strip()
    if not target:
        return 0
    pattern = re.compile(r"(?<!\w)" + re.escape(target) + r"(?!\w)")
    return sum(len(pattern.findall(text)) for text in texts if isinstance(text, str))


def extract_keywords_tfidf(reviews, top_n=20, ngram_range=(1, 2)):
    """
    Extract top keywords from review text using TF-IDF.

    TF-IDF measures how distinctive a term is across the review corpus.
    Terms that appear frequently in a document but rarely across all documents
    receive higher scores.

    Args:
        reviews: list of review dicts with 'review_content' field.
        top_n: Number of top keywords to return.
        ngram_range: Tuple (min_n, max_n) for n-gram extraction.

    Returns:
        list of dicts: [{"keyword": str, "tfidf_score": float, "frequency": int}, ...]
    """
    if not reviews or not isinstance(top_n, int) or isinstance(top_n, bool) or top_n <= 0:
        return []

    valid_reviews = [r for r in reviews if isinstance(r, dict)]
    texts = [
        _clean_for_tfidf(str(r.get("review_content") or ""))
        for r in valid_reviews
    ]
    texts = [t for t in texts if t and len(t.split()) >= 2]

    if len(texts) < 2:
        return []

    # For small corpora (2..6 docs), max_df=0.85 conflicts with min_df=2 (e.g. int(0.85*2)=1 < 2)
    effective_max_df = 1.0 if len(texts) < 7 else 0.85

    vectorizer = TfidfVectorizer(
        max_features=500,
        ngram_range=ngram_range,
        stop_words=list(_STOP_WORDS),
        min_df=2,   # Term must appear in at least 2 documents
        max_df=effective_max_df,
    )

    try:
        tfidf_matrix = vectorizer.fit_transform(texts)
    except ValueError:
        # Not enough documents or vocabulary is empty after filtering
        return []

    feature_names = vectorizer.get_feature_names_out()
    # Average TF-IDF score across all documents for each term
    avg_scores = tfidf_matrix.mean(axis=0).A1

    scored = []
    for idx, score in enumerate(avg_scores):
        term = feature_names[idx]
        # BUG FIX A4: Count actual ngram occurrences, not sum of component words
        freq = _count_ngram_occurrences(texts, term)
        scored.append({
            "keyword": term,
            "tfidf_score": round(float(score), 4),
            "frequency": freq,
        })

    # Sort by TF-IDF score descending
    scored.sort(key=lambda x: x["tfidf_score"], reverse=True)
    return scored[:top_n]


def extract_topics_with_sentiment(reviews, analyzed_reviews=None, top_n=15):
    """
    Extract topics and compute per-topic sentiment from review data.

    Identifies the most discussed product aspects and determines whether
    sentiment around each topic is positive, negative, or mixed.

    Topic sentiment is computed ONLY from reviews that mention the topic,
    not from all reviews in the corpus.

    Args:
        reviews: list of review dicts with 'review_content'.
        analyzed_reviews: optional list of sentiment-analyzed reviews
                          (from sentiment.analyze_batch). If None,
                          sentiment is computed on-the-fly.
        top_n: Number of topics to return.

    Returns:
        list of topic dicts with keyword, mentions, avg_sentiment, and label.
    """
    if not reviews or not isinstance(top_n, int) or isinstance(top_n, bool) or top_n <= 0:
        return []

    from analytics.sentiment import analyze_single

    keywords = extract_keywords_tfidf(reviews, top_n=top_n * 2, ngram_range=(1, 2))

    if not keywords:
        return []

    source = [
        r for r in (analyzed_reviews if analyzed_reviews else reviews)
        if isinstance(r, dict)
    ]
    if not source:
        return []

    # Precompute cleaned text and sentiment score once per review
    prepared_reviews = []
    for review in source:
        cleaned_text = _clean_for_tfidf(
            f"{review.get('review_content') or ''} {review.get('review_title') or ''}"
        )
        raw_sent = review.get("sentiment_score")
        if raw_sent is not None and not isinstance(raw_sent, bool):
            try:
                sent_val = float(raw_sent)
                if not math.isfinite(sent_val):
                    sent_val = 0.0
            except (ValueError, TypeError):
                sent_val = analyze_single(
                    review.get("review_content") or "",
                    review.get("review_title") or "",
                )["compound"]
        else:
            sent_val = analyze_single(
                review.get("review_content") or "",
                review.get("review_title") or "",
            )["compound"]
        prepared_reviews.append((cleaned_text, sent_val))

    # For each keyword, find reviews mentioning it and compute topic sentiment
    # Topic sentiment uses ONLY reviews mentioning that topic.
    topics = []
    for kw_entry in keywords:
        keyword = kw_entry["keyword"]
        pattern = re.compile(r"(?<!\w)" + re.escape(keyword) + r"(?!\w)", re.IGNORECASE)

        mention_sentiments = []
        mention_count = 0

        for cleaned_text, sent_val in prepared_reviews:
            if pattern.search(cleaned_text):
                mention_count += 1
                mention_sentiments.append(sent_val)

        if mention_count < 2:
            # Skip topics with fewer than 2 mentions — insufficient evidence
            continue

        avg_sent = (
            sum(mention_sentiments) / len(mention_sentiments)
            if mention_sentiments
            else 0.0
        )

        if avg_sent >= 0.05:
            label = "POSITIVE"
        elif avg_sent <= -0.05:
            label = "NEGATIVE"
        else:
            label = "MIXED"

        topics.append({
            "topic": keyword,
            "mentions": mention_count,
            "avg_sentiment": round(avg_sent, 4),
            "sentiment_label": label,
        })

    # Sort by mention count descending, take top_n
    topics.sort(key=lambda x: x["mentions"], reverse=True)
    return topics[:top_n]


def extract_ngrams(reviews, n=2, top_k=20, filter_sentiment=None):
    """
    Extract top n-grams from reviews, filtered and classified by phrase sentiment.

    - "positive" phrases: praise and high-performing features (e.g. "battery life", "top notch",
      "fast charging"). Terms indicating issues (e.g. "heating issue", "battery drain") are strictly
      excluded, even if mentioned in 4-5 star reviews.
    - "negative" phrases: critical complaints and product defects (e.g. "heating issue", "overheating",
      "battery drain", "camera lag"). Sourced from low-rated reviews AND from critical phrases in
      higher-rated reviews so prominent complaints are never lost.
    - None: unfiltered top n-grams across all reviews.

    Args:
        reviews: list of review dicts.
        n: n-gram size (1=unigrams, 2=bigrams, 3=trigrams).
        top_k: Number of top n-grams to return.
        filter_sentiment: Optional — "positive", "negative", or None.

    Returns:
        list of dicts: [{"ngram": str, "count": int}, ...]
    """
    if (
        not reviews
        or not isinstance(n, int)
        or isinstance(n, bool)
        or n < 1
        or not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k <= 0
    ):
        return []

    negation_tokens = ("not", "no", "never", "without", "zero")
    multiword_critical_parts = {
        part for phrase in _CRITICAL_INDICATORS if " " in phrase for part in phrase.split()
    }

    # Active stop words for n-grams: preserve critical/praise/feature indicators and negations
    # while eliminating brand names and generic conversational junk
    active_stops = (
        {
            w
            for w in _STOP_WORDS
            if w not in _CRITICAL_INDICATORS
            and w not in _PRAISE_INDICATORS
            and w not in _FEATURE_WORDS
            and w not in multiword_critical_parts
            and w not in negation_tokens
        }
        | _JUNK_WORDS
    )

    candidates = []
    unigram_fallback = []

    for review in reviews:
        if not isinstance(review, dict):
            continue
        raw_score = review.get("review_score")
        score_missing = raw_score is None or (isinstance(raw_score, str) and not raw_score.strip())
        score_val = None if score_missing else _parse_score(raw_score)
        raw_content = _expand_contraction_negations(review.get("review_content") or "")

        # Split on sentence boundaries and contrasting conjunctions so n-grams do not
        # cross clause boundaries (prevents nonsense bigrams like "nice heating")
        clauses = re.split(r"[.,!?;:\n\-]+|\b(?:but|however|although|except|while)\b", raw_content, flags=re.IGNORECASE)

        for clause in clauses:
            cleaned = _clean_for_tfidf(clause)
            words = [
                w for w in cleaned.split()
                if (w not in active_stops and len(w) > 2) or w in ("not", "no", "never")
            ]

            # Identify defect tokens that are explicitly negated (e.g. "no lag", "zero lag", "without heating")
            negated_defect_indices = {
                idx
                for idx, tok in enumerate(words)
                if idx > 0 and tok in _CRITICAL_INDICATORS and words[idx - 1] in negation_tokens
            }
            defect_negator_indices = {idx - 1 for idx in negated_defect_indices}

            for i in range(len(words) - n + 1):
                ngram_indices = range(i, i + n)
                ngram_words = words[i : i + n]
                if any(w in _JUNK_WORDS for w in ngram_words):
                    continue

                ngram = " ".join(ngram_words)

                has_unnegated_defect = (
                    ngram in _CRITICAL_INDICATORS
                    or any(
                        words[j] in _CRITICAL_INDICATORS and j not in negated_defect_indices
                        for j in ngram_indices
                    )
                )
                has_negative_negation = any(
                    words[j] in ("not", "no", "never") and j not in defect_negator_indices
                    for j in ngram_indices
                )
                has_negated_defect = any(j in negated_defect_indices for j in ngram_indices)
                has_critical = has_unnegated_defect or has_negative_negation
                has_praise = any(w in _PRAISE_INDICATORS for w in ngram_words) or (
                    has_negated_defect and any(j in defect_negator_indices for j in ngram_indices)
                )
                has_feature = any(w in _FEATURE_WORDS for w in ngram_words)

                if filter_sentiment == "positive":
                    # Exclude any phrase containing unnegated critical defect terms or negative negations
                    if has_critical:
                        continue
                    # Must be praise or product feature from positive/unspecified review
                    if (has_praise or has_feature) and (score_missing or (score_val is not None and score_val >= 4)):
                        candidates.append(ngram)

                elif filter_sentiment == "negative":
                    # Exclude phrases containing pure unmitigated praise or negated defects ("no lag", "zero lag")
                    if (has_praise or has_negated_defect) and not has_critical:
                        continue
                    # Sourced from low ratings (1-2 stars) OR any review with explicit critical defect terms / negations
                    if has_critical or (score_val is not None and score_val <= 2):
                        candidates.append(ngram)

                else:
                    candidates.append(ngram)

            # Collect unigram fallback candidates for small review sets
            for idx, w in enumerate(words):
                if w not in _JUNK_WORDS and len(w) > 2 and w not in negation_tokens:
                    if idx in negated_defect_indices:
                        continue
                    if filter_sentiment == "negative" and (w in _CRITICAL_INDICATORS or (score_val is not None and score_val <= 2)):
                        if w not in _PRAISE_INDICATORS and w not in multiword_critical_parts:
                            unigram_fallback.append(w)
                    elif filter_sentiment == "positive" and w in _PRAISE_INDICATORS and (score_missing or (score_val is not None and score_val >= 4)):
                        unigram_fallback.append(w)

    counts = Counter(candidates).most_common(top_k)

    # If n-grams yielded fewer than 3 items, supplement with high-signal unigrams
    if len(counts) < min(3, top_k) and unigram_fallback:
        existing_words = set(" ".join(k for k, _ in counts).split())
        for ug, cnt in Counter(unigram_fallback).most_common(top_k):
            if len(counts) >= top_k:
                break
            if ug not in existing_words:
                counts.append((ug, cnt))

    return [{"ngram": ngram, "count": count} for ngram, count in counts]
