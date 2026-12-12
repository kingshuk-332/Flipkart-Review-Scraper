import copy
import ipaddress
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from io import BytesIO
from urllib.parse import parse_qs, urlparse

from flask import Flask, Response, jsonify, render_template, request, send_file

_PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
_OPENPYXL_ILLEGAL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def _parse_int_env(name, default, minimum=1):
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return max(minimum, int(str(raw).strip()))
    except ValueError:
        return default


def _parse_port_env(name="PORT", default=5000):
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        port = int(str(raw).strip())
        if 1 <= port <= 65535:
            return port
    except ValueError:
        pass
    return default


def _to_bool(val, default=False):
    if isinstance(val, bool):
        return val
    if val is None:
        return default
    if isinstance(val, (int, float)):
        return bool(val)
    lower = str(val).strip().lower()
    if lower in ("true", "1", "t", "yes", "on"):
        return True
    if lower in ("false", "0", "f", "no", "off", ""):
        return False
    return bool(val)


_FLASK_DEBUG = os.environ.get("FLASK_DEBUG", "false").strip().lower() in (
    "true",
    "1",
    "t",
    "yes",
)
_LOG_LEVEL_NAME = os.environ.get("LOG_LEVEL", "INFO").strip().upper()
_LOG_LEVEL = getattr(logging, _LOG_LEVEL_NAME, None)
if not isinstance(_LOG_LEVEL, int) or isinstance(_LOG_LEVEL, bool):
    _LOG_LEVEL = logging.INFO

logging.basicConfig(level=_LOG_LEVEL)
logger = logging.getLogger(__name__)
logger.setLevel(_LOG_LEVEL)

app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = _FLASK_DEBUG
app.jinja_env.auto_reload = _FLASK_DEBUG

# Scraper timeouts and global concurrency limits
SCRAPER_TIMEOUT_SHORT = _parse_int_env("SCRAPER_TIMEOUT_SHORT", 60)
SCRAPER_TIMEOUT_LONG = _parse_int_env("SCRAPER_TIMEOUT_LONG", 900)
MAX_CONCURRENT_SCRAPES = _parse_int_env("MAX_CONCURRENT_SCRAPES", 2)
_SCRAPE_SEMAPHORE = threading.BoundedSemaphore(MAX_CONCURRENT_SCRAPES)
_SEMAPHORE_ACQUIRE_TIMEOUT = 3.0
_RETRY_AFTER_SECONDS = "10"

# Scrape caching and concurrency locking to guarantee consistent results
# and eliminate process collisions when navigating between dashboards.
_SCRAPE_CACHE = {}  # key -> (timestamp, data)
_CACHE_TTL = 900    # 15 minutes TTL
_CACHE_MAX_SIZE = 100
_SCRAPE_LOCK = threading.Lock()
_IN_PROGRESS_LOCKS = {}   # key -> threading.Lock()
_IN_PROGRESS_COUNTS = {}  # key -> active/waiting thread count


def _normalize_cache_key(url, page, max_pages, verified_only, all_sorts):
    """Generate a stable cache key based on URL path, query filters, sort order, and crawl parameters."""
    parsed = urlparse((url or "").strip())
    path = re.sub(r"/+", "/", parsed.path or "").rstrip("/") or "/"
    qs = parse_qs(parsed.query, keep_blank_values=False)
    pid = qs.get("pid", [""])[0]
    lid = qs.get("lid", [""])[0]
    bool_verified = _to_bool(verified_only, default=True)
    bool_all_sorts = _to_bool(all_sorts, default=False)
    sort_order = "" if bool_all_sorts else qs.get("sortOrder", [""])[0]
    extra_qs = tuple(
        sorted(
            (k, tuple(v))
            for k, v in qs.items()
            if k not in ("pid", "lid", "sortOrder", "page")
        )
    )

    page_raw = str(page).strip().lower() if page is not None and str(page).strip() else "1"
    if page_raw in ("all", "0", "*"):
        norm_page = "all"
    else:
        try:
            norm_page = str(max(1, int(page_raw)))
        except ValueError:
            norm_page = page_raw

    if max_pages is not None and str(max_pages).strip() and str(max_pages).strip().lower() != "none":
        mp_raw = str(max_pages).strip().lower()
        try:
            norm_max_pages = str(int(mp_raw))
        except ValueError:
            norm_max_pages = mp_raw
    else:
        norm_max_pages = "none"

    if norm_max_pages != "none" and norm_page == "all":
        norm_page = "1"

    return (
        path,
        pid,
        lid,
        sort_order,
        extra_qs,
        norm_page,
        norm_max_pages,
        bool_verified,
        bool_all_sorts,
    )


def _cache_put_locked(cache_key, data, now=None):
    """Evict expired entries, insert data, and enforce _CACHE_MAX_SIZE (caller must hold _SCRAPE_LOCK)."""
    ts_now = time.time() if now is None else now
    expired_keys = [k for k, (ts, _) in _SCRAPE_CACHE.items() if ts_now - ts >= _CACHE_TTL]
    for k in expired_keys:
        _SCRAPE_CACHE.pop(k, None)

    _SCRAPE_CACHE.pop(cache_key, None)
    _SCRAPE_CACHE[cache_key] = (ts_now, data)

    while len(_SCRAPE_CACHE) > _CACHE_MAX_SIZE:
        oldest_key = min(_SCRAPE_CACHE, key=lambda k: _SCRAPE_CACHE[k][0])
        _SCRAPE_CACHE.pop(oldest_key, None)


# ---------------------------------------------------------------------------
# URL Validation (SSRF protection)
# ---------------------------------------------------------------------------

# Private/link-local/loopback IP ranges that must not be contacted
_PRIVATE_NETWORKS = [
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),   # link-local / AWS metadata
    ipaddress.ip_network("::1/128"),           # IPv6 loopback
    ipaddress.ip_network("fc00::/7"),          # IPv6 unique-local
]

_ALLOWED_FLIPKART_HOSTS = {"flipkart.com", "www.flipkart.com"}


def _is_private_or_reserved_ip(ip):
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
        or any(ip in network for network in _PRIVATE_NETWORKS)
    )


def _validate_flipkart_url(url):
    """
    Validate that a URL is a safe, legitimate Flipkart URL.

    Checks performed:
    1. URL is a non-empty string within length limits and free of control/backslash chars.
    2. Scheme is https (not http, ftp, file, etc.).
    3. URL contains no userinfo/credentials and only uses default HTTPS port (None or 443).
    4. Host is not a private/loopback/reserved IP address.
    5. Host is flipkart.com or www.flipkart.com.
    6. URL contains a meaningful non-root path.

    Returns:
        None if valid.
        str error message if invalid.
    """
    if not isinstance(url, str) or not url.strip():
        return "URL is required"

    url = url.strip()
    if len(url) > 4096:
        return "URL exceeds maximum allowed length (4096 characters)."

    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in url) or "\\" in url:
        return "URL contains invalid whitespace, control, or backslash characters."

    try:
        parsed = urlparse(url)
    except Exception:
        return "URL could not be parsed"

    if parsed.scheme != "https":
        return f"URL scheme '{parsed.scheme}' is not allowed. Use https."

    netloc = parsed.netloc or ""
    if parsed.username is not None or parsed.password is not None or "@" in netloc:
        return "URL must not contain user credentials; only standard flipkart.com URLs are allowed."

    if netloc.endswith(":"):
        return "URL contains an empty port specification."

    try:
        port = parsed.port
    except ValueError:
        return "URL contains an invalid port."

    if port not in (None, 443):
        return f"URL port '{port}' is not allowed. Only default HTTPS port 443 is accepted."

    host = parsed.hostname or ""
    if not host:
        return "URL has no hostname"

    # Reject private/loopback/reserved IP addresses (SSRF protection)
    try:
        ip = ipaddress.ip_address(host)
        mapped = getattr(ip, "ipv4_mapped", None)
        if _is_private_or_reserved_ip(ip) or (
            mapped is not None and _is_private_or_reserved_ip(mapped)
        ):
            return "URL hostname resolves to a private or reserved IP address"
    except ValueError:
        # Not an IP address — proceed to domain check
        pass

    # Domain enforcement: only flipkart.com
    host_lower = host.lower()
    if host_lower not in _ALLOWED_FLIPKART_HOSTS:
        return (
            f"Host '{host}' is not allowed. "
            "Only flipkart.com and www.flipkart.com are accepted."
        )

    path = parsed.path or ""
    meaningful_segments = [seg for seg in path.split("/") if seg and seg not in (".", "..")]
    if not path or path == "/" or not meaningful_segments:
        return "URL must include a Flipkart product or review path."

    return None  # Valid


def _validate_page_param(page_str):
    """
    Validate the 'page' query parameter.

    Valid values: positive integer, "all", "0" (treated as all), "*"
    Invalid: negative numbers, non-numeric non-keyword strings.

    Returns:
        (normalized_page_str, error_message_or_None)
    """
    if not page_str:
        return "1", None
    lower = page_str.strip().lower()
    if lower in ("all", "0", "*"):
        return lower, None
    try:
        n = int(lower)
        if n < 1:
            return None, f"'page' must be a positive integer or 'all', got: {page_str!r}"
        return str(n), None
    except ValueError:
        return None, f"Invalid 'page' value: {page_str!r}. Must be a positive integer or 'all'."


def _validate_max_pages_param(max_pages_str):
    """
    Validate the 'max_pages' query parameter.

    Valid values: positive integer.
    Invalid: 0, negative numbers, non-numeric strings, "all" (ambiguous).

    Returns:
        (normalized_value_or_None, error_message_or_None)
    """
    if not max_pages_str:
        return None, None
    try:
        n = int(max_pages_str.strip())
        if n < 1:
            return None, f"'max_pages' must be a positive integer, got: {max_pages_str!r}"
        return str(n), None
    except ValueError:
        return None, f"Invalid 'max_pages' value: {max_pages_str!r}. Must be a positive integer."


def _validate_top_n_param(top_n_str, default=15, maximum=50):
    """
    Validate the 'top_n' query parameter.

    BUG FIX S2: Previously used unguarded int() which raised ValueError
    on non-numeric input, causing unhandled 500 errors.

    Returns:
        (validated_int, error_message_or_None)
    """
    if not top_n_str:
        return default, None
    try:
        n = int(top_n_str.strip())
        if n < 1:
            return None, f"'top_n' must be a positive integer, got: {top_n_str!r}"
        return min(n, maximum), None
    except ValueError:
        return None, f"Invalid 'top_n' value: {top_n_str!r}. Must be a positive integer."


def _parse_scrape_params(default_page="all"):
    """
    Parse and validate common scrape query parameters from request.args.

    Returns:
        tuple: (params_dict_or_None, error_response_or_None)
    """
    url = request.args.get("url", "").strip()
    if not url:
        return None, (
            jsonify({
                "error": "Bad Request",
                "message": "Missing required 'url' parameter",
            }),
            400,
        )

    url_error = _validate_flipkart_url(url)
    if url_error:
        return None, (
            jsonify({"error": "Unprocessable Entity", "message": url_error}),
            422,
        )

    max_pages_str = request.args.get("max_pages", "").strip()
    max_pages, mp_error = _validate_max_pages_param(max_pages_str)
    if mp_error:
        return None, (
            jsonify({"error": "Unprocessable Entity", "message": mp_error}),
            422,
        )

    raw_page_arg = request.args.get("page")
    if raw_page_arg is not None and raw_page_arg.strip():
        page_str = raw_page_arg.strip()
    elif max_pages:
        page_str = "1"
    else:
        page_str = default_page.strip()
    page, page_error = _validate_page_param(page_str)
    if page_error:
        return None, (
            jsonify({"error": "Unprocessable Entity", "message": page_error}),
            422,
        )

    verified = request.args.get("verified", "true").strip().lower() not in (
        "false",
        "0",
        "no",
        "f",
        "off",
    )
    all_sorts_arg = request.args.get("all_sorts")
    if all_sorts_arg is not None and all_sorts_arg.strip():
        all_sorts = all_sorts_arg.strip().lower() in ("true", "1", "yes", "t", "on")
    else:
        all_sorts = None
    refresh = request.args.get("refresh", "false").strip().lower() in (
        "true",
        "1",
        "yes",
        "t",
        "on",
    )

    return {
        "url": url,
        "page": page or "1",
        "max_pages": max_pages,
        "verified": verified,
        "all_sorts": all_sorts,
        "refresh": refresh,
    }, None


def _is_pagination_capped(params):
    """Warn and return True when requested max_pages exceeds Flipkart's 10-page per-sort cap."""
    max_pages = params.get("max_pages")
    capped = bool(max_pages and int(max_pages) > 10)
    if capped:
        logger.warning(
            "Requested max_pages=%s exceeds Flipkart's 10-page per-sort cap for url: %s",
            max_pages,
            params.get("url", ""),
        )
    return capped


def _attach_pagination_header(resp, capped):
    if capped:
        resp.headers["X-Pagination-Capped"] = "true"
    return resp


def _error_response(error, status):
    """Build a JSON error response, attaching Retry-After when status is 429."""
    resp = jsonify(error)
    resp.status_code = status
    if status == 429:
        resp.headers["Retry-After"] = _RETRY_AFTER_SECONDS
    return resp


# ---------------------------------------------------------------------------
# Helper: Run the Scrapy spider and return parsed JSON data
# ---------------------------------------------------------------------------

def _execute_scrapy_subprocess(url, page="1", max_pages=None, verified_only=True, all_sorts=None):
    """Execute Scrapy spider as an isolated subprocess and return raw items."""
    acquired = _SCRAPE_SEMAPHORE.acquire(timeout=_SEMAPHORE_ACQUIRE_TIMEOUT)
    if not acquired:
        logger.warning("Max concurrent scrapes reached; returning 429 for url: %s", url)
        return None, {
            "error": "Too Many Requests",
            "message": "Server is busy processing other scrape requests. Please retry shortly.",
        }, 429

    tmp_output_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
            tmp_output_path = tmp.name

        verified_bool = _to_bool(verified_only, default=True)
        cmd = [
            sys.executable,
            "-m",
            "scrapy",
            "crawl",
            "review",
            "-O",
            tmp_output_path,
            "-a",
            f"url={url}",
            "-a",
            f"page={page}",
            "-a",
            f"verified_only={'true' if verified_bool else 'false'}",
        ]
        if max_pages:
            cmd.extend(["-a", f"max_pages={max_pages}"])

        page_lower = str(page).strip().lower()
        norm_all_sorts = None if all_sorts is None else _to_bool(all_sorts)
        if norm_all_sorts is True or (norm_all_sorts is None and page_lower in ("all", "0", "*")):
            cmd.extend(["-a", "all_sorts=true"])
        elif norm_all_sorts is False:
            cmd.extend(["-a", "all_sorts=false"])

        timeout = (
            SCRAPER_TIMEOUT_LONG
            if (page_lower in ("all", "0", "*") or max_pages)
            else SCRAPER_TIMEOUT_SHORT
        )

        logger.info("Executing Scrapy command: %s", " ".join(cmd))
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            cwd=_PROJECT_DIR,
        )

        if result.returncode != 0:
            request_id = uuid.uuid4().hex[:8]
            logger.error(
                "Scrapy crawl failed [request_id=%s] with code %s:\n%s",
                request_id,
                result.returncode,
                result.stderr,
            )
            return None, {
                "error": "Scraping failed",
                "message": "Upstream review scraping failed. Please try again later.",
                "request_id": request_id,
            }, 502

        if os.path.exists(tmp_output_path) and os.path.getsize(tmp_output_path) > 0:
            with open(tmp_output_path, "r", encoding="utf-8") as f:
                raw_output = f.read().strip()
            if not raw_output:
                return [], None, None
            data = json.loads(raw_output)
            if not isinstance(data, list) or not all(isinstance(item, dict) for item in data):
                logger.error("Scraper produced invalid JSON structure for url: %s", url)
                return None, {
                    "error": "Failed to parse scraper output",
                    "message": "The scraper produced an invalid response structure. Please try again.",
                }, 502
            return data, None, None
        else:
            logger.warning(
                "Scraper returned empty output (0 bytes) for URL: %s. "
                "Possible causes: Flipkart blocked the request, CAPTCHA, "
                "invalid product URL, or no reviews available.",
                url,
            )
            return [], None, None

    except subprocess.TimeoutExpired:
        logger.error("Scrapy crawl timed out for url: %s", url)
        return None, {
            "error": "Gateway Timeout",
            "message": "Scraper timed out while fetching reviews. "
                       "Try fetching fewer pages with max_pages=1 or max_pages=2.",
        }, 504
    except json.JSONDecodeError as e:
        logger.error("JSON decode error reading scraper output: %s", e)
        return None, {
            "error": "Failed to parse scraper output",
            "message": "The scraper produced malformed output. Please try again.",
        }, 502
    except Exception as e:
        logger.error("Unexpected error in scraper: %s", e, exc_info=True)
        return None, {
            "error": "Internal Server Error",
            "message": "An unexpected error occurred. Please try again.",
        }, 500
    finally:
        if tmp_output_path and os.path.exists(tmp_output_path):
            try:
                os.remove(tmp_output_path)
            except PermissionError:
                time.sleep(0.05)
                try:
                    os.remove(tmp_output_path)
                except OSError:
                    pass
            except OSError:
                pass
        _SCRAPE_SEMAPHORE.release()


def _run_scraper(url, page="1", max_pages=None, verified_only=True, all_sorts=None, force_refresh=False):
    """
    Execute the Scrapy spider with caching and per-URL locking to guarantee
    consistent results and prevent duplicate concurrent subprocess collisions.
    """
    page_lower = str(page).strip().lower()
    verified_bool = _to_bool(verified_only, default=True)
    norm_all_sorts = None if all_sorts is None else _to_bool(all_sorts)
    effective_all_sorts = norm_all_sorts is True or (
        norm_all_sorts is None and page_lower in ("all", "0", "*")
    )
    force_refresh_bool = _to_bool(force_refresh, default=False)
    cache_key = _normalize_cache_key(url, page, max_pages, verified_bool, effective_all_sorts)
    now = time.time()
    url_lock = None
    lock_registered = False

    try:
        with _SCRAPE_LOCK:
            if not force_refresh_bool and cache_key in _SCRAPE_CACHE:
                ts, cached_data = _SCRAPE_CACHE[cache_key]
                if now - ts < _CACHE_TTL:
                    logger.info(
                        "Serving scraped data from cache for: %s (ttl remaining: %ds)",
                        url,
                        int(_CACHE_TTL - (now - ts)),
                    )
                    return copy.deepcopy(cached_data), None, None
                _SCRAPE_CACHE.pop(cache_key, None)

            url_lock = _IN_PROGRESS_LOCKS.get(cache_key)
            if url_lock is None:
                url_lock = threading.Lock()
                _IN_PROGRESS_LOCKS[cache_key] = url_lock
            _IN_PROGRESS_COUNTS[cache_key] = _IN_PROGRESS_COUNTS.get(cache_key, 0) + 1
            lock_registered = True

        with url_lock:
            if not force_refresh_bool:
                # Re-check cache after acquiring lock in case another thread finished the crawl
                with _SCRAPE_LOCK:
                    if cache_key in _SCRAPE_CACHE:
                        ts, cached_data = _SCRAPE_CACHE[cache_key]
                        if time.time() - ts < _CACHE_TTL:
                            logger.info("Serving scraped data from cache (post-lock) for: %s", url)
                            return copy.deepcopy(cached_data), None, None
                        _SCRAPE_CACHE.pop(cache_key, None)

            data, err, status = _execute_scrapy_subprocess(
                url,
                page=page,
                max_pages=max_pages,
                verified_only=verified_bool,
                all_sorts=effective_all_sorts,
            )
            if data is not None and not err and bool(_separate_reviews_and_metadata(data)[0]):
                with _SCRAPE_LOCK:
                    _cache_put_locked(cache_key, copy.deepcopy(data))
            return data, err, status
    finally:
        if lock_registered:
            with _SCRAPE_LOCK:
                remaining = _IN_PROGRESS_COUNTS.get(cache_key, 1) - 1
                if remaining <= 0:
                    _IN_PROGRESS_COUNTS.pop(cache_key, None)
                    if _IN_PROGRESS_LOCKS.get(cache_key) is url_lock:
                        _IN_PROGRESS_LOCKS.pop(cache_key, None)
                else:
                    _IN_PROGRESS_COUNTS[cache_key] = remaining


def _separate_reviews_and_metadata(data):
    """
    Separate the scraped data list into individual reviews vs metadata.

    The spider yields mixed item types: product price, summary, and reviews.
    This splits them for analytics processing.

    Classification rules:
      - Contains 'product_price' key → price info item
      - Contains 'avg_rating' or 'total_ratings' key → product summary item
      - Contains 'review_content' or 'review_score' key → individual review

    Returns:
        tuple: (reviews_list, summary_dict_or_None, price_dict_or_None)
    """
    reviews = []
    summary = None
    price_info = None

    if not isinstance(data, list):
        return reviews, summary, price_info

    for item in data:
        if not isinstance(item, dict):
            continue
        if "product_price" in item:
            price_info = item
        elif "avg_rating" in item or "total_ratings" in item or "total_reviews" in item:
            summary = item
        elif "review_content" in item or "review_score" in item:
            reviews.append(item)
        elif "review_title" in item and "review_id" not in item:
            summary = item

    return reviews, summary, price_info


# ---------------------------------------------------------------------------
# Core endpoints
# ---------------------------------------------------------------------------

@app.route("/", methods=["GET"])
def index():
    # If client explicitly prefers html (browser) and did not request format=json
    best = request.accept_mimetypes.best_match(["application/json", "text/html"])
    if best == "text/html" and request.args.get("format", "").strip().lower() != "json":
        return render_template("index.html")
    # API client, curl, test client, or format=json
    return api_info()


def _render_scraper_page(mode):
    return render_template("index.html", page_mode=mode)


@app.route("/full-report", methods=["GET"])
def full_report_page():
    return _render_scraper_page("report")


@app.route("/sentiment-mismatches", methods=["GET"])
def sentiment_mismatches_page():
    return _render_scraper_page("sentiment")


@app.route("/raw-reviews", methods=["GET"])
def raw_reviews_page():
    return _render_scraper_page("raw")


@app.route("/api-info", methods=["GET"])
def api_info():
    return jsonify({
        "name": "Flipkart Review API",
        "version": "2.0",
        "description": "API to scrape Flipkart product reviews with built-in analytics",
        "endpoints": {
            "/v1.0/reviews": "GET reviews for a given Flipkart product URL",
            "/v1.0/analytics/sentiment": "GET sentiment analysis for product reviews",
            "/v1.0/analytics/summary": "GET computed analytics summary",
            "/v1.0/analytics/topics": "GET keyword/topic extraction with sentiment",
            "/v1.0/analytics/report": "GET full analytics report (sentiment + topics + geo)",
            "/v1.0/export/csv": "GET reviews exported as CSV",
            "/v1.0/export/json": "GET reviews exported as JSON",
            "/v1.0/export/excel": "GET reviews exported as Excel (.xlsx)",
            "/sample-data": "GET offline sample dataset with full analytics",
            "/health": "GET service health status",
        },
        "usage": {
            "single_page": "/v1.0/reviews?page=1&url=<FlipkartProductOrReviewURL>",
            "multiple_pages": "/v1.0/reviews?max_pages=3&url=<FlipkartProductOrReviewURL>",
            "all_pages": "/v1.0/reviews?page=all&url=<FlipkartProductOrReviewURL>",
            "sentiment": "/v1.0/analytics/sentiment?page=all&url=<FlipkartProductOrReviewURL>",
            "full_report": "/v1.0/analytics/report?max_pages=5&url=<FlipkartProductOrReviewURL>",
        },
    })


@app.route("/sample-data", methods=["GET"])
def sample_data():
    """Load sample local data and generate complete analytics for instant UI demonstration."""
    sample_file = os.path.join(_PROJECT_DIR, "reviews.json")
    if not os.path.exists(sample_file):
        return jsonify({"error": "Sample data file not found"}), 404

    try:
        with open(sample_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, list):
            logger.error("Sample data file has invalid root type: %s", type(data).__name__)
            return jsonify({"error": "Failed to load sample data"}), 500

        reviews, summary, price_info = _separate_reviews_and_metadata(data)
        from analytics.export import generate_report

        sample_reviews = [
            review for review in reviews if review.get("certified_buyer") is True
        ]
        if sample_reviews:
            sample_subset = sample_reviews[:60]
            verified_flag = True
        else:
            sample_subset = reviews[:60]
            verified_flag = False

        report = generate_report(sample_subset, summary_data=summary, verified_only=verified_flag)
        # Clearly label this as sample data so the frontend can distinguish
        report["data_source"] = "sample_data"
        report["sample_reviews_used"] = len(sample_subset)
        report["total_available_in_sample_file"] = len(reviews)

        if price_info:
            report["product_price"] = price_info.get("product_price", "")

        return jsonify(report), 200
    except Exception as e:
        logger.error("Error generating sample data: %s", e, exc_info=True)
        return jsonify({"error": "Failed to load sample data"}), 500


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy"}), 200


@app.route("/v1.0/reviews", methods=["GET"])
def get_reviews():
    params, err_resp = _parse_scrape_params(default_page="")
    if err_resp:
        return err_resp

    pagination_capped = _is_pagination_capped(params)

    data, error, status = _run_scraper(
        params["url"],
        page=params["page"],
        max_pages=params["max_pages"],
        verified_only=params["verified"],
        all_sorts=params["all_sorts"],
        force_refresh=params["refresh"],
    )

    if error:
        return _error_response(error, status)

    resp = _attach_pagination_header(jsonify(data), pagination_capped)
    return resp, 200


# ---------------------------------------------------------------------------
# Analytics endpoints
# ---------------------------------------------------------------------------

@app.route("/v1.0/analytics/sentiment", methods=["GET"])
def get_sentiment():
    """Scrape reviews and return sentiment analysis for each review."""
    params, err_resp = _parse_scrape_params(default_page="all")
    if err_resp:
        return err_resp

    pagination_capped = _is_pagination_capped(params)

    data, error, status = _run_scraper(
        params["url"],
        page=params["page"],
        max_pages=params["max_pages"],
        verified_only=params["verified"],
        all_sorts=params["all_sorts"],
        force_refresh=params["refresh"],
    )
    if error:
        return _error_response(error, status)

    reviews, summary, price_info = _separate_reviews_and_metadata(data)

    if not reviews:
        resp = _attach_pagination_header(
            jsonify({
                "message": "No reviews found to analyze. "
                           "Flipkart may have blocked the request or the product has no reviews.",
                "reviews": [],
                "aggregate_sentiment": None,
                "positive_ngrams": [],
                "negative_ngrams": [],
            }),
            pagination_capped,
        )
        return resp, 200

    try:
        from analytics.sentiment import aggregate_sentiment, analyze_batch
        from analytics.topics import extract_ngrams

        analyzed = analyze_batch(reviews)
        aggregate = aggregate_sentiment(analyzed)

        resp_payload = {
            "aggregate_sentiment": aggregate,
            "reviews": analyzed,
            "summary": summary,
            "positive_ngrams": extract_ngrams(reviews, n=2, top_k=10, filter_sentiment="positive"),
            "negative_ngrams": extract_ngrams(reviews, n=2, top_k=10, filter_sentiment="negative"),
        }
        if price_info:
            resp_payload["product_price"] = price_info.get("product_price", "")

        resp = _attach_pagination_header(jsonify(resp_payload), pagination_capped)
        return resp, 200
    except Exception as e:
        logger.error("Sentiment analysis failed: %s", e, exc_info=True)
        return jsonify({"error": "Analytics Error", "message": "Sentiment analysis failed."}), 500


@app.route("/v1.0/analytics/summary", methods=["GET"])
def get_summary():
    """Scrape reviews and return computed analytics summary."""
    params, err_resp = _parse_scrape_params(default_page="all")
    if err_resp:
        return err_resp

    pagination_capped = _is_pagination_capped(params)

    data, error, status = _run_scraper(
        params["url"],
        page=params["page"],
        max_pages=params["max_pages"],
        verified_only=params["verified"],
        all_sorts=params["all_sorts"],
        force_refresh=params["refresh"],
    )
    if error:
        return _error_response(error, status)

    reviews, summary, price_info = _separate_reviews_and_metadata(data)

    if not reviews:
        resp = _attach_pagination_header(
            jsonify({
                "message": "No reviews found.",
                "summary": {},
            }),
            pagination_capped,
        )
        return resp, 200

    try:
        from analytics.summary import compute_geo_analysis, compute_summary

        result = compute_summary(reviews, summary)
        result["geographic"] = compute_geo_analysis(reviews)

        if price_info:
            result["product_price"] = price_info.get("product_price", "")

        resp = _attach_pagination_header(jsonify(result), pagination_capped)
        return resp, 200
    except Exception as e:
        logger.error("Summary analytics failed: %s", e, exc_info=True)
        return jsonify({"error": "Analytics Error", "message": "Summary computation failed."}), 500


@app.route("/v1.0/analytics/topics", methods=["GET"])
def get_topics():
    """Scrape reviews and return extracted topics with per-topic sentiment."""
    params, err_resp = _parse_scrape_params(default_page="all")
    if err_resp:
        return err_resp

    # BUG FIX S2: Validate top_n before passing to int() to prevent ValueError → 500
    top_n_str = request.args.get("top_n", "15").strip()
    top_n, top_n_error = _validate_top_n_param(top_n_str)
    if top_n_error:
        return jsonify({"error": "Unprocessable Entity", "message": top_n_error}), 422

    pagination_capped = _is_pagination_capped(params)

    data, error, status = _run_scraper(
        params["url"],
        page=params["page"],
        max_pages=params["max_pages"],
        verified_only=params["verified"],
        all_sorts=params["all_sorts"],
        force_refresh=params["refresh"],
    )
    if error:
        return _error_response(error, status)

    reviews, summary, _ = _separate_reviews_and_metadata(data)

    if not reviews:
        resp = _attach_pagination_header(
            jsonify({"message": "No reviews found.", "topics": []}),
            pagination_capped,
        )
        return resp, 200

    try:
        from analytics.topics import (
            extract_keywords_tfidf,
            extract_ngrams,
            extract_topics_with_sentiment,
        )

        topics = extract_topics_with_sentiment(reviews, top_n=top_n)
        keywords = extract_keywords_tfidf(reviews, top_n=top_n)
        positive_ngrams = extract_ngrams(reviews, n=2, top_k=10, filter_sentiment="positive")
        negative_ngrams = extract_ngrams(reviews, n=2, top_k=10, filter_sentiment="negative")

        resp = _attach_pagination_header(
            jsonify({
                "topics": topics,
                "keywords": keywords,
                "positive_bigrams": positive_ngrams,
                "negative_bigrams": negative_ngrams,
                "positive_ngrams": positive_ngrams,
                "negative_ngrams": negative_ngrams,
            }),
            pagination_capped,
        )
        return resp, 200
    except Exception as e:
        logger.error("Topic extraction failed: %s", e, exc_info=True)
        return jsonify({"error": "Analytics Error", "message": "Topic extraction failed."}), 500


@app.route("/v1.0/analytics/report", methods=["GET"])
def get_report():
    """Scrape reviews and return a full analytics report (sentiment + topics + geo)."""
    params, err_resp = _parse_scrape_params(default_page="all")
    if err_resp:
        return err_resp

    pagination_capped = _is_pagination_capped(params)

    data, error, status = _run_scraper(
        params["url"],
        page=params["page"],
        max_pages=params["max_pages"],
        verified_only=params["verified"],
        all_sorts=params["all_sorts"],
        force_refresh=params["refresh"],
    )
    if error:
        return _error_response(error, status)

    reviews, summary, price_info = _separate_reviews_and_metadata(data)

    if not reviews:
        empty_payload = {"message": "No reviews found.", "report": {}, "reviews": []}
        if summary:
            empty_payload["summary"] = summary
        if price_info:
            empty_payload["product_price"] = price_info.get("product_price", "")
        resp = _attach_pagination_header(jsonify(empty_payload), pagination_capped)
        return resp, 200

    try:
        from analytics.export import generate_report

        report = generate_report(reviews, summary_data=summary, verified_only=params["verified"])

        if price_info:
            report["product_price"] = price_info.get("product_price", "")

        resp = _attach_pagination_header(jsonify(report), pagination_capped)
        return resp, 200
    except Exception as e:
        logger.error("Report generation failed: %s", e, exc_info=True)
        return jsonify({"error": "Analytics Error", "message": "Report generation failed."}), 500


@app.route("/v1.0/export/csv", methods=["GET"])
def export_csv():
    """Scrape reviews and return them as CSV."""
    params, err_resp = _parse_scrape_params(default_page="all")
    if err_resp:
        return err_resp

    include_sentiment = request.args.get("sentiment", "false").strip().lower() in (
        "true", "1", "yes", "t", "on"
    )
    pagination_capped = _is_pagination_capped(params)

    data, error, status = _run_scraper(
        params["url"],
        page=params["page"],
        max_pages=params["max_pages"],
        verified_only=params["verified"],
        all_sorts=params["all_sorts"],
        force_refresh=params["refresh"],
    )
    if error:
        return _error_response(error, status)

    reviews, summary, _ = _separate_reviews_and_metadata(data)

    try:
        if include_sentiment and reviews:
            from analytics.sentiment import analyze_batch
            reviews = analyze_batch(reviews)

        from analytics.export import reviews_to_csv
        csv_content = reviews_to_csv(reviews)

        resp = Response(
            csv_content,
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=flipkart_reviews.csv"},
        )
        return _attach_pagination_header(resp, pagination_capped)
    except Exception as e:
        logger.error("CSV export failed: %s", e, exc_info=True)
        return jsonify({"error": "Export Error", "message": "CSV export failed."}), 500


@app.route("/v1.0/export/json", methods=["GET"])
def export_json():
    """Scrape reviews and return them as a downloadable JSON document."""
    params, err_resp = _parse_scrape_params(default_page="all")
    if err_resp:
        return err_resp

    include_sentiment = request.args.get("sentiment", "false").strip().lower() in (
        "true", "1", "yes", "t", "on"
    )
    pagination_capped = _is_pagination_capped(params)

    data, error, status = _run_scraper(
        params["url"],
        page=params["page"],
        max_pages=params["max_pages"],
        verified_only=params["verified"],
        all_sorts=params["all_sorts"],
        force_refresh=params["refresh"],
    )
    if error:
        return _error_response(error, status)

    reviews, _, _ = _separate_reviews_and_metadata(data)
    try:
        if include_sentiment and reviews:
            from analytics.sentiment import analyze_batch
            reviews = analyze_batch(reviews)

        response = Response(
            json.dumps(reviews, ensure_ascii=False, indent=2),
            mimetype="application/json",
        )
        response.headers["Content-Disposition"] = "attachment; filename=flipkart_reviews.json"
        return _attach_pagination_header(response, pagination_capped)
    except Exception as e:
        logger.error("JSON export failed: %s", e, exc_info=True)
        return jsonify({"error": "Export Error", "message": "JSON export failed."}), 500


def _clean_excel_cell(value):
    if isinstance(value, str):
        return _OPENPYXL_ILLEGAL_CHARS_RE.sub("", value)
    if isinstance(value, dict):
        return {_clean_excel_cell(k): _clean_excel_cell(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean_excel_cell(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_clean_excel_cell(v) for v in value)
    return value


@app.route("/v1.0/export/excel", methods=["GET"])
def export_excel():
    """Scrape reviews and return them as an Excel workbook."""
    params, err_resp = _parse_scrape_params(default_page="all")
    if err_resp:
        return err_resp

    include_sentiment = request.args.get("sentiment", "false").strip().lower() in (
        "true", "1", "yes", "t", "on"
    )
    pagination_capped = _is_pagination_capped(params)

    data, error, status = _run_scraper(
        params["url"],
        page=params["page"],
        max_pages=params["max_pages"],
        verified_only=params["verified"],
        all_sorts=params["all_sorts"],
        force_refresh=params["refresh"],
    )
    if error:
        return _error_response(error, status)

    reviews, _, _ = _separate_reviews_and_metadata(data)
    try:
        if include_sentiment and reviews:
            from analytics.sentiment import analyze_batch
            reviews = analyze_batch(reviews)

        import pandas as pd
        from analytics.export import (
            STANDARD_REVIEW_FIELDS,
            sanitize_review_row,
            sanitize_spreadsheet_cell,
        )

        cleaned_rows = [
            {_clean_excel_cell(str(k)): _clean_excel_cell(v) for k, v in r.items()}
            for r in reviews
            if isinstance(r, dict)
        ]
        sanitized_reviews = [
            {sanitize_spreadsheet_cell(k): v for k, v in sanitize_review_row(row).items()}
            for row in cleaned_rows
        ]
        workbook = BytesIO()
        df = (
            pd.DataFrame(sanitized_reviews)
            if (sanitized_reviews and any(sanitized_reviews))
            else pd.DataFrame(columns=STANDARD_REVIEW_FIELDS)
        )
        df.to_excel(workbook, index=False, engine="openpyxl")
        workbook.seek(0)
        resp = send_file(
            workbook,
            mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            as_attachment=True,
            download_name="flipkart_reviews.xlsx",
        )
        return _attach_pagination_header(resp, pagination_capped)
    except ImportError:
        logger.error("Excel export requires the openpyxl package")
        return jsonify({
            "error": "Export Error",
            "message": "Excel export is unavailable because the workbook dependency is not installed.",
        }), 500
    except Exception as e:
        logger.error("Excel export failed: %s", e, exc_info=True)
        return jsonify({"error": "Export Error", "message": "Excel export failed."}), 500


if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "False").strip().lower() in ("true", "1", "t", "yes")
    host = os.environ.get("HOST", "0.0.0.0").strip() or "0.0.0.0"
    port = _parse_port_env("PORT", 5000)
    app.run(host=host, port=port, debug=debug_mode)
