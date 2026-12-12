"""
API endpoint and UI routing tests.
Validates both REST API endpoints and the Area editorial HTML pages.
"""
import unittest
from app import app


class TestAppAPI(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_root_endpoint_json_for_api_clients(self):
        """API clients without Accept: text/html get the JSON metadata."""
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data.get("name"), "Flipkart Review API")
        self.assertIn("/v1.0/reviews", data.get("endpoints", {}))

    def test_health_endpoint(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data.get("status"), "healthy")

    def test_sample_data_endpoint(self):
        response = self.client.get("/sample-data")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data.get("data_source"), "sample_data")
        self.assertIn("summary", data)
        self.assertIn("sentiment", data)
        self.assertIn("reviews", data)
        self.assertIn("positive_ngrams", data)
        self.assertIn("negative_ngrams", data)
        self.assertGreater(len(data["reviews"]), 0)

    def test_missing_url_parameter(self):
        response = self.client.get("/v1.0/reviews")
        self.assertEqual(response.status_code, 400)
        data = response.get_json()
        self.assertEqual(data.get("error"), "Bad Request")
        self.assertIn("Missing required 'url' parameter", data.get("message", ""))

    def test_invalid_url_returns_422(self):
        response = self.client.get("/v1.0/reviews?url=not-a-url")
        self.assertEqual(response.status_code, 422)

    def test_non_flipkart_url_returns_422(self):
        response = self.client.get("/v1.0/reviews?url=https://amazon.in/product")
        self.assertEqual(response.status_code, 422)

    def test_localhost_url_returns_422(self):
        response = self.client.get("/v1.0/reviews?url=http://localhost:8080")
        self.assertEqual(response.status_code, 422)

    def test_invalid_top_n_returns_422_not_500(self):
        """Previously raised ValueError → 500. Now returns 422."""
        response = self.client.get(
            "/v1.0/analytics/topics?url=https://www.flipkart.com/p/id&top_n=abc"
        )
        self.assertEqual(response.status_code, 422)

    # -----------------------------------------------------------------------
    # Area Editorial UI Pages Tests
    # -----------------------------------------------------------------------

    def test_landing_page_html(self):
        """Browser accessing / gets the Area editorial landing page."""
        response = self.client.get("/", headers={"Accept": "text/html"})
        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)
        # Check Area editorial headline & content
        self.assertIn("Understand Every Review.", html)
        self.assertIn("We've cracked the code.", html)
        self.assertIn("See the Big Picture.", html)
        self.assertIn("Full Report", html)
        self.assertIn("Sentiment &amp; Mismatches", html)
        self.assertIn("Raw Reviews Only", html)
        self.assertIn("Start Scraping ↗", html)

    def test_full_report_page_html(self):
        """Accessing /full-report gets Workspace 01 with complete analytics."""
        response = self.client.get("/full-report", headers={"Accept": "text/html"})
        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)
        self.assertIn("Complete Review Intelligence.", html)
        self.assertIn("starBreakdownBars", html)
        self.assertIn("sentimentChart", html)
        self.assertIn("ratingVsSentimentChart", html)
        self.assertIn("topicsContainer", html)
        self.assertIn("kpiAvgRating", html)
        self.assertIn("kpiControversy", html)
        self.assertIn("Load Sample Data", html)
        self.assertIn("productScrapedCount", html)

    def test_sentiment_mismatches_page_html(self):
        """Accessing /sentiment-mismatches gets Workspace 02 focusing on sentiment and anomalies."""
        response = self.client.get("/sentiment-mismatches", headers={"Accept": "text/html"})
        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)
        self.assertIn("Understand What Customers Feel.", html)
        self.assertIn("sentimentChart", html)
        self.assertIn("kpiMismatchCount", html)
        self.assertIn("What are Review Mismatches?", html)
        self.assertIn("ratingVsSentimentChart", html)

    def test_raw_reviews_page_html(self):
        """Accessing /raw-reviews gets Workspace 03 with clean table, without chart clutter."""
        response = self.client.get("/raw-reviews", headers={"Accept": "text/html"})
        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)
        self.assertIn("Every Review. One Place.", html)
        self.assertIn("reviewsFeed", html)
        self.assertIn("Download CSV", html)
        self.assertIn("Download JSON", html)


class TestHardeningAndReliabilityFixes(unittest.TestCase):
    """Targeted unit and integration tests proving fixes 1 through 14."""

    def setUp(self):
        import app as app_module

        self.app_module = app_module
        self.client = app_module.app.test_client()
        with app_module._SCRAPE_LOCK:
            app_module._SCRAPE_CACHE.clear()
            app_module._IN_PROGRESS_LOCKS.clear()
            app_module._IN_PROGRESS_COUNTS.clear()

    def tearDown(self):
        with self.app_module._SCRAPE_LOCK:
            self.app_module._SCRAPE_CACHE.clear()
            self.app_module._IN_PROGRESS_LOCKS.clear()
            self.app_module._IN_PROGRESS_COUNTS.clear()

    # Fix 1: reviews.json dataset structure & /sample-data response
    def test_fix01_reviews_json_dataset_and_sample_endpoint(self):
        import json
        from pathlib import Path

        repo_root = Path(self.app_module.__file__).resolve().parent
        reviews_path = repo_root / "reviews.json"
        self.assertTrue(reviews_path.is_file())
        raw_items = json.loads(reviews_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(raw_items), 70)

        price_items = [i for i in raw_items if "product_price" in i]
        summary_items = [i for i in raw_items if "avg_rating" in i and "total_ratings" in i]
        review_items = [i for i in raw_items if "review_score" in i and "review_content" in i]
        self.assertEqual(len(price_items), 1)
        self.assertEqual(len(summary_items), 1)
        self.assertTrue(any(r.get("certified_buyer") is True for r in review_items))
        self.assertTrue(any(r.get("certified_buyer") is False for r in review_items))

        resp = self.client.get("/sample-data")
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertEqual(body["data_source"], "sample_data")

    # Fix 2: Scrapy subprocess cwd in app.py and run.py
    def test_fix02_scrapy_subprocess_uses_repo_cwd(self):
        import os
        from unittest.mock import MagicMock, patch
        import run as run_module

        expected_cwd = os.path.dirname(os.path.abspath(self.app_module.__file__))
        completed = MagicMock(returncode=0, stdout="", stderr="")

        with patch("app.subprocess.run", return_value=completed) as mock_run:
            data, err, status = self.app_module._execute_scrapy_subprocess(
                "https://www.flipkart.com/phone/p/itm123?pid=PID1"
            )
            self.assertIsNone(err)
            self.assertIsNone(status)
            self.assertEqual(data, [])
            self.assertEqual(mock_run.call_args.kwargs.get("cwd"), expected_cwd)

        expected_run_cwd = os.path.dirname(os.path.abspath(run_module.__file__))
        with patch("run.subprocess.run", return_value=completed) as mock_crawl_run:
            with self.assertRaises(SystemExit) as ctx:
                run_module.run_crawl(["review", "-a", "url=https://www.flipkart.com/p/itm1"])
            self.assertEqual(ctx.exception.code, 0)
            self.assertEqual(mock_crawl_run.call_args.kwargs.get("cwd"), expected_run_cwd)

    # Fix 3: Configurable timeouts and consistent Gunicorn timeouts
    def test_fix03_scraper_and_gunicorn_timeouts(self):
        import os
        from pathlib import Path
        from unittest.mock import MagicMock, patch
        import run as run_module

        completed = MagicMock(returncode=0, stdout="", stderr="")
        with patch.object(self.app_module, "SCRAPER_TIMEOUT_SHORT", 45), patch.object(
            self.app_module, "SCRAPER_TIMEOUT_LONG", 720
        ), patch("app.subprocess.run", return_value=completed) as mock_run:
            self.app_module._execute_scrapy_subprocess(
                "https://www.flipkart.com/phone/p/itm123", page="1"
            )
            self.assertEqual(mock_run.call_args.kwargs["timeout"], 45)

            self.app_module._execute_scrapy_subprocess(
                "https://www.flipkart.com/phone/p/itm123", page="all"
            )
            self.assertEqual(mock_run.call_args.kwargs["timeout"], 720)

        with patch.dict(os.environ, {"SCRAPER_TIMEOUT_LONG": "900"}):
            cmd = run_module.build_gunicorn_command("127.0.0.1", 5050)
            self.assertIn("--timeout", cmd)
            idx = cmd.index("--timeout")
            self.assertEqual(cmd[idx + 1], "930")
            self.assertIn("127.0.0.1:5050", cmd)

        repo_root = Path(self.app_module.__file__).resolve().parent
        dockerfile_txt = (repo_root / "Dockerfile").read_text(encoding="utf-8")
        procfile_txt = (repo_root / "Procfile").read_text(encoding="utf-8")
        self.assertIn("T=930", dockerfile_txt)
        self.assertIn("SCRAPER_TIMEOUT_LONG + 30", dockerfile_txt)
        self.assertIn("exec gunicorn", dockerfile_txt)
        self.assertIn("--timeout 930", procfile_txt)

    # Fix 4: Global BoundedSemaphore returns 429 + Retry-After, and force_refresh shares per-key lock
    def test_fix04_semaphore_returns_429_with_retry_after_and_refresh_uses_lock(self):
        import threading
        from unittest.mock import MagicMock, patch

        exhausted_sem = threading.BoundedSemaphore(1)
        exhausted_sem.acquire()  # pre-exhaust semaphore

        with patch.object(self.app_module, "_SCRAPE_SEMAPHORE", exhausted_sem), patch.object(
            self.app_module, "_SEMAPHORE_ACQUIRE_TIMEOUT", 0.05
        ), patch("app.subprocess.run") as mock_run:
            resp = self.client.get(
                "/v1.0/reviews?url=https://www.flipkart.com/phone/p/itm123?pid=P1"
            )
            self.assertEqual(resp.status_code, 429)
            self.assertIn("Retry-After", resp.headers)
            mock_run.assert_not_called()

        # Verify force_refresh uses the same per-key lock as normal requests
        url = "https://www.flipkart.com/phone/p/itm123?pid=LOCKTEST"
        key = self.app_module._normalize_cache_key(url, "1", None, True, False)
        observed_locks = []

        def fake_exec(*args, **kwargs):
            with self.app_module._SCRAPE_LOCK:
                observed_locks.append(self.app_module._IN_PROGRESS_LOCKS.get(key))
            return [{"review_score": "5", "review_content": "Great"}], None, None

        with patch.object(self.app_module, "_execute_scrapy_subprocess", side_effect=fake_exec):
            self.app_module._run_scraper(url, page="1", force_refresh=False)
            self.app_module._run_scraper(url, page="1", force_refresh=True)

        self.assertEqual(len(observed_locks), 2)
        self.assertIsNotNone(observed_locks[0])
        self.assertIsNotNone(observed_locks[1])
        self.assertEqual(len(self.app_module._IN_PROGRESS_LOCKS), 0)

    # Fix 5: Cache eviction of expired entries, max size cap, and _IN_PROGRESS_LOCKS cleanup
    def test_fix05_cache_eviction_size_cap_and_lock_cleanup(self):
        import time
        from unittest.mock import patch

        now = time.time()
        with self.app_module._SCRAPE_LOCK:
            # Insert an expired entry
            self.app_module._SCRAPE_CACHE[("expired",)] = (
                now - self.app_module._CACHE_TTL - 10,
                [{"review_score": "1"}],
            )
            # Fill beyond cap with valid entries
            for i in range(self.app_module._CACHE_MAX_SIZE + 5):
                self.app_module._SCRAPE_CACHE[(f"k{i}",)] = (
                    now - 500 + i,
                    [{"review_score": "5"}],
                )
            self.app_module._cache_put_locked(("newest",), [{"review_score": "4"}], now=now)

            self.assertNotIn(("expired",), self.app_module._SCRAPE_CACHE)
            self.assertEqual(len(self.app_module._SCRAPE_CACHE), self.app_module._CACHE_MAX_SIZE)
            # Oldest valid entries k0..k5 should have been evicted to fit 'newest'
            self.assertNotIn(("k0",), self.app_module._SCRAPE_CACHE)
            self.assertIn(("newest",), self.app_module._SCRAPE_CACHE)

        with patch.object(
            self.app_module,
            "_execute_scrapy_subprocess",
            return_value=([{"review_score": "5", "review_content": "Nice"}], None, None),
        ):
            self.app_module._run_scraper("https://www.flipkart.com/phone/p/itm999?pid=P9")
        self.assertEqual(len(self.app_module._IN_PROGRESS_LOCKS), 0)

    # Fix 6: Cache key differentiates lid and sortOrder
    def test_fix06_cache_key_includes_lid_and_sort_order(self):
        fn = self.app_module._normalize_cache_key
        k_base = fn(
            "https://www.flipkart.com/phone/product-reviews/itm1?pid=PID1&lid=LID_A&sortOrder=MOST_HELPFUL",
            "1",
            None,
            True,
            False,
        )
        k_diff_lid = fn(
            "https://www.flipkart.com/phone/product-reviews/itm1?pid=PID1&lid=LID_B&sortOrder=MOST_HELPFUL",
            "1",
            None,
            True,
            False,
        )
        k_diff_sort = fn(
            "https://www.flipkart.com/phone/product-reviews/itm1?pid=PID1&lid=LID_A&sortOrder=MOST_RECENT",
            "1",
            None,
            True,
            False,
        )
        self.assertNotEqual(k_base, k_diff_lid)
        self.assertNotEqual(k_base, k_diff_sort)

    # Fix 7: URL validation rejects empty or "/" path
    def test_fix07_empty_or_root_path_urls_return_422(self):
        for bad_url in ("https://www.flipkart.com", "https://www.flipkart.com/", "https://flipkart.com/"):
            resp = self.client.get(f"/v1.0/reviews?url={bad_url}")
            self.assertEqual(resp.status_code, 422, msg=f"Expected 422 for {bad_url}")

    # Fix 8: 502 response body does not leak subprocess stderr and includes logged request_id
    def test_fix08_502_error_redacts_stderr_and_logs_request_id(self):
        from unittest.mock import MagicMock, patch

        secret_stderr = "Traceback (most recent call last): File '/srv/secret_dir/spider.py' E_INTERNAL_TOKEN"
        failed_proc = MagicMock(returncode=1, stdout="", stderr=secret_stderr)

        with patch("app.subprocess.run", return_value=failed_proc), self.assertLogs(
            self.app_module.logger, level="ERROR"
        ) as cm:
            resp = self.client.get(
                "/v1.0/reviews?url=https://www.flipkart.com/phone/p/itm123?pid=ERR502"
            )

        self.assertEqual(resp.status_code, 502)
        raw_text = resp.get_data(as_text=True)
        self.assertNotIn("secret_dir", raw_text)
        self.assertNotIn("Traceback", raw_text)
        self.assertNotIn("E_INTERNAL_TOKEN", raw_text)
        payload = resp.get_json()
        self.assertNotIn("details", payload)
        self.assertIn("request_id", payload)
        req_id = payload["request_id"]
        self.assertTrue(len(req_id) >= 6)
        logged_output = "\n".join(cm.output)
        self.assertIn(req_id, logged_output)
        self.assertIn("secret_dir", logged_output)

    # Fix 9 & Fix 10: CSV and Excel formula injection neutralised; numeric fields untouched; empty CSV has header
    def test_fix09_and_fix10_csv_excel_formula_sanitisation_and_empty_header(self):
        import csv
        from io import BytesIO, StringIO
        from unittest.mock import patch
        import openpyxl
        from analytics.export import STANDARD_REVIEW_FIELDS, reviews_to_csv

        # Empty CSV export via API has standard header row
        with patch.object(self.app_module, "_run_scraper", return_value=([], None, None)):
            empty_csv_resp = self.client.get(
                "/v1.0/export/csv?url=https://www.flipkart.com/phone/p/itm123"
            )
            self.assertEqual(empty_csv_resp.status_code, 200)
            header_line = empty_csv_resp.get_data(as_text=True).strip()
            self.assertEqual(header_line, ",".join(STANDARD_REVIEW_FIELDS))

        malicious_reviews = [
            {
                "review_id": "r1",
                "review_score": 5,
                "review_title": "=CMD|' /C calc'!A0",
                "review_content": "+SUM(1,2)",
                "reviewer_name": "-1+1",
                "reviewer_location": "@SUM(A1:A2)",
                "reviewer_date": "\t2026-01-01",
                "permalink": "\r/reviews/1",
                "certified_buyer": True,
                "upvote": 12,
                "downvote": 0,
                "sentiment_score": -0.65,
            }
        ]

        csv_text = reviews_to_csv(malicious_reviews)
        rows = list(csv.DictReader(StringIO(csv_text)))
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["review_title"], "'=CMD|' /C calc'!A0")
        self.assertEqual(row["review_content"], "'+SUM(1,2)")
        self.assertEqual(row["reviewer_name"], "'-1+1")
        self.assertEqual(row["reviewer_location"], "'@SUM(A1:A2)")
        self.assertTrue(row["reviewer_date"].startswith("'\t"))
        self.assertTrue(row["permalink"].startswith("'\r"))
        # Numeric fields (-0.65, 5, 12) must not be prefixed with a single quote
        self.assertEqual(row["sentiment_score"], "-0.65")
        self.assertEqual(row["review_score"], "5")

        # Excel export via API
        with patch.object(
            self.app_module, "_run_scraper", return_value=(malicious_reviews, None, None)
        ):
            xlsx_resp = self.client.get(
                "/v1.0/export/excel?url=https://www.flipkart.com/phone/p/itm123"
            )
            self.assertEqual(xlsx_resp.status_code, 200)
            wb = openpyxl.load_workbook(BytesIO(xlsx_resp.data))
            ws = wb.active
            headers = [cell.value for cell in ws[1]]
            values = dict(zip(headers, [cell.value for cell in ws[2]]))
            self.assertEqual(values["review_title"], "'=CMD|' /C calc'!A0")
            self.assertEqual(values["review_content"], "'+SUM(1,2)")
            self.assertEqual(values["reviewer_name"], "'-1+1")
            self.assertEqual(values["reviewer_location"], "'@SUM(A1:A2)")
            # Numeric values remain actual numbers in Excel
            self.assertEqual(values["review_score"], 5)
            self.assertAlmostEqual(values["sentiment_score"], -0.65)

    # Fix 11 & Fix 12: Config defaults and shared query-parameter parser
    def test_fix11_and_fix12_config_and_shared_query_param_helper(self):
        self.assertFalse(self.app_module.app.config["TEMPLATES_AUTO_RELOAD"])
        self.assertFalse(self.app_module.app.jinja_env.auto_reload)

        with self.app_module.app.test_request_context(
            "/v1.0/reviews?url=https://www.flipkart.com/phone/p/itm1&verified=false&all_sorts=true&refresh=1"
        ):
            params, err = self.app_module._parse_scrape_params(default_page="")
            self.assertIsNone(err)
            self.assertEqual(params["page"], "1")
            self.assertFalse(params["verified"])
            self.assertTrue(params["all_sorts"])
            self.assertTrue(params["refresh"])

        for endpoint in (
            "/v1.0/reviews",
            "/v1.0/analytics/sentiment",
            "/v1.0/analytics/summary",
            "/v1.0/analytics/topics",
            "/v1.0/analytics/report",
            "/v1.0/export/csv",
            "/v1.0/export/json",
            "/v1.0/export/excel",
        ):
            r_missing = self.client.get(endpoint)
            self.assertEqual(r_missing.status_code, 400, msg=endpoint)
            r_empty_path = self.client.get(f"{endpoint}?url=https://www.flipkart.com/")
            self.assertEqual(r_empty_path.status_code, 422, msg=endpoint)

    # Fix 13: Pagination cap warning and X-Pagination-Capped header when max_pages > 10
    def test_fix13_pagination_capped_header_and_warning(self):
        from unittest.mock import patch

        with patch.object(
            self.app_module, "_run_scraper", return_value=([{"review_score": "5"}], None, None)
        ):
            with self.assertLogs(self.app_module.logger, level="WARNING") as cm:
                capped_resp = self.client.get(
                    "/v1.0/reviews?url=https://www.flipkart.com/phone/p/itm123&max_pages=15"
                )
            self.assertEqual(capped_resp.status_code, 200)
            self.assertEqual(capped_resp.headers.get("X-Pagination-Capped"), "true")
            self.assertTrue(any("max_pages=15" in m for m in cm.output))

            uncapped_resp = self.client.get(
                "/v1.0/reviews?url=https://www.flipkart.com/phone/p/itm123&max_pages=5"
            )
            self.assertEqual(uncapped_resp.status_code, 200)
            self.assertIsNone(uncapped_resp.headers.get("X-Pagination-Capped"))

    # Fix 14: Hygiene (.gitignore, .dockerignore, non-root Dockerfile, VADER fallback, deleted unused files)
    def test_fix14_repo_and_docker_hygiene(self):
        from pathlib import Path
        from unittest.mock import MagicMock, patch
        import analytics.sentiment as sent_mod

        repo_root = Path(self.app_module.__file__).resolve().parent
        gitignore = (repo_root / ".gitignore").read_text(encoding="utf-8")
        dockerignore = (repo_root / ".dockerignore").read_text(encoding="utf-8")
        dockerfile = (repo_root / "Dockerfile").read_text(encoding="utf-8")

        for entry in (".venv", "__pycache__", ".env", "*.py[cod]"):
            self.assertIn(entry, gitignore)
        self.assertNotIn("reviews.json", gitignore)
        self.assertNotIn("reviews.json", dockerignore)
        self.assertIn("USER appuser", dockerfile)
        self.assertIn("vader_lexicon", dockerfile)

        self.assertFalse((repo_root / "reviewapi" / "middlewares.py").exists())
        self.assertFalse((repo_root / "reviewapi" / "pipelines.py").exists())
        self.assertFalse((repo_root / "reviewapi" / "items.py").exists())

        # Verify lazy VADER download fallback in analytics/sentiment.py
        fake_sia = MagicMock()
        fake_sia.lexicon = {}
        with patch.object(sent_mod, "_analyzer", None), patch.object(
            sent_mod,
            "SentimentIntensityAnalyzer",
            side_effect=[LookupError("missing"), fake_sia],
        ), patch("nltk.download") as mock_dl:
            analyzer = sent_mod._get_analyzer()
            mock_dl.assert_called_once_with("vader_lexicon", quiet=True)
            self.assertIs(analyzer, fake_sia)

    # Fix 15: SSRF hardening against userinfo, non-443/malformed ports, backslashes, expanded IPs, and dot paths
    def test_fix15_ssrf_userinfo_ports_backslashes_ips_and_dot_paths(self):
        rejected_urls = [
            "https://user:pass@www.flipkart.com/phone/p/itm123",
            "https://127.0.0.1@www.flipkart.com/phone/p/itm123",
            "https://@www.flipkart.com/phone/p/itm123",
            "https://www.flipkart.com:8080/phone/p/itm123",
            "https://www.flipkart.com:80/phone/p/itm123",
            "https://www.flipkart.com:99999/phone/p/itm123",
            "https://www.flipkart.com:abc/phone/p/itm123",
            "https://www.flipkart.com:/phone/p/itm123",
            "https://evil.com\\@www.flipkart.com/phone/p/itm123",
            "https://www.flipkart.com/phone/p/itm123\r\nX-Test:1",
            "https://www.flipkart.com/phone/p/itm 123",
            "https://www.flipkart.com/..",
            "https://www.flipkart.com/./..",
            "https://0.0.0.0/p/itm123",
            "https://[::1]/p/itm123",
            "https://[::ffff:127.0.0.1]/p/itm123",
            "https://[fe80::1]/p/itm123",
            "https://www.flipkart.com/p/" + ("a" * 4100),
        ]
        for bad in rejected_urls:
            err = self.app_module._validate_flipkart_url(bad)
            self.assertIsNotNone(err, msg=f"Expected rejection for {bad!r}")

        # Explicit port 443 on valid Flipkart URL is accepted
        self.assertIsNone(
            self.app_module._validate_flipkart_url(
                "https://www.flipkart.com:443/phone/p/itm123?pid=P1"
            )
        )
        # HTTP test via endpoint for userinfo and bad port
        r_userinfo = self.client.get(
            "/v1.0/reviews?url=https://evil@www.flipkart.com/phone/p/itm123"
        )
        self.assertEqual(r_userinfo.status_code, 422)
        r_bad_port = self.client.get(
            "/v1.0/reviews?url=https://www.flipkart.com:8443/phone/p/itm123"
        )
        self.assertEqual(r_bad_port.status_code, 422)

    # Fix 16: Cache key normalization avoids filter collisions and unifies equivalent crawl params
    def test_fix16_cache_key_query_filters_and_param_normalization(self):
        fn = self.app_module._normalize_cache_key

        # Aspect filter query params (aid) must not collide
        k_cam = fn(
            "https://www.flipkart.com/phone/product-reviews/itm1?pid=P1&aid=camera",
            "1",
            None,
            True,
            False,
        )
        k_bat = fn(
            "https://www.flipkart.com/phone/product-reviews/itm1?pid=P1&aid=battery",
            "1",
            None,
            True,
            False,
        )
        self.assertNotEqual(k_cam, k_bat)

        # Reordered query params, trailing slash, and embedded ?page= share the same key
        k_order_a = fn(
            "https://www.flipkart.com/phone/p/itm1/?pid=P1&lid=L1&page=4",
            "01",
            None,
            "true",
            "false",
        )
        k_order_b = fn(
            "https://www.flipkart.com/phone/p/itm1?lid=L1&pid=P1",
            1,
            None,
            True,
            False,
        )
        self.assertEqual(k_order_a, k_order_b)

        # String "false" vs True for verified_only must not collide
        k_unverified = fn(
            "https://www.flipkart.com/phone/p/itm1?pid=P1",
            "1",
            None,
            "false",
            False,
        )
        k_verified = fn(
            "https://www.flipkart.com/phone/p/itm1?pid=P1",
            "1",
            None,
            "true",
            False,
        )
        self.assertNotEqual(k_unverified, k_verified)

        # page="all", "0", "*" normalize to the same key
        k_all = fn("https://www.flipkart.com/phone/p/itm1?pid=P1", "all", None, True, True)
        k_zero = fn("https://www.flipkart.com/phone/p/itm1?pid=P1", "0", None, True, True)
        k_star = fn("https://www.flipkart.com/phone/p/itm1?pid=P1", "*", None, True, True)
        self.assertEqual(k_all, k_zero)
        self.assertEqual(k_all, k_star)

    # Fix 17: max_pages without explicit page avoids 4x all_sorts crawl and shares cache across dashboards
    def test_fix17_cross_dashboard_max_pages_cache_sharing(self):
        from unittest.mock import patch

        sample_items = [
            {"product_price": "₹19,999"},
            {
                "review_id": "r1",
                "review_score": "5",
                "review_title": "Great",
                "review_content": "Battery life and display are awesome.",
                "certified_buyer": True,
                "upvote": "4",
                "downvote": "0",
            },
            {
                "review_id": "r2",
                "review_score": "4",
                "review_title": "Good",
                "review_content": "Battery life is solid and smooth.",
                "certified_buyer": True,
                "upvote": "2",
                "downvote": "0",
            },
        ]
        url = "https://www.flipkart.com/phone/p/itm777?pid=SHARED1"

        with patch.object(
            self.app_module, "_execute_scrapy_subprocess", return_value=(sample_items, None, None)
        ) as mock_exec:
            r_report = self.client.get(f"/v1.0/analytics/report?url={url}&max_pages=3")
            r_reviews = self.client.get(f"/v1.0/reviews?url={url}&max_pages=3")

            self.assertEqual(r_report.status_code, 200)
            self.assertEqual(r_reviews.status_code, 200)
            # Second request served from cache; all_sorts remained False (not 4x crawl)
            self.assertEqual(mock_exec.call_count, 1)
            self.assertFalse(mock_exec.call_args.kwargs["all_sorts"])

        # Blank all_sorts= query arg is treated as None (omitted), not False
        with self.app_module.app.test_request_context(
            f"/v1.0/reviews?url={url}&page=all&all_sorts="
        ):
            params, err = self.app_module._parse_scrape_params(default_page="")
            self.assertIsNone(err)
            self.assertIsNone(params["all_sorts"])

    # Fix 18: Metadata-only (0-review) scrape does not poison cache & concurrent requests deduplicate cleanly
    def test_fix18_metadata_only_not_cached_and_concurrent_dedup(self):
        import threading
        from unittest.mock import patch

        url = "https://www.flipkart.com/phone/p/itm888?pid=NOCACHE0"
        metadata_only = [{"product_price": "₹15,000", "requested_url": url}]
        with_review = [
            {"product_price": "₹15,000", "requested_url": url},
            {"review_id": "r1", "review_score": "5", "review_content": "Superb phone"},
        ]

        with patch.object(
            self.app_module,
            "_execute_scrapy_subprocess",
            side_effect=[(metadata_only, None, None), (with_review, None, None)],
        ) as mock_exec:
            d1, e1, _ = self.app_module._run_scraper(url, page="1")
            self.assertIsNone(e1)
            self.assertEqual(len(d1), 1)
            self.assertEqual(len(self.app_module._SCRAPE_CACHE), 0)

            d2, e2, _ = self.app_module._run_scraper(url, page="1")
            self.assertIsNone(e2)
            self.assertEqual(len(d2), 2)
            self.assertEqual(mock_exec.call_count, 2)
            self.assertEqual(len(self.app_module._SCRAPE_CACHE), 1)

        # Concurrent threads on a new URL run subprocess once and leave zero leaked locks
        concurrent_url = "https://www.flipkart.com/phone/p/itm889?pid=CONC1"
        barrier = threading.Event()
        results = []

        def slow_scrape(*args, **kwargs):
            barrier.wait(timeout=1.0)
            return [{"review_score": "5", "review_content": "Fast"}], None, None

        with patch.object(self.app_module, "_execute_scrapy_subprocess", side_effect=slow_scrape) as mock_conc:
            threads = [
                threading.Thread(
                    target=lambda: results.append(self.app_module._run_scraper(concurrent_url, page="1"))
                )
                for _ in range(4)
            ]
            for t in threads:
                t.start()
            barrier.set()
            for t in threads:
                t.join(timeout=3.0)

            self.assertEqual(len(results), 4)
            self.assertEqual(mock_conc.call_count, 1)
            self.assertEqual(len(self.app_module._IN_PROGRESS_LOCKS), 0)
            self.assertEqual(len(self.app_module._IN_PROGRESS_COUNTS), 0)

    # Fix 19: Subprocess UTF-8 encoding, whitespace output handling, and 502 on malformed JSON
    def test_fix19_subprocess_utf8_and_malformed_output_handling(self):
        from unittest.mock import patch

        url = "https://www.flipkart.com/phone/p/itm555?pid=UTF8"

        def write_whitespace(cmd, **kwargs):
            self.assertEqual(kwargs.get("encoding"), "utf-8")
            self.assertEqual(kwargs.get("errors"), "replace")
            out_idx = cmd.index("-O") + 1
            with open(cmd[out_idx], "w", encoding="utf-8") as f:
                f.write("   \n\t  ")
            m = unittest.mock.MagicMock(returncode=0, stdout="", stderr="")
            return m

        with patch("app.subprocess.run", side_effect=write_whitespace):
            data, err, status = self.app_module._execute_scrapy_subprocess(url)
            self.assertEqual(data, [])
            self.assertIsNone(err)
            self.assertIsNone(status)

        def write_truncated_json(cmd, **kwargs):
            out_idx = cmd.index("-O") + 1
            with open(cmd[out_idx], "w", encoding="utf-8") as f:
                f.write('[{"review_score": "5"')
            return unittest.mock.MagicMock(returncode=0, stdout="", stderr="")

        with patch("app.subprocess.run", side_effect=write_truncated_json):
            data, err, status = self.app_module._execute_scrapy_subprocess(url)
            self.assertIsNone(data)
            self.assertEqual(status, 502)
            self.assertEqual(err["error"], "Failed to parse scraper output")

    # Fix 20: /sample-data preserves per-review VADER sentiment annotations & mismatch flags
    def test_fix20_sample_data_preserves_review_sentiment_and_mismatch_flags(self):
        resp = self.client.get("/sample-data")
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        reviews = body.get("reviews", [])
        self.assertGreater(len(reviews), 0)
        for review in reviews:
            self.assertIn("sentiment_label", review)
            self.assertIn("sentiment_score", review)
            self.assertIn("score_text_mismatch", review)
        self.assertTrue(any(r.get("score_text_mismatch") is True for r in reviews))

    # Fix 21: Root Accept quality negotiation, Excel illegal XML char stripping, and export sentiment support
    def test_fix21_accept_negotiation_and_export_hardening(self):
        from io import BytesIO
        from unittest.mock import patch
        import openpyxl

        # API client preferring JSON over HTML gets JSON
        r_json_pref = self.client.get(
            "/", headers={"Accept": "application/json, text/html;q=0.2"}
        )
        self.assertEqual(r_json_pref.status_code, 200)
        self.assertEqual(r_json_pref.get_json().get("name"), "Flipkart Review API")

        # Browser Accept header gets HTML
        r_browser = self.client.get(
            "/",
            headers={"Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"},
        )
        self.assertEqual(r_browser.status_code, 200)
        self.assertIn("Understand Every Review.", r_browser.get_data(as_text=True))

        # Case-insensitive ?format=JSON overrides HTML Accept header
        r_fmt = self.client.get("/?format=JSON", headers={"Accept": "text/html"})
        self.assertEqual(r_fmt.status_code, 200)
        self.assertEqual(r_fmt.get_json().get("name"), "Flipkart Review API")

        # Excel export strips openpyxl-illegal control chars BEFORE formula sanitisation on both cells and headers
        dirty_reviews = [
            {
                "review_id": "rx1",
                "review_score": "5",
                "review_title": "Clean\x0cTitle",
                "review_content": "Awesome phone\x00\x0b\x1f works great!",
                "reviewer_name": "\x01=CMD()",
                "\x0c=EVIL_HEADER()": "\x02+SUM(1,2)",
                "col\x0c_clean": "ok",
                "certified_buyer": True,
            }
        ]
        with patch.object(
            self.app_module, "_run_scraper", return_value=(dirty_reviews, None, None)
        ):
            xlsx_resp = self.client.get(
                "/v1.0/export/excel?url=https://www.flipkart.com/phone/p/itm123&sentiment=true&max_pages=12"
            )
            self.assertEqual(xlsx_resp.status_code, 200)
            self.assertEqual(xlsx_resp.headers.get("X-Pagination-Capped"), "true")
            wb = openpyxl.load_workbook(BytesIO(xlsx_resp.data))
            ws = wb.active
            headers = [cell.value for cell in ws[1]]
            self.assertIn("'=EVIL_HEADER()", headers)
            self.assertIn("col_clean", headers)
            values = dict(zip(headers, [cell.value for cell in ws[2]]))
            self.assertEqual(values["review_title"], "CleanTitle")
            self.assertEqual(values["review_content"], "Awesome phone works great!")
            self.assertEqual(values["reviewer_name"], "'=CMD()")
            self.assertEqual(values["'=EVIL_HEADER()"], "'+SUM(1,2)")
            self.assertEqual(values["col_clean"], "ok")
            self.assertIn("sentiment_label", values)

            json_resp = self.client.get(
                "/v1.0/export/json?url=https://www.flipkart.com/phone/p/itm123&sentiment=true"
            )
            self.assertEqual(json_resp.status_code, 200)
            exported_json = json_resp.get_json()
            self.assertEqual(len(exported_json), 1)
            self.assertIn("sentiment_label", exported_json[0])

    # Fix 22: Runner, launchers (paths with spaces), and container PORT/permissions consistency
    def test_fix22_runner_launchers_and_container_port_consistency(self):
        import os
        import subprocess
        import sys
        from pathlib import Path
        from unittest.mock import patch
        import run as run_module

        # Safe PORT parsing in app.py and run.py
        for bad_port in ("", "   ", "abc", "0", "-5", "70000"):
            with patch.dict(os.environ, {"PORT": bad_port}):
                self.assertEqual(self.app_module._parse_port_env("PORT", 5000), 5000)
                self.assertEqual(run_module._parse_port_env(5000), 5000)
        with patch.dict(os.environ, {"PORT": "8088"}):
            self.assertEqual(self.app_module._parse_port_env("PORT", 5000), 8088)
            self.assertEqual(run_module._parse_port_env(5000), 8088)

        # build_gunicorn_command uses sys.executable -m gunicorn (safe for directories with spaces)
        g_cmd = run_module.build_gunicorn_command("0.0.0.0", 8080)
        self.assertEqual(g_cmd[:3], [sys.executable, "-m", "gunicorn"])
        self.assertIn("0.0.0.0:8080", g_cmd)

        repo_root = Path(self.app_module.__file__).resolve().parent

        # run.sh uses LF line endings (no CRLF) and exec
        run_sh_bytes = (repo_root / "run.sh").read_bytes()
        self.assertNotIn(b"\r\n", run_sh_bytes)
        self.assertIn(b'exec "$PYTHON_CMD"', run_sh_bytes)

        # Dockerfile, docker-compose.yml, and Procfile honour dynamic PORT and non-root /app ownership
        dockerfile = (repo_root / "Dockerfile").read_text(encoding="utf-8")
        compose = (repo_root / "docker-compose.yml").read_text(encoding="utf-8")
        procfile = (repo_root / "Procfile").read_text(encoding="utf-8")

        self.assertIn("${PORT:-5000}", dockerfile)
        self.assertIn("chown -R appuser:appuser /app", dockerfile)
        self.assertIn("${PORT:-5000}:${PORT:-5000}", compose)
        self.assertIn("0.0.0.0:${PORT:-5000}", procfile)

        # Title-only summary emitted by DOM fallback / no-RATING widget is preserved as summary (not dropped or cached as review)
        reviews_out, sum_out, price_out = self.app_module._separate_reviews_and_metadata(
            [
                {"product_price": "₹9,999"},
                {"review_title": "Test Phone Reviews"},
                {"review_id": "r1", "review_score": "5", "review_content": "Great"},
            ]
        )
        self.assertEqual(price_out, {"product_price": "₹9,999"})
        self.assertEqual(sum_out, {"review_title": "Test Phone Reviews"})
        self.assertEqual(len(reviews_out), 1)

        # On Windows, verify run.bat and run.ps1 work with spaces in path and propagate exit codes
        if os.name == "nt":
            bat_path = str(repo_root / "run.bat")
            bat_res = subprocess.run(
                [bat_path, "--help"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(bat_res.returncode, 0, msg=bat_res.stderr)
            self.assertIn("Usage:", bat_res.stdout)

            bat_fail = subprocess.run(
                [bat_path, "-c", "import sys; sys.exit(7)"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(bat_fail.returncode, 7, msg=bat_fail.stderr)

            ps_fail = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(repo_root / "run.ps1"),
                    "-c",
                    "import sys; sys.exit(7)",
                ],
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(ps_fail.returncode, 7)


if __name__ == "__main__":
    unittest.main()
