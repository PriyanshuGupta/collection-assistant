"""
conftest.py — pytest loads this before collecting any test module, which is the
only safe moment to pin the reference date.

The app now defaults "today" to the real current date (schema._resolve_today),
so the assistant reasons as of now. The eval suite's golden answers, however,
were written against the dataset's 2026-07-01 snapshot. We pin COLLECTIONS_TODAY
here — BEFORE any `app.*` import resolves schema.TODAY — so the goldens stay
reproducible regardless of the wall-clock date the suite runs on.
"""

import os

os.environ.setdefault("COLLECTIONS_TODAY", "2026-07-01")
