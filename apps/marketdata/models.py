"""Market-data models — daily prices, cached in Postgres.

This is an EXTERNAL source (Yahoo Finance via `yfinance`), deliberately kept separate from the
research corpus (apps.ingestion). It is pulled once by `manage.py pull_prices` and read offline from
here — the query path never touches the network. Prices exist to *contextualize* research (chart a
name against when its notes dropped, measure post-report drift), never to be cited as research.
"""
from __future__ import annotations

from django.db import models

# Benchmarks pulled alongside the corpus tickers — used to market-adjust event studies (abnormal
# return = stock return − benchmark return) and to overlay relative performance.
BENCHMARKS = {
    "^GSPC": "S&P 500",
    "^IXIC": "Nasdaq Composite",
}

# The corpus is NVDA-centric (every doc's subject is NVIDIA), so "reports about a ticker" maps
# trivially to NVDA. A general document→ticker map is future work (doc/mvp.md §9 risks).
PRIMARY_TICKER = "NVDA"
DEFAULT_BENCHMARK = "^IXIC"  # Nasdaq — the natural benchmark for a mega-cap semi


class Price(models.Model):
    """One daily OHLCV bar for one ticker. `(ticker, date)` is unique — re-pulls upsert."""

    ticker = models.CharField(max_length=16, db_index=True)  # e.g. "NVDA", "^GSPC"
    date = models.DateField()
    open = models.DecimalField(max_digits=14, decimal_places=4, null=True, blank=True)
    high = models.DecimalField(max_digits=14, decimal_places=4, null=True, blank=True)
    low = models.DecimalField(max_digits=14, decimal_places=4, null=True, blank=True)
    close = models.DecimalField(max_digits=14, decimal_places=4)
    adj_close = models.DecimalField(max_digits=14, decimal_places=4, null=True, blank=True)
    volume = models.BigIntegerField(default=0)

    class Meta:
        constraints = [
            models.UniqueConstraint(fields=["ticker", "date"], name="uniq_price_ticker_date"),
        ]
        indexes = [models.Index(fields=["ticker", "date"])]
        ordering = ["ticker", "date"]

    def __str__(self) -> str:
        return f"{self.ticker} {self.date} {self.close}"
