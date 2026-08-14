"""One-time pull of daily prices (Yahoo Finance) for the corpus tickers + benchmarks.

Run once (like ingestion): `python manage.py pull_prices`. Idempotent — re-runs upsert on
`(ticker, date)`, so it is safe to re-run to extend the window. The read path reads only from the
`Price` table; it never calls Yahoo at query time.
"""
from __future__ import annotations

from decimal import Decimal

from django.core.management.base import BaseCommand

from apps.ingestion.models import Security
from apps.marketdata.models import BENCHMARKS, Price


def _dec(value) -> Decimal | None:
    # value != value is True only for NaN — the compact way to drop missing bars without pandas.
    if value is None or value != value:
        return None
    return Decimal(str(round(float(value), 4)))


class Command(BaseCommand):
    help = "Pull daily OHLCV from Yahoo for the Security universe + benchmarks."

    def add_arguments(self, parser) -> None:
        parser.add_argument("--start", default="2024-01-01", help="First date (YYYY-MM-DD).")
        parser.add_argument("--end", default=None, help="Last date (YYYY-MM-DD); default = today.")
        parser.add_argument(
            "--tickers", nargs="*", default=None,
            help="Override the universe (default = Security registry + benchmarks).",
        )

    def handle(self, *args, **opts) -> None:
        import yfinance as yf  # imported lazily so the app loads without the network dep present

        universe = opts["tickers"] or (
            list(Security.objects.values_list("symbol", flat=True)) + list(BENCHMARKS)
        )
        start, end = opts["start"], opts["end"]
        total = 0

        for ticker in universe:
            df = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=False)
            if df.empty:
                self.stderr.write(f"  {ticker:8} no data (delisted? bad symbol?)")
                continue
            has_adj = "Adj Close" in df.columns
            rows = []
            for idx, r in df.iterrows():
                close = _dec(r["Close"])
                if close is None:
                    continue  # a bar with no close is unusable
                vol = r.get("Volume")
                rows.append(Price(
                    ticker=ticker, date=idx.date(),
                    open=_dec(r["Open"]), high=_dec(r["High"]), low=_dec(r["Low"]),
                    close=close, adj_close=_dec(r["Adj Close"]) if has_adj else close,
                    volume=0 if (vol is None or vol != vol) else int(vol),
                ))
            Price.objects.bulk_create(
                rows, update_conflicts=True, unique_fields=["ticker", "date"],
                update_fields=["open", "high", "low", "close", "adj_close", "volume"],
            )
            total += len(rows)
            span = f"{df.index.min().date()}..{df.index.max().date()}"
            self.stdout.write(f"  {ticker:8} {len(rows):>4} bars  {span}")

        self.stdout.write(self.style.SUCCESS(
            f"pull_prices done: {total} bars across {len(universe)} tickers."
        ))
