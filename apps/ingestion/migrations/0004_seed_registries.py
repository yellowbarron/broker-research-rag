"""Seed the Metric registry and the Security (ticker) universe.

Reproducible on `migrate`. Extend SECURITIES as new names appear in the corpus.
"""
from django.db import migrations

METRICS = [
    # key, label, value_type, unit, applies_to, description
    ("price_target", "Price Target", "numeric", "USD", "sellside", "12-month analyst price target"),
    ("prior_price_target", "Prior Price Target", "numeric", "USD", "sellside",
     "Previous price target (doc-stated prior, e.g. 'from $170')"),
    ("rating", "Rating", "categorical", "", "sellside", "Analyst rating (Buy/Hold/Sell/Outperform/...)"),
    ("current_price", "Current Price", "numeric", "USD", "any", "Spot/last price stated in the document"),
    ("eps_est", "EPS Estimate", "numeric", "USD/sh", "sellside", "Earnings-per-share estimate for a period"),
]

SECURITIES = [
    # symbol, name, aliases (RIC / Bloomberg / legacy)
    ("NVDA", "NVIDIA Corporation", ["NVDA.O", "NVDA.OQ", "NVDA US", "NVDA UN", "NVDA UW"]),
    ("GOOGL", "Alphabet Inc Class A", ["GOOGL.O", "GOOGL US", "GOOGL UW"]),
    ("GOOG", "Alphabet Inc Class C", ["GOOG.O", "GOOG US", "GOOG UW"]),
    ("MSFT", "Microsoft Corporation", ["MSFT.O", "MSFT US", "MSFT UW"]),
    ("AMD", "Advanced Micro Devices Inc", ["AMD.O", "AMD US", "AMD UW"]),
    ("AVGO", "Broadcom Inc", ["AVGO.O", "AVGO US", "AVGO UW"]),
    ("META", "Meta Platforms Inc", ["META.O", "META US", "META UW", "FB"]),
    ("AAPL", "Apple Inc", ["AAPL.O", "AAPL US", "AAPL UW"]),
    ("AMZN", "Amazon.com Inc", ["AMZN.O", "AMZN US", "AMZN UW"]),
    ("TSM", "Taiwan Semiconductor Manufacturing Company", ["TSM US", "2330.TW", "2330 TT"]),
    ("INTC", "Intel Corporation", ["INTC.O", "INTC US", "INTC UW"]),
    ("MU", "Micron Technology Inc", ["MU.O", "MU US", "MU UW"]),
]


def seed(apps, schema_editor):
    Metric = apps.get_model("ingestion", "Metric")
    Security = apps.get_model("ingestion", "Security")
    for key, label, vtype, unit, applies, desc in METRICS:
        Metric.objects.update_or_create(
            key=key,
            defaults={"label": label, "value_type": vtype, "unit": unit,
                      "applies_to": applies, "description": desc},
        )
    for symbol, name, aliases in SECURITIES:
        Security.objects.update_or_create(
            symbol=symbol, defaults={"name": name, "aliases": aliases, "active": True}
        )


def unseed(apps, schema_editor):
    apps.get_model("ingestion", "Metric").objects.filter(
        key__in=[m[0] for m in METRICS]
    ).delete()
    apps.get_model("ingestion", "Security").objects.filter(
        symbol__in=[s[0] for s in SECURITIES]
    ).delete()


class Migration(migrations.Migration):
    dependencies = [("ingestion", "0003_security")]
    operations = [migrations.RunPython(seed, unseed)]
