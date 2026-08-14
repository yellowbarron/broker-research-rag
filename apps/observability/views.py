from __future__ import annotations

from django.db.models import Avg, Sum
from django.shortcuts import render

from .models import QueryTrace


def metrics(request):
    traces = QueryTrace.objects.all()
    agg = traces.aggregate(avg_latency=Avg("latency_ms"), total_cost=Sum("cost_usd"))
    context = {
        "n_queries": traces.count(),
        "avg_latency": round(agg["avg_latency"] or 0),
        "total_cost": agg["total_cost"] or 0,
        "n_abstained": traces.filter(abstained=True).count(),
        "recent": traces[:25],
    }
    return render(request, "observability/metrics.html", context)
