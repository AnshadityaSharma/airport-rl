"""Shared side-by-side metrics table printer, used by every phase's
sanity-check script and (eventually) Phase 8's full comparison report --
one metric per row, one policy/config per column.
"""

METRIC_ROWS = [
    ("Passengers arrived", "passengers_arrived", "{}"),
    ("Passengers processed", "passengers_processed", "{}"),
    ("Still in system at end", "passengers_still_in_system", "{}"),
    ("Avg security wait (min)", "avg_security_wait_min", "{:.2f}"),
    ("Avg immigration wait (min)", "avg_immigration_wait_min", "{:.2f}"),
    ("Avg TOTAL wait (min)", "avg_wait_time_min", "{:.2f}"),
    ("P95 total wait (min)", "p95_wait_time_min", "{:.2f}"),
    ("Max total wait (min)", "max_wait_time_min", "{:.2f}"),
    ("Avg total queue length", "avg_total_queue_length", "{:.2f}"),
    ("Max total queue length", "max_total_queue_length", "{}"),
    ("Throughput (pax/hr)", "throughput_per_hour", "{:.1f}"),
    ("Security crowding %", "crowding_violation_pct", "{:.1f}"),
    ("Immigration crowding %", "immigration_crowding_violation_pct", "{:.1f}"),
]


def get(summary: dict, key: str):
    return summary.get(key, 0.0)


def print_table(title: str, col_labels: list[str], summaries: list[dict], notes: list[str] = None):
    label_w = max(len(r[0]) for r in METRIC_ROWS)
    col_w = 15
    print(f"\n=== {title} ===")
    header = f"{'Metric':<{label_w}}  " + "  ".join(f"{c:>{col_w}}" for c in col_labels)
    print(header)
    print("-" * len(header))
    for label, key, fmt in METRIC_ROWS:
        cells = "  ".join(f"{fmt.format(get(s, key)):>{col_w}}" for s in summaries)
        print(f"{label:<{label_w}}  {cells}")
    if notes:
        print("Notes:")
        for note in notes:
            print(f"  - {note}")
