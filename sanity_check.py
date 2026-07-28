"""Phase 1 sanity check: run the simulation with a fixed 'all lanes open'
policy and eyeball whether the wait times look realistic.

There's no lane-closing logic yet, so "all lanes open" is just the
default behavior of AirportSecuritySim -- this script runs it under a
few different lane counts / seeds so you can see how sensitive the
system is to capacity, which is the whole reason an RL agent will
later be useful.
"""

from env.simulation import AirportSecuritySim


def print_summary(label: str, summary: dict):
    print(f"\n=== {label} ===")
    print(f"  Passengers arrived:      {summary['passengers_arrived']}")
    print(f"  Passengers processed:    {summary['passengers_processed']}")
    print(f"  Still in system at end:  {summary['passengers_still_in_system']}")
    print(f"  Avg wait time (min):     {summary['avg_wait_time_min']:.2f}")
    print(f"  P95 wait time (min):     {summary['p95_wait_time_min']:.2f}")
    print(f"  Max wait time (min):     {summary['max_wait_time_min']:.2f}")
    print(f"  Avg total queue length:  {summary['avg_total_queue_length']:.2f}")
    print(f"  Max total queue length:  {summary['max_total_queue_length']}")
    print(f"  Throughput (pax/hr):     {summary['throughput_per_hour']:.1f}")
    print(f"  Crowding violation %:    {summary['crowding_violation_pct']:.1f}%")
    util = ", ".join(f"L{k}={v*100:.0f}%" for k, v in summary["lane_utilization"].items())
    print(f"  Lane utilization:        {util}")


if __name__ == "__main__":
    # Baseline: 5 lanes, moderate load (~72% of total capacity).
    # arrival_rate=3.0/min * service_time_mean=1.2min / num_lanes=5 = 0.72
    sim = AirportSecuritySim(
        num_lanes=5,
        arrival_rate_per_min=3.0,
        service_time_mean=1.2,
        service_time_std=0.4,
        sim_duration_min=480,  # 8-hour day
        crowding_threshold=5,
        seed=42,
    )
    sim.run()
    print_summary("5 lanes, seed=42 (baseline)", sim.summary())

    # Same load, different seed -- waits should be in the same ballpark
    # but not identical, since arrivals/service times are random.
    sim2 = AirportSecuritySim(
        num_lanes=5,
        arrival_rate_per_min=3.0,
        service_time_mean=1.2,
        service_time_std=0.4,
        sim_duration_min=480,
        crowding_threshold=5,
        seed=7,
    )
    sim2.run()
    print_summary("5 lanes, seed=7 (same load, different randomness)", sim2.summary())

    # Same arrivals, fewer lanes -- capacity (3 * 1/1.2 = 2.5/min) is now
    # BELOW arrival rate (3/min), so the queue should grow without bound.
    # This is the classic unstable-queue case and is a useful sanity check
    # that the sim behaves the way queueing theory predicts.
    sim3 = AirportSecuritySim(
        num_lanes=3,
        arrival_rate_per_min=3.0,
        service_time_mean=1.2,
        service_time_std=0.4,
        sim_duration_min=480,
        crowding_threshold=5,
        seed=42,
    )
    sim3.run()
    print_summary("3 lanes, seed=42 (overloaded -- queue should blow up)", sim3.summary())
