"""Host-side release scheduling, callback validation, and timing metrics."""

import heapq
import math
import time
from collections import Counter


def replay(engine, rows, *, pressure=False, clock=time.perf_counter, sleep=time.sleep):
    requests = {row["request_id"]: row for row in rows}
    if len(requests) != len(rows) or not rows:
        raise ValueError("Expected a nonempty trace of unique request IDs")
    tokens = {key: [] for key in requests}
    commits = {key: [] for key in requests}
    scheduled = {}
    waiting = []
    delayed = []
    active = set()
    steady = {key for key, row in requests.items() if pressure and row["steady"]}
    if pressure and len(steady) != 4:
        raise ValueError("Pressure requires four designated streams")

    for order, row in enumerate(rows):
        key = row["request_id"]
        offset = float(row["arrival_ms"])
        if pressure and key not in steady:
            delayed.append((offset, order, key))
        else:
            scheduled[key] = offset
            heapq.heappush(waiting, (offset, order, key))

    def elapsed():
        return (clock() - start) * 1000

    finished = 0
    in_step = False
    def emit(key, token):
        nonlocal finished
        stamp = elapsed()
        if not in_step or key not in active or type(token) is not int:
            raise ValueError(f"Invalid token callback for {key!r}")
        step_counts[key] += 1
        if step_counts[key] > 8:
            raise ValueError(f"Too many commits per step for {key}")
        tokens[key].append(token)
        commits[key].append(stamp)
        if delayed and key in steady and len(tokens[key]) == 4:
            for offset, order, following in delayed:
                scheduled[following] = stamp + offset
                heapq.heappush(waiting, (stamp + offset, order, following))
            delayed.clear()
        if len(tokens[key]) == requests[key]["output_tokens"]:
            active.remove(key)
            finished += 1

    start = clock()
    while finished < len(rows):
        now = elapsed()
        if now >= 90_000:
            raise TimeoutError("Replay exceeded 90 seconds")
        if not active and waiting and waiting[0][0] > now:
            sleep((waiting[0][0] - now) / 1000)
            continue
        if not active and not waiting:
            raise ValueError("Replay stalled before pressure trigger")
        arrivals = []
        while waiting and waiting[0][0] <= now:
            arrival, _, key = heapq.heappop(waiting)
            row = requests[key]
            arrivals.append(dict(request_id=key, arrival_ms=arrival,
                                 prompt_ids=list(row["prompt_ids"]), output_tokens=row["output_tokens"]))
            active.add(key)
        step_counts = Counter()
        in_step = True
        try:
            engine.step(arrivals, emit)
        finally:
            in_step = False
    if elapsed() > 90_000:
        raise TimeoutError("Final step exceeded replay deadline")
    return dict(token_ids=tokens, scheduled_arrival_ms=scheduled, commit_ms=commits)


def p95(values):
    ordered = sorted(values)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def metrics(trial, expected, steady):
    times = trial["commit_ms"]
    arrivals = trial["scheduled_arrival_ms"]
    result = {
        "exact_fraction": sum(trial["token_ids"][k] == v for k, v in expected.items()) / len(expected),
        "makespan_ms": max(v[-1] for v in times.values()) - min(arrivals.values()),
        "p95_ttft_ms": p95(v[0] - arrivals[k] for k, v in times.items()),
    }
    if steady:
        result["p95_worst_gap_ms"] = p95(
            max(b - a for a, b in zip(times[k], times[k][1:])) for k in steady
        )
    return result
