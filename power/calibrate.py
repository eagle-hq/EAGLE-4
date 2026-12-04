#!/usr/bin/env python3
# Copyright 2026 Eagle AI Corp.
# SPDX-License-Identifier: LicenseRef-Eagle-4-Source-Available

"""Times the decode rounds of a running EAGLE-4 server for calibrate.sh.

    calibrate.py measure <folder> <drafts> <users>...
        sends the workloads at each number of users to the server, which drafts <drafts> tokens at every load,
        and adds one row for each to <folder>/cells.json
    calibrate.py schedule <folder>
        writes the rows as the harness's two calibration files, <folder>/rounds/chain.json and
        <folder>/accept/chain.json, and prints the draft count that the harness takes from them for each number
        of running requests

A decode round is one step of the server, in which every running request verifies its drafts and gains one token
more than it accepts. The policy (eagle_harness/core/chain_width.py) takes, for each number of running requests,
the draft count with the most expected tokens per unit of time.
"""

import json
import os
import re
import statistics
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = f"http://127.0.0.1:{os.environ.get('PORT', '8000')}"
# The generated tokens of a request, the limit of the email workload in bench.sh. Drafts are accepted more often
# in the first tokens of an answer than later, and a request therefore runs as long as the benchmark lets it.
TOKENS = int(os.environ.get("TOKENS", "300"))
WORKLOADS = os.environ.get("WORKLOADS", "email rag").split()
COUNTER = re.compile(r"vllm:spec_decode_num_(drafts|accepted_tokens_per_pos)_total\{(.*)\} ([\d.e+]+)$")


def requests():
    """The prompts of the workloads in turn, each with the extra body of its workload."""
    bodies = {"email": json.loads((HERE / "workloads/email_schema.json").read_text())}
    prompts = [
        [(json.loads(line)["prompt"], bodies.get(name, {})) for line in (HERE / f"workloads/{name}.jsonl").open()]
        for name in WORKLOADS
    ]
    return [request for group in zip(*prompts) for request in group]


def counters():
    """The server's draft rounds and, by draft position, the rounds that accepted the draft of that position."""
    drafts, accepted = 0, {}
    for line in urllib.request.urlopen(BASE + "/metrics", timeout=60).read().decode().splitlines():
        found = COUNTER.match(line)
        if not found:
            continue
        position = re.search(r'position="(\d+)"', found.group(2))
        if found.group(1) == "drafts":
            drafts = int(float(found.group(3)))
        elif position:
            accepted[int(position.group(1))] = int(float(found.group(3)))
    return drafts, [accepted[position] for position in sorted(accepted)]


def stream(prompt, extra, times, tokens=TOKENS):
    """One greedy request. ``times`` receives the arrival time of each piece of text, one piece for each round."""
    body = {"model": "llama-3.1-8b", "messages": [{"role": "user", "content": prompt}], "temperature": 0}
    body.update(extra, max_tokens=tokens, stream=True)
    request = urllib.request.Request(
        BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=36000) as response:
        for line in response:
            if line.startswith(b"data: {") and json.loads(line[6:])["choices"][0]["delta"].get("content"):
                times.append(time.perf_counter())


def round_periods(users, workload):
    """The periods between two rounds of a request while all ``users`` requests decode side by side."""
    arrivals = [[] for _ in range(users)]
    threads = [threading.Thread(target=stream, args=(*workload[i % len(workload)], arrivals[i])) for i in range(users)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    # The prompts are processed before the first text of a request, and the batch shrinks at the first request
    # that ends. The rounds between these two moments are therefore decode rounds of the full batch.
    first, last = max(times[0] for times in arrivals), min(times[-1] for times in arrivals)
    return [
        after - before
        for times in arrivals
        for before, after in zip(times, times[1:])
        if before >= first and after <= last
    ]


def measure(folder, drafts, users_list):
    path = folder / "cells.json"
    cells = json.loads(path.read_text()) if path.exists() else []
    workload = requests()
    # The server keeps a processed prompt, which spares the timed runs that work.
    for request in workload[: max(users_list)]:
        stream(*request, [], tokens=1)
    for users in users_list:
        rounds_before, accepted_before = counters()
        periods = round_periods(users, workload)
        rounds_after, accepted_after = counters()
        cells.append(
            {
                "batch_size": users,
                "width": drafts + 1,  # the verify width of the harness, the drafts and the token before them
                "round_us": statistics.median(periods) * 1e6,
                "count": len(periods),
                "drafts": rounds_after - rounds_before,
                "accepted_per_position": [after - before for before, after in zip(accepted_before, accepted_after)],
            }
        )
        print(f"{drafts} drafts, {users} users: {cells[-1]['round_us'] / 1000:.1f} ms a round", flush=True)
        path.write_text(json.dumps(cells, indent=1))


def schedule(folder):
    from eagle_harness.core.chain_width import chain_widths, load_accept_profile, save_accept_profile, save_round_times
    from eagle_harness.core.limits import MAX_CHAIN_VERIFY_NUM, ComputeIntensity, max_batch_size

    cells = json.loads((folder / "cells.json").read_text())
    if {cell["batch_size"] for cell in cells} != {cell["batch_size"] for cell in cells if cell["width"] == 1}:
        sys.exit("a load lacks its round time without drafts, run calibrate.sh with DRAFTS that start at 0")
    rows = [{key: cell[key] for key in ("batch_size", "width", "round_us", "count")} for cell in cells]
    save_round_times(str(folder), rows)
    # Acceptance by draft position belongs to the head, the model and the workload, and the longest chain gives
    # it for every position.
    longest = [cell for cell in cells if cell["width"] == max(cell["width"] for cell in cells)]
    save_accept_profile(
        str(folder),
        sum(cell["drafts"] for cell in longest),
        [sum(counts) for counts in zip(*(cell["accepted_per_position"] for cell in longest))],
    )

    profile = load_accept_profile(str(folder))
    print("share of rounds that accept the draft at each position:", " ".join(f"{rate:.2f}" for rate in profile.rates))
    print("expected tokens per second of one request, by drafts")
    counts = sorted({cell["width"] - 1 for cell in cells})
    print("users " + "".join(f"{count:>8}" for count in counts))
    for users in sorted({cell["batch_size"] for cell in cells}):
        rates = {
            cell["width"] - 1: profile.expected_tokens(cell["width"]) / cell["round_us"] * 1e6
            for cell in cells
            if cell["batch_size"] == users
        }
        print(f"{users:>5} " + "".join(f"{rates[count]:8.2f}" if count in rates else " " * 8 for count in counts))
    # The call of the server at its start (eagle_harness/vllm/config.py, derived_chain_widths).
    widths = chain_widths(str(folder), MAX_CHAIN_VERIFY_NUM, max_batch_size(ComputeIntensity.CHAIN))
    drafts = [[first, last, width - 1] for first, last, width in widths]
    print("drafts by running requests, as [first, last, drafts]:", drafts)


if __name__ == "__main__":
    command, folder = sys.argv[1], Path(sys.argv[2])
    if command == "measure":
        measure(folder, int(sys.argv[3]), [int(users) for users in sys.argv[4:]])
    else:
        schedule(folder)
