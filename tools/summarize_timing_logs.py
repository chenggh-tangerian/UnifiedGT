#!/usr/bin/env python3
import argparse
import csv
import os
import re
from typing import Optional

AVG_RE = re.compile(r"Avg time per epoch:\s*([0-9.]+)s")
TOTAL_RE = re.compile(r"Total train loop time:\s*([0-9.]+)h")
FILE_RE = re.compile(r"^(.*?)__mb(\d+)_acc(\d+)_iter(\d+)__.*\.log$")


def find_last_value(pattern: re.Pattern, text: str) -> Optional[float]:
    matches = pattern.findall(text)
    if not matches:
        return None
    return float(matches[-1])


def parse_one_log(path: str):
    name = os.path.basename(path)
    m = FILE_RE.match(name)
    if m:
        model = m.group(1)
        micro_bs = int(m.group(2))
        accum = int(m.group(3))
        iter_per_epoch = int(m.group(4))
    else:
        model = os.path.splitext(name)[0]
        micro_bs = None
        accum = None
        iter_per_epoch = None

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    avg_epoch_s = find_last_value(AVG_RE, text)
    total_train_h = find_last_value(TOTAL_RE, text)

    effective_bs = None
    if micro_bs is not None and accum is not None:
        effective_bs = micro_bs * accum

    return {
        "model": model,
        "micro_batch_size": micro_bs,
        "batch_accumulation": accum,
        "effective_batch_size": effective_bs,
        "iter_per_epoch": iter_per_epoch,
        "avg_time_per_epoch_s": avg_epoch_s,
        "total_train_loop_time_h": total_train_h,
        "log_file": path,
    }


def main():
    parser = argparse.ArgumentParser(description="Summarize training timing logs.")
    parser.add_argument("--log-dir", default="./results/time_benchmark_logs",
                        help="Directory containing benchmark .log files")
    parser.add_argument("--output", default=None,
                        help="Output CSV path (default: <log-dir>/timing_summary.csv)")
    args = parser.parse_args()

    log_dir = args.log_dir
    if not os.path.isdir(log_dir):
        raise SystemExit(f"Log directory not found: {log_dir}")

    logs = [
        os.path.join(log_dir, x)
        for x in sorted(os.listdir(log_dir))
        if x.endswith(".log")
    ]
    if not logs:
        raise SystemExit(f"No .log files found in: {log_dir}")

    rows = [parse_one_log(p) for p in logs]

    output = args.output or os.path.join(log_dir, "timing_summary.csv")
    fieldnames = [
        "model",
        "micro_batch_size",
        "batch_accumulation",
        "effective_batch_size",
        "iter_per_epoch",
        "avg_time_per_epoch_s",
        "total_train_loop_time_h",
        "log_file",
    ]

    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    print(f"Wrote summary: {output}")
    for r in rows:
        print(
            f"- {r['model']}: avg_epoch={r['avg_time_per_epoch_s']}s, "
            f"total={r['total_train_loop_time_h']}h, file={r['log_file']}"
        )


if __name__ == "__main__":
    main()
