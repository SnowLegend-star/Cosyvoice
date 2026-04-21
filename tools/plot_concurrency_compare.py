#!/usr/bin/env python3
import argparse
import ast
import re
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple


RE_VERSION = re.compile(r"version(\d+)\s*:\s*(.+)")
RE_START_LEVEL = re.compile(r"Start stress level:\s*concurrency=(\d+)")
RE_REQUESTS = re.compile(
    r"Requests:\s*success=\d+/\d+,\s*failed=\d+,\s*wall_time=[0-9.]+s,\s*qps=([0-9.]+),\s*audio_throughput=([0-9.]+)x"
)
RE_LATENCY_FULL = re.compile(
    r"Latency\(s\):\s*p50=([0-9.]+),\s*p90=[0-9.]+,\s*p95=[0-9.]+,\s*p99=[0-9.]+,\s*mean=([0-9.]+)"
)
RE_LATENCY_SIMPLE = re.compile(
    r"Latency\(s\):\s*p50=([0-9.]+),\s*p95=[0-9.]+,\s*mean=([0-9.]+)"
)
RE_RTF = re.compile(
    r"RTF:\s*p01=[0-9.]+,\s*p05=[0-9.]+,\s*p50=([0-9.]+),\s*p95=[0-9.]+,\s*mean=([0-9.]+)"
)
RE_DICT_METRIC = re.compile(r"([a-zA-Z0-9_]+):\s*(\{.+\})")


def parse_metric_dict(line: str) -> Optional[Tuple[str, Dict[str, float]]]:
    metric_match = RE_DICT_METRIC.search(line)
    if not metric_match:
        return None

    metric_name, metric_payload = metric_match.groups()
    try:
        parsed = ast.literal_eval(metric_payload)
    except (ValueError, SyntaxError):
        return None
    if not isinstance(parsed, dict):
        return None
    return metric_name, parsed


def parse_log(log_path: Path) -> "OrderedDict[str, Dict[int, Dict[str, float]]]":
    data: "OrderedDict[str, Dict[int, Dict[str, float]]]" = OrderedDict()
    current_version: Optional[str] = None
    current_concurrency: Optional[int] = None

    for raw_line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line:
            continue

        version_match = RE_VERSION.search(line)
        if version_match:
            version_id, version_name = version_match.groups()
            current_version = f"version{version_id}: {version_name.strip()}"
            data.setdefault(current_version, {})
            current_concurrency = None
            continue

        level_match = RE_START_LEVEL.search(line)
        if level_match and current_version is not None:
            current_concurrency = int(level_match.group(1))
            data[current_version].setdefault(current_concurrency, {})
            continue

        if current_version is None or current_concurrency is None:
            continue

        req_match = RE_REQUESTS.search(line)
        if req_match:
            qps, audio_throughput_x = req_match.groups()
            data[current_version][current_concurrency]["qps"] = float(qps)
            data[current_version][current_concurrency]["audio_throughput_x"] = float(audio_throughput_x)
            continue

        latency_match = RE_LATENCY_FULL.search(line)
        if latency_match:
            p50, mean = latency_match.groups()
            data[current_version][current_concurrency]["latency_p50_s"] = float(p50)
            data[current_version][current_concurrency]["latency_mean_s"] = float(mean)
            continue

        latency_match = RE_LATENCY_SIMPLE.search(line)
        if latency_match:
            p50, mean = latency_match.groups()
            data[current_version][current_concurrency]["latency_p50_s"] = float(p50)
            data[current_version][current_concurrency]["latency_mean_s"] = float(mean)
            continue

        rtf_match = RE_RTF.search(line)
        if rtf_match:
            p50, mean = rtf_match.groups()
            data[current_version][current_concurrency]["rtf_p50"] = float(p50)
            data[current_version][current_concurrency]["rtf_mean"] = float(mean)
            continue

        dict_metric = parse_metric_dict(line)
        if dict_metric:
            metric_name, metric_values = dict_metric
            metric_mean = metric_values.get("mean")
            metric_p50 = metric_values.get("p50")
            if isinstance(metric_mean, (int, float)):
                data[current_version][current_concurrency][f"{metric_name}_mean"] = float(
                    metric_mean
                )
            if isinstance(metric_p50, (int, float)):
                data[current_version][current_concurrency][f"{metric_name}_p50"] = float(
                    metric_p50
                )
            continue

    return data


def gather_series(
    version_data: Dict[int, Dict[str, float]], metric: str
) -> Tuple[List[int], List[float]]:
    points = []
    for conc, metrics in sorted(version_data.items(), key=lambda kv: kv[0]):
        if metric in metrics:
            points.append((conc, metrics[metric]))
    if not points:
        return [], []
    xs, ys = zip(*points)
    return list(xs), list(ys)


def plot_compare(
    parsed: "OrderedDict[str, Dict[int, Dict[str, float]]]",
    output_path: Path,
    title: str,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            "matplotlib is required. Please install it in your runtime env, e.g. `pip install matplotlib`."
        ) from e

    metric_specs = [
        ("qps", "QPS (higher better)"),
        ("latency_p50_s", "Latency p50 (s, lower better)"),
        ("rtf_mean", "RTF mean (lower better)"),
        ("audio_throughput_x", "Audio Throughput (x, higher better)"),
        ("lock_wait_ms_mean", "Lock Wait mean (ms, lower better)"),
        ("first_chunk_wait_ms_mean", "First Chunk Wait mean (ms, lower better)"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), dpi=140)
    axes = axes.flatten()

    all_concurrency = sorted(
        {
            conc
            for version_data in parsed.values()
            for conc in version_data.keys()
        }
    )

    for ax, (metric, metric_title) in zip(axes, metric_specs):
        for version_name, version_data in parsed.items():
            xs, ys = gather_series(version_data, metric)
            if not xs:
                continue
            ax.plot(xs, ys, marker="o", linewidth=2, label=version_name)
        ax.set_title(metric_title)
        ax.set_xlabel("Concurrency")
        ax.set_ylabel(metric)
        ax.grid(True, alpha=0.3)
        if all_concurrency:
            ax.set_xticks(all_concurrency)

    for ax in axes[len(metric_specs) :]:
        ax.axis("off")

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=min(3, len(labels)))

    fig.suptitle(title, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def print_summary(parsed: "OrderedDict[str, Dict[int, Dict[str, float]]]") -> None:
    print("Parsed versions:")
    for version_name, version_data in parsed.items():
        concs = sorted(version_data.keys())
        print(f"- {version_name}: concurrency={concs}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot line charts comparing concurrency benchmark versions."
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=Path("test_concurrency.log"),
        help="Path to benchmark log file (default: test_concurrency.log)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("test_concurrency_compare.png"),
        help="Output image path (default: test_concurrency_compare.png)",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Concurrency Benchmark Comparison",
        help="Figure title",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show figure window after saving",
    )
    args = parser.parse_args()

    if not args.log.exists():
        raise FileNotFoundError(f"log file not found: {args.log}")

    parsed = parse_log(args.log)
    if len(parsed) == 0:
        raise RuntimeError(f"no version sections parsed from {args.log}")

    plot_compare(parsed, args.out, args.title)
    print_summary(parsed)
    print(f"Saved figure: {args.out}")

    if args.show:
        try:
            import matplotlib.pyplot as plt
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError(
                "matplotlib is required for --show. Please install it in your runtime env."
            ) from e
        img = plt.imread(args.out)
        plt.figure(figsize=(12, 8))
        plt.imshow(img)
        plt.axis("off")
        plt.title(args.title)
        plt.show()


if __name__ == "__main__":
    main()
