"""
Dashboard: CLI tool for viewing MLflow experiment results.

Provides a simple interface to view the latest training run summary.
"""

import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

import mlflow


def find_latest_run(tracking_uri: str = "mlruns/") -> Optional[Dict[str, Any]]:
    """
    Find the latest MLflow run from the local tracking directory.

    Args:
        tracking_uri: Path to MLflow tracking directory.

    Returns:
        Dictionary with run details or None if no runs found.
    """
    if not os.path.exists(tracking_uri):
        return None

    latest_run = None
    latest_time = 0

    # MLflow local file structure: mlruns/<experiment_id>/>run_id>/
    for experiment_dir in os.listdir(tracking_uri):
        exp_path = os.path.join(tracking_uri, experiment_dir)
        if not os.path.isdir(exp_path):
            continue

        # Skip non-experiment directories (like .trash)
        if experiment_dir.startswith("."):
            continue

        for run_dir in os.listdir(exp_path):
            run_path = os.path.join(exp_path, run_dir)
            if not os.path.isdir(run_path):
                continue

            # Check for meta.yaml which indicates a valid run
            meta_path = os.path.join(run_path, "meta.yaml")
            if not os.path.exists(meta_path):
                continue

            # Get run modification time
            mtime = os.path.getmtime(run_path)
            if mtime > latest_time:
                latest_time = mtime
                latest_run = {
                    "experiment_id": experiment_dir,
                    "run_id": run_dir,
                    "path": run_path,
                    "mtime": mtime,
                }

    return latest_run


def parse_run_info(run_path: str) -> Dict[str, Any]:
    """
    Parse run information from MLflow run directory.

    Args:
        run_path: Path to the run directory.

    Returns:
        Dictionary with parsed run information.
    """
    info = {
        "run_id": "",
        "start_time": None,
        "end_time": None,
        "status": "",
        "params": {},
        "metrics": {},
        "tags": {},
    }

    # Parse meta.yaml
    meta_path = os.path.join(run_path, "meta.yaml")
    if os.path.exists(meta_path):
        with open(meta_path, "r") as f:
            for line in f:
                line = line.strip()
                if line.startswith("run_id:"):
                    info["run_id"] = line.split(":", 1)[1].strip()
                elif line.startswith("start_time:"):
                    try:
                        ts = int(line.split(":", 1)[1].strip())
                        info["start_time"] = datetime.fromtimestamp(ts / 1000)
                    except (ValueError, IndexError):
                        pass
                elif line.startswith("end_time:"):
                    try:
                        ts = int(line.split(":", 1)[1].strip())
                        info["end_time"] = datetime.fromtimestamp(ts / 1000)
                    except (ValueError, IndexError):
                        pass
                elif line.startswith("status:"):
                    info["status"] = line.split(":", 1)[1].strip()

    # Parse params
    params_dir = os.path.join(run_path, "params")
    if os.path.exists(params_dir):
        for param_file in os.listdir(params_dir):
            param_path = os.path.join(params_dir, param_file)
            if os.path.isfile(param_path):
                with open(param_path, "r") as f:
                    info["params"][param_file] = f.read()

    # Parse metrics (take latest value)
    metrics_dir = os.path.join(run_path, "metrics")
    if os.path.exists(metrics_dir):
        for metric_file in os.listdir(metrics_dir):
            metric_path = os.path.join(metrics_dir, metric_file)
            if os.path.isfile(metric_path):
                with open(metric_path, "r") as f:
                    lines = f.readlines()
                    if lines:
                        # Last line has the latest value: "timestamp value step"
                        last_line = lines[-1].strip()
                        parts = last_line.split()
                        if len(parts) >= 2:
                            try:
                                info["metrics"][metric_file] = float(parts[1])
                            except ValueError:
                                pass

    # Parse tags
    tags_dir = os.path.join(run_path, "tags")
    if os.path.exists(tags_dir):
        for tag_file in os.listdir(tags_dir):
            tag_path = os.path.join(tags_dir, tag_file)
            if os.path.isfile(tag_path):
                with open(tag_path, "r") as f:
                    info["tags"][tag_file] = f.read()

    return info


def show_latest_run(tracking_uri: str = "mlruns/") -> None:
    """
    Show a formatted summary of the latest MLflow run.

    Args:
        tracking_uri: Path to MLflow tracking directory.
    """
    print("=" * 60)
    print("MLflow Dashboard - Latest Run Summary")
    print("=" * 60)

    # Find latest run
    latest = find_latest_run(tracking_uri)
    if latest is None:
        print(f"No runs found in {tracking_uri}")
        return

    # Parse run info
    info = parse_run_info(latest["path"])

    # Print basic info
    print(f"\nRun ID:        {info['run_id'] or latest['run_id']}")
    print(f"Experiment ID: {latest['experiment_id']}")
    print(f"Status:        {info['status'] or 'Unknown'}")

    if info["start_time"]:
        print(f"Start Time:    {info['start_time'].strftime('%Y-%m-%d %H:%M:%S')}")
    if info["end_time"]:
        duration = info["end_time"] - info["start_time"]
        print(f"End Time:      {info['end_time'].strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Duration:      {duration}")

    # Print metrics
    print(f"\n{'Metrics':=^60}")
    if info["metrics"]:
        # Key metrics first
        key_metrics = ["final_mean_reward", "mean_reward", "final_policy_loss"]
        for key in key_metrics:
            if key in info["metrics"]:
                print(f"  {key:<25}: {info['metrics'][key]:>12.4f}")

        # Other metrics
        print()
        for key, value in sorted(info["metrics"].items()):
            if key not in key_metrics:
                if isinstance(value, float):
                    print(f"  {key:<25}: {value:>12.4f}")
                else:
                    print(f"  {key:<25}: {value:>12}")
    else:
        print("  No metrics logged")

    # Print config params
    print(f"\n{'Configuration':=^60}")
    if info["params"]:
        # Group by prefix
        config_params = {
            k: v for k, v in info["params"].items() if k.startswith("config.")
        }
        other_params = {
            k: v for k, v in info["params"].items() if not k.startswith("config.")
        }

        if config_params:
            print("  Config:")
            for key in sorted(config_params.keys()):
                display_key = key.replace("config.", "")
                print(f"    {display_key:<23}: {config_params[key]:>12}")

        if other_params:
            print("\n  Other Parameters:")
            for key in sorted(other_params.keys()):
                print(f"    {key:<23}: {other_params[key]:>12}")
    else:
        print("  No parameters logged")

    # Print artifacts
    artifacts_dir = os.path.join(latest["path"], "artifacts")
    if os.path.exists(artifacts_dir):
        print(f"\n{'Artifacts':=^60}")
        for root, dirs, files in os.walk(artifacts_dir):
            level = root.replace(artifacts_dir, "").count(os.sep)
            indent = "  " + "  " * level
            subdir = os.path.basename(root)
            if level > 0:
                print(f"{indent}{subdir}/")
            for file in sorted(files)[:10]:  # Limit to first 10 files
                print(f"{indent}  {file}")
            if len(files) > 10:
                print(f"{indent}  ... and {len(files) - 10} more files")

    print("\n" + "=" * 60)


def list_runs(
    tracking_uri: str = "mlruns/",
    limit: int = 10,
) -> List[Dict[str, Any]]:
    """
    List recent runs in the tracking directory.

    Args:
        tracking_uri: Path to MLflow tracking directory.
        limit: Maximum number of runs to return.

    Returns:
        List of run information dictionaries.
    """
    if not os.path.exists(tracking_uri):
        return []

    runs = []

    for experiment_dir in os.listdir(tracking_uri):
        exp_path = os.path.join(tracking_uri, experiment_dir)
        if not os.path.isdir(exp_path) or experiment_dir.startswith("."):
            continue

        for run_dir in os.listdir(exp_path):
            run_path = os.path.join(exp_path, run_dir)
            if not os.path.isdir(run_path):
                continue

            meta_path = os.path.join(run_path, "meta.yaml")
            if not os.path.exists(meta_path):
                continue

            mtime = os.path.getmtime(run_path)
            runs.append({
                "experiment_id": experiment_dir,
                "run_id": run_dir,
                "path": run_path,
                "mtime": mtime,
            })

    # Sort by modification time (newest first)
    runs.sort(key=lambda x: x["mtime"], reverse=True)
    return runs[:limit]


def show_runs_table(
    tracking_uri: str = "mlruns/",
    limit: int = 5,
) -> None:
    """
    Show a table of recent runs.

    Args:
        tracking_uri: Path to MLflow tracking directory.
        limit: Number of runs to display.
    """
    runs = list_runs(tracking_uri, limit)

    if not runs:
        print(f"No runs found in {tracking_uri}")
        return

    print("\n" + "=" * 80)
    print(f"Recent Runs (showing {len(runs)})")
    print("=" * 80)
    print(f"{'Run ID':<20} {'Start Time':<20} {'Status':<12} {'Mean Reward':>15}")
    print("-" * 80)

    for run in runs:
        info = parse_run_info(run["path"])
        run_id = info["run_id"][:17] + "..." if len(info["run_id"]) > 17 else info["run_id"]

        start_str = ""
        if info["start_time"]:
            start_str = info["start_time"].strftime("%Y-%m-%d %H:%M")

        status = info["status"] or "Unknown"

        # Get mean reward if available
        mean_reward = ""
        if "final_mean_reward" in info["metrics"]:
            mean_reward = f"{info['metrics']['final_mean_reward']:.3f}"
        elif "mean_reward" in info["metrics"]:
            mean_reward = f"{info['metrics']['mean_reward']:.3f}"

        print(f"{run_id:<20} {start_str:<20} {status:<12} {mean_reward:>15}")

    print("=" * 80)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="MLflow Dashboard")
    parser.add_argument(
        "--tracking-uri",
        type=str,
        default="mlruns/",
        help="Path to MLflow tracking directory",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Show list of recent runs",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of runs to show in list view",
    )

    args = parser.parse_args()

    if args.list:
        show_runs_table(args.tracking_uri, args.limit)
    else:
        show_latest_run(args.tracking_uri)
