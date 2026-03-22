"""
MLflowLogger: Experiment tracking and model versioning.

Logs hyperparameters, metrics, and model checkpoints.
"""

import os
from datetime import datetime
from typing import Any, Dict, List, Optional

import mlflow


class MLflowLogger:
    """
    MLflow-based logger for experiment tracking.

    Provides a clean interface for logging configs, metrics, and artifacts
    during RL training. Supports context manager usage for automatic
    run management.

    Example:
        >>> with MLflowLogger(experiment_name="my-exp") as logger:
        ...     logger.log_config({"lr": 0.001})
        ...     logger.log_step(100, {"reward": 0.5})
    """

    def __init__(
        self,
        experiment_name: str = "rl-code-reviewer",
        run_name: Optional[str] = None,
        tracking_uri: str = "mlruns/",
    ):
        """
        Initialize MLflow logger and start a run.

        Args:
            experiment_name: Name of the MLflow experiment.
            run_name: Optional custom name for this run.
            tracking_uri: Path to MLflow tracking directory.
        """
        self.experiment_name = experiment_name
        self.run_name = run_name or f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.tracking_uri = tracking_uri
        self._run_id: Optional[str] = None

        # Set up MLflow
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)

        # Start run
        self._start_run()

    def _start_run(self) -> None:
        """Start a new MLflow run."""
        run = mlflow.start_run(run_name=self.run_name)
        self._run_id = run.info.run_id
        print(f"MLflow run started: {self._run_id}")

    def log_config(self, config: Dict[str, Any]) -> None:
        """
        Log configuration parameters.

        Args:
            config: Dictionary of configuration parameters.
        """
        # Flatten nested dicts for MLflow
        flat_config = self._flatten_dict(config, prefix="config")
        mlflow.log_params(flat_config)

    def log_step(self, episode: int, metrics: Dict[str, float]) -> None:
        """
        Log metrics at a specific episode step.

        Args:
            episode: Episode number.
            metrics: Dictionary of metric name -> value.
        """
        # Add episode as a step
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                mlflow.log_metric(key, value, step=episode)

    def log_action_distribution(
        self,
        episode: int,
        action_counts: Dict[str, int],
    ) -> None:
        """
        Log action distribution as a bar chart artifact.

        Args:
            episode: Episode number.
            action_counts: Dictionary mapping action names to counts.
        """
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            # Create bar chart
            fig, ax = plt.subplots(figsize=(10, 6))
            actions = list(action_counts.keys())
            counts = list(action_counts.values())

            ax.bar(actions, counts)
            ax.set_xlabel("Action")
            ax.set_ylabel("Count")
            ax.set_title(f"Action Distribution (Episode {episode})")
            plt.xticks(rotation=45, ha="right")
            plt.tight_layout()

            # Save to temp file and log
            temp_path = f"/tmp/action_dist_{episode}.png"
            plt.savefig(temp_path)
            plt.close()

            mlflow.log_artifact(temp_path, artifact_path="action_distributions")
            os.remove(temp_path)
        except ImportError:
            # If matplotlib not available, log as text
            dist_text = "\n".join(f"{k}: {v}" for k, v in action_counts.items())
            temp_path = f"/tmp/action_dist_{episode}.txt"
            with open(temp_path, "w") as f:
                f.write(f"Action Distribution (Episode {episode})\n")
                f.write("=" * 40 + "\n")
                f.write(dist_text)
            mlflow.log_artifact(temp_path, artifact_path="action_distributions")
            os.remove(temp_path)

    def log_training_curves(
        self,
        rewards: List[float],
        losses: List[float],
    ) -> None:
        """
        Save training curves as a matplotlib plot artifact.

        Args:
            rewards: List of episode rewards.
            losses: List of policy losses.
        """
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(2, 1, figsize=(10, 8))

            # Plot rewards
            axes[0].plot(rewards, label="Episode Reward", alpha=0.6)
            # Add moving average
            if len(rewards) >= 100:
                ma = [
                    sum(rewards[i : i + 100]) / 100
                    for i in range(len(rewards) - 99)
                ]
                axes[0].plot(range(99, len(rewards)), ma, label="MA(100)", linewidth=2)
            axes[0].set_xlabel("Episode")
            axes[0].set_ylabel("Reward")
            axes[0].set_title("Training Rewards")
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)

            # Plot losses
            if losses:
                axes[1].plot(losses, label="Policy Loss", color="red")
                axes[1].set_xlabel("Update")
                axes[1].set_ylabel("Loss")
                axes[1].set_title("Policy Loss")
                axes[1].legend()
                axes[1].grid(True, alpha=0.3)

            plt.tight_layout()

            temp_path = "/tmp/training_curves.png"
            plt.savefig(temp_path)
            plt.close()

            mlflow.log_artifact(temp_path, artifact_path="plots")
            os.remove(temp_path)
        except ImportError:
            # Log as text if matplotlib not available
            temp_path = "/tmp/training_curves.txt"
            with open(temp_path, "w") as f:
                f.write("Training Curves\n")
                f.write("=" * 40 + "\n\n")
                f.write(f"Rewards: {rewards[:10]}... (total: {len(rewards)})\n")
                f.write(f"Losses: {losses[:10]}... (total: {len(losses)})\n")
            mlflow.log_artifact(temp_path, artifact_path="plots")
            os.remove(temp_path)

    def log_model(self, model_path: str, artifact_name: str) -> None:
        """
        Log a model file as an artifact.

        Args:
            model_path: Path to the model file.
            artifact_name: Name for the artifact.
        """
        if os.path.exists(model_path):
            mlflow.log_artifact(model_path, artifact_path=artifact_name)
        else:
            print(f"Warning: Model file not found: {model_path}")

    def log_metrics_final(self, metrics: Dict[str, float]) -> None:
        """
        Log final metrics at the end of training.

        Args:
            metrics: Dictionary of final metric values.
        """
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                mlflow.log_metric(f"final_{key}", value)

    def end_run(self) -> None:
        """End the MLflow run."""
        if self._run_id:
            mlflow.end_run()
            print(f"MLflow run ended: {self._run_id}")
            self._run_id = None

    def __enter__(self) -> "MLflowLogger":
        """Enter context manager."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Exit context manager and end run."""
        self.end_run()

    @staticmethod
    def _flatten_dict(
        d: Dict[str, Any], prefix: str = ""
    ) -> Dict[str, Any]:
        """
        Flatten a nested dictionary for MLflow logging.

        Args:
            d: Dictionary to flatten.
            prefix: Prefix for keys.

        Returns:
            Flattened dictionary.
        """
        items = []
        for key, value in d.items():
            new_key = f"{prefix}.{key}" if prefix else key
            if isinstance(value, dict):
                items.extend(MLflowLogger._flatten_dict(value, new_key).items())
            else:
                # Convert non-primitives to string
                if not isinstance(value, (int, float, str, bool)):
                    value = str(value)
                items.append((new_key, value))
        return dict(items)
