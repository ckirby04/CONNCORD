"""
Training logger — writes metrics, configs, and plots to models/evaluation/.
Each training run gets a timestamped directory. Never overwrites prior runs.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


class TrainingLogger:
    """
    Logs training metrics, hyperparameters, and evaluation results
    to timestamped directories under models/evaluation/.
    """

    def __init__(
        self,
        app_name: str,
        base_dir: str = "models/evaluation",
        run_name: Optional[str] = None,
    ):
        self._start_time = datetime.now()
        timestamp = self._start_time.strftime("%Y%m%d_%H%M%S")
        run_name = run_name or f"{app_name}_{timestamp}"

        self.run_dir = Path(base_dir) / run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.metrics_history: List[Dict] = []
        self.app_name = app_name
        self.run_name = run_name

        self._write_json("run_info.json", {
            "app_name": app_name,
            "run_name": run_name,
            "started_at": self._start_time.isoformat(),
            "status": "running",
        })

    def log_config(self, config: Dict[str, Any]) -> None:
        """Log hyperparameters and training configuration."""
        self._write_json("config.json", config)

    def log_epoch(self, epoch: int, train_metrics: Dict, val_metrics: Optional[Dict] = None) -> None:
        """Log metrics for a training epoch."""
        entry = {
            "epoch": epoch,
            "timestamp": datetime.now().isoformat(),
            "train": train_metrics,
        }
        if val_metrics is not None:
            entry["val"] = val_metrics

        self.metrics_history.append(entry)

        # Append to file (one JSON per line for streaming)
        with open(self.run_dir / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    def log_evaluation(self, metrics: Dict, split: str = "test") -> None:
        """Log final evaluation metrics."""
        self._write_json(f"eval_{split}.json", metrics)

    def log_predictions(self, predictions: List[Dict], split: str = "test") -> None:
        """Log individual predictions for analysis."""
        self._write_json(f"predictions_{split}.json", predictions)

    def log_confusion_matrix(self, cm: List[List[int]], class_names: List[str], split: str = "test") -> None:
        """Log confusion matrix."""
        self._write_json(f"confusion_matrix_{split}.json", {
            "matrix": cm,
            "class_names": class_names,
        })

    def finish(self, final_metrics: Optional[Dict] = None) -> None:
        """Mark the run as complete."""
        info = {
            "app_name": self.app_name,
            "run_name": self.run_name,
            "started_at": self.metrics_history[0]["timestamp"] if self.metrics_history else "unknown",
            "finished_at": datetime.now().isoformat(),
            "status": "completed",
            "total_epochs": len(self.metrics_history),
        }
        if final_metrics:
            info["final_metrics"] = final_metrics
        self._write_json("run_info.json", info)

    def _write_json(self, filename: str, data: Any) -> None:
        path = self.run_dir / filename
        path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")

    @property
    def checkpoint_dir(self) -> Path:
        d = self.run_dir / "checkpoints"
        d.mkdir(exist_ok=True)
        return d
