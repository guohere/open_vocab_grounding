"""Optional experiment tracking adapters for MLflow and Weights & Biases (W&B).

Both `mlflow` and `wandb` are strictly optional dependencies. Passing
`tracker="none"` incurs zero extra imports; passing `tracker="mlflow"` or
`tracker="wandb"` without the corresponding package installed raises a clear
`ImportError` with exact installation instructions.
"""

from __future__ import annotations

import math
import os
import subprocess
from pathlib import Path
from typing import Any, Literal

TrackerKind = Literal["none", "mlflow", "wandb"]

_LOGGED_ARTIFACT_FILENAMES: tuple[str, ...] = (
    "results.json",
    "summary.csv",
    "ablation_comparison.json",
    "robustness_chart.png",
    "counterfactual_collapse_example.png",
)


def get_git_sha() -> str:
    """Return the short git commit SHA of the workspace, or 'unknown' if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        )
        return out.strip() or "unknown"
    except Exception:
        return "unknown"


def _is_valid_metric(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    return False


def flatten_report_metrics(
    report: dict[str, Any],
    prefix: str = "",
) -> dict[str, float]:
    """Flatten a benchmark report's overall, per-condition, and per-subset numeric metrics."""
    metrics: dict[str, float] = {}
    head = f"{prefix}/" if prefix else ""

    for key, val in (report.get("overall") or {}).items():
        if _is_valid_metric(val):
            metrics[f"{head}overall/{key}"] = float(val)

    for cond, stats in (report.get("summary_by_condition") or {}).items():
        for key, val in stats.items():
            if _is_valid_metric(val):
                metrics[f"{head}cond/{cond}/{key}"] = float(val)

    for subset, stats in (report.get("summary_by_subset") or {}).items():
        for key, val in stats.items():
            if _is_valid_metric(val):
                metrics[f"{head}subset/{subset}/{key}"] = float(val)

    return metrics


def flatten_ablation_metrics(ablation_payload: dict[str, Any]) -> dict[str, float]:
    """Flatten raw, spatial_reranked, and ablation_comparison metrics into one flat dict."""
    metrics: dict[str, float] = {}
    if "raw" in ablation_payload:
        metrics.update(flatten_report_metrics(ablation_payload["raw"], prefix="raw"))
    if "spatial" in ablation_payload:
        metrics.update(flatten_report_metrics(ablation_payload["spatial"], prefix="spatial"))
    for key, val in (ablation_payload.get("ablation_comparison") or {}).items():
        if _is_valid_metric(val):
            metrics[f"ablation/{key}"] = float(val)
    return metrics


def collect_artifact_files(output_dir: Path) -> list[tuple[Path, str]]:
    """Collect key benchmark JSON/CSV/chart files under `output_dir` as (path, rel_dir)."""
    found: list[tuple[Path, str]] = []
    if not output_dir.exists():
        return found

    for path in sorted(output_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.name not in _LOGGED_ARTIFACT_FILENAMES:
            continue
        rel_parent = path.parent.relative_to(output_dir).as_posix()
        artifact_subdir = "" if rel_parent == "." else rel_parent
        found.append((path, artifact_subdir))
    return found


class ExperimentTracker:
    """Unified context-managed experiment tracker supporting `none`, `mlflow`, and `wandb`."""

    def __init__(
        self,
        tracker: TrackerKind = "none",
        experiment_name: str = "open-vocab-grounding",
        run_name: str | None = None,
        tracking_uri: str | None = None,
        wandb_project: str | None = None,
        tags: dict[str, str] | None = None,
    ) -> None:
        if tracker not in ("none", "mlflow", "wandb"):
            raise ValueError(
                f"Unsupported tracker '{tracker}'. Choose one of: 'none', 'mlflow', 'wandb'."
            )
        self.tracker: TrackerKind = tracker
        self.experiment_name = experiment_name
        self.run_name = run_name
        self.tracking_uri = tracking_uri
        self.wandb_project = wandb_project or experiment_name
        self.tags = dict(tags or {})
        self._mlflow: Any = None
        self._wandb: Any = None
        self._wandb_run: Any = None
        self._active = False

    def start(self) -> ExperimentTracker:
        if self.tracker == "none":
            self._active = True
            return self

        if self.tracker == "mlflow":
            try:
                import mlflow  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError(
                    "MLflow tracking requires the optional `mlflow` package. "
                    "Install it with: `pip install 'mlflow>=2.16'` or `pip install -e '.[tracking]'`."
                ) from exc

            self._mlflow = mlflow
            uri = self.tracking_uri or os.environ.get("MLFLOW_TRACKING_URI") or "sqlite:///mlflow.db"
            mlflow.set_tracking_uri(uri)
            mlflow.set_experiment(self.experiment_name)
            mlflow.start_run(run_name=self.run_name, tags=self.tags or None)
            self._active = True
            return self

        if self.tracker == "wandb":
            try:
                import wandb  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError(
                    "Weights & Biases tracking requires the optional `wandb` package. "
                    "Install it with: `pip install 'wandb>=0.18'` or `pip install -e '.[tracking]'`."
                ) from exc

            self._wandb = wandb
            tag_list = [f"{k}:{v}" for k, v in self.tags.items()] if self.tags else None
            self._wandb_run = wandb.init(
                project=self.wandb_project,
                name=self.run_name,
                tags=tag_list,
            )
            self._active = True
            return self

        return self

    def __enter__(self) -> ExperimentTracker:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.finish()

    def log_params(self, params: dict[str, Any]) -> None:
        if not self._active or self.tracker == "none":
            return
        clean = {
            str(k): ("none" if v is None else str(v))
            for k, v in params.items()
        }
        if self.tracker == "mlflow" and self._mlflow is not None:
            self._mlflow.log_params(clean)
        elif self.tracker == "wandb" and self._wandb_run is not None:
            self._wandb_run.config.update(clean, allow_val_change=True)

    def log_metrics(self, metrics: dict[str, float]) -> None:
        if not self._active or self.tracker == "none" or not metrics:
            return
        clean = {k: float(v) for k, v in metrics.items() if _is_valid_metric(v)}
        if not clean:
            return
        if self.tracker == "mlflow" and self._mlflow is not None:
            self._mlflow.log_metrics(clean)
        elif self.tracker == "wandb" and self._wandb is not None:
            self._wandb.log(clean)

    def log_artifacts(self, output_dir: str | Path) -> list[Path]:
        """Upload summary JSONs, CSVs, and diagnostic PNG charts from `output_dir`."""
        root = Path(output_dir)
        files = collect_artifact_files(root)
        if not self._active or self.tracker == "none" or not files:
            return [p for p, _ in files]

        if self.tracker == "mlflow" and self._mlflow is not None:
            for file_path, subdir in files:
                if subdir:
                    self._mlflow.log_artifact(str(file_path), artifact_path=subdir)
                else:
                    self._mlflow.log_artifact(str(file_path))
        elif self.tracker == "wandb" and self._wandb is not None and self._wandb_run is not None:
            artifact = self._wandb.Artifact(
                name=f"{self.run_name or 'benchmark'}-outputs",
                type="benchmark-results",
            )
            images_to_log: dict[str, Any] = {}
            for file_path, subdir in files:
                rel_name = f"{subdir}/{file_path.name}" if subdir else file_path.name
                artifact.add_file(str(file_path), name=rel_name)
                if file_path.suffix.lower() == ".png":
                    images_to_log[f"visuals/{rel_name}"] = self._wandb.Image(str(file_path))
            if images_to_log:
                self._wandb.log(images_to_log)
            self._wandb_run.log_artifact(artifact)

        return [p for p, _ in files]

    def log_benchmark_run(
        self,
        payload: dict[str, Any],
        params: dict[str, Any],
        output_dir: str | Path | None = None,
        is_ablation: bool = True,
    ) -> dict[str, float]:
        """High-level helper to log params, flattened metrics, and artifacts in one call."""
        enriched_params = {"git_sha": get_git_sha(), **params}
        self.log_params(enriched_params)
        metrics = (
            flatten_ablation_metrics(payload)
            if is_ablation
            else flatten_report_metrics(payload)
        )
        self.log_metrics(metrics)
        if output_dir is not None:
            self.log_artifacts(output_dir)
        return metrics

    def finish(self) -> None:
        if not self._active:
            return
        try:
            if self.tracker == "mlflow" and self._mlflow is not None:
                self._mlflow.end_run()
            elif self.tracker == "wandb" and self._wandb is not None:
                self._wandb.finish()
        finally:
            self._active = False
