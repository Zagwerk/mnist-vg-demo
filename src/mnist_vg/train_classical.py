"""Träningskommando på CPU för tre fasta klassiska MNIST-modeller; bara validering."""

import argparse
import os
import platform
import resource
import sys
import warnings
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from mnist_vg.data import (
    DEFAULT_DATA_ROOT,
    PROJECT_ROOT,
    array_fingerprint,
    load_mnist,
    make_split,
    training_subset,
)
from mnist_vg.evaluate import (
    evaluate_validation,
    save_json,
    save_validation_figures,
    write_swedish_summary,
)
from mnist_vg.predict import DigitPredictor
from mnist_vg.preprocessing import MNISTPreprocessor

MODEL_NAMES = ("logistic_regression", "random_forest", "svm_rbf")
PREPROCESSING = {
    "input": "integer raw MNIST pixels, (N,28,28) or single (28,28), range 0–255",
    "output": "C-order flattened (N,784), float32, divided by 255",
    "learned_scaler": None,
}


def build_pipeline(
    name: str, seed: int = 42, fast: bool = False, jobs: int = 8
) -> Pipeline:
    """Skapa fasta basmodeller; gemensam skalning lär inte in valideringsstatistik."""
    if name == "logistic_regression":
        classifier = LogisticRegression(
            C=1.0, solver="lbfgs", max_iter=1000, tol=1e-3, random_state=seed
        )
    elif name == "random_forest":
        classifier = RandomForestClassifier(
            n_estimators=20 if fast else 160,
            max_depth=24,
            min_samples_leaf=1,
            min_samples_split=2,
            max_features="sqrt",
            n_jobs=jobs,
            random_state=seed,
        )
    elif name == "svm_rbf":
        classifier = SVC(
            kernel="rbf",
            C=5.0,
            gamma="scale",
            cache_size=1024,
            tol=1e-3,
            random_state=seed,
        )
    else:
        raise ValueError(f"Unknown model: {name}")
    return Pipeline(
        [("preprocessing", MNISTPreprocessor()), ("classifier", classifier)]
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models", nargs="+", choices=("all", *MODEL_NAMES), default=["all"]
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--jobs",
        type=int,
        default=8,
        help="CPU workers for Random Forest (default: 8).",
    )
    parser.add_argument(
        "--threads", type=int, default=4, help="BLAS/OpenMP thread limit (default: 4)."
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Use 1000 training images and 20 forest trees; full validation.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly replace existing experiment outputs.",
    )
    args = parser.parse_args(argv)
    if args.jobs < 1 or args.threads < 1:
        parser.error("--jobs and --threads must be positive.")
    if (
        args.max_train_samples is not None
        and not 10 <= args.max_train_samples <= 50_000
    ):
        parser.error("--max-train-samples must be in [10, 50000].")
    if args.fast and args.max_train_samples is not None:
        parser.error("Use either --fast or --max-train-samples, not both.")
    return args


def run_experiment(args: argparse.Namespace) -> list[dict]:
    """Träna varje vald modell en gång, validera, spara och kontrollera återlästa svar."""
    selected = (
        list(MODEL_NAMES) if "all" in args.models else list(dict.fromkeys(args.models))
    )
    suffix = Path("smoke") if args.fast else Path()
    output_dir = args.output_dir or PROJECT_ROOT / "models" / "classical" / suffix
    results_dir = args.results_dir or PROJECT_ROOT / "results" / suffix
    output_dir, results_dir = Path(output_dir), Path(results_dir)
    protected = [output_dir / f"{name}.joblib" for name in selected]
    protected += [results_dir / "classical_experiment_metadata.json"]
    if not args.overwrite and any(path.exists() for path in protected):
        raise FileExistsError(
            "Outputs already exist. Choose new directories or use --overwrite."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    data = load_mnist(args.data_root)
    split = make_split(data.train_labels, seed=args.seed)
    train_indices = training_subset(
        split.train,
        data.train_labels,
        1000 if args.fast else args.max_train_samples,
        args.seed,
    )
    np.savez_compressed(
        results_dir / "classical_split_indices.npz",
        train=split.train,
        validation=split.validation,
        selected_train=train_indices,
    )
    split_config = {
        "source": "torchvision.datasets.MNIST (official MNIST)",
        "official_train_samples": 60_000,
        "training_pool_samples": 50_000,
        "validation_samples": 10_000,
        "official_test_samples": 10_000,
        "test_evaluated": False,
        "stratified": True,
        "seed": args.seed,
        "selected_training_samples": len(train_indices),
        "training_indices_sha256": array_fingerprint(train_indices),
        "validation_indices_sha256": array_fingerprint(split.validation),
        "official_training_images_sha256": array_fingerprint(data.train_images),
        "official_training_labels_sha256": array_fingerprint(data.train_labels),
    }
    environment = {
        "python": platform.python_version(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_model": next(
            (
                line.partition(":")[2].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            platform.processor(),
        ),
        "logical_cpu_count": os.cpu_count(),
        "available_memory_bytes_at_start": psutil.virtual_memory().available,
        "total_memory_bytes": psutil.virtual_memory().total,
        "cpu_workers": args.jobs,
        "blas_openmp_threads": args.threads,
        "versions": {
            p: version(p)
            for p in (
                "numpy",
                "scipy",
                "scikit-learn",
                "torch",
                "torchvision",
                "joblib",
            )
        },
        "command": [sys.executable, "-m", "mnist_vg.train_classical", *sys.argv[1:]],
        "timing": "perf_counter, CPU wall time; one fit and one batched validation pass",
        "memory": "Linux ru_maxrss: cumulative process peak RSS, not isolated model memory",
    }
    experiment = {
        "started_utc": datetime.now(UTC).isoformat(),
        "split": split_config,
        "environment": environment,
        "preprocessing": PREPROCESSING,
        "fast": args.fast,
        "selection_metric": "validation f1_macro",
        "status": "running",
        "selected_models": selected,
    }
    save_json(results_dir / "classical_experiment_metadata.json", experiment)
    X_train, y_train = (
        data.train_images[train_indices],
        data.train_labels[train_indices],
    )
    X_validation = data.train_images[split.validation]
    y_validation = data.train_labels[split.validation]
    records = []
    print(
        f"Träning: {len(y_train)}; validering: {len(y_validation)}; test: orört.",
        flush=True,
    )
    with threadpool_limits(limits=args.threads):
        for name in selected:
            print(f"Startar {name} på CPU …", flush=True)
            pipeline = build_pipeline(name, args.seed, args.fast, args.jobs)
            timestamp = datetime.now(UTC).isoformat()
            started = perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                pipeline.fit(X_train, y_train)
            training_seconds = perf_counter() - started
            convergence = [
                str(w.message)
                for w in caught
                if issubclass(w.category, ConvergenceWarning)
            ]
            for item in caught:
                print(f"Varning ({name}): {item.message}", flush=True)
            if convergence:
                raise RuntimeError(f"{name} did not converge: {convergence}")
            print(
                f"{name}: träning klar på {training_seconds:.2f} s; validerar …",
                flush=True,
            )
            metrics, predictions = evaluate_validation(
                pipeline, X_validation, y_validation
            )
            model_path = output_dir / f"{name}.joblib"
            joblib.dump(pipeline, model_path, compress=3)
            loaded = DigitPredictor(model_path)
            # Kontrollera sparandet med samma lilla batch; uteslut detta från tidtagningen.
            assert np.array_equal(loaded.predict(X_validation[:32]), predictions[:32])
            assert loaded.predict(X_validation[0]).item() == predictions[0]
            classifier = pipeline.named_steps["classifier"]
            record = {
                "model": name,
                "model_type": type(classifier).__name__,
                "hyperparameters": classifier.get_params(),
                "training_timestamp_utc": timestamp,
                "seed": args.seed,
                "training_samples": len(y_train),
                "training_seconds": training_seconds,
                "training_indices_sha256": split_config["training_indices_sha256"],
                "training_class_counts": np.bincount(y_train, minlength=10).tolist(),
                "validation_class_counts": np.bincount(
                    y_validation, minlength=10
                ).tolist(),
                "model_path": str(model_path.resolve()),
                "artifact_size_bytes": model_path.stat().st_size,
                "process_peak_rss_mib": resource.getrusage(
                    resource.RUSAGE_SELF
                ).ru_maxrss
                / 1024,
                "preprocessing": PREPROCESSING,
                "split": split_config,
                "sklearn_version": version("scikit-learn"),
                "serialization_verified": True,
                "fast": args.fast,
                "warnings": [str(w.message) for w in caught],
                **metrics,
            }
            if hasattr(classifier, "_gamma"):
                record["fitted_gamma"] = float(classifier._gamma)
                record["support_vector_count"] = int(classifier.n_support_.sum())
            if hasattr(classifier, "n_iter_"):
                record["iterations"] = np.asarray(classifier.n_iter_).tolist()
            save_json(output_dir / f"{name}.metadata.json", record)
            save_json(results_dir / f"{name}_validation.json", record)
            pd.DataFrame(
                {
                    "official_training_index": split.validation,
                    "true_digit": y_validation,
                    "predicted_digit": predictions,
                }
            ).to_csv(results_dir / f"{name}_validation_predictions.csv", index=False)
            save_validation_figures(
                metrics,
                X_validation,
                y_validation,
                predictions,
                name,
                results_dir / "figures",
            )
            records.append(record)
            save_json(results_dir / "classical_model_comparison.json", records)
            columns = [
                "model",
                "training_samples",
                "validation_samples",
                "accuracy",
                "precision_macro",
                "recall_macro",
                "f1_macro",
                "training_seconds",
                "prediction_seconds",
                "artifact_size_bytes",
                "process_peak_rss_mib",
            ]
            pd.DataFrame(records)[columns].sort_values(
                "f1_macro", ascending=False
            ).to_csv(results_dir / "classical_model_comparison.csv", index=False)
            print(
                f"{name}: validerings-F1={metrics['f1_macro']:.5f}, "
                f"accuracy={metrics['accuracy']:.5f}, "
                f"prediktion={metrics['prediction_seconds']:.2f} s, "
                f"högsta process-RSS={record['process_peak_rss_mib']:.0f} MiB",
                flush=True,
            )
    experiment.update(status="complete", finished_utc=datetime.now(UTC).isoformat())
    save_json(results_dir / "classical_experiment_metadata.json", experiment)
    write_swedish_summary(records, results_dir / "classical_model_summary.md")
    return records


def main() -> None:
    """Kör från projektroten med PYTHONPATH=src och befintlig .venv."""
    run_experiment(parse_args())


if __name__ == "__main__":
    main()
