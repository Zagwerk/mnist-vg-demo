"""Reproducerbar CNN-träning på sparad MNIST-uppdelning utan åtkomst till sluttestet."""

import argparse
import hashlib
import json
import os
import random
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from mnist_vg.cnn import ARCHITECTURE_ID, MNISTCNN, image_tensor, parameter_count
from mnist_vg.data import (
    DEFAULT_DATA_ROOT,
    PROJECT_ROOT,
    array_fingerprint,
    load_saved_training_validation,
    training_subset,
)
from mnist_vg.evaluate import (
    error_analysis,
    evaluate_validation,
    save_json,
    save_validation_figures,
)
from mnist_vg.predict import CNNPredictor

PREPROCESSING = {
    "normalization": "divide_by_255",
    "dtype": "float32",
    "shape": [1, 28, 28],
    "input": "uint8_0_255",
}


@dataclass
class EarlyStopping:
    """Välj strikt lägre valideringsförlust; stoppa efter patience epoker utan förbättring."""

    patience: int = 3
    best_loss: float = float("inf")
    best_epoch: int = 0
    bad_epochs: int = 0

    def update(self, loss: float, epoch: int) -> bool:
        if not np.isfinite(loss):
            raise ValueError("Validation loss is not finite.")
        if loss < self.best_loss:
            self.best_loss, self.best_epoch, self.bad_epochs = loss, epoch, 0
            return True
        self.bad_epochs += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.bad_epochs >= self.patience


def seed_everything(seed: int) -> None:
    """Ställ in slumptalsgeneratorer och deterministiska beräkningar innan CUDA startas."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def choose_device(requested: str) -> torch.device:
    """Auto kan använda CPU; uttryckligt vald CUDA får inte bytas ut utan felmeddelande."""
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Check GPU access or explicitly use --device cpu."
        )
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(requested)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_epoch(
    model: nn.Module, loader: DataLoader, device: torch.device, optimizer=None
) -> dict:
    """Träna eller utvärdera en gång; flytta bara samlade mått och prediktioner till CPU."""
    training = optimizer is not None
    model.train(training)
    criterion = nn.CrossEntropyLoss()
    total_loss = torch.zeros((), device=device)
    correct = torch.zeros((), device=device)
    count = 0
    predictions, targets = [], []
    with torch.enable_grad() if training else torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=device.type == "cuda")
            labels = labels.to(device, non_blocking=device.type == "cuda")
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.detach() * len(labels)
            predicted = logits.detach().argmax(dim=1)
            correct += (predicted == labels).sum()
            count += len(labels)
            if not training:
                predictions.append(predicted)
                targets.append(labels)
    if count == 0:
        raise ValueError("An epoch needs at least one sample.")
    result = {
        "loss": float((total_loss / count).item()),
        "accuracy": float((correct / count).item()),
    }
    if not np.isfinite(result["loss"]):
        raise ValueError("Training produced a non-finite loss.")
    if not training:
        result["f1_macro"] = float(
            f1_score(
                torch.cat(targets).cpu().numpy(),
                torch.cat(predictions).cpu().numpy(),
                labels=np.arange(10),
                average="macro",
                zero_division=0,
            )
        )
    return result


def save_history_plots(history: list[dict], figure_dir: Path) -> None:
    """Spara uppmätt förlust, accuracy och valideringens makro-F1 utan utjämning."""
    figure_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(history)
    for filename, columns, ylabel in [
        (
            "cnn_training_validation_loss",
            ["train_loss", "validation_loss"],
            "Cross-entropy",
        ),
        (
            "cnn_training_validation_accuracy",
            ["train_accuracy", "validation_accuracy"],
            "Accuracy",
        ),
        ("cnn_validation_macro_f1", ["validation_f1_macro"], "Makro-F1"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 4))
        for column in columns:
            ax.plot(frame["epoch"], frame[column], marker="o", label=column)
        ax.set(xlabel="Epok", ylabel=ylabel, title=f"CNN: {ylabel}")
        ax.set_xticks(frame["epoch"])
        ax.legend()
        fig.tight_layout()
        fig.savefig(figure_dir / f"{filename}.png", dpi=140)
        plt.close(fig)


def fit_cnn(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    device: torch.device,
    checkpoint: Path,
    *,
    epochs: int,
    learning_rate: float,
    patience: int,
    history_path: Path,
) -> tuple[list, int, float]:
    """Träna en gång; spara varje förlustförbättring och återställ exakt dess state_dict."""
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    stopper = EarlyStopping(patience)
    history = []
    synchronize(device)
    started = perf_counter()
    for epoch in range(1, epochs + 1):
        synchronize(device)
        epoch_started = perf_counter()
        train = run_epoch(model, train_loader, device, optimizer)
        validation = run_epoch(model, validation_loader, device)
        synchronize(device)
        elapsed = perf_counter() - epoch_started
        improved = stopper.update(validation["loss"], epoch)
        if improved:
            torch.save(
                {
                    name: value.detach().cpu().clone()
                    for name, value in model.state_dict().items()
                },
                checkpoint,
            )
        history.append(
            {
                "epoch": epoch,
                "train_loss": train["loss"],
                "validation_loss": validation["loss"],
                "train_accuracy": train["accuracy"],
                "validation_accuracy": validation["accuracy"],
                "validation_f1_macro": validation["f1_macro"],
                "epoch_seconds": elapsed,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "checkpoint_improved": improved,
            }
        )
        pd.DataFrame(history).to_csv(history_path, index=False)
        print(
            f"Epok {epoch}/{epochs}: train loss={train['loss']:.5f}, "
            f"val loss={validation['loss']:.5f}, val accuracy={validation['accuracy']:.5f}, "
            f"val makro-F1={validation['f1_macro']:.5f}, tid={elapsed:.2f} s",
            flush=True,
        )
        if stopper.should_stop:
            print(
                f"Tidig stoppning; bästa förlust vid epok {stopper.best_epoch}.",
                flush=True,
            )
            break
    synchronize(device)
    duration = perf_counter() - started
    model.load_state_dict(
        torch.load(checkpoint, map_location=device, weights_only=True)
    )
    model.eval()
    return history, stopper.best_epoch, duration


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--split-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args(argv)
    if (
        min(args.epochs, args.batch_size, args.patience, args.threads) < 1
        or args.num_workers < 0
        or not np.isfinite(args.learning_rate)
        or args.learning_rate <= 0
        or not 0 <= args.dropout < 1
    ):
        parser.error(
            "Use positive epochs/batch/patience/threads/lr, nonnegative workers and dropout in [0,1)."
        )
    return args


def run_training(args) -> dict:
    """Snabbkontroll eller full träning med separata skyddade utdata och bara validering."""
    suffix = Path("smoke") if args.fast else Path()
    model_dir = args.output_dir or PROJECT_ROOT / "models/cnn" / suffix
    result_dir = args.results_dir or PROJECT_ROOT / "results" / suffix
    model_dir, result_dir = Path(model_dir), Path(result_dir)
    checkpoint = model_dir / "best_cnn.pt"
    metadata_path = model_dir / "cnn_metadata.json"
    history_path = result_dir / "cnn_training_history.csv"
    if any(p.exists() for p in (checkpoint, metadata_path, history_path)):
        raise FileExistsError(
            "CNN outputs already exist. Choose new model and results directories."
        )
    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)
    torch.set_num_threads(args.threads)
    device = choose_device(args.device)
    data = load_saved_training_validation(args.data_root, args.split_dir)
    if args.fast:
        train_positions = training_subset(
            np.arange(50_000), data.train_labels, 1000, args.seed
        )
        validation_positions = training_subset(
            np.arange(10_000), data.validation_labels, 1000, args.seed
        )
    else:
        train_positions, validation_positions = np.arange(50_000), np.arange(10_000)
    train_images, train_labels = (
        data.train_images[train_positions],
        data.train_labels[train_positions],
    )
    validation_images = data.validation_images[validation_positions]
    validation_labels = data.validation_labels[validation_positions]
    generator = torch.Generator().manual_seed(args.seed)
    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(
        TensorDataset(image_tensor(train_images), torch.from_numpy(train_labels)),
        shuffle=True,
        generator=generator,
        **loader_options,
    )
    validation_loader = DataLoader(
        TensorDataset(
            image_tensor(validation_images), torch.from_numpy(validation_labels)
        ),
        shuffle=False,
        **loader_options,
    )
    model = MNISTCNN(dropout=args.dropout).to(device)
    print(
        f"Enhet: {device}; GPU: {torch.cuda.get_device_name(device) if device.type == 'cuda' else 'ingen'}",
        flush=True,
    )
    print(
        f"Träning: {len(train_labels)}; validering: {len(validation_labels)}; parametrar: {parameter_count(model)}",
        flush=True,
    )
    print(model, flush=True)
    original_metadata = json.loads(
        (args.split_dir / "classical_experiment_metadata.json").read_text()
    )
    np.savez_compressed(
        result_dir / "cnn_split_indices.npz",
        train=data.indices.train[train_positions],
        validation=data.indices.validation[validation_positions],
    )
    metadata = {
        "model": "cnn",
        "model_type": "MNISTCNN",
        "architecture_id": ARCHITECTURE_ID,
        "architecture_configuration": {"dropout": args.dropout},
        "architecture_description": str(model),
        "trainable_parameters": parameter_count(model),
        "input_tensor_shape": [None, 1, 28, 28],
        "output_tensor_shape": [None, 10],
        "preprocessing": PREPROCESSING,
        "seed": args.seed,
        "training_samples": len(train_labels),
        "validation_samples": len(validation_labels),
        "training_class_counts": np.bincount(train_labels, minlength=10).tolist(),
        "validation_class_counts": np.bincount(
            validation_labels, minlength=10
        ).tolist(),
        "training_indices_sha256": array_fingerprint(
            data.indices.train[train_positions]
        ),
        "split": {
            **original_metadata["split"],
            "selected_training_samples": len(train_labels),
            "validation_samples": len(validation_labels),
            "training_indices_sha256": array_fingerprint(
                data.indices.train[train_positions]
            ),
            "validation_indices_sha256": array_fingerprint(
                data.indices.validation[validation_positions]
            ),
        },
        "fast": args.fast,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "gpu_memory_bytes": torch.cuda.get_device_properties(device).total_memory
        if device.type == "cuda"
        else None,
        "torch_version": str(torch.__version__),
        "environment": {
            key: original_metadata["environment"][key]
            for key in (
                "python",
                "platform",
                "processor",
                "cpu_model",
                "logical_cpu_count",
                "total_memory_bytes",
                "versions",
            )
        },
        "command": [sys.executable, "-m", "mnist_vg.train_cnn", *sys.argv[1:]],
        "cuda_runtime": torch.version.cuda,
        "training_timestamp_utc": datetime.now(UTC).isoformat(),
        "hyperparameters": {
            "optimizer": "Adam",
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "max_epochs": min(args.epochs, 2) if args.fast else args.epochs,
            "patience": args.patience,
            "dropout": args.dropout,
            "loss": "CrossEntropyLoss (raw logits)",
        },
        "checkpoint_selection": "strict minimum validation loss; comparison uses checkpoint macro F1",
        "determinism": {
            "algorithms": True,
            "cudnn_benchmark": False,
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "num_workers": args.num_workers,
            "torch_cpu_threads": args.threads,
            "note": "Reproducibility is scoped to the same software/hardware; no bitwise cross-platform guarantee.",
        },
        "status": "running",
        "test_evaluated": False,
    }
    save_json(metadata_path, metadata)
    history, best_epoch, duration = fit_cnn(
        model,
        train_loader,
        validation_loader,
        device,
        checkpoint,
        epochs=metadata["hyperparameters"]["max_epochs"],
        learning_rate=args.learning_rate,
        patience=args.patience,
        history_path=history_path,
    )
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    metadata.update(
        epochs_completed=len(history),
        best_epoch=best_epoch,
        best_validation_loss=history[best_epoch - 1]["validation_loss"],
        training_seconds=duration,
        checkpoint_sha256=digest,
        artifact_size_bytes=checkpoint.stat().st_size,
    )
    save_json(metadata_path, metadata)
    predictor = CNNPredictor(checkpoint, metadata_path, device=str(device))
    metrics, predictions = evaluate_validation(
        predictor, validation_images, validation_labels
    )
    np.testing.assert_array_equal(
        predictor.predict(validation_images[:16]), predictions[:16]
    )
    cpu_predictor = CNNPredictor(checkpoint, metadata_path, device="cpu")
    np.testing.assert_array_equal(
        cpu_predictor.predict(validation_images[:16]), predictions[:16]
    )
    metadata.update(
        **metrics,
        error_analysis=error_analysis(validation_labels, predictions),
        status="complete",
        serialization_verified=True,
        cpu_loading_verified=True,
        finished_utc=datetime.now(UTC).isoformat(),
    )
    save_json(metadata_path, metadata)
    save_json(result_dir / "cnn_validation.json", metadata)
    pd.DataFrame(
        {
            "official_training_index": data.indices.validation[validation_positions],
            "true_digit": validation_labels,
            "predicted_digit": predictions,
        }
    ).to_csv(result_dir / "cnn_validation_predictions.csv", index=False)
    save_history_plots(history, result_dir / "figures")
    save_validation_figures(
        metrics,
        validation_images,
        validation_labels,
        predictions,
        "cnn",
        result_dir / "figures",
    )
    print(
        f"Bästa epok: {best_epoch}; accuracy={metrics['accuracy']:.5f}; "
        f"makro-F1={metrics['f1_macro']:.5f}; träning={duration:.2f} s",
        flush=True,
    )
    return metadata


def main():
    try:
        run_training(parse_args())
    except torch.cuda.OutOfMemoryError as error:
        raise RuntimeError(
            "GPU-minnet räckte inte. Välj en mindre --batch-size och nya utdatakataloger."
        ) from error


if __name__ == "__main__":
    main()
