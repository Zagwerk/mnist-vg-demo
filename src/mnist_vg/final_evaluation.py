"""Uttryckligt fryst sluttestprotokoll med sparade prediktioner mot upprepad inferens."""

import argparse
import hashlib
import json
import platform
import shutil
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from mnist_vg.data import (
    PROJECT_ROOT,
    _verify_archives,
    array_fingerprint,
    load_saved_training_validation,
    validate_partition,
)
from mnist_vg.evaluate import (
    error_analysis,
    metrics_from_predictions,
    predict_batches,
    save_json,
    save_validation_figures,
    select_model,
)
from mnist_vg.predict import CNNPredictor, DigitPredictor

MODEL_NAMES = ("logistic_regression", "random_forest", "svm_rbf", "cnn")
CONFIGURATION = "final_experiment_configuration.json"
LEDGER = "final_evaluation_metadata.json"


def file_digest(path: Path) -> str:
    """Beräkna filers kontrollsummor utan maskinspecifika sökvägar i protokollet."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def runtime_versions() -> dict:
    return {
        name: version(name)
        for name in (
            "numpy",
            "scipy",
            "scikit-learn",
            "joblib",
            "torch",
            "torchvision",
            "Pillow",
        )
    }


def verify_frozen_files(root: Path, configuration: dict) -> None:
    """Avvisa ändrad prediktionskod, modellfiler, metadata, uppdelningar eller beroenden."""
    for name, digest in configuration["frozen_files"].items():
        if file_digest(root / name) != digest:
            raise RuntimeError(
                f"Frozen input changed: {name}. Do not silently repeat evaluation."
            )
    if configuration["versions"] != runtime_versions():
        raise RuntimeError("Runtime versions differ from the frozen environment.")


def load_predictor(root: Path, record: dict):
    """Använd CPU för alla modeller; RF-parallellism anges uttryckligen bara för inferens."""
    if record["model"] == "cnn":
        return CNNPredictor(
            root / record["artifact"], root / record["metadata"], device="cpu"
        )
    predictor = DigitPredictor(root / record["artifact"])
    if record["model"] == "random_forest":
        predictor.pipeline["classifier"].n_jobs = 4
    return predictor


def freeze_configuration(root: Path = PROJECT_ROOT) -> dict:
    """Välj modell med valideringsdata och frys all indata innan testdata öppnas."""
    result_dir = root / "results"
    config_path = result_dir / CONFIGURATION
    if config_path.exists() or (result_dir / LEDGER).exists():
        raise FileExistsError(
            "A final protocol already exists; it must not be overwritten."
        )
    records = json.loads((result_dir / "all_model_comparison.json").read_text())
    if len(records) != 4 or {r["model"] for r in records} != set(MODEL_NAMES):
        raise ValueError("Four completed validation experiments are required.")
    data = load_saved_training_validation(root / "data/raw", result_dir)
    winner = select_model(records)["model"]
    frozen_files = {}
    models = []
    for name in MODEL_NAMES:
        record = next(r for r in records if r["model"] == name)
        if (
            record["training_samples"] != 50_000
            or record["validation_samples"] != 10_000
            or record["training_indices_sha256"]
            != array_fingerprint(data.indices.train)
            or record["split"]["validation_indices_sha256"]
            != array_fingerprint(data.indices.validation)
        ):
            raise ValueError(
                "Model training conditions differ from the saved full experiment."
            )
        artifact = (
            "models/cnn/best_cnn.pt"
            if name == "cnn"
            else f"models/classical/{name}.joblib"
        )
        metadata = (
            "models/cnn/cnn_metadata.json"
            if name == "cnn"
            else f"models/classical/{name}.metadata.json"
        )
        source_metadata = json.loads((root / metadata).read_text())
        for key in ("accuracy", "f1_macro", "training_indices_sha256"):
            if record[key] != source_metadata[key]:
                raise ValueError(
                    f"Validation/artifact metadata mismatch: {name}, {key}."
                )
        frozen = {
            key: record[key]
            for key in (
                "model",
                "training_samples",
                "validation_samples",
                "training_seconds",
                "accuracy",
                "precision_macro",
                "recall_macro",
                "f1_macro",
                "complexity",
                "training_hardware",
                "hyperparameters",
                "seed",
                "preprocessing",
            )
        }
        frozen.update(
            artifact=artifact,
            metadata=metadata,
            artifact_sha256=file_digest(root / artifact),
            artifact_size_bytes=(root / artifact).stat().st_size,
        )
        predictor = load_predictor(root, frozen)
        if name != "cnn" and predictor.pipeline["classifier"].get_params() != {
            **source_metadata["hyperparameters"],
            **({"n_jobs": 4} if name == "random_forest" else {}),
        }:
            raise ValueError(f"Loaded classifier hyperparameters differ: {name}.")
        for filename in (artifact, metadata):
            frozen_files[filename] = file_digest(root / filename)
        models.append(frozen)
    for path in sorted((root / "src/mnist_vg").glob("*.py")):
        frozen_files[str(path.relative_to(root))] = file_digest(path)
    for name in (
        "requirements.txt",
        "requirements-project.txt",
        "results/classical_split_indices.npz",
        "results/cnn_split_indices.npz",
        "results/all_model_comparison.json",
        "results/classical_experiment_metadata.json",
        "app/streamlit_app.py",
    ):
        frozen_files[name] = file_digest(root / name)
    configuration = {
        "frozen_utc": datetime.now(UTC).isoformat(),
        "selected_model": winner,
        "selection_basis": "validation macro F1, accuracy, common CPU time, name",
        "selection_reason": "Highest recorded validation macro F1; independent of all test outcomes.",
        "checkpoint_rule": "CNN minimum validation loss, restored epoch 9; no post-test checkpoint changes",
        "partition": {
            "official_train": 60_000,
            "train": 50_000,
            "validation": 10_000,
            "test": 10_000,
            "seed": 42,
            "training_indices_sha256": array_fingerprint(data.indices.train),
            "validation_indices_sha256": array_fingerprint(data.indices.validation),
        },
        "test_policy": "One planned prediction pass per model; no tuning, retraining, or model reselection using test results.",
        "prior_test_access": "Previously downloaded/loaded for integrity and structure checks. No test predictions, performance-based tuning or selection found in project/session history; independent external use cannot be proven absent.",
        "prediction_protocol": {
            "device": "cpu",
            "batch_size": 128,
            "threads": 4,
            "random_forest_workers": 4,
            "warmup": "first 32 saved validation images, never test images",
            "repetitions": 1,
            "timing": "perf_counter wall time including preprocessing/batching; excluding load, metrics and figures",
        },
        "upload_preprocessing": "Existing deterministic upload adapter unchanged; official test images bypass upload adaptation and use the exact training representation.",
        "models": models,
        "frozen_files": frozen_files,
        "versions": runtime_versions(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_model": next(
            (
                line.partition(":")[2].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            platform.processor(),
        ),
    }
    save_json(config_path, configuration)
    print(f"Frozen preferred model: {winner}; official test not loaded.", flush=True)
    return configuration


def load_official_test(root: Path) -> tuple[np.ndarray, np.ndarray]:
    """Läs enbart den officiella testdelen i originalordning utan nedladdning."""
    from torchvision.datasets import MNIST

    test = MNIST(root / "data/raw", train=False, download=False)
    images, labels = test.data.numpy(), test.targets.numpy()
    validate_partition(images, labels, 10_000)
    _verify_archives(root / "data/raw/MNIST/raw", MNIST.resources[2:])
    return images, labels


def run_final_evaluation(root: Path = PROJECT_ROOT) -> None:
    """Kör varje väntande modell en gång; färdiga sparade pass får inte köras om."""
    result_dir = root / "results"
    configuration = json.loads((result_dir / CONFIGURATION).read_text())
    verify_frozen_files(root, configuration)
    config_digest = file_digest(result_dir / CONFIGURATION)
    ledger_path = result_dir / LEDGER
    if ledger_path.exists():
        ledger = json.loads(ledger_path.read_text())
        if ledger["configuration_sha256"] != config_digest:
            raise RuntimeError("Frozen protocol hash changed.")
        if ledger["status"] == "complete":
            raise FileExistsError(
                "Test evaluation is complete. Use --report; no repeat inference is permitted."
            )
    else:
        ledger = {
            "configuration_sha256": config_digest,
            "started_utc": datetime.now(UTC).isoformat(),
            "status": "running",
            "model_passes": {},
            "selected_model": configuration["selected_model"],
            "inference_hardware": "CPU",
            "cpu_model": configuration["cpu_model"],
            "batch_size": 128,
            "threads": 4,
            "versions": runtime_versions(),
        }
        save_json(ledger_path, ledger)
    cache_dir = root / "data/final_evaluation" / config_digest
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Värm upp väntande modeller på valideringsdata innan testdata läses in.
    pending = []
    for record in configuration["models"]:
        name = record["model"]
        state = ledger["model_passes"].get(name)
        if state is not None:
            path = cache_dir / f"{name}.npy"
            if (
                state["state"] != "cached"
                or not path.is_file()
                or file_digest(path) != state["sha256"]
            ):
                raise RuntimeError(
                    f"Ambiguous or damaged previous test pass: {name}. Do not rerun automatically."
                )
        else:
            pending.append(record)
    data = load_saved_training_validation(root / "data/raw", result_dir)
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        predictors = {r["model"]: load_predictor(root, r) for r in pending}
        for predictor in predictors.values():
            predictor.predict(data.validation_images[:32])
        inputs_path = cache_dir / "test_inputs.npz"
        if inputs_path.exists():
            if file_digest(inputs_path) != ledger["test_inputs_sha256"]:
                raise RuntimeError("Cached test inputs changed.")
            with np.load(inputs_path) as saved:
                images, labels = saved["images"], saved["labels"]
        else:
            images, labels = load_official_test(root)
            np.savez_compressed(inputs_path, images=images, labels=labels)
            ledger.update(
                test_inputs_sha256=file_digest(inputs_path),
                test_samples=len(labels),
                test_images_sha256=array_fingerprint(images),
                test_labels_sha256=array_fingerprint(labels),
            )
            save_json(ledger_path, ledger)
        for record in pending:
            name = record["model"]
            ledger["model_passes"][name] = {
                "state": "started",
                "started_utc": datetime.now(UTC).isoformat(),
            }
            save_json(ledger_path, ledger)
            print(f"One frozen test pass: {name}", flush=True)
            started = perf_counter()
            predictions = predict_batches(predictors[name], images, batch_size=128)
            seconds = perf_counter() - started
            error_analysis(labels, predictions)
            path = cache_dir / f"{name}.npy"
            with path.open("xb") as stream:
                np.save(stream, predictions, allow_pickle=False)
            ledger["model_passes"][name].update(
                state="cached", prediction_seconds=seconds, sha256=file_digest(path)
            )
            save_json(ledger_path, ledger)
    frame = pd.DataFrame(
        {"official_test_index": np.arange(len(labels)), "true_digit": labels}
    )
    for name in MODEL_NAMES:
        frame[name] = np.load(cache_dir / f"{name}.npy", allow_pickle=False)
    frame.to_csv(result_dir / "final_test_predictions.csv", index=False)
    ledger.update(
        status="complete",
        finished_utc=datetime.now(UTC).isoformat(),
        prediction_table_sha256=file_digest(result_dir / "final_test_predictions.csv"),
    )
    save_json(ledger_path, ledger)
    write_final_reports(root)


def write_final_reports(root: Path = PROJECT_ROOT) -> list[dict]:
    """Återskapa mått och rapporter från sparade prediktioner utan att anropa modeller."""
    result_dir = root / "results"
    configuration = json.loads((result_dir / CONFIGURATION).read_text())
    ledger = json.loads((result_dir / LEDGER).read_text())
    if ledger["status"] != "complete" or ledger["configuration_sha256"] != file_digest(
        result_dir / CONFIGURATION
    ):
        raise RuntimeError(
            "Completed prediction passes and the original frozen protocol are required."
        )
    if (
        file_digest(result_dir / "final_test_predictions.csv")
        != ledger["prediction_table_sha256"]
    ):
        raise RuntimeError("Saved prediction table changed.")
    frame = pd.read_csv(result_dir / "final_test_predictions.csv")
    labels = frame.true_digit.to_numpy()
    if len(frame) != 10_000 or not np.array_equal(
        frame.official_test_index, np.arange(10_000)
    ):
        raise ValueError("Expected 10000 original ordered test indices.")
    records = []
    for original in configuration["models"]:
        name = original["model"]
        predictions = frame[name].to_numpy()
        metrics = metrics_from_predictions(
            labels,
            predictions,
            partition="test",
            prediction_seconds=ledger["model_passes"][name]["prediction_seconds"],
        )
        analysis = error_analysis(labels, predictions)
        for row in analysis["per_class"]:
            row["error_rate"] = (
                row["errors"] / row["samples"] if row["samples"] else 0.0
            )
        records.append(
            {
                "model": name,
                "validation_accuracy": original["accuracy"],
                "validation_f1_macro": original["f1_macro"],
                "training_seconds": original["training_seconds"],
                "training_samples": original["training_samples"],
                "training_hardware": original["training_hardware"],
                "hyperparameters": original["hyperparameters"],
                "preprocessing": original["preprocessing"],
                "complexity": original["complexity"],
                "artifact_size_bytes": original["artifact_size_bytes"],
                "selected_before_test": name == configuration["selected_model"],
                "inference_hardware": "CPU",
                "error_analysis": analysis,
                **metrics,
            }
        )
    save_json(result_dir / "final_test_results.json", records)
    columns = [
        "model",
        "validation_accuracy",
        "validation_f1_macro",
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "f1_weighted",
        "training_seconds",
        "prediction_seconds",
        "training_samples",
        "test_samples",
        "training_hardware",
        "inference_hardware",
        "artifact_size_bytes",
    ]
    pd.DataFrame(records)[columns].to_csv(
        result_dir / "final_test_results.csv", index=False
    )
    disagreements = []
    for name in MODEL_NAMES[:-1]:
        classical, cnn = frame[name].to_numpy(), frame.cnn.to_numpy()
        disagreements.append(
            {
                "classical_model": name,
                "different_predictions": int((classical != cnn).sum()),
                "cnn_correct_classical_wrong": int(
                    ((cnn == labels) & (classical != labels)).sum()
                ),
                "classical_correct_cnn_wrong": int(
                    ((cnn != labels) & (classical == labels)).sum()
                ),
                "both_wrong": int(((cnn != labels) & (classical != labels)).sum()),
            }
        )
    save_json(result_dir / "final_model_disagreements.json", disagreements)
    cache_dir = root / "data/final_evaluation" / ledger["configuration_sha256"]
    inputs_path = cache_dir / "test_inputs.npz"
    if inputs_path.is_file():
        if file_digest(inputs_path) != ledger["test_inputs_sha256"]:
            raise RuntimeError("Cached test images changed; keep the existing figures.")
        with np.load(inputs_path) as saved:
            images = saved["images"]
        for record in records:
            name = record["model"]
            save_validation_figures(
                record,
                images,
                labels,
                frame[name].to_numpy(),
                f"final_{name}",
                result_dir / "figures",
                partition="test",
            )
        selected = configuration["selected_model"]
        shutil.copyfile(
            result_dir / f"figures/final_{selected}_test_errors.png",
            result_dir / "figures/final_misclassified_examples.png",
        )
        differences = np.flatnonzero(frame.svm_rbf.to_numpy() != frame.cnn.to_numpy())[
            :16
        ]
        fig, axes = plt.subplots(2, 8, figsize=(13, 4))
        for ax in axes.flat:
            ax.axis("off")
        for i, ax in zip(differences, axes.flat):
            ax.imshow(images[i], cmap="gray", vmin=0, vmax=255)
            ax.set_title(
                f"Sant {labels[i]}\nSVM {frame.svm_rbf.iloc[i]}, CNN {frame.cnn.iloc[i]}",
                fontsize=9,
            )
        fig.suptitle("Test: första 16 oenigheter mellan SVM och CNN")
        fig.tight_layout()
        fig.savefig(result_dir / "figures/final_model_disagreements.png", dpi=140)
        plt.close(fig)
    lines = [
        "# Slutlig testutvärdering",
        "",
        (
            f"Före testet låstes **{configuration['selected_model']}** som föredragen modell "
            "utifrån valideringsmakro-F1. Valet ändras inte av testresultat. Alla fyra "
            "sparade modeller gjorde en planerad testpassering vardera, utan träning. "
            "Testpartitionen behöll originalordning och förbehandlingen från träningen."
        ),
        "",
        (
            "Testfilerna hade tidigare laddats för integritetskontroller, men inte "
            "använts för prestandabaserat modellval enligt granskad projekthistorik. "
            "Det är denna separation som stöder slutlig utvärdering; frånvaro av extern "
            "användning utanför projektet kan inte bevisas."
        ),
        "",
        "| Modell | Val accuracy | Val makro-F1 | Test accuracy | Test makro-F1 | Träning (s) | Testinferens (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in records:
        lines.append(
            f"| {r['model']} | {r['validation_accuracy']:.5f} | {r['validation_f1_macro']:.5f} | "
            f"{r['accuracy']:.5f} | {r['f1_macro']:.5f} | {r['training_seconds']:.3f} | {r['prediction_seconds']:.3f} |"
        )
    lines += [
        "",
        (
            "Samtliga testtider gäller 10 000 bilder på samma CPU, batch 128 och "
            "fyra trådar/arbetare, inklusive förbehandling men utan laddning, mått eller "
            "figurer. Uppvärmning använde endast 32 valideringsbilder. Tiderna är en "
            "enskild mätning, inte en generell latensgaranti. CNN-träning skedde på GPU "
            "och inkluderar validering/checkpoints; klassiska träningstider gäller CPU-fit. "
            "De är inte en kontrollerad jämförelse av beräkningseffektivitet."
        ),
        "",
        "## Felanalys",
        "",
    ]
    for r in records:
        hardest = sorted(r["error_analysis"]["per_class"], key=lambda c: c["recall"])[
            :3
        ]
        lines += [
            f"### {r['model']}",
            "",
            f"Totalt {r['error_analysis']['total_errors']} fel. Lägst recall: "
            + ", ".join(
                f"{c['digit']} ({c['recall']:.4f}, felandel {c['error_rate']:.4f})"
                for c in hardest
            )
            + ".",
            "",
            "Vanligaste riktade förväxlingar: "
            + ", ".join(
                f"{p['true']}→{p['predicted']} ({p['count']})"
                for p in r["error_analysis"]["confused_pairs"][:5]
            )
            + ".",
            "",
            f"![Testmatris](figures/final_{r['model']}_confusion_matrix.png)",
            "",
            f"![Testfel](figures/final_{r['model']}_test_errors.png)",
            "",
        ]
    lines += [
        "## Modellernas oenigheter",
        "",
        "| Klassisk modell | Olika svar mot CNN | CNN rätt, klassisk fel | Klassisk rätt, CNN fel | Båda fel |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in disagreements:
        lines.append(
            f"| {row['classical_model']} | {row['different_predictions']} | {row['cnn_correct_classical_wrong']} | "
            f"{row['classical_correct_cnn_wrong']} | {row['both_wrong']} |"
        )
    lines += [
        "",
        "![Oenigheter](figures/final_model_disagreements.png)",
        "",
        (
            "Gallerier visar de första 16 relevanta bilderna i fast ordning och är "
            "inte slumpmässigt representativa. Öglor, lutning och strecktjocklek "
            "är möjliga visuella förklaringar, inte fastställda orsaker. Inga etiketter "
            "har omklassificerats. Testanalysen leder inte till modell- eller "
            "förbehandlingsändringar."
        ),
        "",
        "## Tolkning",
        "",
        (
            "Logistisk regression ger en snabb linjär baslinje. Random Forest och "
            "RBF-SVM kan modellera icke-linjära mönster; skogen kan vara stor och "
            "SVM:s stödvektorer kan göra inferens dyr. CNN utnyttjar lokal geometri "
            "och delade konvolutionsvikter. Fördelar i detta standardiserade dataset "
            "innebär inte automatiskt bättre svar på fotografier eller okänd handstil."
        ),
        "",
        (
            "En enda tränings-/valideringsuppdelning och återkommande experiment "
            "kan ge optimistisk validering. Skribentseparation har inte verifierats. "
            "Över- eller underanpassning måste bedömas med flera belägg; träningskurvor "
            "för CNN finns i CNN-rapporten. Inga statistiska signifikanstester har utförts. "
            "Alla framtida förändringar kräver en ny, oberoende utvärderingsplan, inte "
            "trimning mot detta testset."
        ),
        "",
    ]
    (result_dir / "final_evaluation_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--freeze", action="store_true")
    action.add_argument("--run", action="store_true")
    action.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        freeze_configuration()
    elif args.run:
        run_final_evaluation()
    else:
        write_final_reports()


if __name__ == "__main__":
    main()
