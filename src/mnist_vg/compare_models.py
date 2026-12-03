"""Jämför sparade valideringsresultat och tidsmät alla fyra modeller på CPU."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from mnist_vg.data import (
    PROJECT_ROOT,
    array_fingerprint,
    load_saved_training_validation,
)
from mnist_vg.evaluate import predict_batches, save_json, select_model
from mnist_vg.predict import CNNPredictor, DigitPredictor


def benchmark_cpu(
    predictor,
    images: np.ndarray,
    repeats: int = 3,
    single_repeats: int = 20,
    batch_size: int = 128,
) -> dict:
    """Värm upp och tidsmät samma rådata; ta med omvandling men inte modellinläsning."""
    predictor.predict(images[:batch_size])
    batch_times = []
    for _ in range(repeats):
        started = perf_counter()
        predict_batches(predictor, images, batch_size=batch_size)
        batch_times.append(perf_counter() - started)
    single_times = []
    for i in range(single_repeats):
        started = perf_counter()
        predictor.predict(images[i % len(images)])
        single_times.append(1000 * (perf_counter() - started))
    return {
        "cpu_batch_seconds_median": float(np.median(batch_times)),
        "cpu_single_ms_median": float(np.median(single_times)),
        "cpu_single_ms_p95": float(np.percentile(single_times, 95)),
        "batch_measurements_seconds": batch_times,
        "single_measurements_ms": single_times,
        "samples": len(images),
        "batch_size": batch_size,
        "repeats": repeats,
        "single_repeats": single_repeats,
        "warmup_samples": min(batch_size, len(images)),
        "hardware": "CPU",
        "threads": 4,
        "note": "Warm models, preprocessing included; no loading/UI/network; descriptive local measurements.",
    }


def write_report(records: list[dict], root: Path) -> None:
    """Tolka uppmätta kurvor, valideringsfel och CPU-/GPU-tider sakligt."""
    cnn = next(r for r in records if r["model"] == "cnn")
    selected = select_model(records)
    history = pd.read_csv(root / "cnn_training_history.csv")
    first, last = history.iloc[0], history.iloc[-1]
    best = history.loc[history.epoch == cnn["best_epoch"]].iloc[0]
    lines = [
        "# CNN-experiment – milstolpe 4",
        "",
        (
            "CNN är ett kompletterande experiment. De tre obligatoriska klassiska modellerna "
            "och deras ursprungliga resultat är bevarade. Alla modeller använder samma sparade "
            "50 000 träningsbilder och 10 000 valideringsbilder. Testpartitionen har inte laddats "
            "eller använts i denna milstolpe."
        ),
        "",
        "## Arkitektur och metod",
        "",
        (
            "Indata [N,1,28,28] skalas en gång från uint8/0–255 till float32/0–1. "
            "Två block med Conv2d(3×3, padding 1), ReLU och MaxPool2d(2) använder "
            "32 respektive 64 kanaler. Efter 7×7-kartan följer Flatten, Linear(3136,128), "
            "ReLU, Dropout(0,3) och Linear(128,10). Utdata är råa logits. "
            "CrossEntropyLoss får inte föregås av softmax. Vid visning av klassestimat "
            "används softmax en gång; kalibrering är inte verifierad."
        ),
        "",
        (
            f"Antal träningsbara parametrar: **{cnn['trainable_parameters']}**. "
            "Konvolution delar vikter över bildytan och utnyttjar lokal geometri. "
            "De klassiska modellerna ser 784 utplattade pixlar utan uttrycklig lokal struktur."
        ),
        "",
        (
            f"Träning: **{cnn['gpu']}**, CUDA {cnn['cuda_runtime']}, PyTorch {cnn['torch_version']}. "
            f"Adam, lr={cnn['hyperparameters']['learning_rate']}, batch={cnn['hyperparameters']['batch_size']}, "
            f"frö={cnn['seed']}, patience={cnn['hyperparameters']['patience']}. "
            f"{cnn['epochs_completed']} epoker genomfördes på {cnn['training_seconds']:.3f} sekunder. "
            "Tiden omfattar tränings- och valideringspass, checkpointskrivning och historik, "
            "men inte dataladdning eller slutlig rapportering. CUDA synkroniserades vid mätgränser."
        ),
        "",
        (
            "Dataladdaren använder förberedda CPU-tensorer, num_workers=0 och sidlåst minne "
            "för CUDA. Överföringar är non-blocking. Inga stokastiska bildaugmenteringar "
            "eller mixed precision används. Deterministiska PyTorch-algoritmer och "
            "cuDNN-inställningar är aktiverade; CUBLAS_WORKSPACE_CONFIG=:4096:8. "
            "Identiska resultat mellan andra hårdvaror eller biblioteksversioner garanteras inte."
        ),
        "",
        "## Checkpoint och inlärningskurvor",
        "",
        (
            f"Lägst valideringsförlust uppnåddes vid epok **{cnn['best_epoch']}** "
            f"({cnn['best_validation_loss']:.5f}). Den checkpointen återställdes och utvärderades. "
            "Urvalsregeln bestämdes före träning: checkpoint efter förlust, jämförelse mellan "
            "modeller efter den återställda checkpointens makro-F1."
        ),
        "",
        (
            f"Träningsförlust: {first.train_loss:.5f} → {last.train_loss:.5f}; "
            f"valideringsförlust: {first.validation_loss:.5f} → {last.validation_loss:.5f}. "
            f"Vid vald epok var träningsaccuracy {best.train_accuracy:.5f} och "
            f"valideringsaccuracy {best.validation_accuracy:.5f}."
        ),
        "",
        (
            "Träningsmåtten mäts medan vikterna ändras och dropout är aktivt. Valideringen "
            "mäts med fasta vikter och eval-läge. Nivåskillnaden är därför inte en direkt "
            "uppskattning av överanpassning. Träningsförlusten sjunker, medan valideringsförlusten "
            "planar ut och varierar. Epoker efter den valda checkpointen har högre "
            "valideringsförlust; detta stöder att ytterligare träning inte självklart hjälper "
            "enligt förlustmåttet. Modellen visar inte tydlig grov underanpassning. "
            "Dropout och tidig stoppning begränsar flexibiliteten/träningstiden, men deras "
            "enskilda effekt är inte fastställd utan kontrollerade jämförelser."
        ),
        "",
        (
            f"Sista epokens makro-F1 var {last.validation_f1_macro:.5f}, jämfört med "
            f"{cnn['f1_macro']:.5f} för vald checkpoint. Skillnaden ändrar inte den förutbestämda "
            "checkpointregeln. Förlust tar även hänsyn till sannolikhetsfördelningen, "
            "medan makro-F1 bygger på de valda klasserna."
        ),
        "",
    ]
    for name in [
        "cnn_training_validation_loss",
        "cnn_training_validation_accuracy",
        "cnn_validation_macro_f1",
    ]:
        lines += [f"![Träningshistorik](figures/{name}.png)", ""]
    lines += [
        "## Jämförelse",
        "",
        "| Modell | Accuracy | Makro-F1 | Träning (s) | Träningshårdvara | Modellstorlek (MiB) | CPU, en bild median (ms) |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: |",
    ]
    for r in records:
        lines.append(
            f"| {r['model']} | {r['accuracy']:.5f} | {r['f1_macro']:.5f} | "
            f"{r['training_seconds']:.3f} | {r['training_hardware']} | "
            f"{r['artifact_size_bytes'] / 1024**2:.3f} | {r['cpu_single_ms_median']:.3f} |"
        )
    lines += [
        "",
        (
            f"Högst valideringsmakro-F1: **{selected['model']}**. "
            "Standardvalet i appen följer denna regel, inte modellens nyhetsvärde. "
            "Vid lika makro-F1 används accuracy, därefter jämförbar CPU-batchtid och "
            "modellnamn. CNN:s högre uppmätta valideringsresultat ger ett skäl för "
            "den extra komplexiteten i detta experiment, men är ingen garanti på egna bilder."
        ),
        "",
        (
            "Träningstid på GPU får inte jämföras med CPU-träning som en kontrollerad "
            "jämförelse av algoritmisk effektivitet. CNN-tiden omfattar även validering och "
            "checkpoints; de klassiska tiderna omfattar enbart pipeline-fit. Klassiska träningstider återanvänds; "
            "inga klassiska modeller tränades om. Originalens kompletta valideringstider "
            "sparas med angiven enhet. En separat CPU-mätning använder samma första "
            "1 000 sparade valideringsbilder, batchstorlek 128, tre upprepningar efter "
            "uppvärmning och fyra trådar/arbetare för alla modeller. Enbildsmåttet "
            "bygger på 20 anrop. Förbehandling ingår, modelladdning och UI ingår inte. "
            "Detta är lokala beskrivande mätningar; varm cache och systembelastning påverkar dem."
        ),
        "",
        "## CNN:s valideringsfel",
        "",
        f"Totalt **{cnn['error_analysis']['total_errors']} fel**. Lägst recall: "
        + ", ".join(
            f"{c['digit']} ({c['recall']:.4f})"
            for c in sorted(
                cnn["error_analysis"]["per_class"], key=lambda c: c["recall"]
            )[:3]
        )
        + ".",
        "",
        "Vanligaste förväxlingar: "
        + ", ".join(
            f"{p['true']}→{p['predicted']} ({p['count']})"
            for p in cnn["error_analysis"]["confused_pairs"][:5]
        )
        + ".",
        "",
        "![CNN-förväxlingsmatris](figures/cnn_confusion_matrix.png)",
        "",
        "![CNN-felbilder](figures/cnn_validation_errors.png)",
        "",
        (
            "Felgalleriet innehåller de första 16 felen i fast ordning. Liknande öglor, "
            "lutning och ovanliga streck kan vara visuella förklaringar, men har inte "
            "isolerats som orsaker. Inga felaktiga etiketter har fastställts."
        ),
        "",
        "## Inferens, begränsningar och nästa steg",
        "",
        (
            "Endast state_dict sparas i models/cnn/best_cnn.pt. Arkitektur, "
            "förbehandling, kontrollsumma och träningskonfiguration finns i "
            "models/cnn/cnn_metadata.json. Laddning använder weights_only=True och "
            "map_location; både CPU och träningsenheten har verifierats. Streamlit "
            "använder CPU och eval/inference_mode, återanvänder samma bildanpassning "
            "som de klassiska modellerna och tränar aldrig vid start."
        ),
        "",
        (
            "En enda valideringsuppdelning kan ge optimistiskt modellval efter upprepade "
            "experiment. Skribentseparation har inte verifierats. Prestanda på nya "
            "fotografier eller annan handstil är inte uppmätt. Nästa milstolpe låser "
            "modell- och förbehandlingsbeslut, utvärderar slutligt på testpartitionen "
            "och färdigställer kursrapporten. Inga testmått finns i denna rapport."
        ),
        "",
    ]
    (root / "cnn_experiment_report.md").write_text("\n".join(lines), encoding="utf-8")


def compare_all(
    results_dir: Path = PROJECT_ROOT / "results",
    model_root: Path = PROJECT_ROOT / "models",
) -> list[dict]:
    """Bevara klassiska modellposter och spara en separat jämförelse av fyra modeller."""
    comparison = results_dir / "all_model_comparison.json"
    if comparison.exists():
        raise FileExistsError(
            "Four-model comparison already exists; choose new output locations."
        )
    classical = json.loads(
        (results_dir / "classical_model_comparison.json").read_text()
    )
    cnn = json.loads((model_root / "cnn/cnn_metadata.json").read_text())
    if cnn["status"] != "complete" or cnn["fast"]:
        raise ValueError("A complete full-training CNN is required.")
    for record in classical:
        if (
            record["training_indices_sha256"] != cnn["training_indices_sha256"]
            or record["split"]["validation_indices_sha256"]
            != cnn["split"]["validation_indices_sha256"]
        ):
            raise ValueError(
                "Models do not share the same training/validation examples."
            )
    data = load_saved_training_validation(results_dir=results_dir)
    images = data.validation_images[:1000]
    records = []
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        for original in [*classical, cnn]:
            record = dict(original)
            name = record["model"]
            if name == "cnn":
                predictor = CNNPredictor(
                    model_root / "cnn/best_cnn.pt",
                    model_root / "cnn/cnn_metadata.json",
                    device="cpu",
                )
                record["training_hardware"] = cnn["gpu"]
                record["validation_hardware"] = cnn["device"]
                record["complexity"] = (
                    f"{cnn['trainable_parameters']} trainable parameters"
                )
            else:
                predictor = DigitPredictor(model_root / "classical" / f"{name}.joblib")
                classifier = predictor.pipeline["classifier"]
                if hasattr(classifier, "n_jobs"):
                    classifier.n_jobs = 4
                record["training_hardware"] = "CPU"
                record["validation_hardware"] = "CPU"
                if name == "logistic_regression":
                    record["complexity"] = (
                        f"{classifier.coef_.size + classifier.intercept_.size} coefficients/biases"
                    )
                elif name == "random_forest":
                    record["complexity"] = (
                        f"{len(classifier.estimators_)} trees, {sum(t.tree_.node_count for t in classifier.estimators_)} nodes"
                    )
                else:
                    record["complexity"] = (
                        f"{classifier.n_support_.sum()} support vectors"
                    )
            expected = pd.read_csv(
                results_dir / f"{name}_validation_predictions.csv"
            ).predicted_digit.to_numpy()[:1000]
            np.testing.assert_array_equal(predictor.predict(images), expected)
            print(f"CPU-mätning: {name}", flush=True)
            benchmark = benchmark_cpu(predictor, images)
            record.update(
                **{k: v for k, v in benchmark.items() if k.startswith("cpu_")},
                cpu_benchmark=benchmark,
            )
            record["selection_prediction_seconds"] = benchmark[
                "cpu_batch_seconds_median"
            ]
            records.append(record)
    save_json(comparison, records)
    columns = [
        "model",
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "training_seconds",
        "prediction_seconds",
        "training_hardware",
        "validation_hardware",
        "artifact_size_bytes",
        "complexity",
        "cpu_batch_seconds_median",
        "cpu_single_ms_median",
        "cpu_single_ms_p95",
    ]
    pd.DataFrame(records)[columns].to_csv(
        results_dir / "all_model_comparison.csv", index=False
    )
    save_json(
        results_dir / "all_model_benchmark_metadata.json",
        {
            "validation_indices_sha256": array_fingerprint(
                data.indices.validation[:1000]
            ),
            "samples": 1000,
            "seed_of_original_split": 42,
            "batch_size": 128,
            "threads": 4,
            "repeats": 3,
            "single_repeats": 20,
            "test_evaluated": False,
        },
    )
    write_report(records, results_dir)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--model-root", type=Path, default=PROJECT_ROOT / "models")
    args = parser.parse_args()
    compare_all(args.results_dir, args.model_root)
