"""Streamlit-integration med verkliga betrodda modeller och uppladdningar i minnet.

AppTest styr inte operativsystemets filväljare. Ersätt bara uppladdningskomponenten
med kontrollerade bytes i minnet; använd verklig avkodning och prediktion.
Rittester matar in v2-komponentens tillstånd; AppTest kör inte ritytans JavaScript.
Hoppa över modellberoende kontroller i en projektkopia som enbart har källkod.
"""

import base64
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
import streamlit as st
from PIL import Image, ImageDraw
from sklearn.pipeline import Pipeline
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = all(
    (ROOT / "models/classical" / f"{name}.joblib").is_file()
    for name in ("logistic_regression", "random_forest", "svm_rbf")
)


@pytest.fixture(autouse=True)
def clear_app_caches():
    st.cache_resource.clear()
    st.cache_data.clear()
    yield
    st.cache_resource.clear()
    st.cache_data.clear()


def forbid_training(*args, **kwargs):
    raise AssertionError("The application must never train a pipeline.")


def app():
    return AppTest.from_file(ROOT / "app/streamlit_app.py", default_timeout=20)


@pytest.mark.skipif(
    not ARTIFACTS, reason="Trusted saved model artifacts are not available."
)
def test_app_startup_model_selection_and_no_training(monkeypatch):
    monkeypatch.setattr(Pipeline, "fit", forbid_training)
    import torchvision.datasets

    monkeypatch.setattr(torchvision.datasets, "MNIST", forbid_training)
    at = app().run()
    assert not at.exception and not at.error
    from mnist_vg.evaluate import select_model
    from mnist_vg.predict import available_cnn, available_models

    records = available_models(
        ROOT / "results/classical_model_comparison.json", ROOT / "models/classical"
    )
    cnn = available_cnn(
        ROOT / "models/cnn/cnn_metadata.json", ROOT / "models/cnn/best_cnn.pt", records
    )
    assert (
        at.selectbox[0].value
        == select_model([*records, cnn] if cnn else records)["model"]
    )
    assert len(at.dataframe) == 2
    for name in ("logistic_regression", "random_forest", "svm_rbf"):
        at.selectbox[0].select(name).run()
        assert not at.exception and not at.error
        assert at.selectbox[0].value == name


@pytest.mark.skipif(
    not ARTIFACTS, reason="Trusted saved model artifacts are not available."
)
def test_uploaded_digit_prediction_and_score_types(monkeypatch):
    monkeypatch.setattr(Pipeline, "fit", forbid_training)
    image = Image.new("L", (120, 160), 255)
    ImageDraw.Draw(image).line([(30, 30), (90, 30), (48, 130)], fill=0, width=9)
    stream = BytesIO()
    image.save(stream, format="PNG")
    monkeypatch.setattr(
        st,
        "file_uploader",
        lambda *args, **kwargs: SimpleNamespace(getvalue=lambda: stream.getvalue()),
    )
    at = app().run()
    at.selectbox[0].select("svm_rbf").run()
    assert not at.exception and not at.error
    assert "Modellen tror att siffran är:" in at.success[0].value
    next(c for c in at.checkbox if c.label == "Visa modellpoäng").check().run()
    assert not at.exception
    assert any("Okalibrerade beslutspoäng" in c.value for c in at.caption)
    at.selectbox[0].select("logistic_regression").run()
    assert not at.exception
    assert any("Sannolikhetsestimat" in c.value for c in at.caption)


@pytest.mark.skipif(
    not ARTIFACTS, reason="Trusted saved model artifacts are not available."
)
@pytest.mark.parametrize("payload", [b"invalid image", None])
def test_bad_uploads_show_swedish_warning(monkeypatch, payload):
    if payload is None:
        stream = BytesIO()
        Image.new("L", (100, 100), 255).save(stream, format="PNG")
        payload = stream.getvalue()
    monkeypatch.setattr(
        st,
        "file_uploader",
        lambda *args, **kwargs: SimpleNamespace(getvalue=lambda: payload),
    )
    at = app().run()
    assert not at.exception and not at.error
    assert at.warning
    assert not at.success


def test_missing_artifacts_show_recovery_instruction(monkeypatch):
    import mnist_vg.predict

    monkeypatch.setattr(mnist_vg.predict, "available_models", lambda *args: [])
    at = app().run()
    assert not at.exception
    assert at.error
    assert any("tränar eller hämtar inte" in message.value for message in at.info)


@pytest.mark.skipif(
    not ARTIFACTS, reason="Trusted saved model artifacts are not available."
)
def test_model_loading_error_is_presented_without_crash(monkeypatch):
    import mnist_vg.predict

    def unavailable(*args, **kwargs):
        raise mnist_vg.predict.ModelLoadError("Modellen kunde inte laddas.")

    monkeypatch.setattr(mnist_vg.predict, "DigitPredictor", unavailable)
    at = app().run()
    at.selectbox[0].select("logistic_regression").run()
    assert not at.exception
    assert any("kunde inte laddas" in message.value for message in at.error)
    assert any("annan modell" in message.value for message in at.info)


CNN_ARTIFACTS = (ROOT / "models/cnn/best_cnn.pt").is_file()


@pytest.mark.skipif(
    not CNN_ARTIFACTS or not ARTIFACTS,
    reason="Full CNN/classical artifacts unavailable.",
)
def test_cnn_upload_cpu_inference_and_history_without_training(monkeypatch):
    import torch

    import mnist_vg.train_cnn

    monkeypatch.setattr(Pipeline, "fit", forbid_training)
    monkeypatch.setattr(mnist_vg.train_cnn, "fit_cnn", forbid_training)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    image = Image.new("L", (100, 100), 255)
    ImageDraw.Draw(image).line([(20, 20), (75, 20), (40, 80)], fill=0, width=6)
    stream = BytesIO()
    image.save(stream, format="PNG")
    monkeypatch.setattr(
        st,
        "file_uploader",
        lambda *args, **kwargs: SimpleNamespace(getvalue=lambda: stream.getvalue()),
    )
    at = app().run()
    at.selectbox[0].select("cnn").run()
    assert not at.exception and not at.error
    assert at.success
    assert any("Sannolikhetsestimat" in c.value for c in at.caption)
    assert any(tab.label == "CNN-träning" for tab in at.tabs)
    assert len(at.dataframe[0].value) == 4
    assert any("vald epok" in m.value for m in at.markdown)


@pytest.mark.skipif(not ARTIFACTS, reason="Trusted classical artifacts unavailable.")
def test_classical_app_still_works_when_cnn_unavailable(monkeypatch):
    import mnist_vg.predict

    monkeypatch.setattr(mnist_vg.predict, "available_cnn", lambda *args: None)
    at = app().run()
    assert not at.exception and not at.error
    assert "cnn" not in at.selectbox[0].options
    assert at.selectbox[0].value == "svm_rbf"


@pytest.mark.skipif(not ARTIFACTS, reason="Trusted classical artifacts unavailable.")
def test_optional_comparison_can_be_corrupt_without_breaking_app(monkeypatch):
    original_read = Path.read_text

    def read(path, *args, **kwargs):
        if path.name == "all_model_comparison.json":
            return "invalid JSON"
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    at = app().run()
    assert not at.exception and not at.error
    assert at.warning
    assert at.selectbox


@pytest.mark.skipif(
    not CNN_ARTIFACTS or not ARTIFACTS, reason="Trusted model artifacts unavailable."
)
def test_ui_reruns_reuse_loaded_models(monkeypatch):
    import mnist_vg.predict

    counts = {"cnn": 0, "classical": 0}
    original_cnn = mnist_vg.predict.CNNPredictor
    original_classical = mnist_vg.predict.DigitPredictor

    class CountingCNN(original_cnn):
        def __init__(self, *args, **kwargs):
            counts["cnn"] += 1
            super().__init__(*args, **kwargs)

    class CountingClassical(original_classical):
        def __init__(self, *args, **kwargs):
            counts["classical"] += 1
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(mnist_vg.predict, "CNNPredictor", CountingCNN)
    monkeypatch.setattr(mnist_vg.predict, "DigitPredictor", CountingClassical)
    at = app().run()
    at.selectbox[0].select("random_forest").run()
    before = counts.copy()
    at.run()
    at.selectbox[0].select("cnn").run()
    at.selectbox[0].select("random_forest").run()
    assert not at.exception and not at.error
    assert counts == before


@pytest.mark.skipif(not ARTIFACTS, reason="Trusted model artifacts unavailable.")
def test_optional_figures_can_be_missing(monkeypatch):
    original = Path.is_file

    def is_file(path):
        if path.parent.name == "figures":
            return False
        return original(path)

    monkeypatch.setattr(Path, "is_file", is_file)
    at = app().run()
    assert not at.exception and not at.error
    assert any("saknas" in message.value for message in at.info)


def drawing_value(*, blank=False, submitted=True):
    """Representera v2-komponentens webbläsarskapade PNG-tillstånd i AppTest."""
    image = Image.new("RGB", (280, 280), "white")
    if not blank:
        ImageDraw.Draw(image).line(
            [(65, 60), (210, 60), (110, 225)], fill="black", width=16
        )
    stream = BytesIO()
    image.save(stream, format="PNG")
    return {
        "image": "data:image/png;base64,"
        + base64.b64encode(stream.getvalue()).decode(),
        "submitted": submitted,
    }


@pytest.mark.skipif(
    not ARTIFACTS or not CNN_ARTIFACTS, reason="Trusted model artifacts unavailable."
)
def test_drawing_submission_all_models_and_same_preprocessing(monkeypatch):
    import numpy as np

    import mnist_vg.final_evaluation
    import mnist_vg.preprocessing
    import mnist_vg.train_cnn
    from mnist_vg.predict import CNNPredictor, DigitPredictor

    monkeypatch.setattr(Pipeline, "fit", forbid_training)
    monkeypatch.setattr(mnist_vg.train_cnn, "fit_cnn", forbid_training)
    monkeypatch.setattr(
        mnist_vg.final_evaluation, "run_final_evaluation", forbid_training
    )
    value = drawing_value()
    png = base64.b64decode(value["image"].split(",", 1)[1])
    original_preprocess = mnist_vg.preprocessing.preprocess_uploaded_image
    expected = original_preprocess(mnist_vg.preprocessing.load_uploaded_image(png))
    seen = []

    def capture(*args, **kwargs):
        result = original_preprocess(*args, **kwargs)
        seen.append(result)
        return result

    monkeypatch.setattr(mnist_vg.preprocessing, "preprocess_uploaded_image", capture)
    at = app().run()
    at.segmented_control(key="input_method").set_value("Rita en siffra").run()
    assert not at.exception and not at.error and not at.success
    assert at.get("bidi_component")
    at.session_state["digit_drawing"] = {"value": value}
    at.run()
    for name in ("logistic_regression", "random_forest", "svm_rbf", "cnn"):
        at.selectbox(key="model_choice").select(name).run()
        assert not at.exception and not at.error
        assert seen and np.array_equal(seen[-1], expected)
        predictor = (
            CNNPredictor(
                ROOT / "models/cnn/best_cnn.pt", ROOT / "models/cnn/cnn_metadata.json"
            )
            if name == "cnn"
            else DigitPredictor(ROOT / f"models/classical/{name}.joblib")
        )
        label = int(predictor.predict(expected)[0])
        assert at.success[0].value == f"Modellen tror att siffran är: {label}"
        assert not any("MNIST-formaterad" in item.label for item in at.checkbox)


@pytest.mark.skipif(not ARTIFACTS, reason="Trusted model artifacts unavailable.")
def test_drawing_edit_and_clear_remove_prediction_without_inference(monkeypatch):
    import mnist_vg.predict

    at = app().run()
    at.segmented_control(key="input_method").set_value("Rita en siffra").run()
    at.session_state["digit_drawing"] = {"value": drawing_value()}
    at.run()
    assert at.success
    monkeypatch.setattr(mnist_vg.predict.DigitPredictor, "predict", forbid_training)
    monkeypatch.setattr(mnist_vg.predict.CNNPredictor, "predict", forbid_training)
    for value in (drawing_value(submitted=False), {"image": None, "submitted": False}):
        at.session_state["digit_drawing"] = {"value": value}
        at.run()
        assert not at.exception and not at.error and not at.success and not at.warning


@pytest.mark.skipif(not ARTIFACTS, reason="Trusted model artifacts unavailable.")
@pytest.mark.parametrize(
    "value",
    [
        drawing_value(blank=True),
        {"image": "data:image/png;base64,broken!", "submitted": True},
        {"image": "data:image/jpeg;base64,AAAA", "submitted": True},
    ],
)
def test_blank_or_invalid_drawing_shows_warning(value):
    at = app().run()
    at.segmented_control(key="input_method").set_value("Rita en siffra").run()
    at.session_state["digit_drawing"] = {"value": value}
    at.run()
    assert not at.exception and not at.error and not at.success
    assert at.warning


@pytest.mark.skipif(not ARTIFACTS, reason="Trusted model artifacts unavailable.")
def test_switch_from_drawing_back_to_upload(monkeypatch):
    value = drawing_value()
    png = base64.b64decode(value["image"].split(",", 1)[1])
    monkeypatch.setattr(
        st,
        "file_uploader",
        lambda *args, **kwargs: SimpleNamespace(getvalue=lambda: png),
    )
    at = app().run()
    assert at.success
    at.segmented_control(key="input_method").set_value("Rita en siffra").run()
    assert not at.success
    at.segmented_control(key="input_method").set_value("Ladda upp bild").run()
    assert not at.exception and not at.error and at.success
    assert any("MNIST-formaterad" in item.label for item in at.checkbox)


def test_about_shows_environment_and_spotify_without_model_files(monkeypatch):
    import torch

    import mnist_vg.predict

    monkeypatch.setattr(mnist_vg.predict, "available_models", forbid_training)
    monkeypatch.setattr(mnist_vg.predict, "available_cnn", forbid_training)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    at = app()
    at.session_state["main_menu"] = "Om"
    at.run()
    assert not at.exception and not at.error
    assert any(item.value == "Miljö" for item in at.subheader)
    details = at.table[0].value["Värde"].to_dict()
    assert set(details) == {
        "Python-version",
        "Streamlit-version",
        "Plattform",
        "CPU",
        "RAM totalt",
        "CUDA tillgängligt",
        "GPU-modell",
        "VRAM totalt",
    }
    assert details["CUDA tillgängligt"] == "Nej"
    frame = at.get("iframe")[0]
    assert (
        frame.proto.src == "https://open.spotify.com/embed/track/1aRdEu0iSbW5VylwsC1W66"
    )
    assert at.link_button[0].url.startswith(
        "https://open.spotify.com/track/1aRdEu0iSbW5VylwsC1W66"
    )
    assert not at.selectbox


@pytest.mark.skipif(not ARTIFACTS, reason="Trusted model artifacts unavailable.")
def test_about_menu_returns_to_classification(monkeypatch):
    import torch

    at = app().run()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    at.sidebar.radio(key="main_menu").set_value("Om").run()
    assert not at.exception and at.table and at.get("iframe")
    at.sidebar.radio(key="main_menu").set_value("Klassificering").run()
    assert not at.exception and not at.error
    assert at.selectbox(key="model_choice")
    assert at.segmented_control(key="input_method")


def playground(page):
    at = app()
    at.session_state["main_menu"] = page
    return at.run()


def seven_png():
    return base64.b64decode(drawing_value()["image"].split(",", 1)[1])


@pytest.mark.skipif(
    not ARTIFACTS or not CNN_ARTIFACTS, reason="Trusted models unavailable."
)
def test_battle_uses_all_saved_models_and_retains_results_without_repredicting(
    monkeypatch,
):
    import numpy as np
    import torchvision.datasets

    import mnist_vg.final_evaluation
    import mnist_vg.train_cnn
    from mnist_vg.predict import CNNPredictor, DigitPredictor
    from mnist_vg.preprocessing import load_uploaded_image, preprocess_uploaded_image

    monkeypatch.setattr(Pipeline, "fit", forbid_training)
    monkeypatch.setattr(mnist_vg.train_cnn, "fit_cnn", forbid_training)
    monkeypatch.setattr(
        mnist_vg.final_evaluation, "run_final_evaluation", forbid_training
    )
    monkeypatch.setattr(torchvision.datasets, "MNIST", forbid_training)
    at = playground("Modellkampen")
    at.file_uploader(key="battle_upload").upload("seven.png", seven_png()).run()
    assert not at.exception and not at.error and not at.metric
    assert at.button(key="battle_run").label == "Klassificera"
    at.button(key="battle_run").click().run()
    assert not at.exception and not at.error and len(at.metric) == 4
    rows = at.session_state["battle_results"]["rows"]
    pixels = preprocess_uploaded_image(load_uploaded_image(seven_png()))
    for row in rows:
        predictor = (
            CNNPredictor(
                ROOT / "models/cnn/best_cnn.pt", ROOT / "models/cnn/cnn_metadata.json"
            )
            if row["model"] == "cnn"
            else DigitPredictor(ROOT / f"models/classical/{row['model']}.joblib")
        )
        assert row["original"] == int(predictor.predict(pixels)[0])
        assert row["original_seconds"] >= 0
    assert {row["model"] for row in rows} == {
        "logistic_regression",
        "random_forest",
        "svm_rbf",
        "cnn",
    }
    monkeypatch.setattr(DigitPredictor, "predict", forbid_training)
    monkeypatch.setattr(CNNPredictor, "predict", forbid_training)
    at.selectbox(key="battle_intended").select("7").run()
    assert not at.exception and not at.error
    np.testing.assert_array_equal(
        at.dataframe[0].value["Rätt enligt ditt facit"],
        [row["original"] == 7 for row in rows],
    )
    at.run()
    assert not at.exception and len(at.metric) == 4


@pytest.mark.skipif(
    not ARTIFACTS or not CNN_ARTIFACTS, reason="Trusted models unavailable."
)
def test_laboratory_stages_use_identical_raw_inputs_and_invalidate_stale_results(
    monkeypatch,
):
    import numpy as np

    from mnist_vg.predict import CNNPredictor, DigitPredictor
    from mnist_vg.preprocessing import load_uploaded_image
    from mnist_vg.robustness import Perturbation, prepare_experiment

    calls = []
    original_classical, original_cnn = DigitPredictor.predict, CNNPredictor.predict

    def capture(original):
        def predict(self, images):
            calls.append(images.copy())
            return original(self, images)

        return predict

    monkeypatch.setattr(Pipeline, "fit", forbid_training)
    monkeypatch.setattr(DigitPredictor, "predict", capture(original_classical))
    monkeypatch.setattr(CNNPredictor, "predict", capture(original_cnn))
    at = playground("Robusthetslaboratoriet")
    at.file_uploader(key="lab_upload").upload("seven.png", seven_png()).run()
    at.slider(key="lab_shift_x").set_value(15).run()
    assert not calls
    at.button(key="lab_run").click().run()
    assert not at.exception and not at.error and len(calls) == 8
    baseline, _, altered = prepare_experiment(
        load_uploaded_image(seven_png()), Perturbation(shift_x=15)
    )
    for index, pixels in enumerate(calls):
        np.testing.assert_array_equal(pixels, baseline if index % 2 == 0 else altered)
        assert pixels.dtype == np.uint8 and pixels.shape == (28, 28)
    at.slider(key="lab_noise").set_value(10).run()
    assert len(calls) == 8 and not at.metric
    assert at.session_state.get("lab_results") is None
    at.segmented_control(key="lab_stage").set_value(
        "Före förbehandling (originalbild)"
    ).run()
    at.button(key="lab_run").click().run()
    assert not at.exception and not at.error and len(calls) == 16
    baseline, _, altered = prepare_experiment(
        load_uploaded_image(seven_png()),
        Perturbation(noise_std=10, shift_x=15),
        before_preprocessing=True,
    )
    for index, pixels in enumerate(calls[8:]):
        np.testing.assert_array_equal(pixels, baseline if index % 2 == 0 else altered)
    at.button(key="lab_reset").click().run()
    assert not at.exception and not at.metric and len(calls) == 16
    assert at.slider(key="lab_shift_x").value == 0
    assert at.slider(key="lab_noise").value == 0


@pytest.mark.skipif(not ARTIFACTS, reason="Trusted models unavailable.")
def test_battle_drawing_edit_or_clear_removes_results_without_prediction(monkeypatch):
    from mnist_vg.predict import CNNPredictor, DigitPredictor

    at = playground("Modellkampen")
    at.segmented_control(key="battle_input_method").set_value("Rita en siffra").run()
    at.session_state["battle_drawing"] = {"value": drawing_value()}
    at.run()
    assert not at.exception and at.metric
    monkeypatch.setattr(DigitPredictor, "predict", forbid_training)
    monkeypatch.setattr(CNNPredictor, "predict", forbid_training)
    for value in (drawing_value(submitted=False), {"image": None, "submitted": False}):
        at.session_state["battle_drawing"] = {"value": value}
        at.run()
        assert not at.exception and not at.metric
        assert at.session_state.get("battle_results") is None


@pytest.mark.skipif(not ARTIFACTS, reason="Trusted models unavailable.")
@pytest.mark.parametrize(
    "page,prefix", [("Modellkampen", "battle"), ("Robusthetslaboratoriet", "lab")]
)
def test_playground_bad_upload_clears_results(page, prefix):
    at = playground(page)
    at.session_state[f"{prefix}_results"] = {"fingerprint": "old", "rows": []}
    at.file_uploader(key=f"{prefix}_upload").upload("broken.png", b"invalid").run()
    assert not at.exception and at.warning and not at.metric
    assert at.session_state.get(f"{prefix}_results") is None


@pytest.mark.skipif(not ARTIFACTS, reason="Trusted models unavailable.")
def test_battle_missing_and_broken_models_do_not_stop_other_predictions(monkeypatch):
    import mnist_vg.predict

    monkeypatch.setattr(mnist_vg.predict, "available_cnn", lambda *args: None)
    original = mnist_vg.predict.DigitPredictor.__init__

    def load(self, path):
        if Path(path).stem == "random_forest":
            raise mnist_vg.predict.ModelLoadError("Skadad modellfil")
        original(self, path)

    monkeypatch.setattr(mnist_vg.predict.DigitPredictor, "__init__", load)
    at = playground("Modellkampen")
    at.file_uploader(key="battle_upload").upload("seven.png", seven_png()).run()
    at.button(key="battle_run").click().run()
    assert not at.exception and len(at.metric) == 2 and len(at.error) == 1
    assert any("CNN" in warning.value for warning in at.warning)
    assert len(at.dataframe[0].value) == 2


@pytest.mark.skipif(
    not ARTIFACTS or not CNN_ARTIFACTS, reason="Trusted models unavailable."
)
def test_battle_reuses_cached_models_across_comparison_clicks(monkeypatch):
    from mnist_vg.predict import CNNPredictor, DigitPredictor

    at = playground("Modellkampen")
    at.file_uploader(key="battle_upload").upload("seven.png", seven_png()).run()
    at.button(key="battle_run").click().run()
    assert not at.exception and not at.error and len(at.metric) == 4
    monkeypatch.setattr(DigitPredictor, "__init__", forbid_training)
    monkeypatch.setattr(CNNPredictor, "__init__", forbid_training)
    at.button(key="battle_run").click().run()
    assert not at.exception and not at.error and len(at.metric) == 4


@pytest.mark.skipif(
    not ARTIFACTS or not CNN_ARTIFACTS, reason="Trusted models unavailable."
)
def test_pasted_battle_image_requires_submission_before_classification(monkeypatch):
    """Simulera webbläsarens inklistringstillstånd; urklippets JavaScript kontrolleras separat."""
    from mnist_vg.predict import CNNPredictor, DigitPredictor

    monkeypatch.setattr(Pipeline, "fit", forbid_training)
    image = drawing_value()
    at = playground("Modellkampen")
    at.segmented_control(key="battle_input_method").set_value("Rita en siffra").run()
    at.session_state["battle_drawing"] = {"value": image}
    at.run()
    assert not at.exception and len(at.metric) == 4
    expected = {
        row["model"]: row["original"]
        for row in at.session_state["battle_results"]["rows"]
    }
    at.sidebar.radio(key="main_menu").set_value("Klassificering").run()
    at.segmented_control(key="input_method").set_value("Rita en siffra").run()
    at.session_state["digit_drawing"] = {"value": {**image, "submitted": False}}
    with monkeypatch.context() as blocked:
        blocked.setattr(DigitPredictor, "predict", forbid_training)
        blocked.setattr(CNNPredictor, "predict", forbid_training)
        at.run()
        assert not at.exception and not at.success
    at.session_state["digit_drawing"] = {"value": image}
    for name, label in expected.items():
        at.selectbox(key="model_choice").select(name).run()
        assert not at.exception and not at.error
        assert at.success[0].value == f"Modellen tror att siffran är: {label}"


@pytest.mark.skipif(
    not ARTIFACTS or not CNN_ARTIFACTS, reason="Trusted models unavailable."
)
def test_battle_drawing_compares_on_each_submission_but_not_on_other_reruns(
    monkeypatch,
):
    from mnist_vg.predict import CNNPredictor, DigitPredictor

    calls = []

    def capture(original):
        def predict(self, images):
            calls.append(type(self).__name__)
            return original(self, images)

        return predict

    monkeypatch.setattr(Pipeline, "fit", forbid_training)
    monkeypatch.setattr(DigitPredictor, "predict", capture(DigitPredictor.predict))
    monkeypatch.setattr(CNNPredictor, "predict", capture(CNNPredictor.predict))
    at = playground("Modellkampen")
    at.segmented_control(key="battle_input_method").set_value("Rita en siffra").run()
    assert not calls
    for submission in (1, 2):
        at.session_state["battle_drawing"] = {
            "value": {**drawing_value(), "submission": submission}
        }
        at.run()
        assert not at.exception and not at.error and len(at.metric) == 4
        assert not at.button  # Ritytans Klassificera är den enda åtgärd som behövs.
        assert len(calls) == 4 * submission
        at.selectbox(key="battle_intended").select(str(submission)).run()
        at.run()
        assert not at.exception and len(calls) == 4 * submission
    assert calls.count("CNNPredictor") == 2
    assert calls.count("DigitPredictor") == 6
    at.session_state["battle_drawing"] = {
        "value": {**drawing_value(submitted=False), "submission": 2}
    }
    at.run()
    assert not at.exception and not at.metric and len(calls) == 8
    assert at.session_state.get("battle_results") is None
