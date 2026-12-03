"""Liten inbäddad rityta för Streamlit v2 som skickar PNG-data till bildhanteringen."""

import base64
import binascii

import streamlit as st

from mnist_vg.preprocessing import (
    MAX_IMAGE_PIXELS,
    MAX_IMAGE_SIDE,
    MAX_UPLOAD_BYTES,
    ImageInputError,
)

CANVAS_HTML = """
<div class="drawing">
  <p id="drawing-help">Rita en enda siffra med svart penna på den vita ytan.</p>
  <canvas width="280" height="280" aria-label="Rityta för en handskriven siffra"
          aria-describedby="drawing-help"></canvas>
  <div class="actions">
    <button type="button" id="clear">Rensa</button>
    <button type="button" id="classify">Klassificera</button>
    <button type="button" id="copy">Kopiera</button>
    <button type="button" id="paste">Klistra in</button>
  </div>
  <p id="clipboard-status" role="status" aria-live="polite"></p>
</div>
"""

CANVAS_CSS = """
.drawing { color: var(--st-text-color); font-family: var(--st-font); }
canvas {
  display: block; width: 280px; max-width: 100%; height: auto;
  background: white; border: 1px solid #777; border-radius: 4px;
  touch-action: none; cursor: crosshair;
}
.actions { display: flex; gap: 0.25rem; margin-top: 0.75rem; overflow-x: auto; }
#clipboard-status { font-size: 0.875rem; margin: 0.5rem 0 0; }
button {
  font: inherit; font-size: 0.875rem; color: var(--st-text-color); cursor: pointer;
  flex-shrink: 0; white-space: nowrap;
  background: var(--st-secondary-background-color);
  border: 1px solid var(--st-border-color); border-radius: 6px;
  padding: 0.5rem 0.4rem;
}
button:focus-visible { outline: 2px solid var(--st-primary-color); }
"""

CANVAS_JS = """
export default function(component) {
  const { parentElement, data, setStateValue } = component;
  const canvas = parentElement.querySelector("canvas");
  const context = canvas.getContext("2d");
  // Bevara varje ritytas pixlar och pekartillstånd när Streamlit ritar om vyn.
  if (!canvas.drawingState) {
    canvas.drawingState = { image: null, pointer: null, hydration: 0, clipboardBusy: false };
    context.fillStyle = "white";
    context.fillRect(0, 0, canvas.width, canvas.height);
  }
  const state = canvas.drawingState;
  state.submission = Math.max(state.submission ?? 0, data?.value?.submission ?? 0);
  const status = parentElement.querySelector("#clipboard-status");
  const copyButton = parentElement.querySelector("#copy");
  const pasteButton = parentElement.querySelector("#paste");
  const message = text => { status.textContent = text; };
  const setClipboardBusy = busy => {
    state.clipboardBusy = busy;
    copyButton.disabled = busy;
    pasteButton.disabled = busy;
  };
  setClipboardBusy(state.clipboardBusy);
  const clipboardAvailable = operation => {
    if (!globalThis.isSecureContext || !navigator.clipboard?.[operation]) {
      message("Urklipp stöds inte här. Öppna appen via localhost eller HTTPS i en webbläsare med stöd för bildurklipp.");
      return false;
    }
    if (state.pointer !== null) {
      message("Avsluta pennstrecket innan du använder urklipp.");
      return false;
    }
    return !state.clipboardBusy;
  };
  const clipboardError = error => {
    message(error.name === "NotAllowedError" || error.name === "SecurityError"
      ? "Åtkomst till urklipp nekades. Tillåt urklipp för appen i webbläsaren och försök igen."
      : "Bilden kunde inte kopieras eller klistras in. Kontrollera urklippet och försök igen.");
  };
  const image = data?.value?.image ?? null;
  if (image !== state.image) {
    const hydration = ++state.hydration;
    state.image = image;
    context.fillStyle = "white";
    context.fillRect(0, 0, canvas.width, canvas.height);
    if (image) {
      const restored = new Image();
      restored.onload = () => {
        if (state.hydration === hydration) context.drawImage(restored, 0, 0);
      };
      restored.src = image;
    }
  }
  const position = event => {
    const bounds = canvas.getBoundingClientRect();
    return [
      (event.clientX - bounds.left) * canvas.width / bounds.width,
      (event.clientY - bounds.top) * canvas.height / bounds.height
    ];
  };
  const publish = submitted => {
    state.image = canvas.toDataURL("image/png");
    // En ny inskickning måste nå Python även när pixlarna är oförändrade.
    if (submitted) state.submission++;
    setStateValue("value", { image: state.image, submitted, submission: state.submission });
  };
  canvas.onpointerdown = event => {
    if (event.button !== 0 || state.pointer !== null) return;
    event.preventDefault();
    state.hydration++;
    state.pointer = event.pointerId;
    canvas.setPointerCapture(event.pointerId);
    context.strokeStyle = "black";
    context.fillStyle = "black";
    context.lineWidth = 16;
    context.lineCap = "round";
    context.lineJoin = "round";
    const [x, y] = position(event);
    context.beginPath();
    context.arc(x, y, context.lineWidth / 2, 0, 2 * Math.PI);
    context.fill();
    context.beginPath();
    context.moveTo(x, y);
  };
  canvas.onpointermove = event => {
    if (state.pointer !== event.pointerId) return;
    event.preventDefault();
    context.lineTo(...position(event));
    context.stroke();
  };
  const finish = event => {
    if (state.pointer !== event.pointerId) return;
    state.pointer = null;
    if (canvas.hasPointerCapture(event.pointerId)) {
      canvas.releasePointerCapture(event.pointerId);
    }
    publish(false); // Redigering tar bort föregående resultat; inferens kräver ett klick.
  };
  canvas.onpointerup = finish;
  canvas.onpointercancel = finish;
  canvas.onlostpointercapture = finish;
  parentElement.querySelector("#clear").onclick = () => {
    state.hydration++;
    state.pointer = null;
    state.image = null;
    context.fillStyle = "white";
    context.fillRect(0, 0, canvas.width, canvas.height);
    message("");
    setStateValue("value", { image: null, submitted: false });
  };
  parentElement.querySelector("#classify").onclick = () => publish(true);
  copyButton.onclick = async () => {
    if (!clipboardAvailable("write")) return;
    if (typeof ClipboardItem === "undefined") {
      message("Webbläsaren stöder inte kopiering av bilder till urklipp.");
      return;
    }
    setClipboardBusy(true);
    try {
      // Starta urklippsskrivningen i klickhanteraren för att behålla användaraktiveringen.
      const blob = new Promise((resolve, reject) => {
        canvas.toBlob(value => value ? resolve(value) : reject(new Error("PNG encoding failed")), "image/png");
      });
      await navigator.clipboard.write([new ClipboardItem({ "image/png": blob })]);
      message("Bilden är kopierad. Byt vy och klicka på Klistra in.");
    } catch (error) {
      clipboardError(error);
    } finally {
      setClipboardBusy(false);
    }
  };
  pasteButton.onclick = async () => {
    if (!clipboardAvailable("read")) return;
    const revision = state.hydration;
    setClipboardBusy(true);
    let objectUrl;
    try {
      const items = await navigator.clipboard.read();
      const item = items.find(value => value.types.includes("image/png") || value.types.includes("image/jpeg"));
      if (!item) {
        message("Urklippet innehåller ingen PNG- eller JPEG-bild. Kopiera en bild och försök igen.");
        return;
      }
      const type = item.types.includes("image/png") ? "image/png" : "image/jpeg";
      const blob = await item.getType(type);
      if (!blob.size || blob.size > data.limits.maxBytes) {
        message("Bilden i urklippet måste vara högst 5 MiB stor.");
        return;
      }
      objectUrl = URL.createObjectURL(blob);
      const pasted = new Image();
      pasted.src = objectUrl;
      await pasted.decode();
      const width = pasted.naturalWidth;
      const height = pasted.naturalHeight;
      if (Math.min(width, height) < 2 || Math.max(width, height) > data.limits.maxSide || width * height > data.limits.maxPixels) {
        message("Bilden i urklippet måste vara minst 2×2, högst 4096 pixlar per sida och högst 8 miljoner pixlar totalt.");
        return;
      }
      // En långsam inklistring får inte skriva över nya pennstreck, rensningar eller sidbyten.
      if (!canvas.isConnected || state.hydration !== revision) return;
      state.hydration++;
      const ratio = Math.min(canvas.width / width, canvas.height / height);
      const scaledWidth = width * ratio;
      const scaledHeight = height * ratio;
      context.fillStyle = "white";
      context.fillRect(0, 0, canvas.width, canvas.height);
      context.drawImage(pasted, (canvas.width - scaledWidth) / 2,
                        (canvas.height - scaledHeight) / 2, scaledWidth, scaledHeight);
      publish(false); // Inklistring ersätter bilden och tar bort den gamla prediktionen.
      message("Bilden är inklistrad. Klicka på Klassificera när du är klar.");
    } catch (error) {
      clipboardError(error);
    } finally {
      if (objectUrl) URL.revokeObjectURL(objectUrl);
      setClipboardBusy(false);
    }
  };
}
"""

_CANVAS = st.components.v2.component(
    "mnist_digit_canvas", html=CANVAS_HTML, css=CANVAS_CSS, js=CANVAS_JS
)


def submitted_png(value: dict | None) -> bytes | None:
    """Avkoda bara uttryckligen inskickade ritbilder; kontrollera innehållet senare."""
    if not isinstance(value, dict) or value.get("submitted") is not True:
        return None
    image = value.get("image")
    prefix = "data:image/png;base64,"
    if (
        not isinstance(image, str)
        or not image.startswith(prefix)
        or len(image) > 4 * ((MAX_UPLOAD_BYTES + 2) // 3) + len(prefix)
    ):
        raise ImageInputError("Ritbilden kunde inte läsas. Rensa ytan och försök igen.")
    try:
        return base64.b64decode(image[len(prefix) :], validate=True)
    except (binascii.Error, ValueError) as error:
        raise ImageInputError(
            "Ritbilden kunde inte läsas. Rensa ytan och försök igen."
        ) from error


def render_drawing_canvas(*, key: str = "digit_drawing") -> bytes | None:
    """Bevara ritningen vid modellbyte och lämna bilddata först efter inskickning."""
    value = st.session_state.get(key, {}).get("value")
    result = _CANVAS(
        key=key,
        data={
            "value": value,
            "limits": {
                "maxBytes": MAX_UPLOAD_BYTES,
                "maxSide": MAX_IMAGE_SIDE,
                "maxPixels": MAX_IMAGE_PIXELS,
            },
        },
        default={"value": {"image": None, "submitted": False}},
        on_value_change=lambda: None,
        height="content",
    )
    return submitted_png(result.value)
