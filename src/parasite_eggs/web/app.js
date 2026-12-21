"use strict";

const ACCEPTED_TYPES = ["image/jpeg", "image/png"];
const GENERIC_ERROR = "The request failed. Please try again.";
const WORKING_TEXT = "Computing explanation\u2026 (a few seconds)";
const EXPLAIN_FAILED_TEXT = "The explanation could not be computed.";
const NO_EGG_TEXT = "No egg found";
const MIN_BOX_LINE_WIDTH = 2;
const BOX_LINE_WIDTH_DIVISOR = 300;
const MIN_FONT_SIZE = 12;
const FONT_SIZE_DIVISOR = 40;
const HUE_STEP = 67;

const state = {
  image: null,
  blob: null,
  trueSpecies: null,
  prediction: null,
  requestId: 0,
};

const elements = {};

function byId(id) {
  return document.getElementById(id);
}

function makeElement(tag, className, text) {
  const node = document.createElement(tag);
  if (className) {
    node.className = className;
  }
  if (text !== undefined) {
    node.textContent = text;
  }
  return node;
}

function formatConfidence(value) {
  return value.toFixed(2);
}

function speciesColour(classId) {
  return "hsl(" + ((classId * HUE_STEP) % 360) + ", 80%, 45%)";
}

function showError(message) {
  elements.errorLine.textContent = message;
  elements.errorLine.hidden = false;
}

function clearError() {
  elements.errorLine.textContent = "";
  elements.errorLine.hidden = true;
}

async function requestJson(url, options) {
  let response;
  try {
    response = await fetch(url, options);
  } catch (networkError) {
    throw new Error(GENERIC_ERROR);
  }
  let payload = null;
  try {
    payload = await response.json();
  } catch (parseError) {
    payload = null;
  }
  if (!response.ok) {
    throw new Error(payload && payload.error ? "Error: " + payload.error : GENERIC_ERROR);
  }
  return payload;
}

function postImage(url, blob) {
  return requestJson(url, { method: "POST", headers: { "Content-Type": blob.type }, body: blob });
}

function loadImage(blob) {
  return new Promise(function (resolve, reject) {
    const url = URL.createObjectURL(blob);
    const image = new Image();
    image.onload = function () {
      URL.revokeObjectURL(url);
      resolve(image);
    };
    image.onerror = function () {
      URL.revokeObjectURL(url);
      reject(new Error("The browser could not read this image."));
    };
    image.src = url;
  });
}

/* ---------- canvas ---------- */

function visibleDetections() {
  if (!state.prediction) {
    return [];
  }
  const threshold = Number(elements.slider.value);
  return state.prediction.detections.filter(function (detection) {
    return detection.confidence >= threshold;
  });
}

function drawBox(context, detection, scale) {
  const colour = speciesColour(detection.class_id);
  const fontSize = Math.max(MIN_FONT_SIZE, Math.round(scale / FONT_SIZE_DIVISOR));
  const label = detection.species + " " + formatConfidence(detection.confidence);
  context.strokeStyle = colour;
  context.lineWidth = Math.max(MIN_BOX_LINE_WIDTH, Math.round(scale / BOX_LINE_WIDTH_DIVISOR));
  context.strokeRect(detection.x1, detection.y1, detection.x2 - detection.x1, detection.y2 - detection.y1);
  context.font = "bold " + fontSize + "px sans-serif";
  const labelWidth = context.measureText(label).width + 8;
  const labelTop = Math.max(0, detection.y1 - fontSize - 6);
  context.fillStyle = colour;
  context.fillRect(detection.x1, labelTop, labelWidth, fontSize + 6);
  context.fillStyle = "#ffffff";
  context.textBaseline = "top";
  context.fillText(label, detection.x1 + 4, labelTop + 3);
}

function redrawCanvas() {
  if (!state.image) {
    return;
  }
  const canvas = elements.canvas;
  const context = canvas.getContext("2d");
  canvas.width = state.image.naturalWidth;
  canvas.height = state.image.naturalHeight;
  context.drawImage(state.image, 0, 0);
  const scale = Math.max(canvas.width, canvas.height);
  visibleDetections().forEach(function (detection) {
    drawBox(context, detection, scale);
  });
}

/* ---------- comparison ---------- */

function speciesLabel(species) {
  return species === null ? NO_EGG_TEXT : species;
}

function correctnessMark(species) {
  if (state.trueSpecies === null) {
    return "";
  }
  return species === state.trueSpecies ? " \u2713" : " \u2717";
}

function renderDetectionList() {
  const list = elements.detectionList;
  list.replaceChildren();
  const detections = visibleDetections();
  if (detections.length === 0) {
    list.appendChild(makeElement("li", "muted", "none above the threshold"));
    return;
  }
  detections.forEach(function (detection) {
    const item = makeElement("li");
    const swatch = makeElement("span", "swatch");
    swatch.style.backgroundColor = speciesColour(detection.class_id);
    item.appendChild(swatch);
    item.appendChild(makeElement("span", "", detection.species + " " + formatConfidence(detection.confidence)));
    list.appendChild(item);
  });
}

function renderAgreement(prediction) {
  const line = elements.agreement;
  line.hidden = prediction.baseline === null;
  if (prediction.baseline === null) {
    return;
  }
  const yolo = speciesLabel(prediction.species);
  const resnet = prediction.baseline.species;
  const agree = prediction.species === resnet;
  line.className = agree ? "agreement agree" : "agreement disagree";
  line.textContent = agree
    ? "Both models agree: " + yolo
    : "Models disagree: YOLO says " + yolo + ", ResNet says " + resnet;
}

function renderTruth() {
  const truth = elements.truth;
  truth.hidden = state.trueSpecies === null;
  if (state.trueSpecies !== null) {
    truth.textContent = "True species: " + state.trueSpecies;
  }
}

function renderYoloColumn(prediction) {
  elements.yoloVerdict.textContent = prediction.species === null
    ? NO_EGG_TEXT + correctnessMark(prediction.species)
    : prediction.species + " (" + formatConfidence(prediction.confidence) + ")" + correctnessMark(prediction.species);
  renderDetectionList();
  elements.latency.textContent = "Detector latency: " + prediction.latency_ms.toFixed(0) + " ms";
}

function renderResnetColumn(baseline) {
  const container = elements.baselineBars;
  container.replaceChildren();
  elements.resnetColumn.hidden = baseline === null;
  elements.columns.classList.toggle("single", baseline === null);
  if (baseline === null) {
    return;
  }
  elements.resnetVerdict.textContent = baseline.species + " (" + formatConfidence(baseline.confidence) + ")"
    + correctnessMark(baseline.species);
  baseline.top.forEach(function (entry) {
    const row = makeElement("div", "bar-row");
    row.appendChild(makeElement("div", "", entry.species + " " + formatConfidence(entry.probability)));
    const track = makeElement("div", "bar-track");
    const fill = makeElement("div", "bar-fill");
    fill.style.width = (entry.probability * 100).toFixed(1) + "%";
    track.appendChild(fill);
    row.appendChild(track);
    container.appendChild(row);
  });
}

function renderResult(prediction) {
  renderAgreement(prediction);
  renderTruth();
  renderYoloColumn(prediction);
  renderResnetColumn(prediction.baseline);
  elements.comparison.hidden = false;
}

/* ---------- explanations ---------- */

function setOverlay(slot, source, emptyText) {
  slot.status.hidden = source !== null;
  slot.image.hidden = source === null;
  if (source === null) {
    slot.status.textContent = emptyText;
    slot.image.removeAttribute("src");
  } else {
    slot.image.src = source;
  }
}

function markExplanationWorking() {
  elements.retryButton.hidden = true;
  setOverlay(elements.occlusionSlot, null, WORKING_TEXT);
  setOverlay(elements.gradcamSlot, null, WORKING_TEXT);
}

function showExplanations(result) {
  setOverlay(elements.occlusionSlot, result.occlusion_png, "No egg found, so there is nothing to occlude.");
  setOverlay(elements.gradcamSlot, result.gradcam_png, "No Grad-CAM available.");
}

function markExplanationFailed() {
  setOverlay(elements.occlusionSlot, null, EXPLAIN_FAILED_TEXT);
  setOverlay(elements.gradcamSlot, null, EXPLAIN_FAILED_TEXT);
  elements.retryButton.hidden = false;
}

async function explain(blob, requestId) {
  markExplanationWorking();
  try {
    const result = await postImage("/api/explain", blob);
    if (requestId === state.requestId) {
      showExplanations(result);
    }
  } catch (error) {
    if (requestId === state.requestId) {
      showError(error.message);
      markExplanationFailed();
    }
  }
}

function retryExplanation() {
  if (state.blob) {
    clearError();
    explain(state.blob, state.requestId);
  }
}

/* ---------- actions ---------- */

async function analyse(blob, trueSpecies) {
  if (!ACCEPTED_TYPES.includes(blob.type)) {
    showError("Please choose a JPEG or PNG image.");
    return;
  }
  clearError();
  const requestId = ++state.requestId;
  try {
    const [image, prediction] = await Promise.all([loadImage(blob), postImage("/api/predict", blob)]);
    if (requestId !== state.requestId) {
      return;
    }
    state.image = image;
    state.blob = blob;
    state.trueSpecies = trueSpecies;
    state.prediction = prediction;
    elements.placeholder.hidden = true;
    redrawCanvas();
    renderResult(prediction);
  } catch (error) {
    if (requestId === state.requestId) {
      showError(error.message);
    }
    return;
  }
  explain(blob, requestId);
}

async function chooseSample() {
  const option = elements.sampleSelect.selectedOptions[0];
  if (!option || option.value === "") {
    return;
  }
  try {
    const response = await fetch("/api/samples/" + encodeURIComponent(option.value) + "/image");
    if (!response.ok) {
      throw new Error(GENERIC_ERROR);
    }
    await analyse(await response.blob(), option.dataset.species);
  } catch (error) {
    showError(error.message === GENERIC_ERROR ? error.message : GENERIC_ERROR);
  }
}

function chooseFile(file) {
  if (file) {
    elements.sampleSelect.value = "";
    analyse(file, null);
  }
}

function updateThreshold() {
  elements.confValue.textContent = Number(elements.slider.value).toFixed(2);
  redrawCanvas();
  if (state.prediction) {
    renderDetectionList();
  }
}

/* ---------- start-up ---------- */

function fillSamplePicker(samples) {
  const groups = new Map();
  samples.forEach(function (sample) {
    if (!groups.has(sample.true_species)) {
      const group = document.createElement("optgroup");
      group.label = sample.true_species;
      groups.set(sample.true_species, group);
      elements.sampleSelect.appendChild(group);
    }
    const number = groups.get(sample.true_species).children.length + 1;
    const option = makeElement("option", "", sample.true_species + " \u2014 sample " + number);
    option.value = String(sample.id);
    option.dataset.species = sample.true_species;
    groups.get(sample.true_species).appendChild(option);
  });
  elements.sampleSelect.disabled = samples.length === 0;
}

function describeModel(info) {
  const models = info.has_baseline ? "YOLO vs ResNet baseline" : "YOLO";
  elements.modelInfo.textContent = info.classes.length + " species \u00b7 " + models;
}

function bindEvents() {
  elements.sampleSelect.addEventListener("change", chooseSample);
  elements.fileInput.addEventListener("change", function () {
    chooseFile(elements.fileInput.files[0]);
  });
  elements.slider.addEventListener("input", updateThreshold);
  elements.retryButton.addEventListener("click", retryExplanation);
  ["dragenter", "dragover"].forEach(function (name) {
    elements.dropzone.addEventListener(name, function (event) {
      event.preventDefault();
      elements.dropzone.classList.add("dragging");
    });
  });
  ["dragleave", "drop"].forEach(function (name) {
    elements.dropzone.addEventListener(name, function (event) {
      event.preventDefault();
      elements.dropzone.classList.remove("dragging");
    });
  });
  elements.dropzone.addEventListener("drop", function (event) {
    chooseFile(event.dataTransfer.files[0]);
  });
}

async function start() {
  const ids = {
    errorLine: "error-line", modelInfo: "model-info", sampleSelect: "sample-select", fileInput: "file-input",
    dropzone: "dropzone", canvas: "canvas", placeholder: "placeholder", slider: "conf-slider",
    confValue: "conf-value", comparison: "comparison", agreement: "agreement", truth: "truth",
    columns: "columns", yoloVerdict: "yolo-verdict", detectionList: "detection-list", latency: "latency",
    resnetColumn: "resnet-column", resnetVerdict: "resnet-verdict", baselineBars: "baseline-bars",
    retryButton: "retry-button",
  };
  Object.keys(ids).forEach(function (name) {
    elements[name] = byId(ids[name]);
  });
  elements.occlusionSlot = { image: byId("occlusion-image"), status: byId("occlusion-status") };
  elements.gradcamSlot = { image: byId("gradcam-image"), status: byId("gradcam-status") };
  bindEvents();
  try {
    const info = await requestJson("/api/info");
    describeModel(info);
    elements.slider.value = String(info.conf);
    elements.confValue.textContent = Number(info.conf).toFixed(2);
    fillSamplePicker(info.samples);
  } catch (error) {
    showError(error.message);
  }
}

start();
