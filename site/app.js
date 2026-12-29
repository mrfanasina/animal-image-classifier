/*
 * Site statique qui sert a tester le modèle en ligne.
 * Il trouve tout seul le bon chemin de l'API : /predict (API seule)
 * ou /api/predict (service complet avec l'interface Gradio).
 */

// on peut mettre ?api=http://localhost:8000 dans l'URL pour tester avec une API locale
const API_PARAM = new URLSearchParams(location.search).get("api");
const API_BASE = (API_PARAM || "https://animal-image-classifier-0v5i.onrender.com").replace(/\/+$/, "");
const MAX_BYTES = 10 * 1024 * 1024;
const TIMEOUT_MS = 100000; // le service peut mettre ~1 min a se réveiller

const CLASSES = [
  { key: "cat", name: "Chat", en: "cat" },
  { key: "dog", name: "Chien", en: "dog" },
  { key: "bird", name: "Oiseau", en: "bird" },
];

const $ = (id) => document.getElementById(id);

const el = {
  status: $("status"),
  statusText: $("statusText"),
  drop: $("drop"),
  file: $("file"),
  pickBtn: $("pickBtn"),
  dropEmpty: $("dropEmpty"),
  dropPreview: $("dropPreview"),
  previewImg: $("previewImg"),
  fileName: $("fileName"),
  resetBtn: $("resetBtn"),
  dropBusy: $("dropBusy"),
  busyText: $("busyText"),
  resultEmpty: $("resultEmpty"),
  resultError: $("resultError"),
  errorText: $("errorText"),
  resultBody: $("resultBody"),
  winnerName: $("winnerName"),
  winnerSub: $("winnerSub"),
  bars: $("bars"),
};

let apiPrefix = null; // "" ou "/api" (null tant qu'on sait pas encore)
let currentFile = null;
let objectUrl = null;
let requestId = 0; // sert a ignorer la réponse d'une image si on en a déja choisi une autre

function setStatus(state, text) {
  el.status.dataset.state = state;
  el.statusText.textContent = text;
}

async function fetchWithTimeout(url, options = {}, timeout = TIMEOUT_MS) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeout);
  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } finally {
    clearTimeout(timer);
  }
}

async function detectApi() {
  if (apiPrefix !== null) return apiPrefix;
  for (const prefix of ["", "/api"]) {
    try {
      const res = await fetchWithTimeout(API_BASE + prefix + "/health", {}, 75000);
      if (!res.ok) continue;
      const data = await res.json();
      if (data && typeof data.model_loaded === "boolean") {
        apiPrefix = prefix;
        return prefix;
      }
    } catch (_) {
      // on essaie le préfixe suivant
    }
  }
  return null;
}

async function checkHealth() {
  setStatus("loading", "Connexion à l'API…");
  const prefix = await detectApi();
  if (prefix === null) {
    setStatus("error", "Service indisponible");
    return;
  }
  try {
    const res = await fetchWithTimeout(API_BASE + prefix + "/health", {}, 75000);
    const data = await res.json();
    if (data.model_loaded) {
      setStatus("ok", "Service prêt");
    } else {
      setStatus("error", "Modèle non chargé");
    }
  } catch (_) {
    setStatus("error", "Service indisponible");
  }
}

function showEmptyResult() {
  el.resultEmpty.hidden = false;
  el.resultBody.hidden = true;
  el.resultError.hidden = true;
}

function showError(message) {
  el.resultEmpty.hidden = true;
  el.resultBody.hidden = true;
  el.errorText.textContent = message;
  el.resultError.hidden = false;
}

function showResult(data) {
  const probabilities = data.probabilities || {};
  const rows = CLASSES.map((cls) => ({
    ...cls,
    value: Number(probabilities[cls.key] ?? 0),
  }));
  const top = rows.reduce((a, b) => (b.value > a.value ? b : a), rows[0]);

  el.winnerName.textContent = top.name;
  el.winnerSub.textContent =
    "Classe « " + top.en + " » · confiance " + Math.round(top.value * 100) + " %";

  el.bars.replaceChildren();
  for (const row of rows) {
    const li = document.createElement("li");
    li.className = "bar" + (row === top ? " is-winner" : "");

    const head = document.createElement("div");
    head.className = "bar-head";

    const name = document.createElement("span");
    name.className = "bar-name";
    name.textContent = row.name + " (" + row.en + ")";

    const value = document.createElement("span");
    value.className = "bar-value";
    value.textContent = (row.value * 100).toFixed(1) + " %";

    head.append(name, value);

    const track = document.createElement("div");
    track.className = "bar-track";

    const fill = document.createElement("span");
    fill.className = "bar-fill";
    fill.style.width = "0%";
    track.append(fill);
    li.append(head, track);
    el.bars.append(li);

    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        fill.style.width = Math.max(0, Math.min(100, row.value * 100)) + "%";
      });
    });
  }

  el.resultEmpty.hidden = true;
  el.resultError.hidden = true;
  el.resultBody.hidden = false;
}

function setBusy(busy, text) {
  el.dropBusy.hidden = !busy;
  if (text) el.busyText.textContent = text;
  el.resetBtn.disabled = busy;
}

async function errorDetail(res) {
  try {
    const data = await res.json();
    if (typeof data.detail === "string") return data.detail;
    return res.status + " " + res.statusText;
  } catch (_) {
    return res.status + " " + res.statusText;
  }
}

async function predict(file, id) {
  setBusy(true, "Réveil du service…");
  const prefix = await detectApi();
  if (id !== requestId) return;

  if (prefix === null) {
    setBusy(false);
    setStatus("error", "Service indisponible");
    showError(
      "Impossible de joindre l'API. Vérifiez votre connexion, puis réessayez dans une minute."
    );
    return;
  }

  setBusy(true, "Analyse en cours…");
  const form = new FormData();
  form.append("file", file);

  try {
    const res = await fetchWithTimeout(
      API_BASE + prefix + "/predict",
      { method: "POST", body: form },
      TIMEOUT_MS
    );
    if (id !== requestId) return;

    if (!res.ok) {
      setBusy(false);
      const detail = await errorDetail(res);
      showError("L'API a refusé l'image : " + detail);
      return;
    }

    const data = await res.json();
    if (id !== requestId) return;

    setBusy(false);
    setStatus("ok", "Service prêt");
    showResult(data);
  } catch (err) {
    if (id !== requestId) return;
    setBusy(false);
    const timeout = err && err.name === "AbortError";
    showError(
      timeout
        ? "Le service met trop de temps à répondre. Réessayez dans un instant."
        : "Impossible de joindre l'API. Vérifiez votre connexion, puis réessayez."
    );
  }
}

function clearPreview() {
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = null;
  currentFile = null;
  el.previewImg.removeAttribute("src");
  el.fileName.textContent = "";
  el.dropPreview.hidden = true;
  el.dropEmpty.hidden = false;
  el.file.value = "";
  setBusy(false);
  showEmptyResult();
}

function selectFile(file) {
  if (!file) return;

  if (!file.type.startsWith("image/")) {
    showError("Ce fichier n'est pas une image. Choisissez un JPG, PNG, WebP ou GIF.");
    return;
  }
  if (file.size > MAX_BYTES) {
    showError("Image trop volumineuse : 10 Mo maximum.");
    return;
  }

  requestId += 1;
  const id = requestId;

  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = URL.createObjectURL(file);
  currentFile = file;

  el.previewImg.src = objectUrl;
  el.fileName.textContent = file.name + " · " + (file.size / 1024).toFixed(0) + " Ko";
  el.dropEmpty.hidden = true;
  el.dropPreview.hidden = false;
  showEmptyResult();
  predict(file, id);
}

/* les événements */

el.drop.addEventListener("click", (event) => {
  if (event.target === el.resetBtn || el.resetBtn.contains(event.target)) return;
  if (el.dropBusy.hidden === false) return;
  el.file.click();
});

el.drop.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    if (el.dropBusy.hidden === false) return;
    el.file.click();
  }
});

el.file.addEventListener("change", () => {
  if (el.file.files && el.file.files[0]) selectFile(el.file.files[0]);
});

el.resetBtn.addEventListener("click", (event) => {
  event.stopPropagation();
  requestId += 1;
  clearPreview();
});

["dragenter", "dragover"].forEach((type) => {
  el.drop.addEventListener(type, (event) => {
    event.preventDefault();
    el.drop.classList.add("is-drag");
  });
});

["dragleave", "drop"].forEach((type) => {
  el.drop.addEventListener(type, (event) => {
    event.preventDefault();
    el.drop.classList.remove("is-drag");
  });
});

el.drop.addEventListener("drop", (event) => {
  const files = event.dataTransfer && event.dataTransfer.files;
  if (files && files[0]) selectFile(files[0]);
});

document.addEventListener("paste", (event) => {
  const items = event.clipboardData && event.clipboardData.items;
  if (!items) return;
  for (const item of items) {
    if (item.type.startsWith("image/")) {
      const file = item.getAsFile();
      if (file) {
        selectFile(file);
        break;
      }
    }
  }
});

checkHealth();
