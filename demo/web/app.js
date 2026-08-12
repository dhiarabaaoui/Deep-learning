const state = {
  l1: { image: null, name: null, running: false },
  l2: { image: null, name: null, running: false },
  l3: { image: null, name: null, running: false },
};

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const allowedTypes = ["image/jpeg", "image/png", "image/webp"];

const formatPercent = (value) => `${(value * 100).toFixed(1).replace(".", ",")} %`;
const formatTime = (milliseconds) => milliseconds == null ? "—" : milliseconds >= 1000
  ? `${(milliseconds / 1000).toFixed(2).replace(".", ",")} s`
  : `${milliseconds.toFixed(0)} ms`;
const signed = (value, digits, suffix = "") => value == null ? "—" : `${value >= 0 ? "+" : ""}${value.toFixed(digits).replace(".", ",")}${suffix}`;

function showImage(element, data) {
  const stage = element.parentElement;
  if (data) {
    element.src = data;
    stage.classList.add("has-image");
  } else {
    element.removeAttribute("src");
    stage.classList.remove("has-image");
  }
}

function setStatus(tool, message, error = false) {
  const element = $(`#${tool}-status`);
  element.textContent = message;
  element.style.color = error ? "var(--danger)" : "";
}

function validateFile(file) {
  if (!file) return "Aucun fichier sélectionné.";
  if (!allowedTypes.includes(file.type)) return "Utilisez une image PNG, JPG ou WEBP.";
  if (file.size > 12 * 1024 * 1024) return "Cette image dépasse la limite de 12 Mo.";
  return null;
}

function assignImage(tool, imageData, name = "Image réutilisée", exampleSource = null) {
  state[tool].image = imageData;
  state[tool].name = name;
  $$(`.example-choice[data-tool="${tool}"]`).forEach((button) => {
    const active = exampleSource !== null && button.dataset.src === exampleSource;
    button.classList.toggle("active", active);
    button.setAttribute("aria-pressed", String(active));
  });
  $(`#${tool}-preview`).src = imageData;
  $(`#${tool}-drop`).classList.add("has-image");
  $(`#${tool}-run`).disabled = false;
  setStatus(tool, `${name} · prête à être traitée`);

  if (tool === "l1") $("#l2-reuse").disabled = false;
  if (tool === "l2") {
    $("#l3-reuse").disabled = false;
    clearL2Results();
    showImage($("#original-result"), imageData);
  }
}

function readBlob(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(new Error("L’exemple n’a pas pu être chargé."));
    reader.readAsDataURL(blob);
  });
}

async function loadExample(button) {
  const { tool, src, name } = button.dataset;
  setStatus(tool, "Chargement de l’exemple…");
  try {
    const response = await fetch(src);
    if (!response.ok) throw new Error("L’exemple n’a pas pu être chargé.");
    const imageData = await readBlob(await response.blob());
    assignImage(tool, imageData, name, src);
  } catch (error) {
    setStatus(tool, error.message, true);
  }
}

function loadFile(tool, file) {
  const error = validateFile(file);
  if (error) {
    setStatus(tool, error, true);
    return;
  }
  const reader = new FileReader();
  reader.onload = () => assignImage(tool, reader.result, file.name);
  reader.readAsDataURL(file);
}

function wireDropZone(tool) {
  const drop = $(`#${tool}-drop`);
  $(`#${tool}-input`).addEventListener("change", (event) => loadFile(tool, event.target.files[0]));
  ["dragenter", "dragover"].forEach((eventName) => drop.addEventListener(eventName, (event) => {
    event.preventDefault();
    drop.classList.add("dragging");
  }));
  ["dragleave", "drop"].forEach((eventName) => drop.addEventListener(eventName, (event) => {
    event.preventDefault();
    drop.classList.remove("dragging");
  }));
  drop.addEventListener("drop", (event) => loadFile(tool, event.dataTransfer.files[0]));
}

async function post(endpoint, payload) {
  const response = await fetch(endpoint, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.detail || "Le traitement n’a pas pu être terminé.");
  return result;
}

function toggleButton(tool, running, activeText, idleText) {
  state[tool].running = running;
  const button = $(`#${tool}-run`);
  button.disabled = running || !state[tool].image;
  button.classList.toggle("loading", running);
  button.querySelector("span").textContent = running ? activeText : idleText;
}

async function runL1() {
  if (!state.l1.image || state.l1.running) return;
  toggleButton("l1", true, "Vérification en cours", "Vérifier l’image");
  setStatus("l1", "Nous vérifions la nature de votre visuel…");
  try {
    const result = await post("/api/classify", { image_data: state.l1.image });
    const classification = result.classification;
    const isPhoto = classification.label === "Photo";
    $("#l1-placeholder").hidden = true;
    $("#l1-result").hidden = false;
    $("#decision-orb").classList.toggle("non-photo", !isPhoto);
    $("#decision-label").textContent = classification.label;
    $("#decision-confidence").textContent = formatPercent(
      Math.max(classification.photo_probability, classification.non_photo_probability)
    );
    $("#l1-message").textContent = isPhoto
      ? "Cette image peut intégrer un parcours destiné aux contenus photographiques."
      : "Ce visuel a été identifié comme une illustration, un schéma ou un contenu non photographique.";
    setStatus("l1", `Contrôle terminé en ${formatTime(result.total_time_ms)}.`);
  } catch (error) {
    setStatus("l1", error.message, true);
  } finally {
    toggleButton("l1", false, "", "Vérifier l’image");
  }
}

function clearL2Results() {
  showImage($("#degraded-result"), null);
  showImage($("#restored-result"), null);
  ["#psnr-gain", "#ssim-gain", "#mae-gain", "#l2-time"].forEach((id) => $(id).textContent = "—");
}

async function runL2() {
  if (!state.l2.image || state.l2.running) return;
  clearL2Results();
  showImage($("#original-result"), state.l2.image);
  toggleButton("l2", true, "Création du comparatif", "Voir la démonstration");
  setStatus("l2", "Ajout du bruit, puis restauration de la photographie…");
  try {
    const result = await post("/api/denoise", {
      image_data: state.l2.image,
      mode: "simulate_gaussian",
      noise_sigma: 0.15,
    });
    showImage($("#original-result"), result.images.original);
    showImage($("#degraded-result"), result.images.degraded || result.images.original);
    showImage($("#restored-result"), result.images.restored);
    const gains = result.metrics.gains;
    if (gains) {
      $("#psnr-gain").textContent = signed(gains.psnr_gain_db, 2, " dB");
      $("#ssim-gain").textContent = signed(gains.ssim_gain, 3);
      $("#mae-gain").textContent = signed(gains.mae_reduction, 4);
    } else {
      $("#psnr-gain").textContent = "Image réelle";
      $("#ssim-gain").textContent = "Sans référence";
      $("#mae-gain").textContent = "—";
    }
    $("#l2-time").textContent = formatTime(result.inference.inference_time_ms);
    setStatus("l2", `Comparatif créé en ${formatTime(result.total_time_ms)} : photo bruitée face à la photo restaurée.`);
    window.setTimeout(() => {
      $(".l2-results").scrollIntoView({ behavior: "smooth", block: "start" });
    }, 120);
  } catch (error) {
    setStatus("l2", error.message, true);
  } finally {
    toggleButton("l2", false, "", "Voir la démonstration");
  }
}

async function runL3() {
  if (!state.l3.image || state.l3.running) return;
  toggleButton("l3", true, "Création en cours", "Générer la description");
  setStatus("l3", "Nous interprétons la scène et préparons sa description…");
  $("#caption-text").textContent = "“Analyse de la photo en cours…”";
  try {
    const result = await post("/api/caption", { image_data: state.l3.image });
    $("#caption-text").textContent = `“${result.captioning.caption}”`;
    $("#caption-time").textContent = formatTime(result.total_time_ms);
    setStatus("l3", "Description générée avec succès · résultat produit en anglais.");
  } catch (error) {
    $("#caption-text").textContent = "“La description n’a pas pu être générée.”";
    setStatus("l3", error.message, true);
  } finally {
    toggleButton("l3", false, "", "Générer la description");
  }
}

wireDropZone("l1");
wireDropZone("l2");
wireDropZone("l3");

$("#l1-run").addEventListener("click", runL1);
$("#l2-run").addEventListener("click", runL2);
$("#l3-run").addEventListener("click", runL3);
$("#l2-reuse").addEventListener("click", () => assignImage("l2", state.l1.image, "Photo reprise de la solution 01"));
$("#l3-reuse").addEventListener("click", () => assignImage("l3", state.l2.image, "Image reprise de la solution 02"));

$$('.example-choice').forEach((button) => button.addEventListener("click", () => loadExample(button)));
