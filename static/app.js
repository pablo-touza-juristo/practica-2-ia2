const modelSelect = document.getElementById("model");
const textArea = document.getElementById("text");
const predictBtn = document.getElementById("predict");
const summary = document.getElementById("summary");
const probabilities = document.getElementById("probabilities");
const errorBox = document.getElementById("error");

async function loadModels() {
  const response = await fetch("/models");
  const data = await response.json();
  modelSelect.innerHTML = "";
  data.models.forEach((model) => {
    const option = document.createElement("option");
    option.value = model;
    option.textContent = model;
    modelSelect.appendChild(option);
  });
}

function renderProbabilities(items) {
  probabilities.innerHTML = "";
  items.forEach((item) => {
    const row = document.createElement("div");
    row.className = "prob-row";
    const label = document.createElement("span");
  label.textContent = item.label_name || `Clase ${item.label}`;
    const bar = document.createElement("div");
    bar.className = "prob-bar";
    const fill = document.createElement("div");
    fill.className = "prob-fill";
    fill.style.width = `${(item.probability * 100).toFixed(1)}%`;
    bar.appendChild(fill);
    const value = document.createElement("span");
    value.textContent = `${(item.probability * 100).toFixed(2)}%`;
    row.appendChild(label);
    row.appendChild(bar);
    row.appendChild(value);
    probabilities.appendChild(row);
  });
}

predictBtn.addEventListener("click", async () => {
  errorBox.textContent = "";
  summary.textContent = "Clasificando...";
  probabilities.innerHTML = "";

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text: textArea.value,
        model: modelSelect.value,
      }),
    });

    if (!response.ok) {
      const payload = await response.json();
      throw new Error(payload.detail || "Error al clasificar");
    }

    const data = await response.json();
    summary.textContent = `Predicción: ${data.predicted_label_name} (${data.model})`;
    renderProbabilities(data.probabilities);
  } catch (error) {
    summary.textContent = "No hay resultado";
    errorBox.textContent = error.message;
  }
});

loadModels();
