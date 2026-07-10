const API_BASE = window.RL_API_BASE || "http://localhost:8000";

const CATEGORY_COLOR = {
  security: "var(--security)",
  logic: "var(--logic)",
  style: "var(--style)",
  performance: "var(--performance)",
};

function categoryOf(actionName) {
  return actionName.split("_")[0];
}

const codeInput = document.getElementById("code-input");
const languageSelect = document.getElementById("language-select");
const runBtn = document.getElementById("run-btn");
const errorBox = document.getElementById("error-box");
const loadingState = document.getElementById("loading-state");

const decisionPanel = document.getElementById("decision-panel");
const decisionBars = document.getElementById("decision-bars");
const chosenActionEl = document.getElementById("chosen-action");
const latencyEl = document.getElementById("latency");

const contextPanel = document.getElementById("context-panel");
const contextGrid = document.getElementById("context-grid");

const feedbackPanel = document.getElementById("feedback-panel");
const feedbackText = document.getElementById("feedback-text");

function renderDecision(actionProbabilities, chosenAction) {
  decisionBars.innerHTML = "";
  const sorted = [...actionProbabilities].sort((a, b) => b.probability - a.probability);

  for (const { action, probability } of sorted) {
    const row = document.createElement("div");
    row.className = "decision-bar-row" + (action === chosenAction ? " chosen" : "");

    const name = document.createElement("span");
    name.className = "decision-bar-name";
    name.textContent = action;

    const track = document.createElement("div");
    track.className = "decision-bar-track";
    const fill = document.createElement("div");
    fill.className = "decision-bar-fill";
    fill.style.width = "0%";
    fill.style.background = CATEGORY_COLOR[categoryOf(action)] || "var(--ink-soft)";
    track.appendChild(fill);

    const pct = document.createElement("span");
    pct.className = "decision-bar-pct";
    pct.textContent = Math.round(probability * 100) + "%";

    row.appendChild(name);
    row.appendChild(track);
    row.appendChild(pct);
    decisionBars.appendChild(row);

    requestAnimationFrame(() => {
      fill.style.width = Math.max(probability * 100, 2) + "%";
    });
  }

  chosenActionEl.textContent = chosenAction;
  chosenActionEl.style.background = CATEGORY_COLOR[categoryOf(chosenAction)] || "var(--ink-soft)";
}

function renderContext(context, usedContext) {
  contextGrid.innerHTML = "";
  const entries = Object.entries(context);
  if (!usedContext) {
    const note = document.createElement("div");
    note.className = "context-cell";
    note.innerHTML = `<span class="context-key">note</span><div class="context-value" style="font-size:13px;font-weight:400;">This policy was trained on the code embedding alone — these values are shown for reference, not fed to it.</div>`;
    contextGrid.appendChild(note);
  }
  for (const [key, value] of entries) {
    const cell = document.createElement("div");
    cell.className = "context-cell";
    const displayValue = typeof value === "number" ? value.toFixed(2) : String(value);
    cell.innerHTML = `<span class="context-key">${key.replace(/_/g, " ")}</span><div class="context-value">${displayValue}</div>`;
    contextGrid.appendChild(cell);
  }
}

async function runReview() {
  const code = codeInput.value.trim();
  errorBox.hidden = true;
  if (!code) {
    errorBox.textContent = "Paste some code first.";
    errorBox.hidden = false;
    return;
  }

  runBtn.disabled = true;
  loadingState.hidden = false;
  decisionPanel.hidden = true;
  contextPanel.hidden = true;
  feedbackPanel.hidden = true;

  try {
    const res = await fetch(`${API_BASE}/review`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ code, language: languageSelect.value }),
    });

    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      throw new Error(body.detail || `Request failed (${res.status})`);
    }

    const data = await res.json();

    renderDecision(data.action_probabilities, data.action_taken);
    decisionPanel.hidden = false;
    latencyEl.textContent = `${Math.round(data.latency_ms)}ms`;

    renderContext(data.inferred_context, data.used_context);
    contextPanel.hidden = false;

    feedbackText.textContent = data.feedback;
    feedbackPanel.hidden = false;
  } catch (err) {
    errorBox.textContent = err.message || "Something went wrong reaching the API.";
    errorBox.hidden = false;
  } finally {
    runBtn.disabled = false;
    loadingState.hidden = true;
  }
}

runBtn.addEventListener("click", runReview);
codeInput.addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === "Enter") runReview();
});

// Load the real, committed results from the last training run (no live
// compute needed for this section -- it's a static snapshot of an actual
// run's output, checked into the repo as models/eval_results.json).
async function loadResults() {
  const grid = document.getElementById("results-grid");
  try {
    const res = await fetch("results.json");
    if (!res.ok) throw new Error("no results.json yet");
    const r = await res.json();

    const pct = (v) => (typeof v === "number" ? Math.round(v * 100) + "%" : "—");
    const cards = [
      ["Shipped policy (code embedding only)", pct(r.category_accuracy)],
      ["Best fixed guess", pct(r.fixed_best_baseline_accuracy)],
      ["Random", pct(r.random_baseline_accuracy)],
      ["+ bug-type hint (not shipped)", pct(r.full_state_accuracy)],
    ];

    grid.innerHTML = "";
    for (const [label, value] of cards) {
      const card = document.createElement("div");
      card.className = "result-card";
      card.innerHTML = `<span class="result-label">${label}</span><span class="result-value">${value}</span>`;
      grid.appendChild(card);
    }
  } catch {
    grid.innerHTML = `<div class="result-card"><span class="result-label">results.json not published yet — see the repo's models/eval_results.json</span></div>`;
  }
}
loadResults();
