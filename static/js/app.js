/* Smart Parking Detection - dashboard front-end logic. */
"use strict";

const $ = (sel) => document.querySelector(sel);

// --------------------------------------------------------------------------
// Toast helper
// --------------------------------------------------------------------------
let toastTimer = null;
function toast(message, isError = false) {
  const el = $("#toast");
  el.textContent = message;
  el.style.borderColor = isError ? "var(--red)" : "var(--border)";
  el.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add("hidden"), 3000);
}

// --------------------------------------------------------------------------
// Theme toggle
// --------------------------------------------------------------------------
$("#theme-toggle").addEventListener("click", () => {
  const html = document.documentElement;
  const next = html.dataset.theme === "dark" ? "light" : "dark";
  html.dataset.theme = next;
  $("#theme-toggle").textContent = next === "dark" ? "🌙" : "☀️";
  localStorage.setItem("theme", next);
});
const savedTheme = localStorage.getItem("theme");
if (savedTheme) {
  document.documentElement.dataset.theme = savedTheme;
  $("#theme-toggle").textContent = savedTheme === "dark" ? "🌙" : "☀️";
}

// --------------------------------------------------------------------------
// Stats polling + gauge
// --------------------------------------------------------------------------
const GAUGE_CIRC = 2 * Math.PI * 52; // r = 52

function updateGauge(pct) {
  const fg = $("#gauge-fg");
  fg.style.strokeDashoffset = GAUGE_CIRC * (1 - pct / 100);
  fg.style.stroke =
    pct >= 85 ? "var(--red)" : pct >= 50 ? "var(--yellow)" : "var(--green)";
  $("#gauge-pct").textContent = `${Math.round(pct)}%`;
}

async function pollStats() {
  try {
    const res = await fetch("/api/stats");
    const data = await res.json();
    $("#stat-total").textContent = data.total;
    $("#stat-occupied").textContent = data.occupied;
    $("#stat-available").textContent = data.available;
    $("#stat-fps").textContent = data.fps;
    updateGauge(data.occupancy_percentage);

    const pill = $("#status-pill");
    if (data.error) {
      pill.textContent = "● Error";
      pill.className = "pill pill-bad";
    } else {
      pill.textContent = "● Live";
      pill.className = "pill pill-ok";
    }
  } catch (e) {
    $("#status-pill").textContent = "● Offline";
    $("#status-pill").className = "pill pill-bad";
  }
}
setInterval(pollStats, 1000);
pollStats();

// --------------------------------------------------------------------------
// History chart
// --------------------------------------------------------------------------
const chart = new Chart($("#history-chart"), {
  type: "line",
  data: {
    labels: [],
    datasets: [
      {
        label: "Occupancy %",
        data: [],
        borderColor: "#4f8cff",
        backgroundColor: "rgba(79,140,255,0.15)",
        fill: true,
        tension: 0.35,
        pointRadius: 0,
      },
    ],
  },
  options: {
    responsive: true,
    animation: false,
    scales: {
      y: { min: 0, max: 100, ticks: { color: "#8b95a7" }, grid: { color: "rgba(255,255,255,0.05)" } },
      x: { ticks: { color: "#8b95a7", maxTicksLimit: 6 }, grid: { display: false } },
    },
    plugins: { legend: { display: false } },
  },
});

async function pollHistory() {
  try {
    const res = await fetch("/api/history");
    const { history } = await res.json();
    chart.data.labels = history.map((h) => h.time);
    chart.data.datasets[0].data = history.map((h) => h.occupancy_percentage);
    chart.update();
  } catch (e) {
    /* ignore transient errors */
  }
}
setInterval(pollHistory, 3000);
pollHistory();

// --------------------------------------------------------------------------
// Snapshot / CSV / toggle boxes
// --------------------------------------------------------------------------
$("#snapshot-btn").addEventListener("click", async () => {
  const res = await fetch("/api/snapshot", { method: "POST" });
  const data = await res.json();
  if (data.url) {
    window.open(data.url, "_blank");
    toast("Snapshot saved.");
  } else toast(data.error || "Snapshot failed.", true);
});

$("#export-csv").addEventListener("click", () => {
  window.location.href = "/api/export_csv";
});

$("#toggle-boxes").addEventListener("click", async () => {
  const res = await fetch("/api/toggle_detections", { method: "POST" });
  const data = await res.json();
  toast(`Vehicle boxes ${data.show_detections ? "on" : "off"}.`);
});

// --------------------------------------------------------------------------
// Source switching
// --------------------------------------------------------------------------
async function setSource(type, value) {
  toast("Switching source…");
  const res = await fetch("/api/source", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ type, value }),
  });
  const data = await res.json();
  if (data.error) toast(data.error, true);
  else toast("Source updated.");
}

document.querySelectorAll("[data-source]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const type = btn.dataset.source;
    if (type === "webcam") setSource("webcam", $("#webcam-index").value);
    else if (type === "ip") setSource("ip", $("#ip-url").value);
  });
});

$("#upload-btn").addEventListener("click", async () => {
  const input = $("#file-input");
  if (!input.files.length) return toast("Choose a file first.", true);
  const fd = new FormData();
  fd.append("file", input.files[0]);
  toast("Uploading…");
  const res = await fetch("/api/upload", { method: "POST", body: fd });
  const data = await res.json();
  if (data.error) toast(data.error, true);
  else toast(`Playing ${data.filename}.`);
});

// --------------------------------------------------------------------------
// Slot editor
// --------------------------------------------------------------------------
const editor = {
  active: false,
  canvas: $("#editor-canvas"),
  ctx: null,
  bg: new Image(),
  slots: [], // [{id, points:[[x,y]..]}]
  current: [], // points of slot being drawn
};
editor.ctx = editor.canvas.getContext("2d");

function drawEditor() {
  const { ctx, canvas, bg } = editor;
  if (bg.complete && bg.naturalWidth) ctx.drawImage(bg, 0, 0, canvas.width, canvas.height);
  // existing slots
  editor.slots.forEach((slot) => {
    drawPolygon(slot.points, "rgba(46,204,113,0.85)", "rgba(46,204,113,0.2)", slot.id);
  });
  // in-progress slot
  if (editor.current.length) {
    drawPolygon(editor.current, "rgba(245,196,81,0.95)", "rgba(245,196,81,0.2)", null, true);
  }
}

function drawPolygon(points, stroke, fill, id, open = false) {
  const ctx = editor.ctx;
  ctx.beginPath();
  points.forEach((p, i) => (i === 0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1])));
  if (!open) ctx.closePath();
  ctx.lineWidth = 2;
  ctx.strokeStyle = stroke;
  ctx.stroke();
  if (!open) {
    ctx.fillStyle = fill;
    ctx.fill();
  }
  ctx.fillStyle = stroke;
  points.forEach((p) => {
    ctx.beginPath();
    ctx.arc(p[0], p[1], 4, 0, Math.PI * 2);
    ctx.fill();
  });
  if (id != null && points.length) {
    const cx = points.reduce((s, p) => s + p[0], 0) / points.length;
    const cy = points.reduce((s, p) => s + p[1], 0) / points.length;
    ctx.fillStyle = "#fff";
    ctx.font = "bold 16px sans-serif";
    ctx.fillText(id, cx - 5, cy + 5);
  }
}

async function openEditor() {
  // Load existing slots + a fresh raw frame to draw on.
  const [slotsRes] = await Promise.all([fetch("/api/slots")]);
  editor.slots = (await slotsRes.json()).slots || [];
  editor.current = [];

  editor.bg.onload = () => {
    editor.canvas.width = editor.bg.naturalWidth || 1280;
    editor.canvas.height = editor.bg.naturalHeight || 720;
    drawEditor();
  };
  editor.bg.src = "/api/raw_frame?t=" + Date.now();

  editor.active = true;
  $("#video").classList.add("hidden");
  editor.canvas.classList.remove("hidden");
  $("#editor-bar").classList.remove("hidden");
  toast("Editor open. Click 4 corners per slot.");
}

function closeEditor() {
  editor.active = false;
  $("#video").classList.remove("hidden");
  editor.canvas.classList.add("hidden");
  $("#editor-bar").classList.add("hidden");
}

editor.canvas.addEventListener("click", (e) => {
  if (!editor.active) return;
  const rect = editor.canvas.getBoundingClientRect();
  const x = Math.round(((e.clientX - rect.left) / rect.width) * editor.canvas.width);
  const y = Math.round(((e.clientY - rect.top) / rect.height) * editor.canvas.height);
  editor.current.push([x, y]);
  if (editor.current.length === 4) {
    const nextId = editor.slots.length ? Math.max(...editor.slots.map((s) => s.id)) + 1 : 1;
    editor.slots.push({ id: nextId, points: editor.current });
    editor.current = [];
  }
  drawEditor();
});

$("#open-editor").addEventListener("click", openEditor);
$("#exit-editor").addEventListener("click", closeEditor);
$("#undo-point").addEventListener("click", () => {
  if (editor.current.length) editor.current.pop();
  else if (editor.slots.length) editor.slots.pop();
  drawEditor();
});
$("#clear-slots").addEventListener("click", () => {
  editor.slots = [];
  editor.current = [];
  drawEditor();
});
$("#save-slots").addEventListener("click", async () => {
  const res = await fetch("/api/slots", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ slots: editor.slots }),
  });
  const data = await res.json();
  if (data.error) toast(data.error, true);
  else {
    toast(`Saved ${data.count} slots.`);
    closeEditor();
  }
});

// --------------------------------------------------------------------------
// On page load, (re)start the sample parking video from the beginning so a
// browser reload always shows the cars again. Remove this block if you prefer
// the server to keep whatever source was last selected.
// --------------------------------------------------------------------------
window.addEventListener("DOMContentLoaded", () => {
  fetch("/api/source", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ type: "file", value: "sample_parking.mp4" }),
  }).catch(() => {});
});
