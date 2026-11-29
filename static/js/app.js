(() => {
  "use strict";
  const MAX_BYTES = parseInt(document.body.dataset.maxMb || "10", 10) * 1024 * 1024;
  const ALLOWED = ["image/jpeg", "image/png"];
  const $ = (id) => document.getElementById(id);
  let selectedFile = null;
  let previewUrl = null;
  const charts = {};

  // ---------- helpers ----------
  async function api(url, options) {
    let res;
    try { res = await fetch(url, options); }
    catch (e) { throw new Error("Cannot reach the server. Is it running?"); }
    let body = null;
    try { body = await res.json(); } catch (e) { /* non-JSON */ }
    if (!res.ok || !body || body.success === false) {
      throw new Error((body && body.error && body.error.message) || `Request failed (${res.status}).`);
    }
    return body.data;
  }
  function el(tag, props = {}, ...kids) {
    const n = document.createElement(tag);
    Object.entries(props).forEach(([k, v]) => {
      if (k === "class") n.className = v; else if (k === "text") n.textContent = v; else n.setAttribute(k, v);
    });
    kids.forEach((k) => n.append(k));
    return n;
  }
  const pct = (v) => (v == null ? "–" : (v * 100).toFixed(1) + "%");
  const num = (v, d = 3) => (v == null ? "–" : Number(v).toFixed(d));
  const show = (n, on = true) => n.classList.toggle("hidden", !on);

  function banner(msg, isError) {
    const b = $("banner");
    b.textContent = msg || "";
    b.classList.toggle("error", !!isError);
    show(b, !!msg);
  }

  // ---------- health & categories ----------
  async function loadHealth() {
    try {
      const h = await api("/api/health");
      const dot = $("healthDot");
      dot.className = "dot " + (h.status === "ok" ? "ok" : "warn");
      $("healthText").textContent = h.status === "ok"
        ? `Model ready · ${h.categories.length} categor${h.categories.length === 1 ? "y" : "ies"} · ${h.device}`
        : "No trained model";
      banner(h.model_loaded ? "" : (h.message || "No trained model available."), false);
      if (!h.model_loaded) banner(h.message, false);
    } catch (e) {
      $("healthDot").className = "dot err";
      $("healthText").textContent = "Backend unreachable";
      banner(e.message, true);
    }
  }

  async function loadCategories() {
    const sel = $("categorySelect");
    sel.replaceChildren();
    try {
      const { categories } = await api("/api/categories");
      if (!categories.length) {
        sel.append(el("option", { value: "", text: "No trained categories" }));
      }
      categories.forEach((c) => {
        const label = c.backbone_pretrained === false ? `${c.category} (TEST ONLY – untrained backbone)` : c.category;
        sel.append(el("option", { value: c.category, text: label }));
      });
    } catch (e) { sel.append(el("option", { value: "", text: "Unavailable" })); }
    updateButtons();
  }

  // ---------- file selection ----------
  function setError(msg) { const e = $("uploadError"); e.textContent = msg || ""; show(e, !!msg); }

  function chooseFile(file) {
    setError("");
    if (!file) return;
    const okType = ALLOWED.includes(file.type) || /\.(jpe?g|png)$/i.test(file.name);
    if (!okType) return setError("Unsupported format. Please choose a JPG, JPEG or PNG image.");
    if (file.size === 0) return setError("The selected file is empty.");
    if (file.size > MAX_BYTES) return setError(`File is too large (max ${MAX_BYTES / 1024 / 1024} MB).`);
    const url = URL.createObjectURL(file);
    const probe = new Image();
    probe.onload = () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      previewUrl = url; selectedFile = file;
      $("preview").src = url; show($("preview")); show($("dropPrompt"), false);
      $("fileMeta").textContent = `${file.name} · ${(file.size / 1024).toFixed(0)} KB · ${probe.naturalWidth}×${probe.naturalHeight}px`;
      updateButtons();
    };
    probe.onerror = () => { URL.revokeObjectURL(url); setError("This file could not be read as an image."); };
    probe.src = url;
  }

  function clearSelection() {
    selectedFile = null;
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = null;
    $("fileInput").value = "";
    show($("preview"), false); show($("dropPrompt"));
    $("fileMeta").textContent = ""; setError(""); updateButtons();
  }

  function updateButtons() {
    const ready = !!selectedFile && !!$("categorySelect").value;
    $("analyzeBtn").disabled = !ready;
    $("clearBtn").disabled = !selectedFile;
  }

  // ---------- analyze (XHR for upload progress) ----------
  function analyze() {
    if (!selectedFile) return;
    setError("");
    const fd = new FormData();
    fd.append("image", selectedFile);
    fd.append("category", $("categorySelect").value);
    const prog = $("progress"), bar = $("progressBar");
    prog.classList.remove("indeterminate"); bar.style.width = "0%"; show(prog);
    $("analyzeBtn").disabled = true; $("analyzeBtn").textContent = "Analyzing…";

    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/analyze");
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable) bar.style.width = Math.round((e.loaded / e.total) * 100) + "%";
    };
    xhr.upload.onload = () => prog.classList.add("indeterminate"); // server is now running inference
    const finish = () => {
      show(prog, false); $("analyzeBtn").textContent = "Analyze image"; updateButtons();
    };
    xhr.onload = () => {
      finish();
      let body = null;
      try { body = JSON.parse(xhr.responseText); } catch (e) { /* ignore */ }
      if (xhr.status >= 200 && xhr.status < 300 && body && body.success) {
        renderResult(body.data); refreshAll();
      } else {
        setError((body && body.error && body.error.message) || `Analysis failed (${xhr.status}).`);
      }
    };
    xhr.onerror = () => { finish(); setError("Cannot reach the server. Is it running?"); };
    xhr.send(fd);
  }

  function renderResult(r) {
    show($("resultEmpty"), false); show($("resultBody"));
    const pill = $("statusPill");
    pill.className = "status-pill " + r.status; pill.textContent = r.status;
    $("resultMeta").textContent = `Inspection #${r.inspection_id} · ${r.category}`;
    $("rScore").textContent = num(r.anomaly_score, 4);
    $("rThr").textContent = num(r.threshold, 4);
    $("rCount").textContent = r.defect_count;
    $("rCat").textContent = r.defect_category;
    $("imgOriginal").src = r.original_url;
    $("imgAnnotated").src = r.annotated_url + "?t=" + Date.now();
    $("dlPdf").href = `/api/report/${r.inspection_id}.pdf`;
    $("dlCsv").href = `/api/report/${r.inspection_id}.csv`;
    let note = "Score above the threshold indicates an anomaly; the model reports where, not what type.";
    if (r.status === "UNCERTAIN") note = `Score lies within ±10% of the threshold (${r.uncertain_band[0]}–${r.uncertain_band[1]}). Manual review recommended.`;
    if (r.backbone_pretrained === false) note = "WARNING: this model uses an untrained backbone (pipeline test only). Results are not meaningful.";
    $("rNote").textContent = note;
  }

  // ---------- stats / charts ----------
  const PALETTE = { blue: "#3b82f6", cyan: "#22d3ee", red: "#ef4444", green: "#22c55e", yellow: "#eab308", grey: "#64748b" };
  function chart(id, config) {
    if (charts[id]) charts[id].destroy();
    Chart.defaults.color = "#8e9bb0"; Chart.defaults.borderColor = "#2d3644";
    charts[id] = new Chart($(id), config);
  }

  async function loadStats() {
    let s;
    try { s = await api("/api/stats"); } catch (e) { banner(e.message, true); return; }
    $("kpiTotal").textContent = s.total; $("kpiDefective").textContent = s.defective;
    $("kpiNormal").textContent = s.non_defective; $("kpiUncertain").textContent = s.uncertain;

    const ev = s.model_evaluation || [];
    const totalN = ev.reduce((a, c) => a + (c.n_test_images || 0), 0);
    if (ev.length && totalN) {
      const acc = ev.reduce((a, c) => a + c.image_accuracy * c.n_test_images, 0) / totalN;
      $("kpiAcc").textContent = pct(acc);
      $("kpiAccSub").textContent = `Weighted over ${ev.length} categor${ev.length === 1 ? "y" : "ies"}, ${totalN} test images`;
    } else {
      $("kpiAcc").textContent = "Not evaluated"; $("kpiAccSub").textContent = "Train a model to produce evaluation results";
    }

    const has = s.total > 0;
    show($("analyticsEmpty"), !has); show($("charts"), has);
    if (has) {
      chart("chStatus", { type: "doughnut", data: { labels: ["Defective", "Non-defective", "Uncertain"],
        datasets: [{ data: [s.defective, s.non_defective, s.uncertain], backgroundColor: [PALETTE.red, PALETTE.green, PALETTE.yellow], borderWidth: 0 }] },
        options: { plugins: { legend: { position: "bottom" } } } });
      const defLabels = s.by_defect_category.map((d) => d.label);
      chart("chDefect", { type: "bar", data: { labels: defLabels.length ? defLabels : ["No defects found"],
        datasets: [{ label: "Flagged images", data: defLabels.length ? s.by_defect_category.map((d) => d.n) : [0], backgroundColor: PALETTE.cyan }] },
        options: { plugins: { legend: { display: false } }, scales: { y: { beginAtZero: true, ticks: { precision: 0 } } } } });
      chart("chProduct", { type: "bar", data: { labels: s.by_product_category.map((d) => d.label),
        datasets: [{ label: "Total", data: s.by_product_category.map((d) => d.total), backgroundColor: PALETTE.blue },
                   { label: "Defective", data: s.by_product_category.map((d) => d.defective), backgroundColor: PALETTE.red }] },
        options: { scales: { y: { beginAtZero: true, ticks: { precision: 0 } } } } });
      chart("chTrend", { type: "line", data: { labels: s.trend.map((d) => d.day),
        datasets: [{ label: "Total", data: s.trend.map((d) => d.total), borderColor: PALETTE.blue, tension: .3 },
                   { label: "Defective", data: s.trend.map((d) => d.defective), borderColor: PALETTE.red, tension: .3 },
                   { label: "Non-defective", data: s.trend.map((d) => d.normal), borderColor: PALETTE.green, tension: .3 }] },
        options: { scales: { y: { beginAtZero: true, ticks: { precision: 0 } } } } });
    }

    // evaluation table
    const tb = $("evalTable").querySelector("tbody"); tb.replaceChildren();
    show($("evalEmpty"), !ev.length); show($("evalTable"), !!ev.length);
    ev.forEach((c) => {
      const tr = el("tr");
      [c.category, pct(c.image_accuracy), pct(c.precision), pct(c.recall), pct(c.f1),
       num(c.image_auroc, 4), c.pixel_auroc == null ? "–" : num(c.pixel_auroc, 4), c.n_test_images ?? "–"]
        .forEach((v) => tr.append(el("td", { text: String(v) })));
      tb.append(tr);
    });
  }

  // ---------- history ----------
  async function loadHistory() {
    let h;
    try { h = await api("/api/history?limit=25"); } catch (e) { banner(e.message, true); return; }
    const tb = $("historyTable").querySelector("tbody"); tb.replaceChildren();
    const has = h.items.length > 0;
    show($("historyEmpty"), !has); show($("historyTable"), has);
    $("exportAll").classList.toggle("hidden", !has); $("resetBtn").disabled = !has;
    h.items.forEach((it) => {
      const tr = el("tr");
      const img = el("img", { class: "thumb", src: it.annotated_url, alt: "" });
      tr.append(el("td", { text: "#" + it.inspection_id }),
        el("td", { text: it.inspected_at.replace("T", " ") }),
        el("td", {}, img, el("span", { class: "fname", text: it.image_filename })),
        el("td", { text: it.product_category }),
        el("td", {}, el("span", { class: "tag " + it.prediction_status, text: it.prediction_status })),
        el("td", { text: num(it.anomaly_score, 4) }),
        el("td", { text: String(it.defect_count) }),
        el("td", {}, el("a", { class: "btn ghost sm", href: `/api/report/${it.inspection_id}.pdf`, text: "PDF" }), " ",
                     el("a", { class: "btn ghost sm", href: `/api/report/${it.inspection_id}.csv`, text: "CSV" })));
      tb.append(tr);
    });
  }

  function refreshAll() { loadStats(); loadHistory(); }

  // ---------- reset modal ----------
  function openModal() { $("confirmInput").value = ""; $("confirmBtn").disabled = true; show($("modal")); $("confirmInput").focus(); }
  function closeModal() { show($("modal"), false); }
  async function doReset() {
    try {
      await api("/api/reset", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ confirm: "RESET" }) });
      closeModal();
      show($("resultBody"), false); show($("resultEmpty"));
      refreshAll();
    } catch (e) { closeModal(); banner(e.message, true); }
  }

  // ---------- wiring ----------
  function init() {
    const dz = $("dropzone"), input = $("fileInput");
    $("browseBtn").addEventListener("click", (e) => { e.stopPropagation(); input.click(); });
    dz.addEventListener("click", (e) => { if (!selectedFile && e.target !== $("browseBtn")) input.click(); });
    dz.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
    input.addEventListener("change", () => chooseFile(input.files[0]));
    ["dragenter", "dragover"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("drag"); }));
    ["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("drag"); }));
    dz.addEventListener("drop", (e) => chooseFile(e.dataTransfer.files[0]));
    $("categorySelect").addEventListener("change", updateButtons);
    $("analyzeBtn").addEventListener("click", analyze);
    $("clearBtn").addEventListener("click", clearSelection);
    $("resetBtn").addEventListener("click", openModal);
    $("cancelBtn").addEventListener("click", closeModal);
    $("confirmInput").addEventListener("input", (e) => { $("confirmBtn").disabled = e.target.value !== "RESET"; });
    $("confirmBtn").addEventListener("click", doReset);
    $("modal").addEventListener("click", (e) => { if (e.target === $("modal")) closeModal(); });
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeModal(); });
    loadHealth(); loadCategories(); refreshAll();
  }
  document.addEventListener("DOMContentLoaded", init);
})();
