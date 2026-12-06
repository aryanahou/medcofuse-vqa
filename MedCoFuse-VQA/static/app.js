"use strict";
(() => {
  const $ = (sel, el = document) => el.querySelector(sel);
  const el = {
    modelSelect: $("#modelSelect"), statusPill: $("#statusPill"), statusText: $("#statusText"), aboutBtn: $("#aboutBtn"),
    mockBanner: $("#mockBanner"), uploadBtn: $("#uploadBtn"), fileInput: $("#fileInput"), sampleList: $("#sampleList"),
    sampleCount: $("#sampleCount"), sampleHint: $("#sampleHint"), overlaySeg: $("#overlaySeg"), sourceSelect: $("#sourceSelect"),
    opacity: $("#opacity"), showInput: $("#showInput"), stage: $("#stage"), emptyState: $("#emptyState"),
    emptyNote: $("#emptyNote"), canvasWrap: $("#canvasWrap"), photo: $("#photo"), overlay: $("#overlay"), imageMeta: $("#imageMeta"),
    legend: $("#legend"), legendText: $("#legendText"), domainSeg: $("#domainSeg"), domainHint: $("#domainHint"),
    domainNote: $("#domainNote"),
    askForm: $("#askForm"), question: $("#question"), askBtn: $("#askBtn"), chipsLabel: $("#chipsLabel"), chips: $("#chips"),
    error: $("#error"), result: $("#result"), historyBlock: $("#historyBlock"), history: $("#history"),
    about: $("#about"), aboutBody: $("#aboutBody"),
  };

  const S = {
    status: null, modelId: null, datasets: [], dataset: null, samples: [], sample: null,
    image: null, blob: null, blobName: null, results: [], current: null, nextId: 1,
    overlay: "attention", source: "Ensemble", opacity: 0.6, showInput: false,
    busy: false, uploading: false, deepLink: parseDeepLink(), autoDetect: false, domainNote: null,
  };

  // ---------- small helpers ----------
  function esc(s) {
    return String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }
  function pct(p) {
    if (p == null || isNaN(p)) return "–";
    const v = p * 100;
    return v > 0 && v < 1 ? "<1%" : v > 99 && v < 100 ? ">99%" : `${Math.round(v)}%`;
  }
  const cap = s => (s ? s.charAt(0).toUpperCase() + s.slice(1) : s);
  const sameQ = (a, b) => a.trim().toLowerCase().replace(/[?.!\s]+$/, "") === b.trim().toLowerCase().replace(/[?.!\s]+$/, "");

  async function api(path, opts = {}) {
    const init = { method: opts.method || "GET", headers: {} };
    if (opts.json !== undefined) {
      init.method = opts.method || "POST";
      init.headers["Content-Type"] = "application/json";
      init.body = JSON.stringify(opts.json);
    } else if (opts.body !== undefined) {
      init.method = "POST";
      init.body = opts.body;
      Object.assign(init.headers, opts.headers || {});
    }
    let res;
    try {
      res = await fetch(path, init);
    } catch (e) {
      throw new Error("Cannot reach the server. Is it still running?");
    }
    let data = null;
    try { data = await res.json(); } catch (e) { /* not JSON */ }
    if (!res.ok) throw new Error((data && data.error) || `Request failed (${res.status})`);
    return data;
  }

  function parseDeepLink() {
    const p = new URLSearchParams(location.search);
    if (!p.has("case") && !p.has("model")) return null;
    return { model: p.get("model"), case: p.get("case"), q: p.get("q") };
  }

  function showError(msg) {
    el.error.textContent = msg;
    el.error.hidden = !msg;
  }

  // ---------- colour map (inferno-like) for the heat maps ----------
  const STOPS = [[0, [0, 0, 4]], [0.25, [87, 16, 110]], [0.5, [188, 55, 84]], [0.75, [249, 142, 9]], [1, [252, 255, 164]]];
  const LUT = Array.from({ length: 256 }, (_, i) => {
    const t = i / 255;
    let k = 0;
    while (k < STOPS.length - 2 && t > STOPS[k + 1][0]) k++;
    const [t0, c0] = STOPS[k], [t1, c1] = STOPS[k + 1];
    const f = (t - t0) / (t1 - t0);
    return c0.map((v, j) => Math.round(v + (c1[j] - v) * f));
  });
  // weak values fade out, strong ones are fully opaque; real attention maps are spread out, so the ramp starts low
  const alphaOf = v => { const t = Math.min(1, Math.max(0, (v - 0.10) / 0.45)); return t * t * (3 - 2 * t); };

  // ---------- status / model ----------
  let pollTimer = null;
  async function refreshStatus() {
    clearTimeout(pollTimer);
    let st;
    try {
      st = await api("/api/status");
    } catch (e) {
      setStatus("error", "Server unreachable");
      pollTimer = setTimeout(refreshStatus, 3000);
      return;
    }
    S.status = st;
    el.mockBanner.hidden = !st.mock;
    renderModelSelect();
    renderEmptyNote(st);
    if (st.state === "loading") {
      const dl = st.download;
      setStatus("loading", dl ? `Downloading model${dl.total ? ` ${Math.min(99, Math.floor(100 * dl.done / dl.total))}%` : ""}` : "Loading model");
      pollTimer = setTimeout(refreshStatus, 1000);
    } else if (st.state === "ready") {
      const dev = st.device === "cuda" ? `GPU, ${st.precision}` : st.device === "cpu" ? "CPU" : st.device;
      setStatus("ready", `Ready · ${dev}`);
      if (st.model && st.model.id !== S.modelId) await onModelReady(st.model);
    } else if (st.state === "error") {
      setStatus("error", "Model failed to load");
      showError(`The model could not be loaded:\n${st.message}`);
    } else {
      setStatus("", st.message || "No model");
    }
    updateControls();
  }

  function setStatus(kind, text) {
    el.statusPill.className = `status ${kind}`;
    el.statusText.textContent = text;
    el.statusPill.title = (S.status && S.status.message) || "";
  }

  function renderEmptyNote(st) {
    let t = "Upload an image or pick a sample case on the left.";
    if (st.state === "loading") {
      const dl = st.download;
      t = dl && dl.total
        ? `Downloading the model (${Math.round(dl.done / 1e6)} of ${Math.round(dl.total / 1e6)} MB). This happens on the first start only.`
        : "The model is starting. This can take a minute.";
    } else if (st.state === "error") {
      t = "The model could not be loaded.";
    }
    el.emptyNote.textContent = t;
  }

  function renderModelSelect() {
    const st = S.status;
    el.modelSelect.closest("label").hidden = st.switchable === false;
    const current = st.model ? st.model.id : null;
    const opts = st.bundles.map(b => `<option value="${esc(b.id)}">${esc(b.label)}${b.error ? " (unreadable)" : ""}</option>`).join("");
    if (el.modelSelect.dataset.opts !== opts) {
      el.modelSelect.innerHTML = opts;
      el.modelSelect.dataset.opts = opts;
    }
    if (current && st.state !== "loading") el.modelSelect.value = current;
    el.modelSelect.disabled = st.state === "loading" || st.bundles.length < 2;
  }

  async function switchModel(id) {
    showError("");
    try {
      await api("/api/model", { json: { id } });
      S.modelId = null;
      setStatus("loading", "Loading model");
      updateControls();
      refreshStatus();
    } catch (e) {
      showError(e.message);
      renderModelSelect();
    }
  }

  async function onModelReady(model) {
    S.modelId = model.id;
    S.datasets = model.datasets;
    if (!S.datasets.some(d => d.id === S.dataset)) S.dataset = S.datasets.length ? S.datasets[0].id : null;
    S.results = [];
    S.current = null;
    renderDomains();
    renderResult();
    renderHistory();
    await loadSamples();
    if (S.blob) {                                // the server forgets images when the model changes
      const keep = S.sample && S.samples.find(s => s.id === S.sample.id);
      await uploadBlob(S.blob, S.blobName, keep || null);
    }
    renderChips();
    runDeepLink();
  }

  // ---------- samples ----------
  async function loadSamples() {
    try {
      S.samples = (await api("/api/samples")).samples;
    } catch (e) {
      S.samples = [];
    }
    renderSamples();
  }

  function renderSamples() {
    el.sampleCount.textContent = S.samples.length ? String(S.samples.length) : "";
    el.sampleHint.hidden = !S.samples.length;
    if (!S.samples.length) {
      el.sampleList.innerHTML = `<div class="sample-empty">This model bundle has no sample cases. Build it with <code>tools/build_bundle.py</code> to add verified examples.</div>`;
      return;
    }
    const order = S.datasets.map(d => d.id);
    const groups = {};
    S.samples.forEach(s => { (groups[s.dataset] = groups[s.dataset] || []).push(s); });
    const rank = k => (order.includes(k) ? order.indexOf(k) : order.length);
    const keys = Object.keys(groups).sort((a, b) => rank(a) - rank(b));
    const rankOf = s => (s.demo ? 0 : 1);            // the order "<dataset> example N" was numbered in
    el.sampleList.innerHTML = keys.map(k => {
      const info = groups[k][0].dataset_info;
      const items = groups[k].slice().sort((a, b) => rankOf(a) - rankOf(b) || a.index - b.index).map(s => `
        <button type="button" class="sample${S.sample && S.sample.id === s.id ? " on" : ""}" data-i="${s.index}" title="${esc(s.title)}">
          <img src="${esc(s.url)}" alt="" loading="lazy">
          <span><span class="sample-title">${esc(s.title)}</span></span>
        </button>`).join("");
      const dom = info.domain === "pathology" ? "pathology" : "radiology";
      return `<div class="sample-group ${dom}"><i class="dot"></i>${dom === "pathology" ? "Pathology" : "Radiology"} · ${esc(info.source)}<span class="src">test set</span></div>${items}`;
    }).join("");
  }

  async function openSample(sample, askIndex) {
    if (S.uploading) return;
    showError("");
    try {
      const res = await fetch(sample.url);
      if (!res.ok) throw new Error("Could not load the sample image.");
      const blob = await res.blob();
      if (S.datasets.some(d => d.id === sample.dataset)) S.dataset = sample.dataset;
      S.domainNote = null;
      renderDomains();
      await uploadBlob(blob, sample.file || sample.title, sample);
      if (askIndex != null && sample.questions[askIndex]) {
        const q = sample.questions[askIndex];
        el.question.value = cap(q.question);
        await askQuestion(q.question);
      }
    } catch (e) {
      showError(e.message);
    }
  }

  // ---------- upload ----------
  async function uploadBlob(blob, name, sample) {
    if (!S.status || S.status.state !== "ready") { showError("The model is not ready yet."); return; }
    S.uploading = true;
    el.stage.classList.add("busy");
    updateControls();
    try {
      const meta = await api("/api/images", {
        body: blob,
        headers: { "Content-Type": blob.type || "application/octet-stream", "X-Filename": encodeURIComponent(name || "image") },
      });
      S.image = meta;
      S.blob = blob;
      S.blobName = name;
      S.sample = sample || null;
      S.autoDetect = !sample;
      if (!sample) S.domainNote = null;
      S.results = [];
      S.current = null;
      showError("");
      showPhoto();
      renderSamples();
      renderChips();
      renderResult();
      renderHistory();
    } catch (e) {
      showError(e.message);
    } finally {
      S.uploading = false;
      el.stage.classList.remove("busy");
      updateControls();
    }
  }

  function showPhoto() {
    if (!S.image) {
      el.canvasWrap.hidden = true;
      el.emptyState.hidden = false;
      el.imageMeta.textContent = "";
      return;
    }
    el.emptyState.hidden = true;
    el.canvasWrap.hidden = false;
    const src = S.showInput ? S.image.input_url : S.image.display_url;
    if (el.photo.getAttribute("src") !== src) {
      el.photo.onload = () => {
        layoutStage();
        if (S.autoDetect) { S.autoDetect = false; autoDomain(); }
      };
      el.photo.src = src;
    } else {
      layoutStage();
    }
    const parts = [S.image.name, `${S.image.width} × ${S.image.height} px`];
    if (S.sample) parts.push(`${S.sample.dataset_info.source} test set`);
    if (S.showInput && S.status && S.status.model) parts.push(`network input ${S.status.model.img_size} px, trimmed and padded to a square`);
    el.imageMeta.textContent = parts.join(" · ");
    el.imageMeta.title = el.imageMeta.textContent;
  }

  function layoutStage() {
    if (el.canvasWrap.hidden || !el.photo.naturalWidth) return;
    const cs = getComputedStyle(el.stage);
    const aw = el.stage.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
    const ah = el.stage.clientHeight - parseFloat(cs.paddingTop) - parseFloat(cs.paddingBottom);
    const nw = el.photo.naturalWidth, nh = el.photo.naturalHeight;
    const k = Math.min(aw / nw, ah / nh, 4);
    const w = Math.max(1, Math.floor(nw * k)), h = Math.max(1, Math.floor(nh * k));
    el.canvasWrap.style.width = `${w}px`;
    el.canvasWrap.style.height = `${h}px`;
    const dpr = window.devicePixelRatio || 1;
    el.overlay.width = Math.round(w * dpr);
    el.overlay.height = Math.round(h * dpr);
    drawOverlay();
  }

  // ---------- heat map ----------
  function currentMap() {
    const r = S.current;
    if (!r || !r.heatmaps || S.overlay === "off") return null;
    const set = r.heatmaps[S.overlay];
    if (!set) return null;
    const src = (r.heatmaps.sources || []).find(x => x.name === S.source);
    return { grid: r.heatmaps.grid, values: (src && set[src.id]) || set.ensemble };
  }

  function drawOverlay() {
    const ctx = el.overlay.getContext("2d");
    ctx.clearRect(0, 0, el.overlay.width, el.overlay.height);
    const m = currentMap();
    renderLegend(m);
    if (!m || !S.image || el.canvasWrap.hidden) return;
    const [gh, gw] = m.grid;
    const off = document.createElement("canvas");
    off.width = gw; off.height = gh;
    const octx = off.getContext("2d");
    const img = octx.createImageData(gw, gh);
    for (let i = 0; i < gw * gh; i++) {
      const v = Math.min(1, Math.max(0, m.values[i] || 0));
      const c = LUT[Math.round(v * 255)];
      img.data[4 * i] = c[0]; img.data[4 * i + 1] = c[1]; img.data[4 * i + 2] = c[2];
      img.data[4 * i + 3] = Math.round(255 * alphaOf(v));
    }
    octx.putImageData(img, 0, 0);
    const W = el.overlay.width, H = el.overlay.height;
    ctx.save();
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.globalAlpha = S.opacity;
    if (S.showInput) {
      ctx.drawImage(off, 0, 0, W, H);
    } else {
      const cb = S.image.content_box, ob = S.image.overlay_box;
      ctx.beginPath();
      ctx.rect(cb[0] * W, cb[1] * H, cb[2] * W, cb[3] * H);
      ctx.clip();
      ctx.drawImage(off, ob[0] * W, ob[1] * H, ob[2] * W, ob[3] * H);
    }
    ctx.restore();
  }

  function renderLegend(m) {
    el.legend.hidden = !m;
    if (!m) return;
    const r = S.current;
    let text = S.overlay === "attention"
      ? "Attention: where the answer was read from"
      : "Grad-CAM: regions that raised this answer";
    if (S.overlay === "gradcam" && r.heatmaps.gradcam_empty) text = "Grad-CAM: no region raised this answer";
    el.legendText.textContent = text;
  }

  function renderSourceSelect() {
    // The networks whose map can be shown: from the current answer, or (before any answer) from the selected image
    // type's ensemble, so the choice can be made first. Options are network names, the same in both cases.
    const r = S.current;
    let names = r && r.heatmaps && r.heatmaps.sources ? r.heatmaps.sources.map(x => x.name) : [];
    if (!names.length) {
      const d = S.datasets.find(x => x.id === S.dataset);
      const ens = d && d.ensemble ? d.ensemble.map(e => e.model) : [];
      names = ens.length > 1 ? ["Ensemble", ...ens] : ens;
    }
    if (!names.length) names = ["Ensemble"];
    const html = names.map(n => `<option value="${esc(n)}">${esc(n)}</option>`).join("");
    if (el.sourceSelect.dataset.opts !== html) {
      el.sourceSelect.innerHTML = html;
      el.sourceSelect.dataset.opts = html;
    }
    if (!names.includes(S.source)) S.source = names[0];
    el.sourceSelect.value = S.source;
    el.sourceSelect.disabled = names.length < 2;
  }

  // ---------- domains and chips ----------
  function renderDomains() {
    el.domainSeg.innerHTML = S.datasets.map(d => {
      const dom = d.domain === "pathology" ? "pathology" : "radiology";
      return `<button type="button" data-d="${esc(d.id)}" class="${dom}${d.id === S.dataset ? " on" : ""}" aria-pressed="${d.id === S.dataset}" title="${esc(d.detail)}"><span class="d-l">${dom === "pathology" ? "Pathology" : "Radiology"}</span><span class="d-s">${esc(d.source)}</span></button>`;
    }).join("");
    const d = S.datasets.find(x => x.id === S.dataset);
    el.domainHint.textContent = d ? d.detail : "";
    el.domainNote.textContent = S.domainNote || "";
    el.domainNote.hidden = !S.domainNote;
  }

  // An uploaded image does not say which benchmark it resembles. Colour separates the two domains well enough:
  // stained slides and specimen photos are coloured, scans are greyscale. SLAKE vs VQA-RAD stays the user's choice.
  function imageChroma(img) {
    try {
      const c = document.createElement("canvas");
      c.width = c.height = 48;
      const x = c.getContext("2d", { willReadFrequently: true });
      x.drawImage(img, 0, 0, 48, 48);
      const d = x.getImageData(0, 0, 48, 48).data;
      let sum = 0, n = 0;
      for (let i = 0; i < d.length; i += 4) {
        const mx = Math.max(d[i], d[i + 1], d[i + 2]), mn = Math.min(d[i], d[i + 1], d[i + 2]);
        if (mx < 16) continue;                     // black borders and padding
        sum += mx - mn; n++;
      }
      return n ? sum / n : null;
    } catch (e) {
      return null;
    }
  }

  function autoDomain() {
    const ch = imageChroma(el.photo);
    if (ch == null) return;
    const want = ch >= 22 ? "pathology" : ch <= 6 ? "radiology" : null;
    if (!want || domainOf(S.dataset) === want) return;
    const target = S.datasets.find(d => d.domain === want);
    if (!target) return;
    S.dataset = target.id;
    S.domainNote = want === "pathology"
      ? "Switched to Pathology: the image is in colour, like a stained slide."
      : "Switched to Radiology: the image is greyscale, like a scan.";
    renderDomains();
    renderChips();
    renderSourceSelect();
  }

  function domainOf(id) {
    return (S.status && S.status.domains && S.status.domains[id]) || "radiology";
  }

  function renderChips() {
    const asked = q => S.results.some(r => sameQ(r.question, q));
    let items;
    if (S.sample && S.sample.questions.length) {
      el.chipsLabel.textContent = "Verified questions for this case";
      items = S.sample.questions.map(q => ({ q: q.question, ref: q.answer }));
    } else {
      el.chipsLabel.textContent = S.image ? "Suggestions" : "Suggestions (upload an image first)";
      const sug = (S.status && S.status.suggestions) || {};
      items = (sug[domainOf(S.dataset)] || []).map(q => ({ q }));
    }
    const icon = done => done
      ? `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="m3.5 8.5 3 3 6-7" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>`
      : `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3 8h9m-3.5-3.5L12 8l-3.5 3.5" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
    el.chips.innerHTML = items.map((it, i) => {
      const done = asked(it.q);
      return `<button type="button" class="chip${done ? " done" : ""}" data-i="${i}">
        <span class="q">${icon(done)}<span>${esc(cap(it.q))}</span></span>
      </button>`;
    }).join("");
    el.chips._items = items;
    updateControls();
  }

  function setDataset(id) {
    if (id === S.dataset) return;
    S.dataset = id;
    S.domainNote = null;
    renderDomains();
    renderChips();
    renderSourceSelect();
  }

  // ---------- asking ----------
  function referenceFor(q) {
    if (!S.sample) return null;
    const hit = S.sample.questions.find(x => sameQ(x.question, q));
    return hit ? hit.answer : null;
  }

  async function askQuestion(q, retried) {
    q = (q || "").trim();
    if (!q) { el.question.focus(); return; }
    if (!S.image) { showError("Upload an image or choose a sample case first."); return; }
    if (S.busy) return;
    showError("");
    S.busy = true;
    el.stage.classList.add("busy");
    updateControls();
    try {
      const res = await api("/api/ask", { json: { image_id: S.image.image_id, question: q, dataset: S.dataset, reference: referenceFor(q) } });
      res.id = S.nextId++;
      res.datasetLabel = (S.datasets.find(d => d.id === res.dataset) || {}).label || res.dataset;
      S.results.unshift(res);
      S.current = res;
      if (S.overlay === "off") setOverlay("attention");
      renderResult();
      renderHistory();
      renderChips();
      drawOverlay();
      loadReliance(res);
    } catch (e) {
      if (!retried && /no longer in memory/i.test(e.message) && S.blob) {
        S.busy = false;
        await uploadBlob(S.blob, S.blobName, S.sample);
        return await askQuestion(q, true);
      }
      showError(e.message);
    } finally {
      S.busy = false;
      el.stage.classList.remove("busy");
      updateControls();
    }
  }

  async function loadReliance(res) {
    res.reliance = { pending: true };
    renderReliance(res);
    try {
      res.reliance = await api("/api/reliance", { json: { image_id: S.image.image_id, question: res.question, dataset: res.dataset } });
    } catch (e) {
      res.reliance = { available: false, reason: e.message };
    }
    renderReliance(res);
  }

  function renderReliance(res) {
    if (S.current !== res) return;
    const box = $("#reliance", el.result);
    if (!box) return;
    const r = res.reliance || {};
    if (r.pending) { box.innerHTML = `<span class="small">Checking the same question on other images…</span>`; return; }
    if (!r.available) { box.innerHTML = `<span class="small">${esc(r.reason || "Not available.")}</span>`; return; }
    const d = r.delta;
    const [cls, word] = d >= 0.25 ? ["strong", "Strong"] : d >= 0.10 ? ["moderate", "Moderate"] : ["weak", "Weak: the answer comes mostly from the question"];
    const dom = domainOf(res.dataset);
    box.innerHTML = `<span class="reliance-verdict ${cls}">${word}</span><br>
      <span class="small">“${esc(r.answer)}” gets ${pct(r.p_image)} with this image and ${pct(r.p_other)} on average with
      ${r.n} unrelated ${esc(dom)} images; the answer changed on ${r.changed} of ${r.n}.</span>`;
  }

  function renderResult() {
    const r = S.current;
    renderSourceSelect();
    if (!r) { el.result.hidden = true; el.result.innerHTML = ""; return; }
    el.result.hidden = false;
    el.result.className = "block result";
    const c = Math.max(0, Math.min(1, r.confidence || 0));
    const level = c >= 0.7 ? "" : c >= 0.4 ? " mid" : " low";
    const closed = r.kind === "closed";
    const bars = r.alternatives.map(a => `
      <li class="${a.answer === r.answer ? "top" : ""}"><span class="lbl" title="${esc(a.answer)}">${esc(a.answer)}</span>
      <span class="bar"><i style="width:${Math.max(1, Math.round(a.p * 100))}%"></i></span><span class="val">${pct(a.p)}</span></li>`).join("");
    const models = r.models.map(m => `
      <tr><td>${esc(m.name)}${m.tta ? ' <span class="small">+ TTA</span>' : ""}</td><td>${esc(m.answer)}</td>
      <td class="num">${pct(m.confidence)}</td><td class="num">${m.weight.toFixed(2)}</td></tr>`).join("");
    const scale = r.scale ? `
      <div class="kv"><span>Image detail used</span><span>
        <span class="split" aria-hidden="true"><i style="width:${Math.round(r.scale.fine * 100)}%"></i></span>
        <span class="small">Fine map (1/16 resolution) ${pct(r.scale.fine)} · coarse map (1/32) ${pct(r.scale.coarse)}</span></span></div>` : "";
    const qType = closed ? `Yes/no (router ${pct(r.p_closed)})` : `Open-ended (router ${pct(1 - r.p_closed)})`;
    el.result.innerHTML = `
      <div class="result-q">${esc(cap(r.question))}</div>
      <div class="answer-row">
        <div class="answer">${esc(cap(r.answer))}</div>
        <div class="conf${level}" title="Confidence of this answer">
          <svg class="ring" viewBox="0 0 36 36" aria-hidden="true"><circle class="bg" cx="18" cy="18" r="15.915"/>
            <circle class="fg" cx="18" cy="18" r="15.915" stroke-dasharray="${(c * 100).toFixed(1)} 100"/></svg>
          <div class="conf-val">${pct(r.confidence)}</div><div class="conf-label">confidence</div></div>
      </div>
      <div class="tags"><span class="tag">${closed ? "Yes/no question" : r.choices ? "Choice question" : "Open question"}</span>
        <span class="tag time">${(r.elapsed_ms / 1000).toFixed(1)} s · ${esc(r.datasetLabel || r.dataset)}</span></div>
      <div class="sub">${closed ? "Yes or no" : r.choices ? "Options named in the question" : "Most likely answers"}</div>
      <ul class="bars">${bars}</ul>
      <details class="explain" open>
        <summary>How the answer was formed</summary>
        <table class="models"><thead><tr><th>Network</th><th>Answer</th><th class="num">Conf.</th><th class="num">Weight</th></tr></thead>
        <tbody>${models}</tbody></table>
        <div class="kv"><span>Question read as</span><span>${qType}</span></div>
        ${scale}
        <div class="kv"><span>Image reliance</span><span id="reliance"></span></div>
      </details>`;
    renderReliance(r);
  }

  function renderHistory() {
    const items = S.results;
    el.historyBlock.hidden = items.length < 2;
    el.history.innerHTML = items.map(r => `
      <li tabindex="0" data-id="${r.id}" class="${r === S.current ? "on" : ""}">
        <span class="h-q" title="${esc(r.question)}">${esc(cap(r.question))}</span><span class="h-a">${esc(r.answer)} <span class="small">${pct(r.confidence)}</span></span>
      </li>`).join("");
  }

  function selectHistory(id) {
    const r = S.results.find(x => x.id === Number(id));
    if (!r) return;
    S.current = r;
    renderResult();
    renderHistory();
    drawOverlay();
  }

  // ---------- controls ----------
  function setOverlay(v) {
    S.overlay = v;
    el.overlaySeg.querySelectorAll("button").forEach(b => b.classList.toggle("on", b.dataset.v === v));
    renderSourceSelect();
    drawOverlay();
  }

  function updateControls() {
    const ready = S.status && S.status.state === "ready";
    document.querySelector(".viewer-toolbar").classList.toggle("inactive", !S.image);
    const can = ready && S.image && !S.busy && !S.uploading;
    el.askBtn.disabled = !can;
    el.askBtn.innerHTML = S.busy ? `<span class="spinner"></span>Running` : "Ask";
    el.uploadBtn.disabled = !ready || S.uploading;
    el.question.disabled = !ready;
    el.chips.querySelectorAll(".chip").forEach(c => { c.disabled = !can; });
    el.domainSeg.querySelectorAll("button").forEach(b => { b.disabled = S.busy; });
  }

  function renderAbout() {
    const st = S.status || {};
    const m = st.model;
    if (!m) { el.aboutBody.innerHTML = `<p>No model is loaded.</p>`; return; }
    const bench = m.benchmark && m.benchmark.datasets ? m.benchmark.datasets : null;
    const rows = m.datasets.map(d => {
      const ens = d.ensemble.map(e => `${esc(e.model)} ${e.weight.toFixed(2)}${e.tta ? " +TTA" : ""}`).join(", ");
      const b = bench && bench[d.id];
      const acc = b ? `${b.overall.toFixed(1)}% <span class="muted">(yes/no ${b.yesno.toFixed(1)}, open ${b.open.toFixed(1)}; n=${b.n})</span>` : "–";
      return `<tr><td>${esc(d.label)}</td><td>${ens}</td><td>${acc}</td></tr>`;
    }).join("");
    const when = m.created ? new Date(m.created).toLocaleString() : "unknown";
    el.aboutBody.innerHTML = `
      <h3>${esc(m.label)}</h3>
      <p>Two ImageNet backbones (${esc(m.backbones.join(" and "))}) with a BERT question encoder, a question-routed
      multi-scale resampler and co-attention fusion. Answers are chosen from ${m.n_answers ? m.n_answers.toLocaleString() : "the"} answers seen in training.
      Bundle built ${esc(when)}${m.notebook ? ` from ${esc(m.notebook)}` : ""}. Running on ${esc(st.device)}${st.precision && st.device === "cuda" ? ` (${esc(st.precision)})` : ""}.</p>
      <h3>Predictors per image domain</h3>
      <table><thead><tr><th>Domain</th><th>Ensemble</th><th>Test accuracy in this app</th></tr></thead><tbody>${rows}</tbody></table>
      <p class="small">${bench ? `Accuracy measured by the bundle builder on each benchmark's full test split with this app's own code (${esc(m.benchmark.matching || "canonical")} answer matching).` : "No benchmark check was stored with this bundle."}</p>
      <h3>Heat maps</h3>
      <p><b>Attention</b> traces the answer back through the network: how strongly the question-conditioned answer pooling attended to each visual latent, times how strongly each latent attended to each image location, mixed over the two feature scales by the question's scale gate.</p>
      <p><b>Grad-CAM</b> weights the backbone feature maps that the fusion layers read by the gradient of the chosen answer's log-probability, so it highlights regions whose features increased that answer.</p>
      <p>Both are coarse (one cell per 16 × 16 pixels of the network input) and show what the model used.</p>
      <h3>Data and use</h3>
      <p>Trained on the public SLAKE, VQA-RAD and PathVQA datasets (plus ROCOv2 image–caption pretraining). The sample cases come from their test splits. This is a research prototype, not a medical device.</p>`;
  }

  // ---------- deep links: ?case=<id or number>&q=<number>&model=<id> ----------
  function runDeepLink() {
    const dl = S.deepLink;
    if (!dl) return;
    if (dl.model && S.status.switchable !== false && S.status.model && dl.model !== S.status.model.id &&
        S.status.bundles.some(b => b.id === dl.model)) {
      const target = dl.model;
      dl.model = null;
      switchModel(target);
      return;
    }
    S.deepLink = null;
    if (!dl.case) return;
    const n = parseInt(dl.case, 10);
    const sample = S.samples.find(s => s.id === dl.case) || (String(n) === dl.case ? S.samples[n - 1] : null);
    if (!sample) { showError(`No sample case "${dl.case}" in this model bundle.`); return; }
    const qi = dl.q ? parseInt(dl.q, 10) - 1 : null;
    openSample(sample, qi);
  }

  // ---------- events ----------
  el.modelSelect.addEventListener("change", () => switchModel(el.modelSelect.value));
  el.aboutBtn.addEventListener("click", () => { renderAbout(); el.about.showModal(); });
  el.about.addEventListener("click", e => { if (e.target === el.about) el.about.close(); });
  el.uploadBtn.addEventListener("click", () => el.fileInput.click());
  el.fileInput.addEventListener("change", () => {
    const f = el.fileInput.files[0];
    if (f) uploadBlob(f, f.name, null);
    el.fileInput.value = "";
  });
  el.sampleList.addEventListener("click", e => {
    const b = e.target.closest(".sample");
    if (b) openSample(S.samples[Number(b.dataset.i)]);
  });
  el.overlaySeg.addEventListener("click", e => {
    const b = e.target.closest("button");
    if (b) setOverlay(b.dataset.v);
  });
  el.sourceSelect.addEventListener("change", () => { S.source = el.sourceSelect.value; drawOverlay(); });
  el.opacity.addEventListener("input", () => { S.opacity = el.opacity.value / 100; drawOverlay(); });
  el.showInput.addEventListener("change", () => { S.showInput = el.showInput.checked; showPhoto(); });
  el.domainSeg.addEventListener("click", e => {
    const b = e.target.closest("button");
    if (b && !b.disabled) setDataset(b.dataset.d);
  });
  el.askForm.addEventListener("submit", e => { e.preventDefault(); askQuestion(el.question.value); });
  el.question.addEventListener("keydown", e => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); askQuestion(el.question.value); }
  });
  el.chips.addEventListener("click", e => {
    const b = e.target.closest(".chip");
    if (!b || b.disabled) return;
    const it = el.chips._items[Number(b.dataset.i)];
    el.question.value = cap(it.q);
    askQuestion(it.q);
  });
  el.history.addEventListener("click", e => {
    const li = e.target.closest("li");
    if (li) selectHistory(li.dataset.id);
  });
  el.history.addEventListener("keydown", e => {
    const li = e.target.closest("li");
    if (li && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); selectHistory(li.dataset.id); }
  });
  document.addEventListener("keydown", e => {
    if (e.key === "/" && document.activeElement !== el.question && !/INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName)) {
      e.preventDefault();
      el.question.focus();
    }
  });

  // drag and drop anywhere on the page
  let dragDepth = 0;
  const hasFiles = e => e.dataTransfer && Array.from(e.dataTransfer.types || []).includes("Files");
  window.addEventListener("dragenter", e => { if (hasFiles(e)) { dragDepth++; document.body.classList.add("dragging"); } });
  window.addEventListener("dragleave", e => { if (hasFiles(e) && --dragDepth <= 0) { dragDepth = 0; document.body.classList.remove("dragging"); } });
  window.addEventListener("dragover", e => { if (hasFiles(e)) e.preventDefault(); });
  window.addEventListener("drop", e => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    dragDepth = 0;
    document.body.classList.remove("dragging");
    const f = e.dataTransfer.files[0];
    if (f) uploadBlob(f, f.name, null);
  });

  if (window.ResizeObserver) new ResizeObserver(() => layoutStage()).observe(el.stage);
  else window.addEventListener("resize", layoutStage);

  showPhoto();
  updateControls();
  refreshStatus();
})();
