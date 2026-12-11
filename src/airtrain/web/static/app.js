const state = {
  tab: "overview",
  diaryFilter: "",
  onlyCuriosities: false,
  selectedTraceId: null,
  traces: [],
  overview: null,
};

function esc(value) {
  return String(value ?? "").replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  }[ch]));
}

async function api(url, options = {}) {
  const res = await fetch(url, options);
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.detail || data.message || `Request failed (${res.status})`);
  }
  return data;
}

function showToast(msg) {
  const el = document.getElementById("actionToast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(window.__toastTimer);
  window.__toastTimer = setTimeout(() => el.classList.remove("show"), 7000);
}

function showTab(name) {
  state.tab = name;
  document.querySelectorAll("[data-tab-panel]").forEach((p) => {
    p.classList.toggle("hidden", p.dataset.tabPanel !== name);
  });
  document.querySelectorAll("[data-tab-btn]").forEach((b) => {
    b.classList.toggle("active", b.dataset.tabBtn === name);
  });
  if (name === "harnesses") loadHarnesses();
  if (name === "diary") loadDiary();
  if (name === "kb") {
    loadKB();
    loadWatchlists();
  }
  if (name === "traces") loadTraces();
}

async function loadOverview() {
  const d = await api("/api/overview");
  state.overview = d;
  const s = d.stats;
  document.getElementById("autonomyBadge").textContent = `autonomy:${d.autonomy_mode}`;

  const metrics = [
    ["ACTIVE CLAIMS", s.active_kb_claims],
    ["KB UPDATES", s.kb_updates],
    ["DIARY ENTRIES", s.diary_entries],
    ["OPEN CURIOSITIES", s.open_curiosities],
    ["PLAYBOOK RULES", s.playbook_rules],
    ["TOKENS TODAY", s.budget.tokens_used],
  ];
  document.getElementById("statsGrid").innerHTML = metrics
    .map(
      ([label, val]) => `
      <div class="bezel">
        <div class="bezel-core">
          <div class="stat-label">${esc(label)}</div>
          <div class="stat-value">${esc(val)}</div>
        </div>
      </div>`
    )
    .join("");

  document.getElementById("capsulesList").innerHTML = d.capsules
    .map(
      (c) => `
      <div class="list-item">
        <div class="section-head" style="margin-bottom:6px;">
          <div class="actions-row" style="align-items:center;">
            <strong>${esc(c.model_family)} · v${c.version}</strong>
            ${
              c.is_active
                ? '<span class="pill pill-active">ACTIVE</span>'
                : `<button class="btn btn-sm" onclick="rollbackCapsule('${esc(c.model_family)}', ${c.version})">Rollback to v${c.version}</button>`
            }
          </div>
          <span class="meta-line">eval=${c.eval_score} · anchor=${c.anchor_score} · tokens=${c.avg_tokens}</span>
        </div>
        <div class="section-desc">${esc(c.system_preamble)}</div>
        <ul class="rule-list">${(c.rules || []).map((r) => `<li>${esc(r)}</li>`).join("")}</ul>
      </div>`
    )
    .join("");

  document.getElementById("runsList").innerHTML = d.training_runs.length
    ? d.training_runs
        .map(
          (r) => `
        <div class="list-item">
          <div class="section-head" style="margin-bottom:4px;">
            <strong>${esc(r.model_family)} · v${r.baseline_version} -> v${r.candidate_version}</strong>
            <span class="pill ${r.promoted ? "pill-active" : "pill-warn"}">${r.promoted ? "PROMOTED" : "KEPT BASELINE"}</span>
          </div>
          <div class="meta-line">target ${r.baseline_score} -> ${r.candidate_score} · anchor ${r.anchor_baseline_score} -> ${r.anchor_candidate_score}</div>
          <div class="section-desc" style="margin-top:6px;">${esc(r.critic_summary)}</div>
        </div>`
        )
        .join("")
    : '<div class="section-desc">No training runs recorded yet. Trigger Train Claude or Train Gemini above.</div>';
}

async function loadHarnesses() {
  const d = await api("/api/harnesses");
  document.getElementById("harnessesGrid").innerHTML = d.harnesses
    .map(
      (h) => `
      <div class="harness-card">
        <div>
          <div class="section-head" style="margin-bottom:6px;">
            <strong>${esc(h.name)}</strong>
            <span class="pill ${h.connected ? "pill-active" : ""}">
              ${h.connected ? `CONNECTED (${esc(h.transport_detected || "stdio")})` : h.detected ? "DETECTED" : "NOT INSTALLED"}
            </span>
          </div>
          <div class="meta-line">${esc(h.format)}</div>
          <div class="meta-line" style="margin-top:4px; word-break:break-all;">${esc(h.config_path)}</div>
        </div>
        <div class="actions-row">
          <button class="btn btn-sm btn-primary" onclick="connectHarness('${esc(h.id)}', 'stdio')">Connect stdio</button>
          <button class="btn btn-sm" onclick="connectHarness('${esc(h.id)}', 'http')">Connect HTTP</button>
        </div>
      </div>`
    )
    .join("");
}

async function connectHarness(id, transport) {
  try {
    const res = await api("/api/harnesses/connect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ harness_id: id, transport }),
    });
    showToast(`Connected ${res.name} (${res.transport}) -> ${res.config_path}`);
    loadHarnesses();
  } catch (err) {
    showToast(`Error: ${err.message}`);
  }
}

async function verifyMcp() {
  showToast("Running live MCP stdio handshake...");
  try {
    const res = await api("/api/harnesses/verify", { method: "POST" });
    document.getElementById("mcpVerifyBox").textContent = JSON.stringify(res, null, 2);
    showToast(res.ok ? `MCP verified: ${res.tool_count} tools in ${res.latency_ms} ms` : `MCP check failed: ${res.error}`);
  } catch (err) {
    showToast(`Error: ${err.message}`);
  }
}

async function loadDiary() {
  const q = document.getElementById("dSearch").value || "";
  const params = new URLSearchParams();
  if (q) params.set("q", q);
  if (state.diaryFilter) params.set("entry_type", state.diaryFilter);
  if (state.onlyCuriosities) params.set("only_open_curiosities", "true");
  const d = await api(`/api/diary?${params.toString()}`);

  document.getElementById("diaryList").innerHTML = d.entries.length
    ? d.entries
        .map(
          (e) => `
        <div class="list-item">
          <div class="section-head" style="margin-bottom:4px;">
            <div>
              <span class="pill">${esc(e.entry_type)}</span>
              <strong style="margin-left:6px;">${esc(e.title)}</strong>
            </div>
            <span class="meta-line">${esc(e.author_model)} · ${esc(e.created_at)}</span>
          </div>
          <div style="color:#d4d4d8;">${esc(e.content)}</div>
          ${
            e.entry_type === "curiosity" && !e.resolved
              ? `<div class="actions-row" style="margin-top:8px;">
                   <button class="btn btn-sm" onclick="resolveCuriosity(${e.id})">Mark Resolved</button>
                 </div>`
              : e.resolution_notes
              ? `<div class="meta-line" style="margin-top:6px;">Resolved: ${esc(e.resolution_notes)}</div>`
              : ""
          }
        </div>`
        )
        .join("")
    : '<div class="section-desc">No matching diary entries.</div>';
}

function setDiaryFilter(type, btn) {
  state.onlyCuriosities = type === "open_curiosities";
  state.diaryFilter = state.onlyCuriosities ? "" : type;
  document.querySelectorAll("[data-diary-chip]").forEach((c) => c.classList.remove("active"));
  btn.classList.add("active");
  loadDiary();
}

async function resolveCuriosity(id) {
  const notes = window.prompt("Resolution note:");
  if (!notes) return;
  await api(`/api/diary/${id}/resolve`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ resolution_notes: notes }),
  });
  showToast(`Resolved curiosity #${id}`);
  loadDiary();
  loadOverview();
}

async function createDiary() {
  const title = document.getElementById("dTitle").value.trim();
  const content = document.getElementById("dContent").value.trim();
  if (!title || !content) return showToast("Title and content are required.");
  await api("/api/diary", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      title,
      content,
      entry_type: document.getElementById("dType").value,
      tags: document.getElementById("dTags").value.split(",").map((s) => s.trim()).filter(Boolean),
    }),
  });
  document.getElementById("dTitle").value = "";
  document.getElementById("dContent").value = "";
  showToast("Saved diary entry.");
  loadDiary();
  loadOverview();
}

async function loadKB() {
  const q = document.getElementById("kSearch").value || "";
  const inc = document.getElementById("kIncludeSuperseded").checked;
  const d = await api(`/api/kb?q=${encodeURIComponent(q)}&include_superseded=${inc}`);

  document.getElementById("updatesList").innerHTML = d.updates.length
    ? d.updates
        .map(
          (u) => `
        <div class="list-item">
          <span class="pill ${u.change_type === "superseded" ? "pill-active" : ""}">${esc(u.change_type)}</span>
          <span style="margin-left:6px;">${esc(u.summary)}</span>
          <div class="meta-line" style="margin-top:4px;">${esc(u.created_at)}</div>
        </div>`
        )
        .join("")
    : '<div class="section-desc">No knowledge changelog events yet.</div>';

  document.getElementById("claimsList").innerHTML = d.claims.length
    ? d.claims
        .map(
          (c) => `
        <div class="list-item">
          <div class="section-head" style="margin-bottom:4px;">
            <div>
              <strong>${esc(c.subject)}</strong>
              <span class="pill" style="margin-left:6px;">${esc(c.predicate)}</span>
              ${c.status === "superseded" ? '<span class="pill pill-warn" style="margin-left:4px;">SUPERSEDED</span>' : ""}
            </div>
            <span class="meta-line">wins ${c.wins}/${c.impressions}</span>
          </div>
          <div style="color:#d4d4d8;">${esc(c.claim_text)}</div>
          <div class="meta-line" style="margin-top:4px;">scope=${esc(c.scope)} · verified=${esc(c.verified_at)}</div>
        </div>`
        )
        .join("")
    : '<div class="section-desc">No claims found.</div>';
}

async function createClaim() {
  const subject = document.getElementById("kSubject").value.trim();
  const claim_text = document.getElementById("kClaim").value.trim();
  if (!subject || !claim_text) return showToast("Subject and claim text are required.");
  const res = await api("/api/kb", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      subject,
      predicate: document.getElementById("kPred").value.trim() || "fact",
      claim_text,
      source_url: document.getElementById("kUrl").value.trim(),
    }),
  });
  document.getElementById("kSubject").value = "";
  document.getElementById("kClaim").value = "";
  showToast(`Claim ${res.resolution}: ${res.subject}`);
  loadKB();
  loadOverview();
}

async function loadWatchlists() {
  const d = await api("/api/watchlists");
  document.getElementById("watchList").innerHTML = d.watchlists.length
    ? d.watchlists
        .map(
          (w) => `
        <div class="list-item">
          <div class="section-head" style="margin-bottom:2px;">
            <strong>${esc(w.topic)}</strong>
            <button class="btn btn-sm" onclick="deleteWatch(${w.id})">Remove</button>
          </div>
          <div class="meta-line">${esc(w.source_kind)} · last=${esc(w.last_checked_at || "never")}</div>
        </div>`
        )
        .join("")
    : '<div class="section-desc">No active watchlists.</div>';
}

async function addWatch() {
  const topic = document.getElementById("wTopic").value.trim();
  if (!topic) return;
  await api("/api/watchlists", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ topic }),
  });
  document.getElementById("wTopic").value = "";
  showToast(`Added watchlist: ${topic}`);
  loadWatchlists();
}

async function deleteWatch(id) {
  await api(`/api/watchlists/${id}`, { method: "DELETE" });
  loadWatchlists();
}

async function loadTraces() {
  const d = await api("/api/traces");
  state.traces = d.traces;
  document.getElementById("tracesList").innerHTML = d.traces.length
    ? d.traces
        .map(
          (t) => `
        <div class="trace-row ${state.selectedTraceId === t.id ? "selected" : ""}" onclick="selectTrace(${t.id})">
          <div class="section-head" style="margin-bottom:4px;">
            <strong>#${t.id} ${esc(t.provider)} / ${esc(t.model)}</strong>
            <span class="pill ${t.outcome === "success" ? "pill-active" : ""}">${esc(t.outcome)}</span>
          </div>
          <div class="section-desc">${esc(t.request_summary)}</div>
        </div>`
        )
        .join("")
    : '<div class="section-desc">No proxy or MCP traces yet.</div>';

  if (state.traces.length && !state.selectedTraceId) {
    selectTrace(state.traces[0].id);
  } else if (state.selectedTraceId) {
    renderTraceDetail(state.traces.find((x) => x.id === state.selectedTraceId));
  }
}

function selectTrace(id) {
  state.selectedTraceId = id;
  document.querySelectorAll(".trace-row").forEach((el) => el.classList.remove("selected"));
  const trace = state.traces.find((x) => x.id === id);
  renderTraceDetail(trace);
  loadTracesHighlight(id);
}

function loadTracesHighlight(id) {
  const rows = document.querySelectorAll(".trace-row");
  rows.forEach((row) => {
    if (row.textContent.trim().startsWith(`#${id} `)) row.classList.add("selected");
  });
}

function renderTraceDetail(t) {
  const box = document.getElementById("traceDetail");
  if (!t) {
    box.innerHTML = '<div class="section-desc">Select a trace to inspect compiled context and attribution.</div>';
    return;
  }
  box.innerHTML = `
    <div class="section-head">
      <strong>Trace #${t.id} · ${esc(t.model_family)}</strong>
      <div class="actions-row">
        <button class="btn btn-sm btn-primary" onclick="markOutcome(${t.id}, 'success')">Mark Win</button>
        <button class="btn btn-sm" onclick="markOutcome(${t.id}, 'corrected')">Corrected</button>
        <button class="btn btn-sm" onclick="markOutcome(${t.id}, 'failure')">Mark Fail</button>
      </div>
    </div>
    <div class="meta-line">latency=${Number(t.latency_ms).toFixed(1)} ms · in=${t.tokens_in} · out=${t.tokens_out} · scope=${esc(t.project_scope)}</div>
    <div style="margin-top:12px;">
      <div class="stat-label">REQUEST</div>
      <pre>${esc(t.request_summary)}</pre>
    </div>
    <div style="margin-top:12px;">
      <div class="stat-label">COMPILED INJECTED CONTEXT</div>
      <pre>${esc(t.compiled_context || "(none)")}</pre>
    </div>
    <div style="margin-top:12px;">
      <div class="stat-label">RESPONSE PREVIEW</div>
      <pre>${esc(t.response_summary || "(streamed / empty)")}</pre>
    </div>
  `;
}

async function markOutcome(id, outcome) {
  let feedback = "";
  if (outcome !== "success") {
    feedback = window.prompt("Correction / failure lesson for Weightless Trainer:", "Verify active updates first.") || "";
  }
  await api(`/api/traces/${id}/outcome`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ outcome, feedback }),
  });
  showToast(`Trace #${id} marked ${outcome}`);
  loadTraces();
  loadOverview();
}

async function runTrain(family) {
  showToast(`Running weightless training cycle for ${family}...`);
  const r = await api(`/api/train/${family}`, { method: "POST" });
  showToast(
    `${family}: ${r.promoted ? `Promoted v${r.new_version}` : `Kept v${r.baseline_version}`} (target ${r.baseline_target_score} -> ${r.candidate_target_score}, anchor ${r.candidate_anchor_score})`
  );
  loadOverview();
}

async function runDaemon(job) {
  showToast("Running full autonomy cycle (Research + Dream + Train)...");
  const r = await api(`/api/daemon/run/${job}`, { method: "POST" });
  showToast(`Autonomy cycle finished: ${JSON.stringify(r)}`);
  loadOverview();
}

async function rollbackCapsule(family, ver) {
  await api(`/api/capsules/${family}/rollback/${ver}`, { method: "POST" });
  showToast(`Rolled back ${family} to v${ver}`);
  loadOverview();
}

function toggleCmdPalette(force) {
  const modal = document.getElementById("cmdModal");
  const open = force !== undefined ? force : !modal.classList.contains("open");
  modal.classList.toggle("open", open);
}

document.addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
    e.preventDefault();
    toggleCmdPalette();
  } else if (e.key === "Escape") {
    toggleCmdPalette(false);
  }
});

loadOverview();
