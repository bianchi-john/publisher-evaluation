"use strict";
const $ = (s, el = document) => el.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const fmt = (x, d = 1) => (x === null || x === undefined || x === "") ? "–" : Number(x).toFixed(d);
let ORDER = [], LABELS = {};   // the built-in families, from /api/status (one source: models.FAMILY_LABELS)
const label = (m) => LABELS[m] || m.replace(/^custom\//, "") + " (custom)";
const modelSort = (a, b) => (ORDER.indexOf(a) + 1 || 99) - (ORDER.indexOf(b) + 1 || 99) || a.localeCompare(b);
let STATUS = {};

async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  const body = r.headers.get("content-type")?.includes("json") ? await r.json() : await r.text();
  if (!r.ok) throw body && body.message ? body : {message: `HTTP ${r.status}`};
  return body;
}

/* ---------------------------------------------------------------- routing */
const pages = {evaluate: () => {}, publishers: loadPublishers, articles: loadArticles, models: loadModels, about: () => {}};
function route() {
  const page = (location.hash.slice(1) || "evaluate").split("/")[0];
  const name = pages[page] ? page : "evaluate";
  document.querySelectorAll(".page").forEach((p) => (p.hidden = p.id !== `page-${name}`));
  document.querySelectorAll("#nav a").forEach((a) => a.classList.toggle("on", a.getAttribute("href") === `#${name}`));
  pages[name]();
}
window.addEventListener("hashchange", route);

/* ---------------------------------------------------------------- sortable table */
/* options: onClick(row); onSort(key, dir): the rows come already sorted (by the server) and a click on a header asks
   for another order. */
function table(el, columns, rows, {onClick, onSort} = {}) {
  let key = el.dataset.sort || columns[0].key, dir = Number(el.dataset.dir || 1);
  const draw = () => {
    const sorted = onSort ? rows : [...rows].sort((a, b) => {
      const x = columns.find((c) => c.key === key).value(a), y = columns.find((c) => c.key === key).value(b);
      if (x === null || x === undefined) return 1;
      if (y === null || y === undefined) return -1;
      return (typeof x === "number" ? x - y : String(x).localeCompare(String(y))) * dir;
    });
    el.innerHTML = "<thead><tr>" + columns.map((c) => `<th data-k="${c.key}" class="${c.num ? "num" : ""}">${esc(c.title)}${c.key === key ? (dir > 0 ? " ↑" : " ↓") : ""}</th>`).join("") +
      "</tr></thead><tbody>" + sorted.map((r, i) => `<tr data-i="${rows.indexOf(r)}" class="${onClick ? "click" : ""}">` +
      columns.map((c) => `<td class="${c.num ? "num" : ""} ${c.cls || ""}">${c.html ? c.html(r) : esc(c.value(r) ?? "–")}</td>`).join("") + "</tr>").join("") + "</tbody>";
    el.querySelectorAll("th").forEach((th) => th.onclick = () => {
      dir = th.dataset.k === key ? -dir : (columns.find((c) => c.key === th.dataset.k).num ? -1 : 1);
      key = th.dataset.k; el.dataset.sort = key; el.dataset.dir = dir;
      onSort ? onSort(key, dir) : draw();
    });
    if (onClick) el.querySelectorAll("tbody tr").forEach((tr) => tr.onclick = () => onClick(rows[tr.dataset.i]));
  };
  draw();
}

const urlColumn = () => ({key: "url", title: "Article", cls: "url", value: (a) => a.url || a.article_id,
  html: (a) => a.url ? `<a href="${esc(a.url)}" target="_blank" rel="noopener noreferrer">${esc(a.url)}</a>` : `<span title="text given by the user">${esc(a.article_id)}</span>`});
const scoreColumns = (models) => models.map((m) => ({key: m, title: label(m), num: true, value: (a) => a.scores[m] ?? null, html: (a) => fmt(a.scores[m])}));

/* ---------------------------------------------------------------- evaluate */
let mode = "url";
document.querySelectorAll(".seg button").forEach((b) => b.onclick = () => {
  mode = b.dataset.mode;
  document.querySelectorAll(".seg button").forEach((x) => x.classList.toggle("on", x === b));
  document.querySelectorAll("[data-for]").forEach((d) => (d.hidden = d.dataset.for !== mode));
});
$("textarea[name=text]").addEventListener("input", (e) => {
  const n = e.target.value.trim() ? e.target.value.trim().split(/\s+/).length : 0;
  $("#wc").textContent = `(${n.toLocaleString()} words; 100–1,500)`;
});

/* the models the user chooses to run: one box per built-in family or custom model; the choice is remembered */
const CHOICE_KEY = "pe-models-unchecked";
const unchecked = () => { try { return new Set(JSON.parse(localStorage.getItem(CHOICE_KEY) || "[]")); } catch { return new Set(); } };
const STATUS_SHORT = {needs_gpu: "needs a GPU", needs_backbone: "backbone not downloaded", invalid: "invalid"};
async function loadModelChoice(list) {
  const models = list || await api("/api/models");
  const groups = {};
  models.forEach((m) => (groups[m.builtin ? m.family : m.model_id] ||= []).push(m));
  const off = unchecked();
  $("#model-boxes").innerHTML = Object.entries(groups).sort(([a], [b]) => modelSort(a, b)).map(([k, ms]) => {
    const ready = ms.some((m) => m.status === "ready"), why = STATUS_SHORT[ms[0].status] || ms[0].status;
    return `<label class="box ${ready ? "" : "off"}" title="${esc(ready ? "" : ms[0].reasons.join("; "))}">
      <input type="checkbox" value="${esc(k)}" ${ready && !off.has(k) ? "checked" : ""} ${ready ? "" : "disabled"}>
      ${esc(label(k))}${ready ? "" : ` <small>${esc(why)}</small>`}</label>`;
  }).join("") || `<span class="muted small">No models found.</span>`;
  $("#model-boxes").querySelectorAll("input").forEach((i) => i.onchange = () => {
    const now = [...$("#model-boxes").querySelectorAll("input:not(:disabled):not(:checked)")].map((x) => x.value);
    try { localStorage.setItem(CHOICE_KEY, JSON.stringify(now)); } catch { /* the choice is just not remembered */ }
  });
}

$("#eval-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const f = new FormData(e.target);
  const body = mode === "url" ? {url: f.get("url")} : {text: f.get("text"), title: f.get("title"), domain: f.get("domain")};
  body.keep_text = f.get("keep_text") === "on";
  body.models = [...$("#model-boxes").querySelectorAll("input:checked")].map((i) => i.value);
  const btn = $("button[type=submit]", e.target), prog = $("#eval-progress"), err = $("#eval-error");
  if (!body.models.length) { err.textContent = "Choose at least one model to run."; err.hidden = false; return; }
  btn.disabled = true; err.hidden = true; $("#eval-result").hidden = true; prog.hidden = false;
  try {
    let job = await api("/api/evaluate", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
    while (job.state === "queued" || job.state === "running") {
      $("span:last-child", prog).textContent = job.state === "queued" ? "Waiting for the previous evaluation…" : `${job.step[0]?.toUpperCase() ?? ""}${job.step.slice(1)}…`;
      await new Promise((r) => setTimeout(r, 700));
      job = await api(`/api/jobs/${job.job_id}`);
    }
    if (job.state === "failed") throw job.error;
    showResult(job.result);
  } catch (x) {
    err.textContent = x.message || String(x); err.hidden = false;
  } finally {
    btn.disabled = false; prog.hidden = true;
  }
});

function highlight(text) {
  return esc(text).replace(/\[(OUTLET|AUTHOR|URL|EMAIL)\]/g, (m, k) => `<span class="ph ph-${k}">${m}</span>`);
}

function scaleBar(score) {
  const ticks = [20, 40, 60, 80].map((t) => `<span class="tick" style="left:${t}%"></span>`).join("");
  return `<div class="scale" role="img" aria-label="score ${fmt(score)} of 100">${ticks}<span class="fill" style="width:${Math.max(0, Math.min(100, score))}%"></span></div>`;
}

function showResult(r) {
  PUB = null;   // the new article changes the outlet scores
  const a = r.article, ok = r.results.filter((x) => x.status === "ok"), other = r.results.filter((x) => x.status !== "ok");
  const counts = {};
  (r.anonymous_text.match(/\[(OUTLET|AUTHOR|URL|EMAIL)\]/g) || []).forEach((m) => (counts[m] = (counts[m] || 0) + 1));
  $("#eval-result").innerHTML = `
    <div class="card">
      <div class="art-head">
        <div><div class="title">${esc(a.title || "(no title)")}</div>
          <div class="chips">
            <span class="chip">${esc(a.domain)}</span><span class="chip">${a.words.toLocaleString()} words</span>
            <span class="chip">${a.origin === "url" ? "downloaded" : "text given by the user"}</span>
            ${a.paper_article ? `<span class="chip warn">article of the paper (${esc(a.paper_article)})</span>` : ""}
            <span class="chip ${a.known_outlet ? "warn" : "good"}">${a.known_outlet ? `outlet of the paper, fold ${a.paper_fold}` : "outlet not in the paper"}</span>
          </div></div>
        <div class="muted small">${esc(a.article_id)}</div>
      </div>
      <div class="scores">
        ${ok.sort((x, y) => modelSort(x.model, y.model)).map((x) => `
          <div class="score-row" title="${esc(x.fold_scores.map((v) => fmt(v, 2)).join(" · "))}">
            <div class="name">${esc(label(x.model))}<small>${x.folds === "custom" ? "custom model" : x.folds.includes("-") ? "mean of the 5 fold models" : `fold ${x.folds} model (never saw this outlet)`}${x.reason ? " · " + esc(x.reason) : ""}</small></div>
            ${scaleBar(x.score)}<div class="val">${fmt(x.score)}</div>
          </div>`).join("")}
        ${ok.length ? `<div class="scale-axis"><span></span><div><span>0</span><span>20</span><span>40</span><span>60</span><span>80</span><span>100</span></div><span></span></div>` : ""}
      </div>
      ${other.length ? `<div class="skip" style="margin-top:12px">${other.map((x) => `<div><strong>${esc(label(x.model))}</strong>: ${esc(x.reason || x.status)}</div>`).join("")}</div>` : ""}
      <p class="muted small" style="margin-bottom:0">Predictions of the outlet's reliability score from this one article. One article is a weak signal: see the outlet mean on the Publishers page.</p>
    </div>
    <div class="card">
      <h2>What the models read</h2>
      <div class="legend">${Object.entries(counts).map(([k, n]) => `<span>${highlight(k)} × ${n}</span>`).join("") || "<span>nothing replaced</span>"}</div>
      <div class="anon">${highlight(r.anonymous_text)}</div>
      ${r.replacements.length ? `<details style="margin-top:12px"><summary>${r.replacements.length} names replaced by GLiNER</summary>
        <p class="small">${r.replacements.map((x) => `${esc(x.original)} → ${esc(x.placeholder)}`).join(" · ")}</p></details>` : ""}
    </div>`;
  $("#eval-result").hidden = false;
}

/* ---------------------------------------------------------------- publishers */
let PUB = null;
async function loadPublishers() {
  if (!PUB) PUB = await api("/api/publishers");
  const byDomain = {};
  PUB.forEach((p) => { (byDomain[p.domain] ||= {domain: p.domain, fold: p.paper_fold, n: 0, m: {}}).m[p.model] = p; byDomain[p.domain].n = Math.max(byDomain[p.domain].n, p.n); });
  const models = [...new Set(PUB.map((p) => p.model))].sort(modelSort);
  const q = $("#pub-search").value.trim().toLowerCase();
  const rows = Object.values(byDomain).filter((r) => r.domain.includes(q));
  $("#pub-count").textContent = `${rows.length} outlets`;
  table($("#pub-table"), [
    {key: "domain", title: "Outlet", value: (r) => r.domain},
    {key: "src", title: "In the paper", value: (r) => r.fold ? `fold ${r.fold}` : "no"},
    {key: "n", title: "Articles", num: true, value: (r) => r.n},
    ...models.map((m) => ({key: m, title: label(m), num: true, value: (r) => r.m[m]?.mean ?? null,
      html: (r) => r.m[m] ? `${fmt(r.m[m].mean)}<span class="ci">${r.m[m].ci_low !== null ? `${fmt(r.m[m].ci_low, 0)}–${fmt(r.m[m].ci_high, 0)}` : ""}</span>` : "–"})),
  ], rows, {onClick: showPublisher});
}
$("#pub-search").addEventListener("input", () => loadPublishers());

async function showPublisher(r) {
  const box = $("#pub-detail");
  const arts = (await api(`/api/articles?domain=${encodeURIComponent(r.domain)}&limit=1000`)).rows;
  const models = Object.keys(r.m).sort(modelSort);
  box.innerHTML = `<div class="family-head"><h2>${esc(r.domain)}</h2><button onclick="this.closest('.card').hidden=true">Close</button></div>
    <div class="scores">${models.map((m) => { const p = r.m[m]; return `
      <div class="score-row"><div class="name">${esc(label(m))}<small>${p.n} articles · SD ${fmt(p.sd)} · 95% CI ${p.ci_low !== null ? `${fmt(p.ci_low)}–${fmt(p.ci_high)}` : "–"}</small></div>
      ${scaleBar(p.mean)}<div class="val">${fmt(p.mean)}</div></div>`; }).join("")}</div>
    <h3>Articles</h3><div class="table-wrap" style="max-height:360px"><table class="data" id="pub-arts"></table></div>
    <p class="muted small">Interval: 95% bootstrap of the mean of the article scores (2,000 resamples). Predictions, not ratings.</p>`;
  box.hidden = false;
  table($("#pub-arts"), [urlColumn(), {key: "origin", title: "Origin", value: (a) => a.origin}, ...scoreColumns(models)], arts);
  box.scrollIntoView({behavior: "smooth", block: "start"});
}

/* ---------------------------------------------------------------- articles */
let artPage = 0, artTotal = 0, artTimer = null;
const PAGE = 100;
async function loadArticles() {
  const el = $("#art-table");
  const p = new URLSearchParams({q: $("#art-search").value.trim(), origin: $("#art-origin").value, sort: el.dataset.sort || "domain",
                                 desc: Number(el.dataset.dir || 1) < 0, offset: artPage * PAGE, limit: PAGE});
  const res = await api(`/api/articles?${p}`);
  artTotal = res.total;
  $("#art-page").textContent = res.total ? `${(artPage * PAGE + 1).toLocaleString()}–${Math.min(res.total, (artPage + 1) * PAGE).toLocaleString()} of ${res.total.toLocaleString()}` : "no articles";
  table(el, [{key: "domain", title: "Outlet", value: (a) => a.domain}, urlColumn(), {key: "origin", title: "Origin", value: (a) => a.origin},
             ...scoreColumns(res.models)], res.rows, {onSort: () => { artPage = 0; loadArticles(); }});
}
$("#art-search").addEventListener("input", () => { clearTimeout(artTimer); artTimer = setTimeout(() => { artPage = 0; loadArticles(); }, 250); });
$("#art-origin").addEventListener("change", () => { artPage = 0; loadArticles(); });
$("#art-prev").onclick = () => { artPage = Math.max(0, artPage - 1); loadArticles(); };
$("#art-next").onclick = () => { if ((artPage + 1) * PAGE < artTotal) { artPage += 1; loadArticles(); } };

/* ---------------------------------------------------------------- models */
const STATUS_TEXT = {ready: "ready", needs_backbone: "needs the backbone", needs_gpu: "needs a GPU", invalid: "invalid"};
async function loadModels(list) {
  const models = list || await api("/api/models");
  const groups = {};
  models.forEach((m) => (groups[m.builtin ? m.family : m.model_id] ||= []).push(m));
  $("#model-list").innerHTML = Object.entries(groups).sort(([a], [b]) => modelSort(a, b)).map(([k, ms]) => {
    const m0 = ms[0], reasons = [...new Set(ms.flatMap((m) => m.reasons))];
    return `<div class="card family"><div class="family-head"><h2>${esc(m0.builtin ? m0.label : m0.family === "custom" ? m0.model_id.slice(7) : m0.label)}</h2>
      <span class="chip">${m0.builtin ? "built-in · paper" : "custom"} · ${esc(m0.kind)}</span></div>
      ${m0.description ? `<p class="muted small">${esc(m0.description)}</p>` : ""}
      <div class="folds">${ms.sort((a, b) => (a.fold || 0) - (b.fold || 0)).map((m) => `<div class="fold">${m.fold ? `fold ${m.fold}` : "model"} · <span class="status ${m.status}">${STATUS_TEXT[m.status] || m.status}</span>${m.digest ? ` <span class="muted">${esc(m.digest.slice(0, 8))}</span>` : ""}</div>`).join("")}</div>
      ${!m0.builtin ? `<p class="small muted">Training declared: ${esc(JSON.stringify(m0.training) === "{}" ? "nothing (refused on the paper's outlets)" : JSON.stringify(m0.training))}</p>` : ""}
      ${reasons.length ? `<ul class="reasons">${reasons.map((r) => `<li>${esc(r)}</li>`).join("")}</ul>` : ""}</div>`;
  }).join("") || `<p class="muted">No models found.</p>`;
}
$("#rescan").onclick = async () => {
  try { const list = await api("/api/models/scan", {method: "POST"}); await loadModels(list); loadModelChoice(list); }
  catch (x) { $("#import-msg").textContent = x.message; }
};
$("#import").onchange = async (e) => {
  const f = e.target.files[0]; if (!f) return;
  const fd = new FormData(); fd.append("file", f);
  $("#import-msg").textContent = "Checking the model (probe run)…";
  try {
    const m = await api("/api/models/import", {method: "POST", body: fd});
    $("#import-msg").textContent = m.status === "ready" ? `${m.model_id}: ready` : `${m.model_id}: ${m.status} – ${m.reasons.join("; ")}`;
    loadModels(); loadModelChoice();
  } catch (x) { $("#import-msg").textContent = x.message; }
  e.target.value = "";
};

/* ---------------------------------------------------------------- start */
(async () => {
  try {
    STATUS = await api("/api/status");
    ORDER = STATUS.families.map((f) => f.key);
    LABELS = Object.fromEntries(STATUS.families.map((f) => [f.key, f.label]));
    $("#gliner-missing").hidden = STATUS.gliner_ready || STATUS.public;
    $("#device").textContent = `${STATUS.device.toUpperCase()}${STATUS.public ? " · read-only" : ""} · v${STATUS.version}`;
    if (STATUS.public) { $("#eval-form").innerHTML = `<p class="muted">This is a read-only instance: install the tool locally to evaluate articles.</p>`; $("#import-label").hidden = true; $("#rescan").hidden = true; }
  } catch (x) { /* the pages still try */ }
  loadModelChoice().catch(() => {});
  route();
})();
