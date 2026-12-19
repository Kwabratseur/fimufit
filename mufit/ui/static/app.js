/* fimufit web UI — plain JavaScript, no build step. Plotly is served locally from /vendor. */
"use strict";

// ------------------------------------------------------------------ tiny helpers
// Let append/replaceChildren skip null/false, so optional parts can be written inline as `cond ? el : null`.
for (const fn of ["append", "replaceChildren"]) {
  const orig = Element.prototype[fn];
  Element.prototype[fn] = function (...kids) { return orig.apply(this, kids.flat(Infinity).filter((k) => k != null && k !== false)); };
}
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === false || v == null) continue;
    if (k === "class") el.className = v;
    else if (k === "style" && typeof v === "object") Object.assign(el.style, v);
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "html") el.innerHTML = v;
    else if (v === true) el.setAttribute(k, "");
    else el.setAttribute(k, v);
  }
  for (const kid of kids.flat(Infinity)) {
    if (kid == null || kid === false) continue;
    el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
  return el;
}

async function api(method, url, body, isForm) {
  const opts = { method, headers: {} };
  if (body !== undefined) {
    if (isForm) opts.body = body;
    else { opts.body = JSON.stringify(body); opts.headers["Content-Type"] = "application/json"; }
  }
  const res = await fetch(url, opts);
  let data = null;
  try { data = await res.json(); } catch { /* empty body */ }
  if (!res.ok) {
    const err = new Error((data && data.detail) || `Request failed (${res.status})`);
    err.line = data && data.line;
    throw err;
  }
  return data;
}

function toast(msg, bad = false) {
  const t = h("div", { class: "t" + (bad ? " bad" : "") }, msg);
  $("#toast").append(t);
  setTimeout(() => t.remove(), bad ? 6000 : 2800);
}

function debounce(fn, ms) {
  let t;
  return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); };
}

function fmt(v, digits = 4) {
  if (v == null || Number.isNaN(v)) return "–";
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-3 || a >= 1e6)) return v.toExponential(2);
  return Number(v.toPrecision(digits)).toString();
}

function fmtDuration(seconds) {
  if (seconds < 120) return `${seconds} s`;
  if (seconds < 7200) return `${+(seconds / 60).toFixed(1)} min`;
  if (seconds < 172800) return `${+(seconds / 3600).toFixed(1)} h`;
  return `${+(seconds / 86400).toFixed(1)} days`;
}

function fmtShift(seconds) {
  const sign = seconds < 0 ? "−" : "+";
  let s = Math.abs(Math.round(seconds));
  if (s === 0) return "0";
  const parts = [];
  for (const [u, n] of [["y", 31557600], ["d", 86400], ["h", 3600], ["min", 60], ["s", 1]]) {
    if (s >= n && parts.length < 2) { parts.push(`${Math.floor(s / n)} ${u}`); s %= n; }
  }
  return sign + parts.join(" ");
}

const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const PALETTE = ["#2F6FB2", "#C17C00", "#2E8B57", "#7A4FB0", "#0E8C8C", "#A3452F", "#5A6B78", "#B5367A"];
const color = (i) => PALETTE[i % PALETTE.length];

// ------------------------------------------------------------------ plotting
function baseLayout(extra = {}) {
  const ink = css("--ink"), grid = css("--rule-2"), sub = css("--ink-2");
  return Object.assign({
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    font: { family: css("--font"), color: ink, size: 13 },
    margin: { l: 56, r: 16, t: 12, b: 36 },
    hovermode: "x unified",
    legend: { orientation: "h", y: 1.02, yanchor: "bottom", x: 0, font: { color: sub } },
    xaxis: { gridcolor: grid, zeroline: false, linecolor: grid },
    yaxis: { gridcolor: grid, zeroline: false, linecolor: grid },
  }, extra);
}
const PLOT_CFG = { responsive: true, displaylogo: false, modeBarButtonsToRemove: ["lasso2d", "select2d"] };

function draw(el, traces, layout) {
  if (!window.Plotly) { setTimeout(() => draw(el, traces, layout), 100); return; }
  [...el.children].forEach((c) => { if (!c.classList.contains("plot-container")) c.remove(); });
  if (el._fullLayout && !el.querySelector(".plot-container")) Plotly.purge(el);  // container was cleared
  Plotly.react(el, traces, baseLayout(layout), PLOT_CFG);
}

/** One panel per column, shared time axis (different units never share a y axis). */
function drawStack(el, chart, columns, opts = {}) {
  const n = columns.length;
  if (!n) { el.replaceChildren(h("div", { class: "empty" }, "Nothing to show yet.")); return; }
  const gap = 0.03, hEach = (1 - gap * (n - 1)) / n;
  const traces = [], layout = { height: Math.max(260, 150 * n + 40), showlegend: false, margin: { l: 64, r: 16, t: 8, b: 30 } };
  const grid = css("--rule-2");
  columns.forEach((c, i) => {
    const ax = i === 0 ? "" : String(i + 1);
    traces.push({ x: chart.x, y: chart.series[c], name: c, type: "scattergl", mode: "lines",
      line: { width: 1.4, color: opts.colors ? opts.colors[c] : color(i) }, xaxis: "x", yaxis: "y" + ax, connectgaps: false });
    const top = 1 - i * (hEach + gap);
    layout["yaxis" + ax] = { domain: [top - hEach, top], gridcolor: grid, zeroline: false,
      title: { text: c, font: { size: 12 } }, automargin: true };
  });
  layout.xaxis = { gridcolor: grid, anchor: "y" + (n === 1 ? "" : n), showspikes: true, spikemode: "across", spikethickness: 1 };
  draw(el, traces, layout);
}

// ------------------------------------------------------------------ state + routing
const S = { project: null, info: null, summary: null, step: "data", job: null, pollTimer: null };
const STEPS = ["data", "model", "test", "fit", "results", "predict"];

window.addEventListener("hashchange", route);
document.addEventListener("DOMContentLoaded", async () => {
  try { S.info = await api("GET", "/api/info"); } catch (e) { toast(e.message, true); }
  $$("#rail li").forEach((li) => li.querySelector("button").addEventListener("click", () => go(li.dataset.step)));
  $("#projectName").addEventListener("change", async (e) => {
    S.project = await api("PATCH", `/api/projects/${S.project.id}`, { name: e.target.value.trim() || "Untitled project" });
    toast("Project renamed");
  });
  route();
});

function go(step) { location.hash = `#/p/${S.project.id}/${step}`; }

async function route() {
  clearInterval(S.pollTimer);
  if (S.pollTimers) { S.pollTimers.forEach((timer) => clearInterval(timer)); S.pollTimers = new Set(); }
  const m = location.hash.match(/^#\/p\/([a-z0-9]+)(?:\/(\w+))?/);
  if (!m) return renderHome();
  if (!S.project || S.project.id !== m[1]) {
    S.predictCase = undefined; S.predictScope = undefined;
    try { S.project = await api("GET", `/api/projects/${m[1]}`); S.summary = null; }
    catch (e) { toast(e.message, true); location.hash = "#/"; return; }
  }
  S.step = STEPS.includes(m[2]) ? m[2] : "data";
  chrome(true);
  const main = $("#main");
  main.replaceChildren();
  ({ data: renderData, model: renderModel, test: renderTest, fit: renderFit, results: renderResults, predict: renderPredict })[S.step](main);
  main.focus({ preventScroll: true });
  window.scrollTo(0, 0);
}

function chrome(inProject) {
  $("#rail").hidden = !inProject;
  $("#projectTitle").hidden = !inProject;
  $("#topActions").hidden = !inProject;
  if (!inProject) return;
  $("#projectName").value = S.project.name;
  $("#exportLink").href = `/api/projects/${S.project.id}/export`;
  document.title = `${S.project.name} – fimufit`;
  updateRail();
}

function updateRail() {
  const p = S.project;
  const done = {
    data: !!p.merged,
    model: !!(p.merged && p.model.target && Object.values(p.model.params || {}).every((v) => v.lo != null && v.hi != null)),
    test: !!(p.model.tested || p.fit),
    fit: !!p.fit || (p.cases || []).some((c) => !!c.fit),
    results: !!p.fit || (p.cases || []).some((c) => !!c.fit),
    predict: false,
  };
  $$("#rail li").forEach((li) => {
    li.classList.toggle("active", li.dataset.step === S.step);
    li.classList.toggle("done", done[li.dataset.step]);
    li.querySelector("button").setAttribute("aria-current", li.dataset.step === S.step ? "step" : "false");
  });
}

function stepHead(title, text, ...extra) {
  return h("div", { class: "step-head" }, h("div", {}, h("h1", {}, title), h("p", { class: "muted" }, text)), h("div", { class: "spacer" }), ...extra);
}

function nextBar(hint, label, step, enabled = true) {
  return h("div", { class: "next-bar" }, h("span", { class: "hint" }, hint || ""),
    h("button", { disabled: !enabled, onclick: () => go(step) }, label));
}

function helpDetails(summary, ...content) {
  return h("details", { class: "onboarding-details" }, h("summary", {}, summary), ...content);
}

function caseLinkedParams(case_) {
  return new Set(case_ && S.caseChain
    ? (S.caseChain.nodes.find((n) => n.id === case_.id)?.linked_params || []) : []);
}

// ------------------------------------------------------------------ home
function onboardingGuide() {
  const steps = [
    ["Data", "Add or inspect files, map columns, and merge them onto one time grid."],
    ["Model", "Write equations or choose a template; add cases when you need separate models."],
    ["Test", "Check starting guesses, graphs, and intermediate outputs."],
    ["Fit", "Fit each case, or run the dependency-aware batch."],
    ["Results", "Compare every case and intermediate simulation in one chart."],
    ["Predict", "Combine cases or try one model with explicit data scopes and generated inputs."],
  ];
  return h("section", { class: "panel onboarding-guide" },
    h("div", { class: "row center" },
      h("div", {}, h("h2", { style: { marginBottom: ".25rem" } }, "New here? Follow a guided path"),
        h("p", { class: "muted", style: { marginBottom: 0 } }, "Start with an example, then use the left-hand rail. No prior knowledge of cases or model syntax is required.")),
      h("span", { class: "tag ok" }, "5-minute tour")),
    h("details", { class: "onboarding-details" },
      h("summary", {}, "Show the six steps"),
      h("ol", { class: "onboarding-steps" }, steps.map(([name, text]) => h("li", {}, h("strong", {}, name), h("span", {}, text))))));
}

async function renderHome() {
  chrome(false);
  document.title = "fimufit";
  S.project = null;
  const main = $("#main");
  const list = h("ul", { class: "project-list" }, h("li", { class: "loading" }, "Loading projects…"));
  const nameInput = h("input", { placeholder: "e.g. Living room heating", "aria-label": "New project name", style: { minWidth: "18rem" } });
  const importInput = h("input", { type: "file", accept: ".zip", hidden: true, onchange: async (e) => {
    const fd = new FormData(); fd.append("file", e.target.files[0]);
    try { const p = await api("POST", "/api/import", fd, true); location.hash = `#/p/${p.id}/data`; } catch (err) { toast(err.message, true); }
  } });

  main.replaceChildren(h("div", { class: "home" },
    h("section", { class: "hero" },
      h("div", {},
        h("h1", {}, "Fit a model to your measurements"),
        h("p", {}, "Drop in CSV exports from loggers, weather stations or Home Assistant. Line them up on one time axis, write your model as plain equations, and let fimufit find the parameters that make the model follow the data."),
        h("div", { class: "start-row" },
          h("button", { onclick: async () => {
            const p = await api("POST", "/api/projects", { name: "Example: heated room", example: true });
            location.hash = `#/p/${p.id}/data`;
          } }, "Try it with example data"),
          h("button", { class: "ghost", onclick: async () => {
            try {
              const p = await api("POST", "/api/projects", { name: "Multi-case example", example: true, multi_case: true });
              location.hash = `#/p/${p.id}/model`;
            } catch (e) { toast(e.message, true); }
          } }, "Try multi-case example"),
        ),
      ),
      h("figure", { class: "hero-plot", style: { margin: 0 } }, heroSvg(),
        h("figcaption", { class: "legend-inline" },
          h("span", {}, h("i", { class: "swatch measured" }), "measured"),
          h("span", {}, h("i", { class: "swatch model" }), "fitted model"))),
    ),
    onboardingGuide(),
    h("section", { class: "panel" },
      h("h2", {}, "Start a new project"),
      h("form", { class: "row", onsubmit: async (e) => {
        e.preventDefault();
        const p = await api("POST", "/api/projects", { name: nameInput.value.trim() || "Untitled project" });
        location.hash = `#/p/${p.id}/data`;
      } }, nameInput, h("button", { type: "submit" }, "Create project"),
        h("button", { type: "button", class: "ghost", onclick: () => importInput.click() }, "Open a project file (.zip)"), importInput)),
    h("section", { class: "panel" }, h("h2", {}, "Your projects"), list),
  ));
  try {
    const projects = await api("GET", "/api/projects");
    list.replaceChildren(...(projects.length ? projects.map((p) => h("li", {},
      h("a", { href: `#/p/${p.id}/${p.fitted ? "predict" : "data"}` }, p.name),
      h("span", { class: "tag" }, `${p.files} file${p.files === 1 ? "" : "s"}`),
      p.fitted ? h("span", { class: "tag ok" }, "fitted") : null,
      h("span", { class: "spacer" }),
      h("small", {}, p.updated ? new Date(p.updated * 1000).toLocaleString() : ""),
      h("button", { class: "danger small", onclick: async () => {
        if (!confirm(`Delete "${p.name}" and its uploaded files? This cannot be undone.`)) return;
        await api("DELETE", `/api/projects/${p.id}`); renderHome();
      } }, "Delete"))) : [h("li", { class: "muted" }, "No projects yet. Start one above, or try the example.")]));
    if (S.info) list.after(h("p", { class: "muted", style: { marginTop: ".75rem", fontSize: ".85rem" } }, `Projects are saved in ${S.info.home}`));
  } catch (e) { list.replaceChildren(h("li", {}, e.message)); }
}

function heroSvg() {
  // measured points with noise, and the smooth model line through them
  const W = 400, H = 300, pts = [], line = [];
  for (let i = 0; i <= 60; i++) {
    const x = 20 + i * 6, t = i / 60;
    const y = 170 - 90 * Math.sin(t * 5.2) * Math.exp(-t * 0.9) - 40 * t;
    line.push(`${x},${y.toFixed(1)}`);
    if (i % 3 === 0) pts.push([x, y + Math.sin(i * 12.9898) * 9]);
  }
  const svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Measured points with a fitted model curve">
    <g stroke="var(--rule-2)" stroke-width="1">${[60, 120, 180, 240].map((y) => `<line x1="10" x2="390" y1="${y}" y2="${y}"/>`).join("")}</g>
    ${pts.map(([x, y]) => `<circle cx="${x}" cy="${y.toFixed(1)}" r="4" fill="var(--measured)"/>`).join("")}
    <polyline points="${line.join(" ")}" fill="none" stroke="var(--model)" stroke-width="3" stroke-linecap="round"/>
  </svg>`;
  return h("div", { html: svg, style: { height: "calc(100% - 2rem)" } });
}

// ------------------------------------------------------------------ step 1: data
function fileColor(p, fid) { return color(p.files.findIndex((f) => f.id === fid)); }

function renderData(main) {
  const p = S.project;
  const input = h("input", { type: "file", multiple: true, accept: ".csv,.txt,.tsv,.dat", hidden: true, onchange: (e) => upload(e.target.files) });
  const drop = h("div", { class: "dropzone", tabindex: "0", role: "button", onclick: () => input.click(),
    onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } } },
    h("strong", {}, "Drop CSV files here, or click to choose"),
    h("span", { class: "muted" }, "Separators, decimal commas, extra header lines and date formats are detected for you."), input);
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { if (e.dataTransfer.types.includes("Files")) { e.preventDefault(); drop.classList.add("over"); } }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, () => drop.classList.remove("over")));
  drop.addEventListener("drop", (e) => { if (e.dataTransfer.files.length) { e.preventDefault(); upload(e.dataTransfer.files); } });

  async function upload(files) {
    const fd = new FormData();
    for (const f of files) fd.append("files", f);
    drop.querySelector("strong").textContent = `Reading ${files.length} file${files.length > 1 ? "s" : ""}…`;
    try {
      const res = await api("POST", `/api/projects/${p.id}/files`, fd, true);
      S.project = res.project;
      toast(`Added ${res.added.length} file${res.added.length > 1 ? "s" : ""}`);
      await autoMerge();
      route();
    } catch (e) { toast(e.message, true); route(); }
  }

  const genBox = h("div", {});
  const outliers = outlierPanel();
  S.genBox = genBox;
  main.append(
    stepHead("Data", "Add your CSV files, give each measured column the name your model will use, and merge everything onto one time grid.",
      h("button", { class: "ghost", onclick: () => openGenerator() }, "Generate data")),
    helpDetails("New to Data? Follow this order",
      h("ol", { class: "onboarding-steps" },
        h("li", {}, h("strong", {}, "Add files"), h("span", {}, "Use your CSVs or the example data.")),
        h("li", {}, h("strong", {}, "Check columns and time"), h("span", {}, "Rename/map columns and inspect the alignment chart.")),
        h("li", {}, h("strong", {}, "Merge"), h("span", {}, "Confirm the regular time grid and gap filling.")),
        h("li", {}, h("strong", {}, "Optional cleaning"), h("span", {}, "Raw outliers, project filters, and cases are advanced options—not required for a first run.")),
        h("li", {}, h("strong", {}, "Continue"), h("span", {}, "Use Continue to Model when the merged data looks right.")))),
    drop, genBox, outliers,
    h("div", { style: { height: "1.25rem" } }),
  );
  if (S.gen && S.gen.pid === p.id) renderGenerator();
  if (!p.files.length) {
    main.append(h("p", { class: "muted" }, "Tip: files can come from different sources and have different time steps; fimufit lines them up for you."));
    return;
  }
  main.append(h("h2", {}, "Files"), ...p.files.map((f) => fileCard(f)));
  S.sections = { outliers, board: mappingBoard(), align: alignPanel(), merge: mergePanel(), filters: filterPanel(), cases: casesPanel() };
  main.append(S.sections.board, S.sections.align, S.sections.merge, S.sections.filters, S.sections.cases);
  main.append(nextBar(p.merged ? `${p.merged.rows.toLocaleString()} rows, every ${fmtDuration(p.merged.interval)}` : "Merge the data to continue",
    "Continue to Model", "model", !!p.merged));
}

function fileCard(f) {
  const p = S.project, s = f.settings, t = f.time;
  const facts = [];
  facts.push({ ",": "comma separated", ";": "semicolon separated", "\t": "tab separated", "|": "pipe separated" }[s.delimiter] || `separator "${s.delimiter}"`);
  if (s.decimal === ",") facts.push("decimal comma");
  if (s.skiprows) facts.push(`${s.skiprows} header line${s.skiprows > 1 ? "s" : ""} skipped`);
  if (s.layout === "long") facts.push(`one row per change (${s.long_key} / ${s.long_value}) → turned into columns`);
  facts.push({ auto: `time from "${t.column}"${t.dayfirst ? " (day first)" : ""}`, knmi: `KNMI date + hour (${t.column} + ${t.column2})`,
    unix_s: `Unix seconds in "${t.column}"`, unix_ms: `Unix milliseconds in "${t.column}"`, format: `time "${t.column}" as ${t.format}`,
    row: "no time column: one row per interval" }[t.mode] || t.mode);
  facts.push(`${f.rows.toLocaleString()} rows`);
  if (f.generator) facts.unshift("generated");

  const chartBox = h("div", { class: "plot short", hidden: true });
  const chartBtn = h("button", { class: "ghost small", onclick: async () => {
    if (!chartBox.hidden) { chartBox.hidden = true; chartBtn.textContent = "Show chart"; return; }
    chartBox.hidden = false; chartBtn.textContent = "Hide chart";
    chartBox.replaceChildren(h("div", { class: "loading" }, "Reading…"));
    try {
      const r = await api("GET", `/api/projects/${p.id}/files/${f.id}/chart`);
      chartBox.replaceChildren();
      const cols = Object.keys(r.chart.series);
      if (!cols.length) chartBox.replaceChildren(h("div", { class: "empty" }, "No columns of this file are in use. Drag one into the dataset below."));
      else drawStack(chartBox, r.chart, cols);
    } catch (e) { chartBox.replaceChildren(h("div", { class: "note bad" }, e.message)); }
  } }, "Show chart");

  const headers = f.headers || [];
  const sel = (opts, val, attrs) => h("select", attrs, opts.map(([v, l]) => h("option", { value: v, selected: v === val }, l)));
  const fDelim = sel([[",", "comma ,"], [";", "semicolon ;"], ["\t", "tab"], ["|", "pipe |"]], s.delimiter);
  const fDec = sel([[".", "point 1.5"], [",", "comma 1,5"]], s.decimal);
  const fSkip = h("input", { type: "number", min: 0, value: s.skiprows || 0, style: { width: "5rem" } });
  const fLayout = sel([["wide", "one column per sensor"], ["long", "one row per reading (name + value columns)"]], s.layout);
  const fKey = sel(headers.map((c) => [c, c]), s.long_key || "");
  const fVal = sel(headers.map((c) => [c, c]), s.long_value || "");
  const colOpts = [["", "(none)"], ...headers.map((c) => [c, c])];
  const fMode = sel([["auto", "detect automatically"], ["format", "use a format I give"], ["knmi", "KNMI: date + hour (1-24)"],
    ["unix_s", "Unix timestamp (seconds)"], ["unix_ms", "Unix timestamp (ms)"], ["row", "no time column: fixed interval"]], t.mode);
  const fCol = sel(colOpts, t.column || ""), fCol2 = sel(colOpts, t.column2 || "");
  const fDay = h("input", { type: "checkbox", checked: !!t.dayfirst });
  const fFormat = h("input", { value: t.format || "", placeholder: "%d-%m-%Y %H:%M", style: { width: "11rem" } });
  const fTz = h("input", { value: t.tz || "UTC", list: "tzlist", style: { width: "11rem" } });
  const fShift = h("input", { type: "number", step: "0.25", value: t.shift_hours || 0, style: { width: "5rem" } });
  const fStart = h("input", { type: "datetime-local", value: (t.start || "2000-01-01T00:00").slice(0, 16) });
  const fInt = h("input", { type: "number", min: 1, value: t.interval || 60, style: { width: "6rem" } });

  async function applyRead() {
    try {
      S.project = await api("PATCH", `/api/projects/${p.id}/files/${f.id}`, { settings: { delimiter: fDelim.value, decimal: fDec.value,
        skiprows: +fSkip.value, layout: fLayout.value, long_key: fKey.value || null, long_value: fVal.value || null } });
      await autoMerge(); route(); toast("File re-read");
    } catch (e) { toast(e.message, true); }
  }
  async function applyTime() {
    try {
      S.project = await api("PATCH", `/api/projects/${p.id}/files/${f.id}`, { time: { mode: fMode.value, column: fCol.value || null,
        column2: fCol2.value || null, dayfirst: fDay.checked, format: fFormat.value || null, tz: fTz.value || "UTC",
        shift_hours: +fShift.value || 0, start: fStart.value, interval: +fInt.value } });
      await autoMerge(); route(); toast("Time settings applied");
    } catch (e) { toast(e.message, true); }
  }
  const timeCol = new Set([t.column, t.column2].filter(Boolean));

  return h("article", { class: "file-card" },
    h("header", {}, h("span", { class: "file-dot", style: { background: fileColor(p, f.id) } }), h("h3", {}, f.name),
      h("div", { class: "facts" }, facts.map((x) => h("span", { class: "tag" }, x))),
      h("div", { class: "actions" }, f.generator ? h("button", { class: "ghost small", onclick: () => openGenerator(f) }, "Edit profile") : null, chartBtn,
        h("button", { class: "danger small", onclick: async () => {
          if (!confirm(`Remove ${f.name} from this project?`)) return;
          S.project = await api("DELETE", `/api/projects/${p.id}/files/${f.id}`); await autoMerge(); route();
        } }, "Remove"))),
    h("div", { style: { padding: "0 .9rem" } }, chartBox),
    h("details", {}, h("summary", {}, "Reading settings and preview"),
      h("div", { class: "inner" },
        h("div", { class: "row" },
          h("label", { class: "field" }, h("span", {}, "Separator"), fDelim),
          h("label", { class: "field" }, h("span", {}, "Decimal mark"), fDec),
          h("label", { class: "field" }, h("span", {}, "Lines to skip before the header"), fSkip),
          h("label", { class: "field" }, h("span", {}, "Layout"), fLayout),
          fLayout.value === "long" ? [h("label", { class: "field" }, h("span", {}, "Name column"), fKey), h("label", { class: "field" }, h("span", {}, "Value column"), fVal)] : null,
          h("button", { class: "ghost", onclick: applyRead }, "Re-read file")),
        h("h4", { style: { margin: "1rem 0 .4rem" } }, "Time"),
        h("div", { class: "row" },
          h("label", { class: "field" }, h("span", {}, "How time is written"), fMode),
          h("label", { class: "field" }, h("span", {}, "Time column"), fCol),
          h("label", { class: "field" }, h("span", {}, "Second column (date + time, hour)"), fCol2),
          h("label", { class: "field" }, h("span", {}, "Format"), fFormat),
          h("label", { class: "field" }, h("span", {}, "Day before month"), fDay),
          h("label", { class: "field" }, h("span", {}, "Time zone of the file"), fTz),
          h("label", { class: "field" }, h("span", {}, "Shift (hours)"), fShift),
          fMode.value === "row" ? [h("label", { class: "field" }, h("span", {}, "Start"), fStart), h("label", { class: "field" }, h("span", {}, "Seconds per row"), fInt)] : null,
          h("button", { class: "ghost", onclick: applyTime }, "Apply time settings")),
        h("datalist", { id: "tzlist" }, ["UTC", "Europe/Amsterdam", "Europe/London", "Europe/Berlin", "America/New_York", "America/Los_Angeles", "Asia/Tokyo"].map((z) => h("option", { value: z }))),
        h("p", { class: "muted", style: { fontSize: ".85rem", marginTop: ".5rem" } }, "Format codes: %Y year, %m month, %d day, %H hour, %M minute, %S second. Everything is converted to UTC so files from different sources line up."),
        h("div", { class: "table-scroll" }, h("table", { class: "data preview-table" },
          h("thead", {}, h("tr", {}, headers.map((c) => h("th", { class: timeCol.has(c) ? "time" : "" },
            timeCol.has(c) ? [c, h("small", { style: { display: "block", fontWeight: 400 } }, "time")]
              : h("button", { class: "linklike", title: `Use "${c}" as the time column`, onclick: async () => {
                try {
                  S.project = await api("PATCH", `/api/projects/${p.id}/files/${f.id}`, { time: { mode: "auto", column: c, column2: null } });
                  await autoMerge(); route(); toast(`Time now read from "${c}"`);
                } catch (e) { toast(e.message, true); }
              } }, c, h("small", {}, "use as time")))))),
          h("tbody", {}, (f.preview || []).map((r) => h("tr", {}, r.map((v) => h("td", {}, v)))))))
      )));
}

// ---- mapping board: drag file columns onto dataset columns
function mappingBoard() {
  const p = S.project;
  const opts = S.info || { aggs: ["mean"], fills: ["interpolate"], transforms: ["none"] };
  const byTarget = {};
  const unused = [];
  for (const f of p.files) {
    for (const c of f.columns) {
      const m = f.mapping[c.name] || {};
      const item = { f, c, m };
      if (m.target) (byTarget[m.target] = byTarget[m.target] || []).push(item);
      else unused.push(item);
    }
  }

  function chip({ f, c, m }) {
    const factor = [
      (m.scale && +m.scale !== 1) || (m.offset && +m.offset !== 0) ? `×${fmt(+m.scale || 1, 3)}${+m.offset ? (m.offset > 0 ? "+" : "") + fmt(+m.offset, 3) : ""}` : "",
      +m.shift ? `⇄ ${fmtShift(+m.shift)}` : "",
    ].filter(Boolean).join(" ") || null;
    const el = h("button", { class: "chip" + (c.numeric ? "" : " text"), draggable: "true", type: "button",
      title: `${c.name} from ${f.name}. Drag to a dataset column, or click for options.`,
      onclick: (e) => chipPopover(e.currentTarget, f, c, m) },
      h("span", { class: "grip" }), h("span", { class: "file-dot", style: { background: fileColor(p, f.id), width: ".55rem", height: ".55rem" } }),
      h("span", { class: "name" }, c.name), c.sample && c.sample[0] ? h("span", { class: "sample" }, c.sample[0]) : null,
      factor ? h("span", { class: "factor" }, factor) : null);
    el.addEventListener("dragstart", (e) => {
      e.dataTransfer.setData("application/x-fimufit-col", JSON.stringify({ fid: f.id, col: c.name }));
      e.dataTransfer.effectAllowed = "move"; el.classList.add("dragging");
    });
    el.addEventListener("dragend", () => el.classList.remove("dragging"));
    return el;
  }

  function dropTarget(el, onCol, onTarget) {
    el.addEventListener("dragover", (e) => {
      const types = e.dataTransfer.types;
      if (types.includes("application/x-fimufit-col") || (onTarget && types.includes("application/x-fimufit-target"))) {
        e.preventDefault(); el.classList.add("over");
      }
    });
    el.addEventListener("dragleave", (e) => { if (!el.contains(e.relatedTarget)) el.classList.remove("over"); });
    el.addEventListener("drop", (e) => {
      el.classList.remove("over");
      const col = e.dataTransfer.getData("application/x-fimufit-col");
      const tgt = e.dataTransfer.getData("application/x-fimufit-target");
      if (col) { e.preventDefault(); onCol(JSON.parse(col)); }
      else if (tgt && onTarget) { e.preventDefault(); onTarget(tgt); }
    });
  }

  const rows = p.order.map((name) => {
    const cfg = p.targets[name] || {};
    const sel = (key, list, labels) => h("select", { "aria-label": `${key} for ${name}`, title: labels.title,
      onchange: (e) => setTarget(name, { [key]: e.target.value }) },
      list.map((v) => h("option", { value: v, selected: (cfg[key] || list[0]) === v }, labels[v] || v)));
    const row = h("div", { class: "target", "data-name": name },
      h("span", { class: "handle", draggable: "true", title: "Drag to reorder", "aria-hidden": "true" }),
      h("input", { class: "tname", value: name, "aria-label": "Column name", spellcheck: "false",
        onchange: async (e) => {
          const nv = e.target.value.trim();
          if (!nv || nv === name) return;
          try { S.project = await api("PATCH", `/api/projects/${p.id}`, { renames: { [name]: nv } }); await refreshData(); }
          catch (err) { toast(err.message, true); e.target.value = name; }
        } }),
      h("div", { class: "chips" }, (byTarget[name] || []).map(chip)),
      h("div", { class: "opts" },
        sel("agg", opts.aggs, { title: "How to combine several readings in one time step", mean: "average", sum: "sum", last: "last", first: "first", max: "max", min: "min", median: "median" }),
        sel("fill", opts.fills, { title: "How to fill gaps", interpolate: "fill: straight line", ffill: "fill: hold last value (no limit)", none: "leave gaps" }),
        sel("transform", opts.transforms, { title: "For cumulative meters (kWh counters)", none: "as is", diff: "meter → per step", rate: "meter → per second" })));
    const handle = row.querySelector(".handle");
    handle.addEventListener("dragstart", (e) => {
      e.dataTransfer.setData("application/x-fimufit-target", name); e.dataTransfer.setDragImage(row, 20, 20); row.classList.add("dragging");
    });
    handle.addEventListener("dragend", () => row.classList.remove("dragging"));
    dropTarget(row, ({ fid, col }) => mapCol(fid, col, name), (moved) => {
      if (moved === name) return;
      const order = p.order.filter((t) => t !== moved);
      order.splice(order.indexOf(name), 0, moved);
      saveProject({ order });
    });
    return row;
  });

  const newZone = h("div", { class: "new-target" }, "Drop a column here to add it to the dataset under its own name");
  dropTarget(newZone, ({ fid, col }) => {
    let base = col.split("(")[0].replace(/\W+/g, "_").replace(/^_+|_+$/g, "") || "column";
    if (/^\d/.test(base)) base = "c_" + base;
    // the column's current row does not count as taken if this column is its only source
    const cur = p.files.find((f) => f.id === fid).mapping[col].target;
    const taken = (n) => p.targets[n] && !(n === cur && (byTarget[n] || []).length === 1);
    let name = base, i = 2;
    while (taken(name)) name = `${base}_${i++}`;
    mapCol(fid, col, name);
  });
  const unusedZone = h("div", { class: "unused" }, h("strong", {}, "Not used"),
    h("span", { class: "muted" }, " — drop columns here to leave them out"), h("div", { class: "chips" }, unused.map(chip)));
  dropTarget(unusedZone, ({ fid, col }) => mapCol(fid, col, null));

  return h("section", { class: "panel" },
    h("h2", {}, "Dataset columns"),
    h("p", { class: "muted" }, "Each row is one column of the merged dataset. Drag the file columns (left of each row's name) between rows: two files that measured the same thing can feed one column. Click a column chip to convert units, e.g. ×0.1 for KNMI temperatures in tenths of a degree. Rename a row to the name your model uses."),
    h("div", { class: "targets" }, rows, newZone),
    unusedZone);

  async function mapCol(fid, col, target) {
    try {
      S.project = await api("PATCH", `/api/projects/${p.id}/files/${fid}`, { mapping: { [col]: { target } } });
      if (target && !S.project.order.includes(target)) S.project.order.push(target);
      await refreshData();
    } catch (e) { toast(e.message, true); }
  }
  async function setTarget(name, patch) {
    const targets = { ...p.targets, [name]: { ...p.targets[name], ...patch } };
    await saveProject({ targets });
  }
  async function saveProject(patch) {
    try { S.project = await api("PATCH", `/api/projects/${p.id}`, patch); await refreshData(); }
    catch (e) { toast(e.message, true); }
  }
}

function chipPopover(anchor, f, c, m) {
  $$(".popover").forEach((x) => x.remove());
  const p = S.project;
  const targetSel = h("select", {}, h("option", { value: "" }, "Not used"),
    p.order.map((t) => h("option", { value: t, selected: m.target === t }, t)), h("option", { value: "__new" }, "New column…"));
  const newName = h("input", { placeholder: "new column name", hidden: true });
  targetSel.addEventListener("change", () => { newName.hidden = targetSel.value !== "__new"; if (!newName.hidden) newName.focus(); });
  const scale = h("input", { type: "number", step: "any", value: m.scale ?? 1 });
  const offset = h("input", { type: "number", step: "any", value: m.offset ?? 0 });
  const close = () => { pop.remove(); document.removeEventListener("keydown", esc); anchor.focus(); };
  const esc = (e) => { if (e.key === "Escape") close(); };
  const pop = h("div", { class: "popover", role: "dialog", "aria-label": `Options for ${c.name}` },
    h("h4", {}, c.name), h("p", { class: "muted", style: { fontSize: ".85rem" } }, `from ${f.name}; e.g. ${(c.sample || []).join(", ")}`),
    h("label", { class: "field" }, h("span", {}, "Dataset column"), targetSel), newName,
    h("div", { class: "row", style: { marginTop: ".6rem" } },
      h("label", { class: "field" }, h("span", {}, "Multiply by"), scale),
      h("label", { class: "field" }, h("span", {}, "Then add"), offset)),
    h("p", { class: "muted", style: { fontSize: ".8rem" } }, "Examples: W → kW ×0.001, tenths of °C ×0.1, °F → °C ×0.5556 then add −17.78, J/cm² per hour → W/m² ×2.778."),
    h("div", { class: "row" }, h("button", { onclick: async () => {
      const target = targetSel.value === "__new" ? newName.value.trim() : targetSel.value || null;
      try {
        S.project = await api("PATCH", `/api/projects/${p.id}/files/${f.id}`, { mapping: { [c.name]: { target, scale: +scale.value || 1, offset: +offset.value || 0 } } });
        close(); await refreshData();
      } catch (e) { toast(e.message, true); }
    } }, "Apply"), h("button", { class: "ghost", onclick: close }, "Cancel")));
  document.body.append(pop);
  const r = anchor.getBoundingClientRect();
  pop.style.left = Math.min(r.left, innerWidth - pop.offsetWidth - 12) + "px";
  pop.style.top = (r.bottom + pop.offsetHeight + 8 < innerHeight ? r.bottom + 6 : Math.max(8, r.top - pop.offsetHeight - 6)) + "px";
  targetSel.focus();
  setTimeout(() => document.addEventListener("keydown", esc), 0);
  setTimeout(() => document.addEventListener("pointerdown", function out(e) {
    if (!pop.contains(e.target)) { pop.remove(); document.removeEventListener("pointerdown", out); }
  }), 0);
}

async function autoMerge() {
  const p = S.project;
  if (!p.files.length || !p.order.length) return;
  try { const r = await api("POST", `/api/projects/${p.id}/merge`); S.project = r.project; S.merged = r; }
  catch (e) { S.merged = { error: e.message }; }
}

function mergePanel() {
  const p = S.project, mc = p.merge || {};
  const chartBox = h("div", { class: "plot tall" }, h("div", { class: "loading" }, "Merging…"));
  const statsBox = h("div", { class: "table-scroll" });
  const intervals = [["", `Automatic${p.merged ? ` (${fmtDuration(p.merged.interval)})` : ""}`], ["60", "1 minute"], ["300", "5 minutes"],
    ["600", "10 minutes"], ["900", "15 minutes"], ["1800", "30 minutes"], ["3600", "1 hour"], ["86400", "1 day"]];
  if (mc.interval && !intervals.some(([v]) => v === String(mc.interval))) intervals.push([String(mc.interval), fmtDuration(mc.interval)]);
  intervals.push(["custom", "Other…"]);
  const fInt = h("select", {}, intervals.map(([v, l]) => h("option", { value: v, selected: String(mc.interval || "") === v }, l)));
  const fIntNum = h("input", { type: "number", min: 1, step: "any", value: 2, style: { width: "5rem" }, "aria-label": "Time step amount" });
  const fIntUnit = h("select", { "aria-label": "Time step unit" }, [["1", "seconds"], ["60", "minutes"], ["3600", "hours"], ["86400", "days"]].map(([v, l]) => h("option", { value: v, selected: v === "60" }, l)));
  const fIntCustom = h("span", { class: "row center", hidden: true, style: { gap: ".4rem" } }, fIntNum, fIntUnit,
    h("button", { class: "ghost small", onclick: () => {
      const sec = Math.max(1, Math.round(+fIntNum.value * +fIntUnit.value));
      if (!intervals.some(([v]) => v === String(sec))) fInt.insertBefore(h("option", { value: String(sec) }, fmtDuration(sec)), fInt.lastChild);
      fInt.value = String(sec); fIntCustom.hidden = true; apply();
    } }, "Use"));
  const fGap = h("input", { type: "number", min: 0, value: mc.gap_limit ?? 12, style: { width: "6rem" } });
  const fStart = h("input", { type: "datetime-local", value: (mc.start || "").replace(" ", "T").slice(0, 16) });
  const fEnd = h("input", { type: "datetime-local", value: (mc.end || "").replace(" ", "T").slice(0, 16) });
  const apply = async () => {
    try {
      S.project = await api("PATCH", `/api/projects/${p.id}`, { merge: { interval: fInt.value ? +fInt.value : null,
        gap_limit: +fGap.value, start: fStart.value || null, end: fEnd.value || null } });
      await autoMerge(); route();
    } catch (e) { toast(e.message, true); }
  };
  fInt.addEventListener("change", () => { if (fInt.value === "custom") { fIntCustom.hidden = false; fIntNum.focus(); } else { fIntCustom.hidden = true; apply(); } });
  [fGap, fStart, fEnd].forEach((el) => el.addEventListener("change", apply));

  const show = (r) => {
    if (r.error) { chartBox.replaceChildren(h("div", { class: "note bad" }, r.error)); return; }
    chartBox.replaceChildren();
    drawStack(chartBox, r.chart, Object.keys(r.chart.series));
    statsBox.replaceChildren(h("table", { class: "data" },
      h("thead", {}, h("tr", {}, ["Column", "Filled", "Min", "Mean", "Max"].map((x, i) => h("th", { class: i > 1 ? "num" : "" }, x)))),
      h("tbody", {}, r.stats.map((s) => h("tr", {},
        h("td", {}, h("code", {}, s.name)),
        h("td", {}, h("span", { class: "coverage" }, h("i", { style: { width: `${(s.coverage * 100).toFixed(0)}%` } })), `${(s.coverage * 100).toFixed(0)}%`),
        h("td", { class: "num" }, fmt(s.min)), h("td", { class: "num" }, fmt(s.mean)), h("td", { class: "num" }, fmt(s.max)))))));
    const low = r.stats.filter((s) => s.coverage < 0.8);
    if (low.length) statsBox.append(h("div", { class: "note warn" }, `Large gaps in ${low.map((s) => s.name).join(", ")}. Gaps longer than the fill limit stay empty; the model only uses the stretch where all its inputs have values.`));
  };
  if (S.merged && !S.merged.error && S.merged.project && S.merged.project.id === p.id) setTimeout(() => show(S.merged));
  else if (p.merged) api("GET", `/api/projects/${p.id}/merged`).then((r) => { S.merged = r; show(r); }).catch((e) => show({ error: e.message }));
  else if (S.merged && S.merged.error) setTimeout(() => show(S.merged));
  else chartBox.replaceChildren(h("div", { class: "empty" }, "Map at least one column to see the merged data."));

  return h("section", { class: "panel" },
    h("div", { class: "row center" }, h("h2", { style: { margin: 0 } }, "Merged data"), h("span", { class: "spacer" }),
      p.merged ? h("a", { class: "button ghost small", href: `/api/projects/${p.id}/merged.csv` }, "Download merged CSV") : null),
    p.merged ? h("p", { class: "muted" }, `${new Date(p.merged.start + "Z").toUTCString().slice(5, 22)} to ${new Date(p.merged.end + "Z").toUTCString().slice(5, 22)} UTC · ${p.merged.rows.toLocaleString()} rows`) : null,
    h("div", { class: "row", style: { marginBottom: "1rem" } },
      h("label", { class: "field" }, h("span", {}, "Time step"), h("span", { class: "row center", style: { gap: ".4rem" } }, fInt, fIntCustom)),
      h("label", { class: "field" }, h("span", {}, "Fill gaps up to (steps)"), fGap),
      h("label", { class: "field" }, h("span", {}, "From (UTC)"), fStart),
      h("label", { class: "field" }, h("span", {}, "Until (UTC)"), fEnd)),
    chartBox, statsBox);
}

// ---- filters & cases (issues #11, #12): conditional row filters, outlier removal, cases with own models
const FILTER_OP_LABELS = {
  "<": "< less than", "<=": "≤ at most", ">": "> greater than", ">=": "≥ at least",
  "==": "= equals", "!=": "≠ not equal", "between": "between … and …",
  "outlier_z": "remove outliers (z-score)", "outlier_iqr": "remove outliers (IQR)", "outlier_mad": "remove outliers (robust MAD)",
};
const OUTLIER_OPS = ["outlier_z", "outlier_iqr", "outlier_mad"];
const CONDITION_OP_LABELS = Object.fromEntries(
  Object.entries(FILTER_OP_LABELS).filter(([op]) => !OUTLIER_OPS.includes(op)));

function outlierPanel() {
  const p = S.project;
  const panel = h("section", { class: "panel raw-outliers" });
  if (!p.merged) { panel.hidden = true; return panel; }
  const cols = p.merged.columns || [];
  const methods = [["", "none"], ["outlier_z", "z-score"], ["outlier_iqr", "IQR"], ["outlier_mad", "robust MAD"]];
  const rows = cols.map((name) => {
    const cfg = (p.targets[name] || {}).outliers || {};
    const method = h("select", { "aria-label": `Outlier method for ${name}` },
      methods.map(([v, l]) => h("option", { value: v, selected: (cfg.method || "") === v }, l)));
    const threshold = h("input", { type: "number", step: "any", min: 0.1,
      value: cfg.threshold ?? (cfg.method === "outlier_iqr" ? 1.5 : 3.0),
      style: { width: "6rem" }, "aria-label": `Outlier threshold for ${name}`, hidden: !cfg.method });
    const save = debounce(async () => {
      const targets = { ...p.targets, [name]: { ...(p.targets[name] || {}) } };
      if (method.value) targets[name].outliers = { method: method.value, threshold: +threshold.value || (method.value === "outlier_iqr" ? 1.5 : 3.0) };
      else delete targets[name].outliers;
      try {
        S.project = await api("PATCH", `/api/projects/${p.id}`, { targets });
        await autoMerge();
        await refreshData(false);
        toast(`${name}: ${method.value ? "outlier removal saved" : "outlier removal disabled"}`);
      } catch (e) { toast(e.message, true); }
    }, 350);
    method.addEventListener("change", () => { threshold.hidden = !method.value; save(); });
    threshold.addEventListener("change", save);
    return h("div", { class: "row center", style: { padding: ".35rem 0", borderBottom: "1px solid var(--rule-2)" } },
      h("code", {}, name), h("span", { class: "spacer" }), method, threshold);
  });
  panel.append(
    h("h2", {}, "Raw dataset · outlier removal"),
    h("p", { class: "muted" }, "Remove sensor spikes before merging and before project/case filters. Choose a method per column; outliers become gaps and are then filled according to the column’s fill setting."),
    rows);
  return panel;
}

function filterPanel() {
  const p = S.project;
  const panel = h("section", { class: "panel" });
  if (!p.merged) return panel;
  const cols = p.merged.columns || [];
  const filters = p.filters || [];
  const resultBox = h("div", {});
  const chartBox = h("div", { class: "plot short", hidden: true });
  const rowsBox = h("div", { class: "filter-rows" });

  const preview = debounce(async () => {
    try {
      const r = await api("POST", `/api/projects/${p.id}/filters/preview`, { filters });
      const info = r.info;
      resultBox.replaceChildren(
        h("div", { class: "note " + (info.removed > 0 ? "warn" : "good") },
          h("p", {}, `${info.kept.toLocaleString()} of ${(info.kept + info.removed).toLocaleString()} rows kept` +
            (info.removed > 0 ? ` · ${info.removed.toLocaleString()} removed` : ""))),
        ...info.per_filter.filter((f) => f.error).map((f) => h("div", { class: "note bad" }, f.error)));
      chartBox.hidden = false;
      drawStack(chartBox, r.chart, Object.keys(r.chart.series));
    } catch (e) { resultBox.replaceChildren(h("div", { class: "note bad" }, e.message)); }
  }, 300);

  function drawRows() {
    rowsBox.replaceChildren(...filters.map((f, i) => {
      const isOutlier = OUTLIER_OPS.includes(f.op);
      const colSel = h("select", { "aria-label": "Column", onchange: (e) => { f.column = e.target.value; save(); } },
        cols.map((c) => h("option", { value: c, selected: c === f.column }, c)));
      const opSel = h("select", { "aria-label": "Condition", onchange: (e) => { f.op = e.target.value; drawRows(); save(); } },
        Object.entries(CONDITION_OP_LABELS).map(([v, l]) => h("option", { value: v, selected: v === f.op }, l)));
      let valInput;
      if (isOutlier) {
        valInput = h("input", { type: "number", step: "any", value: f.threshold ?? (f.op === "outlier_iqr" ? 1.5 : 3.0),
          style: { width: "5rem" }, "aria-label": "Threshold",
          oninput: (e) => { f.threshold = +e.target.value; save(); } });
      } else if (f.op === "between") {
        valInput = h("span", { class: "row center", style: { gap: ".3rem" } },
          h("input", { type: "number", step: "any", value: (f.value || [0, 1])[0], style: { width: "6rem" }, "aria-label": "From",
            oninput: (e) => { f.value = [+e.target.value, (f.value || [0, 1])[1]]; save(); } }),
          h("span", {}, "and"),
          h("input", { type: "number", step: "any", value: (f.value || [0, 1])[1], style: { width: "6rem" }, "aria-label": "To",
            oninput: (e) => { f.value = [(f.value || [0, 1])[0], +e.target.value]; save(); } }));
      } else {
        valInput = h("input", { type: "number", step: "any", value: f.value ?? 0, style: { width: "7rem" }, "aria-label": "Value",
          oninput: (e) => { f.value = +e.target.value; save(); } });
      }
      return h("div", { class: "row center filter-row", style: { gap: ".4rem", marginBottom: ".3rem" } },
        h("span", { class: "muted" }, "Keep rows where"),
        colSel, opSel,
        isOutlier ? h("span", { class: "muted" }, "threshold") : null,
        valInput,
        h("button", { class: "danger small", "aria-label": "Remove filter", onclick: () => { filters.splice(i, 1); drawRows(); save(); } }, "✕"));
    }));
  }

  async function save() {
    try {
      S.project = await api("PATCH", `/api/projects/${p.id}`, { filters });
      preview();
    } catch (e) { toast(e.message, true); }
  }

  panel.append(
    h("h2", {}, "Filter rows"),
    h("p", { class: "muted" }, "Keep only the rows you want to model: night time (solar = 0), a temperature range, … These project filters run after the raw outlier settings above; cases below can add their own conditions."),
    rowsBox,
    h("div", { class: "row", style: { marginTop: ".4rem" } },
      h("button", { class: "ghost small", onclick: () => {
        filters.push({ column: cols[0], op: "<", value: 0 }); drawRows(); save();
      } }, "+ Condition")),
    resultBox, chartBox);
  drawRows();
  if (filters.length) preview();
  return panel;
}

function casesPanel() {
  const p = S.project;
  const panel = h("section", { class: "panel" });
  if (!p.merged) return panel;
  const cols = p.merged.columns || [];
  const cases = p.cases || [];
  const listBox = h("div", {});
  const chainBox = h("div", { class: "diagram" });

  async function refresh() {
    S.project = await api("GET", `/api/projects/${p.id}`);
    drawList();
    drawChain();
  }

  function drawList() {
    const allCases = S.project.cases || [];
    listBox.replaceChildren(...allCases.map((c) => {
      const filterTags = (c.filters || []).map((f) => h("span", { class: "tag" },
        `${f.column} ${FILTER_OP_LABELS[f.op] ? FILTER_OP_LABELS[f.op].split(" ")[0] : f.op} ${f.value ?? f.threshold ?? ""}`));
      const usesTags = (c.uses || []).map((u) => {
        const used = allCases.find((x) => x.id === u);
        return used ? h("span", { class: "tag ok" }, `uses ${used.name}`) : null;
      });
      return h("div", { class: "row center", style: { padding: ".4rem 0", borderBottom: "1px solid var(--rule-2)" } },
        h("div", {},
          h("strong", {}, c.name),
          c.fit ? h("span", { class: "tag ok", style: { marginLeft: ".4rem" } }, "fitted") : null,
          h("div", { class: "facts", style: { marginTop: ".2rem" } }, filterTags, usesTags)),
        h("span", { class: "spacer" }),
        h("button", { class: "ghost small", onclick: () => editCase(c) }, "Edit"),
        h("button", { class: "danger small", onclick: async () => {
          if (!confirm(`Delete case "${c.name}"?`)) return;
          await api("DELETE", `/api/projects/${p.id}/cases/${c.id}`);
          refresh();
        } }, "Delete"));
    }));
    if (!allCases.length) listBox.replaceChildren(h("p", { class: "muted" },
      "No cases yet. A case is a named subset of your data (e.g. only night rows) with its own model and parameters. Fit the simple cases first, then let later cases reuse their parameters."));
  }

  async function drawChain() {
    if (!(S.project.cases || []).length) { chainBox.replaceChildren(); return; }
    try {
      const chain = await api("GET", `/api/projects/${p.id}/cases/chain`);
      const nodes = chain.nodes, order = chain.order;
      if (!nodes.length) { chainBox.replaceChildren(); return; }
      // vertical layout: fit order top to bottom, results to the right
      const rowH = 56, boxW = 180, boxH = 36, W = 520, H = order.length * rowH + 20;
      const pos = {};
      order.forEach((cid, i) => { pos[cid] = { x: 20, y: 10 + i * rowH }; });
      const esc = (t) => String(t).replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
      let edges = "", boxes = "";
      chain.edges.forEach((e) => {
        const A = pos[e.from], B = pos[e.to];
        if (!A || !B) return;
        edges += `<path d="M${A.x + boxW / 2},${A.y + boxH} L${B.x + boxW / 2},${B.y}" fill="none" stroke="var(--ink-3)" stroke-width="1.5" marker-end="url(#carr)"/>`;
      });
      nodes.forEach((n) => {
        const { x, y } = pos[n.id];
        if (!pos[n.id]) return;
        boxes += `<rect x="${x}" y="${y}" width="${boxW}" height="${boxH}" rx="4" fill="var(--sheet)" stroke="${n.fitted ? "var(--model)" : "var(--ink-2)"}" stroke-width="${n.fitted ? 2 : 1.5}"/>`;
        boxes += `<text x="${x + boxW / 2}" y="${y + boxH / 2 + 4}" text-anchor="middle" font-size="12">${esc(n.name)}</text>`;
        const label = [n.target, n.params.length ? `$ ${n.params.join(", ")}` : "", n.filters ? `${n.filters} filter${n.filters > 1 ? "s" : ""}` : ""].filter(Boolean).join(" · ");
        if (label) boxes += `<text x="${x + boxW + 12}" y="${y + boxH / 2 + 4}" font-size="11" style="fill:var(--ink-2)">${esc(label)}</text>`;
      });
      chainBox.replaceChildren(h("div", { html:
        `<svg viewBox="0 0 ${W} ${H}" style="max-height:${H}px" role="img" aria-label="Case dependency chain">
          <defs><marker id="carr" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="var(--ink-3)"/></marker></defs>
          ${edges}${boxes}</svg>` }),
        h("p", { class: "legend-inline" },
          h("span", {}, "Fit order: top to bottom. Arrows: parameters from the upper case are used as fixed values in the lower one.")));
    } catch (e) { chainBox.replaceChildren(h("div", { class: "note bad" }, e.message)); }
  }

  function editCase(c) {
    const isNew = !c;
    const case_ = c || { name: "", filters: [], uses: [], model: { text: p.model.text, target: p.model.target, params: {}, fixed: {}, initial: {} } };
    const nameIn = h("input", { value: case_.name, placeholder: "e.g. Night, no solar", style: { minWidth: "14rem" } });
    const filtersBox = h("div", {});
    const usesBox = h("div", {});
    const msg = h("div", {});
    const allCases = (S.project.cases || []).filter((x) => x.id !== case_.id);

    function drawFilterEdits() {
      filtersBox.replaceChildren(...case_.filters.map((f, i) => h("div", { class: "row center", style: { gap: ".4rem", marginBottom: ".3rem" } },
        h("select", { onchange: (e) => { f.column = e.target.value; } }, cols.map((col) => h("option", { value: col, selected: col === f.column }, col))),
        h("select", { onchange: (e) => { f.op = e.target.value; drawFilterEdits(); } },
          Object.entries(CONDITION_OP_LABELS).map(([v, l]) => h("option", { value: v, selected: v === f.op }, l))),
        OUTLIER_OPS.includes(f.op)
          ? h("input", { type: "number", step: "any", value: f.threshold ?? 3, style: { width: "5rem" }, oninput: (e) => { f.threshold = +e.target.value; } })
          : f.op === "between"
            ? h("span", { class: "row center", style: { gap: ".3rem" } },
              h("input", { type: "number", step: "any", value: (f.value || [0, 1])[0], style: { width: "6rem" }, oninput: (e) => { f.value = [+e.target.value, (f.value || [0, 1])[1]]; } }),
              h("input", { type: "number", step: "any", value: (f.value || [0, 1])[1], style: { width: "6rem" }, oninput: (e) => { f.value = [(f.value || [0, 1])[0], +e.target.value]; } }))
            : h("input", { type: "number", step: "any", value: f.value ?? 0, style: { width: "7rem" }, oninput: (e) => { f.value = +e.target.value; } }),
        h("button", { class: "danger small", onclick: () => { case_.filters.splice(i, 1); drawFilterEdits(); } }, "✕"))));
    }

    function drawUsesEdits() {
      usesBox.replaceChildren(...allCases.map((other) => h("label", { class: "row center", style: { gap: ".4rem" } },
        h("input", { type: "checkbox", checked: (case_.uses || []).includes(other.id),
          onchange: (e) => {
            case_.uses = case_.uses || [];
            if (e.target.checked) case_.uses.push(other.id);
            else case_.uses = case_.uses.filter((u) => u !== other.id);
          } }),
        `Use fitted parameters from "${other.name}"${other.fit ? "" : " (not fitted yet)"}`)));
    }

    drawFilterEdits();
    drawUsesEdits();

    const dlg = h("div", { class: "popover", role: "dialog", "aria-label": "Edit case", style: { position: "fixed", top: "10%", left: "50%", transform: "translateX(-50%)", maxWidth: "34rem", width: "90%", maxHeight: "80vh", overflow: "auto" } },
      h("h3", {}, isNew ? "New case" : `Edit ${case_.name}`),
      h("p", { class: "muted", style: { fontSize: ".85rem" } }, "A case filters the merged data and has its own copy of the model. Fit simple cases first; later cases can inherit their fitted parameters."),
      h("label", { class: "field" }, h("span", {}, "Name"), nameIn),
      h("h4", {}, "Filters (rows must match all)"),
      filtersBox,
      h("button", { class: "ghost small", onclick: () => { case_.filters.push({ column: cols[0], op: "==", value: 0 }); drawFilterEdits(); } }, "+ Condition"),
      allCases.length ? [h("h4", { style: { marginTop: ".8rem" } }, "Inherit parameters from"), usesBox] : null,
      msg,
      h("div", { class: "row", style: { marginTop: "1rem" } },
        h("button", { onclick: async () => {
          try {
            const body = { name: nameIn.value.trim() || "Case", filters: case_.filters, uses: case_.uses || [] };
            if (isNew) await api("POST", `/api/projects/${p.id}/cases`, body);
            else await api("PATCH", `/api/projects/${p.id}/cases/${case_.id}`, body);
            dlg.remove(); refresh();
          } catch (e) { msg.replaceChildren(h("div", { class: "note bad" }, e.message)); }
        } }, isNew ? "Create case" : "Save"),
        h("button", { class: "ghost", onclick: () => dlg.remove() }, "Cancel")));
    document.body.append(dlg);
  }

  panel.append(
    h("div", { class: "row center" }, h("h2", { style: { margin: 0 } }, "Cases"), h("span", { class: "spacer" }),
      h("button", { class: "ghost small", onclick: () => editCase(null) }, "+ New case")),
    h("p", { class: "muted" }, "Split your data into cases with their own filters and models. For example: fit the heat loss at night (solar = 0), then fit the solar gain during the day while reusing the night parameters. Fit order runs top to bottom in the chain below."),
    listBox, chainBox);
  drawList();
  drawChain();
  return panel;
}

// ---- data generator: build profiles (ProfileGenerator steps and more), optionally run the model on them
const GEN_KINDS = {
  steps: ["Steps (value until row)", []],
  constant: ["Constant", [["value", "Value", 0]]],
  ramp: ["Straight line", [["start_value", "From", 0], ["end_value", "To", 1]]],
  daily: ["Day and night cycle", [["mean", "Average", 10], ["amplitude", "Up and down by", 5], ["peak_hour", "Highest at hour", 15]]],
  sun: ["Sun", [["peak", "Peak", 500], ["sunrise", "Sunrise (hour)", 8], ["sunset", "Sunset (hour)", 17]]],
  schedule: ["Daily on/off schedule", [["on", "On value", 1], ["off", "Off value", 0], ["from_hour", "On from hour", 7], ["to_hour", "Off at hour", 22]]],
  random: ["Random walk", [["mean", "Start at", 0], ["step", "Step size", 0.1], ["min", "Lowest", ""], ["max", "Highest", ""]]],
};

async function openGenerator(file, predictInput = null, box = null) {
  const p = S.project;
  if (box) S.genBox = box;
  if (!S.genTemplates) {
    try { S.genTemplates = await api("GET", "/api/profiles/templates"); } catch (e) { return toast(e.message, true); }
  }
  const base = predictInput ? {
    start: p.merged.start, interval: p.merged.interval, length: p.merged.rows,
    columns: [{ name: predictInput.name, kind: "constant", value: 0, noise: 0 }],
    simulate: { enabled: false },
  } : (file && file.generator ? file.generator : S.genTemplates.templates.room.spec);
  S.gen = { pid: p.id, fid: file ? file.id : null, name: file ? file.name.replace(/\.csv$/i, "") : "generated",
    spec: JSON.parse(JSON.stringify(base)), predictInput };
  S.gen.spec.simulate = S.gen.spec.simulate || { enabled: false };
  renderGenerator();
  S.genBox.scrollIntoView({ behavior: "smooth", block: "start" });
}

function renderGenerator() {
  const G = S.gen, p = S.project, spec = G.spec;
  const isPredict = !!G.predictInput;
  const box = S.genBox;
  if (!box) return;
  const preview = h("div", { class: "plot" });
  const msg = h("div", {});
  const modelBox = h("div", {});
  const refresh = debounce(async () => {
    try {
      const r = await api("POST", `/api/projects/${p.id}/generate/preview`, { spec });
      msg.replaceChildren(h("p", { class: "muted" }, `${r.rows.toLocaleString()} rows from ${r.start} to ${r.end} UTC`));
      drawStack(preview, r.chart, Object.keys(r.chart.series));
    } catch (e) { msg.replaceChildren(h("div", { class: "note bad" }, e.message)); }
  }, 350);

  const num = (obj, key, label, opts = {}) => h("label", { class: "field" }, h("span", {}, label),
    h("input", { type: "number", step: "any", value: obj[key] ?? "", style: { width: opts.width || "7rem" }, oninput: (e) => {
      obj[key] = e.target.value === "" ? "" : +e.target.value; refresh(); if (opts.after) opts.after();
    } }));

  // time axis
  const unitSel = h("select", { "aria-label": "Step unit" }, [["1", "seconds"], ["60", "minutes"], ["3600", "hours"], ["86400", "days"]].map(([v, l]) => h("option", { value: v }, l)));
  const unit = [86400, 3600, 60, 1].find((u) => spec.interval % u === 0) || 1;
  unitSel.value = String(unit);
  const stepIn = h("input", { type: "number", min: 1, step: "any", value: spec.interval / unit, style: { width: "5rem" }, "aria-label": "Step" });
  const span = h("small", { class: "muted" });
  const showSpan = () => { span.textContent = `= ${fmtDuration(Math.round(spec.interval * (spec.length - 1)))}`; };
  const setStep = () => { spec.interval = Math.max(1, +stepIn.value * +unitSel.value); showSpan(); refresh(); };
  stepIn.addEventListener("input", setStep); unitSel.addEventListener("change", setStep);
  const startIn = h("input", { type: "datetime-local", value: String(spec.start || "2025-01-01 00:00").replace(" ", "T").slice(0, 16),
    oninput: (e) => { spec.start = e.target.value.replace("T", " "); refresh(); } });
  showSpan();

  const tmpl = h("select", { "aria-label": "Start from", onchange: (e) => {
    const t = S.genTemplates.templates[e.target.value];
    if (!t) return;
    G.spec = JSON.parse(JSON.stringify(t.spec)); G.spec.simulate = G.spec.simulate || { enabled: false };
    renderGenerator();
  } }, h("option", { value: "" }, "Start from…"), Object.entries(S.genTemplates.templates).map(([k, t]) => h("option", { value: k }, t.label)));
  const nameIn = h("input", { value: G.name, "aria-label": "File name", oninput: (e) => { G.name = e.target.value; } });

  const colsBox = h("div", { class: "gen-cols" }, spec.columns.map((c, i) => columnEditor(c, i)));

  function columnEditor(c, i) {
    const kindSel = h("select", { "aria-label": "Shape", onchange: (e) => {
      c.kind = e.target.value;
      for (const [k, , d] of GEN_KINDS[c.kind][1]) if (c[k] === undefined) c[k] = d;
      if (c.kind === "steps" && !c.steps) c.steps = [[0, Math.round(spec.length / 2)], [1, spec.length]];
      renderGenerator();
    } }, Object.entries(GEN_KINDS).map(([k, [l]]) => h("option", { value: k, selected: c.kind === k }, l)));
    const fields = (GEN_KINDS[c.kind] || [null, []])[1].map(([k, l]) => num(c, k, l));
    let steps = null;
    if (c.kind === "steps") {
      c.steps = c.steps || [];
      const stepTime = (row) => {
        const t = Date.parse(String(spec.start).replace(" ", "T") + "Z") + row * spec.interval * 1000;
        return Number.isNaN(t) ? "" : new Date(t).toISOString().slice(0, 16).replace("T", " ");
      };
      steps = h("table", { class: "data gen-steps" },
        h("thead", {}, h("tr", {}, h("th", {}, "Value"), h("th", {}, "Until row"), h("th", {}, "Until (UTC)"), h("th", {}))),
        h("tbody", {}, c.steps.map((st, j) => {
          const when = h("td", { class: "muted" }, stepTime(st[1]));
          return h("tr", {},
            h("td", {}, h("input", { type: "number", step: "any", value: st[0], "aria-label": "Value", oninput: (e) => { st[0] = +e.target.value; refresh(); } })),
            h("td", {}, h("input", { type: "number", min: 0, step: 1, value: st[1], "aria-label": "Until row", oninput: (e) => { st[1] = Math.round(+e.target.value); when.textContent = stepTime(st[1]); refresh(); } })),
            when,
            h("td", {}, h("button", { class: "danger small", "aria-label": "Remove step", onclick: () => { c.steps.splice(j, 1); renderGenerator(); } }, "Remove")));
        })),
        h("tfoot", {}, h("tr", {}, h("td", { colspan: 4 }, h("button", { class: "ghost small", onclick: () => {
          const last = c.steps.length ? c.steps[c.steps.length - 1] : null;
          if (!last) c.steps.push([0, spec.length]);
          else if (last[1] >= spec.length) {
            // the last step already reaches the end: split it in two
            const from = c.steps.length > 1 ? c.steps[c.steps.length - 2][1] : 0;
            last[1] = Math.round((from + spec.length) / 2);
            c.steps.push([last[0], spec.length]);
          } else c.steps.push([last[0], spec.length]);
          renderGenerator();
        } }, "Add step")))));
    }
    return h("div", { class: "gen-col" },
      h("div", { class: "row" },
        h("label", { class: "field" }, h("span", {}, "Column name"), h("input", { value: c.name || "", class: "mono", style: { width: "9rem" }, spellcheck: "false",
          oninput: (e) => { c.name = e.target.value.trim(); refresh(); } })),
        h("label", { class: "field" }, h("span", {}, "Shape"), kindSel),
        fields,
        num(c, "noise", "Noise (±)", { width: "5.5rem" }),
        h("span", { class: "spacer" }),
        h("button", { class: "danger small", onclick: () => { spec.columns.splice(i, 1); renderGenerator(); } }, "Remove column")),
      steps);
  }

  // model column
  const sim = spec.simulate;
  const simToggle = h("input", { type: "checkbox", checked: !!sim.enabled, onchange: (e) => { sim.enabled = e.target.checked; drawModel(); refresh(); } });
  async function drawModel() {
    if (isPredict) { modelBox.replaceChildren(); return; }
    if (!sim.enabled) { modelBox.replaceChildren(); return; }
    modelBox.replaceChildren(h("p", { class: "muted" }, "Reading the model…"));
    let s;
    try { s = await api("POST", `/api/projects/${p.id}/model/check`, { text: p.model.text, save: false }); }
    catch (e) { modelBox.replaceChildren(h("div", { class: "note bad" }, `The model in step 2 has an error: ${e.message}`)); return; }
    sim.params = sim.params || {};
    const names = [...s.info.fit, ...s.info.fixed];
    names.forEach((k) => { if (sim.params[k] === undefined) sim.params[k] = (p.model.params[k] || {}).value ?? (p.model.fixed || {})[k] ?? 1; });
    const outs = s.info.outputs;
    if (!outs.includes(sim.target)) sim.target = s.info.states[0] || outs[outs.length - 1];
    const missing = s.info.inputs.filter((x) => x !== "dt" && !spec.columns.some((c) => c.name === x));
    modelBox.replaceChildren(
      h("p", { class: "muted" }, "Uses the model from step 2 with the values below. Fitting this data should give these values back."),
      missing.length ? h("div", { class: "note warn" }, `The model also reads ${missing.join(", ")}. Add ${missing.length > 1 ? "these columns" : "this column"} above.`) : null,
      h("div", { class: "row" },
        h("label", { class: "field" }, h("span", {}, "Calculate"), h("select", { onchange: (e) => { sim.target = e.target.value; refresh(); } },
          outs.map((o) => h("option", { value: o, selected: o === sim.target }, o)))),
        names.map((k) => num(sim.params, k, (s.info.fit.includes(k) ? "$" : "*") + k)),
        h("label", { class: "field" }, h("span", {}, "Start value"), h("input", { type: "number", step: "any", value: sim.initial ?? "", style: { width: "6rem" },
          oninput: (e) => { sim.initial = e.target.value === "" ? null : +e.target.value; refresh(); } })),
        num(sim, "noise", "Noise (±)", { width: "5.5rem" })));
  }

  box.replaceChildren(h("section", { class: "panel generator" },
    h("div", { class: "row center" }, h("h2", { style: { margin: 0 } }, isPredict ? `Generate profile for ${G.predictInput.name}` : (G.fid ? "Edit generated data" : "Generate data")), h("span", { class: "spacer" }), isPredict ? null : tmpl),
    h("p", { class: "muted" }, isPredict ? `This profile will replace only the ${G.predictInput.name} input when you run Predict.` : "Build input profiles yourself, for example to try a model before you have measurements, or to create test data where the right answer is known."),
    h("div", { class: "row" },
      isPredict ? h("p", { class: "muted" }, `Input variable: ${G.predictInput.name}`) : h("label", { class: "field" }, h("span", {}, "File name"), nameIn),
      h("label", { class: "field" }, h("span", {}, "Start (UTC)"), startIn),
      h("label", { class: "field" }, h("span", {}, "Time step"), h("span", { class: "row center", style: { gap: ".4rem" } }, stepIn, unitSel)),
      h("label", { class: "field" }, h("span", {}, "Rows"), h("input", { type: "number", min: 2, step: 1, value: spec.length, style: { width: "7rem" },
        oninput: (e) => { spec.length = Math.max(2, Math.round(+e.target.value)); showSpan(); refresh(); } }), span)),
    h("h3", { style: { marginTop: "1.1rem" } }, "Columns"),
    colsBox,
    !isPredict ? h("button", { class: "ghost small", onclick: () => {
      let n = 1; while (spec.columns.some((c) => c.name === `x${n}`)) n++;
      spec.columns.push({ name: `x${n}`, kind: "constant", value: 0, noise: 0 }); renderGenerator();
    } }, "Add column") : null,
    !isPredict ? [h("h3", { style: { marginTop: "1.1rem" } }, h("label", { class: "row center", style: { gap: ".5rem" } }, simToggle, "Also calculate a column with the model")), modelBox] : null,
    h("h3", { style: { marginTop: "1.1rem" } }, "Preview"), msg, preview,
    h("div", { class: "row", style: { marginTop: "1rem" } },
      h("button", { onclick: async () => {
        if (isPredict) {
          const predict = G.predictInput;
          S.predictSources = S.predictSources || {};
          S.predictSources[predict.key] = S.predictSources[predict.key] || {};
          S.predictSources[predict.key][predict.name] = { source: "generate", spec: JSON.parse(JSON.stringify(spec)) };
          S.gen = null; box.replaceChildren();
          if (predict.onDone) predict.onDone();
          return;
        }
        try {
          const r = await api("POST", `/api/projects/${p.id}/generate`, { spec, name: G.name, fid: G.fid });
          S.project = r.project; S.gen = null; S.merged = null;
          toast(G.fid ? "Generated file updated" : "Generated file added");
          route();
        } catch (e) { toast(e.message, true); }
      } }, isPredict ? "Use for prediction" : (G.fid ? "Update file" : "Add to project")),
      h("button", { class: "ghost", onclick: () => {
        const predict = G.predictInput;
        S.gen = null; box.replaceChildren();
        if (predict && predict.onCancel) predict.onCancel();
      } }, "Cancel"))));
  drawModel();
  refresh();
}

// ---- alignment editor: drag columns in time (left/right) and value (up/down)
const toMs = (t) => Date.parse(t.replace(" ", "T") + "Z");
const msToStr = (ms) => new Date(ms).toISOString().slice(0, 19).replace("T", " ");

/** Rebuild the Data step's lower sections in place (keeps the page where it is). */
async function refreshData(merge = true) {
  if (merge) await autoMerge();
  if (!S.sections) return route();
  for (const [key, make] of Object.entries({ outliers: outlierPanel, board: mappingBoard, align: alignPanel, merge: mergePanel, filters: filterPanel, cases: casesPanel })) {
    const fresh = make();
    S.sections[key].replaceWith(fresh);
    S.sections[key] = fresh;
  }
}

function alignPanel() {
  const p = S.project;
  const panel = h("section", { class: "panel align" });
  if (!p.files.length || !p.order.length) return panel;
  const A = S.align = S.align && S.align.pid === p.id ? S.align : { pid: p.id, selected: null, mode: "move", xrange: null };
  const timeline = h("div", { class: "timeline" });
  const chart = h("div", { class: "plot lanes", tabindex: "0", "aria-label": "Columns over time. In Move mode drag a line, or use the arrow keys to nudge the selected column." });
  const side = h("div", { class: "align-side" });
  const status = h("p", { class: "muted align-status" }, "Loading columns…");
  const modeSeg = h("div", { class: "segmented", role: "radiogroup", "aria-label": "Mouse mode" },
    [["move", "Move columns"], ["zoom", "Zoom and pan"]].map(([v, l]) => h("label", {},
      h("input", { type: "radio", name: "alignmode", value: v, checked: A.mode === v }), l)));
  modeSeg.addEventListener("change", () => { A.mode = $("input:checked", modeSeg).value; drawLanes(); });

  panel.append(
    h("div", { class: "row center" }, h("h2", { style: { margin: 0 } }, "Line up in time and value"), h("span", { class: "spacer" }), modeSeg),
    h("p", { class: "muted" }, "Each bar is one file column. Drag a bar or a line sideways to move it in time, or a line up or down to shift its values. The shaded band is the period where all columns have data."),
    timeline, status,
    h("div", { class: "align-grid" }, chart, side));

  let lanes = [], ov = null;
  api("GET", `/api/projects/${p.id}/sources`).then((r) => {
    lanes = r.lanes.map((l) => ({ ...l, xs: l.x.map(toMs), key: `${l.fid}::${l.col}` }));
    ov = r.overlap ? r.overlap.map(toMs) : null;
    if (!lanes.length) { status.textContent = "No columns in use yet."; return; }
    if (!lanes.some((l) => l.key === A.selected)) A.selected = lanes[0].key;
    status.textContent = ov ? `All columns overlap from ${msToStr(ov[0])} to ${msToStr(ov[1])} UTC (${fmtDuration((ov[1] - ov[0]) / 1000)}).`
      : "These columns have no period in common. Move them in time until the bars overlap.";
    status.classList.toggle("warn-text", !ov);
    drawTimeline(); drawLanes(); drawSide();
  }).catch((e) => { status.textContent = e.message; });

  const sel = () => lanes.find((l) => l.key === A.selected);
  const select = (key) => {
    A.selected = key;
    $$(".tl-row", timeline).forEach((row) => row.classList.toggle("on", lanes[+row.dataset.i].key === key));
    highlight(); drawSide();
  };

  async function commit(lane, patch) {
    if (Object.values(patch).some((v) => !Number.isFinite(v))) { drawTimeline(); drawLanes(); return; }
    try {
      S.project = await api("PATCH", `/api/projects/${p.id}/files/${lane.fid}`, { mapping: { [lane.col]: patch } });
      await refreshData();
    } catch (e) { toast(e.message, true); }
  }

  // ---------- timeline: one bar per column over the full period
  function drawTimeline() {
    const lo = Math.min(...lanes.map((l) => l.xs[0])), hi = Math.max(...lanes.map((l) => l.xs[l.xs.length - 1]));
    const pad = (hi - lo) * 0.03 || 3600e3, t0 = lo - pad, t1 = hi + pad;
    const W = 1000, rowH = 26, labelW = 230, H = lanes.length * rowH + 26;
    const X = (t) => labelW + (t - t0) / (t1 - t0) * (W - labelW - 10);
    const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
    let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Time coverage of each column">`;
    if (ov) svg += `<rect x="${X(ov[0])}" y="0" width="${Math.max(2, X(ov[1]) - X(ov[0]))}" height="${H - 22}" class="tl-overlap"/>`;
    const ticks = niceTimeTicks(t0, t1, 6);
    ticks.forEach((t) => { svg += `<line x1="${X(t)}" x2="${X(t)}" y1="0" y2="${H - 22}" class="tl-grid"/><text x="${X(t)}" y="${H - 6}" text-anchor="middle" class="tl-tick">${esc(tickLabel(t, t1 - t0))}</text>`; });
    lanes.forEach((l, i) => {
      const y = i * rowH + 4, x0 = X(l.xs[0]), x1 = X(l.xs[l.xs.length - 1]);
      const on = l.key === A.selected;
      svg += `<g class="tl-row${on ? " on" : ""}" data-i="${i}">
        <text x="${labelW - 8}" y="${y + 13}" text-anchor="end" class="tl-label">${esc(l.target)} <tspan class="tl-src">· ${esc(l.col.length > 18 ? l.col.slice(0, 17) + "…" : l.col)}</tspan></text>
        <rect x="${x0}" y="${y}" width="${Math.max(4, x1 - x0)}" height="${rowH - 8}" rx="3" class="tl-bar" fill="${fileColor(p, l.fid)}"/>
        ${+l.shift ? (x1 + 90 > W
          ? `<text x="${x0 - 6}" y="${y + 13}" class="tl-shift" text-anchor="end">${esc(fmtShift(+l.shift))}</text>`
          : `<text x="${x1 + 6}" y="${y + 13}" class="tl-shift">${esc(fmtShift(+l.shift))}</text>`) : ""}
      </g>`;
    });
    svg += "</svg>";
    timeline.innerHTML = svg;
    const el = timeline.firstChild;
    $$(".tl-row", el).forEach((row) => {
      const i = +row.dataset.i, lane = lanes[i], bar = $(".tl-bar", row);
      row.addEventListener("pointerdown", (e) => {
        e.preventDefault();
        select(lane.key);
        const startX = e.clientX, scale = (t1 - t0) / ((W - labelW - 10) * el.getBoundingClientRect().width / W);
        const x0 = +bar.getAttribute("x");
        let dms = 0;
        const move = (ev) => {
          dms = snapMs((ev.clientX - startX) * scale, t1 - t0);
          $$(".tl-bar", el)[i].setAttribute("x", x0 + (dms / (t1 - t0)) * (W - labelW - 10));
          status.textContent = `Moving ${lane.target} · ${lane.col} by ${fmtShift(dms / 1000)}`;
          status.classList.remove("warn-text");
        };
        const up = () => {
          window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up);
          if (Math.abs(dms) >= 1000) commit(lane, { shift: (+lane.shift || 0) + dms / 1000 });
        };
        window.addEventListener("pointermove", move); window.addEventListener("pointerup", up);
      });
    });
  }

  // ---------- lane chart: one panel per column, shared time axis
  function drawLanes() {
    const n = lanes.length, gap = 0.025, hEach = (1 - gap * (n - 1)) / n, grid = css("--rule-2");
    const traces = [], layout = { height: Math.max(300, 110 * n + 50), showlegend: false, hovermode: "closest",
      margin: { l: 70, r: 12, t: 8, b: 30 }, dragmode: A.mode === "move" ? false : "zoom" };
    lanes.forEach((l, i) => {
      const ax = i === 0 ? "" : String(i + 1);
      traces.push({ x: l.x, y: l.y, type: "scattergl", mode: "lines", name: `${l.target} · ${l.col}`,
        line: { width: l.key === A.selected ? 2.4 : 1.3, color: fileColor(p, l.fid) }, xaxis: "x", yaxis: "y" + ax,
        hovertemplate: `${l.target} · ${l.col}<br>%{x}<br>%{y}<extra></extra>` });
      const top = 1 - i * (hEach + gap);
      layout["yaxis" + ax] = { domain: [top - hEach, top], gridcolor: grid, zeroline: false, fixedrange: A.mode === "move",
        title: { text: l.target, font: { size: 12 } }, automargin: true };
    });
    layout.xaxis = { type: "date", gridcolor: grid, anchor: "y" + (n === 1 ? "" : n), range: A.xrange || undefined };
    layout.shapes = ov ? [{ type: "rect", xref: "x", yref: "paper", x0: msToStr(ov[0]), x1: msToStr(ov[1]), y0: 0, y1: 1,
      fillcolor: css("--measured"), opacity: 0.07, line: { width: 0 } }] : [];
    chart.classList.toggle("moving", A.mode === "move");
    draw(chart, traces, layout);
    if (!chart.dataset.bound) { bindDrag(); chart.dataset.bound = "1"; }
  }

  function highlight() {
    if (!chart.data) return;
    Plotly.restyle(chart, { "line.width": lanes.map((l) => (l.key === A.selected ? 2.4 : 1.3)) });
  }

  function laneAt(e) {
    const fl = chart._fullLayout;
    if (!fl) return null;
    const r = chart.getBoundingClientRect(), sz = fl._size;
    const px = e.clientX - r.left - sz.l, py = e.clientY - r.top - sz.t;
    if (px < 0 || px > sz.w || py < 0 || py > sz.h) return null;
    const yf = 1 - py / sz.h;
    const i = lanes.findIndex((_, k) => { const d = fl["yaxis" + (k ? k + 1 : "")].domain; return yf >= d[0] && yf <= d[1]; });
    return i < 0 ? null : { i, px, py, sz, fl };
  }

  function bindDrag() {
    chart.addEventListener("pointerdown", (e) => {
      if (A.mode !== "move" || e.button !== 0) return;
      const hit = laneAt(e);
      if (!hit) return;
      e.preventDefault(); e.stopPropagation();
      chart.focus({ preventScroll: true });
      const { i, sz, fl } = hit, lane = lanes[i];
      select(lane.key);
      const xa = fl.xaxis, ya = fl["yaxis" + (i ? i + 1 : "")];
      const msPerPx = (xa.r2l(xa.range[1]) - xa.r2l(xa.range[0])) / sz.w;
      const yr = ya.range.slice(), valPerPx = (yr[1] - yr[0]) / ((ya.domain[1] - ya.domain[0]) * sz.h);
      Plotly.relayout(chart, { [`yaxis${i ? i + 1 : ""}.range`]: yr, [`yaxis${i ? i + 1 : ""}.autorange`]: false });
      const sx = e.clientX, sy = e.clientY;
      let axis = null, dms = 0, dval = 0, frame = 0;
      const move = (ev) => {
        const dx = ev.clientX - sx, dy = ev.clientY - sy;
        if (!axis && Math.hypot(dx, dy) > 5) axis = Math.abs(dx) >= Math.abs(dy) ? "time" : "value";
        if (!axis) return;
        if (axis === "time") { dms = snapMs(dx * msPerPx, msPerPx * sz.w); dval = 0; }
        else { dval = snapVal(-dy * valPerPx, yr[1] - yr[0]); dms = 0; }
        cancelAnimationFrame(frame);
        frame = requestAnimationFrame(() => {
          Plotly.restyle(chart, { x: [dms ? lane.xs.map((t) => msToStr(t + dms)) : lane.x], y: [lane.y.map((v) => (v == null ? v : v + dval))] }, [i]);
          status.classList.remove("warn-text");
          status.textContent = axis === "time" ? `Moving ${lane.target} · ${lane.col} by ${fmtShift(dms / 1000)}`
            : `Shifting ${lane.target} · ${lane.col} values by ${dval > 0 ? "+" : ""}${fmt(dval, 3)}`;
        });
      };
      const up = () => {
        window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up);
        A.xrange = xa.range.slice();
        if (axis === "time" && Math.abs(dms) >= 1000) commit(lane, { shift: (+lane.shift || 0) + dms / 1000 });
        else if (axis === "value" && dval !== 0) commit(lane, { offset: (+lane.offset || 0) + dval });
        else drawLanes();
      };
      window.addEventListener("pointermove", move); window.addEventListener("pointerup", up);
    }, true);
    chart.addEventListener("plotly_relayout", () => { if (chart._fullLayout) A.xrange = chart._fullLayout.xaxis.range.slice(); });
    // keyboard: arrows nudge the selected column (Shift = bigger steps)
    chart.addEventListener("keydown", (e) => {
      const lane = sel();
      if (!lane || !["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(e.key)) return;
      e.preventDefault();
      const step = (p.merged && p.merged.interval) || lane.step || 60;
      if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
        const d = (e.shiftKey ? 86400 : step) * (e.key === "ArrowLeft" ? -1 : 1);
        commit(lane, { shift: (+lane.shift || 0) + d });
      } else {
        const vals = lane.y.filter((v) => v != null);
        const span = (Math.max(...vals) - Math.min(...vals)) || 1;
        const d = snapVal(span * (e.shiftKey ? 0.1 : 0.01), span) * (e.key === "ArrowDown" ? -1 : 1);
        commit(lane, { offset: (+lane.offset || 0) + d });
      }
    });
  }

  // ---------- exact values for the selected column
  function drawSide() {
    const lane = sel();
    if (!lane) { side.replaceChildren(); return; }
    const sh = +lane.shift || 0;
    const unitSel = h("select", { "aria-label": "Shift unit" }, [["60", "minutes"], ["3600", "hours"], ["86400", "days"], ["31557600", "years"]].map(([v, l]) => h("option", { value: v }, l)));
    const best = [31557600, 86400, 3600, 60].find((u) => Math.abs(sh) >= u && Math.abs(sh / u - Math.round(sh / u)) < 1e-6) || (Math.abs(sh) >= 86400 ? 86400 : Math.abs(sh) >= 3600 ? 3600 : 60);
    unitSel.value = String(best);
    const shiftIn = h("input", { type: "number", step: "any", value: +(sh / best).toPrecision(8), style: { width: "7rem" }, "aria-label": "Time shift" });
    unitSel.addEventListener("change", () => { shiftIn.value = +(sh / +unitSel.value).toPrecision(8); });
    const scaleIn = h("input", { type: "number", step: "any", value: lane.scale ?? 1 });
    const offIn = h("input", { type: "number", step: "any", value: lane.offset ?? 0 });
    const others = lanes.filter((l) => l.key !== lane.key);
    const alignSel = h("select", { "aria-label": "Align start with" },
      others.map((l) => h("option", { value: l.key }, `${l.target} · ${l.col}`)), h("option", { value: "__date" }, "a date…"));
    const alignDate = h("input", { type: "datetime-local", hidden: !others.length, value: msToStr(lane.xs[0]).replace(" ", "T").slice(0, 16) });
    if (others.length) alignDate.hidden = true; else alignSel.value = "__date";
    alignSel.addEventListener("change", () => { alignDate.hidden = alignSel.value !== "__date"; });
    const file = p.files.find((f) => f.id === lane.fid);
    const siblings = Object.entries(file.mapping).filter(([c, m]) => m.target && c !== lane.col);

    side.replaceChildren(
      h("h3", {}, lane.target, h("small", { class: "muted", style: { display: "block", fontWeight: 400 } }, `${lane.col} from ${lane.file}`)),
      h("p", { class: "muted", style: { fontSize: ".85rem" } }, `${msToStr(lane.xs[0])} to ${msToStr(lane.xs[lane.xs.length - 1])} UTC · ${lane.n.toLocaleString()} readings${lane.step ? `, about every ${fmtDuration(Math.round(lane.step))}` : ""}`),
      h("label", { class: "field" }, h("span", {}, "Move in time"), h("span", { class: "row center", style: { gap: ".4rem" } }, shiftIn, unitSel)),
      h("p", { class: "muted", style: { fontSize: ".8rem", margin: ".2rem 0 .6rem" } }, "Positive is later, negative is earlier."),
      h("div", { class: "row" }, h("label", { class: "field" }, h("span", {}, "Multiply by"), scaleIn), h("label", { class: "field" }, h("span", {}, "Then add"), offIn)),
      h("div", { class: "row", style: { marginTop: ".6rem" } },
        h("button", { onclick: () => commit(lane, { shift: +shiftIn.value * +unitSel.value, scale: +scaleIn.value || 1, offset: +offIn.value || 0 }) }, "Apply"),
        h("button", { class: "ghost", onclick: () => commit(lane, { shift: 0, scale: 1, offset: 0 }) }, "Reset")),
      h("h4", { style: { margin: "1.1rem 0 .4rem" } }, "Start together with"),
      h("div", { class: "row center", style: { gap: ".4rem" } }, alignSel, alignDate,
        h("button", { class: "ghost", onclick: () => {
          const target = alignSel.value === "__date" ? toMs(alignDate.value.replace("T", " ") + ":00") : lanes.find((l) => l.key === alignSel.value).xs[0];
          if (Number.isNaN(target)) return toast("Pick a date first", true);
          commit(lane, { shift: (+lane.shift || 0) + (target - lane.xs[0]) / 1000 });
        } }, "Align")),
      siblings.length ? h("div", { style: { marginTop: "1rem" } },
        h("button", { class: "ghost small", onclick: async () => {
          const mapping = {};
          siblings.forEach(([c]) => { mapping[c] = { shift: +lane.shift || 0 }; });
          try { S.project = await api("PATCH", `/api/projects/${p.id}/files/${lane.fid}`, { mapping }); await refreshData(); }
          catch (e) { toast(e.message, true); }
        } }, `Give the other ${siblings.length} column${siblings.length > 1 ? "s" : ""} of ${lane.file} the same time shift`)) : null,
      h("p", { class: "muted", style: { fontSize: ".8rem", marginTop: "1rem" } }, "With the chart focused, the arrow keys nudge this column: ← → by one time step, ↑ ↓ by 1% of its range. Hold Shift for a day or 10%."));
  }
  return panel;
}

function snapMs(ms, visibleSpan) {
  // round to a step that suits the zoom level
  const steps = [1e3, 60e3, 300e3, 900e3, 3600e3, 21600e3, 86400e3, 7 * 86400e3];
  const want = visibleSpan / 400;
  const step = steps.find((s) => s >= want) || steps[steps.length - 1];
  return Math.round(ms / step) * step;
}

function snapVal(v, span) {
  const step = Math.pow(10, Math.floor(Math.log10(Math.max(span, 1e-12) / 200)));
  return Math.round(v / step) * step;
}

function niceTimeTicks(t0, t1, n) {
  const span = t1 - t0, day = 86400e3;
  const steps = [3600e3, 6 * 3600e3, day, 7 * day, 30 * day, 91 * day, 365.25 * day, 2 * 365.25 * day, 5 * 365.25 * day];
  const step = steps.find((s) => span / s <= n) || steps[steps.length - 1];
  const out = [];
  for (let t = Math.ceil(t0 / step) * step; t <= t1; t += step) out.push(t);
  return out;
}

function tickLabel(t, span) {
  const d = new Date(t);
  if (span > 2 * 365 * 86400e3) return String(d.getUTCFullYear());
  if (span > 60 * 86400e3) return d.toLocaleDateString(undefined, { month: "short", year: "numeric", timeZone: "UTC" });
  if (span > 2 * 86400e3) return d.toLocaleDateString(undefined, { day: "numeric", month: "short", timeZone: "UTC" });
  return d.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit", timeZone: "UTC" });
}

// ------------------------------------------------------------------ step 2: model
const TEMPLATES = {
  "Heated room (thermal RC)": `# Single-zone room: one temperature, one heat capacity
# $ = fit this parameter, * = fixed constant, other names = data columns
# dt is the time step in seconds
Qtr   = (Tenv - Tobj) * 0.001 / $U      # heat loss to outside (kW)
Qsol  = Psol * 0.001 * $gsol            # solar gain (kW)
Qel   = Pe                              # heater power (kW)
dTobj = (Qtr + Qsol + Qel) * dt / $C    # temperature change this step
Tobj  = Tobj + dTobj                    # state: previous value + change
`,
  "Straight line y = a·x + b": `# Static fit: no state, every row stands on its own
y = $a * x + $b
`,
  "First-order lag (sensor, tank)": `# Output follows the input with time constant tau
y = y + (u * $gain - y) * (1 - exp(-dt / $tau))
`,
  "Two-node building (air + mass)": `# Air node and a heavy thermal-mass node
Qam  = (Tmass - Tair) * $Hm             # mass to air (kW)
Qout = (Tenv - Tair) * $Hout            # air to outside (kW)
Tmass = Tmass - Qam * dt / $Cm
Tair  = Tair + (Qam + Qout + Pe + Psol * $gsol * 0.001) * dt / $Ca
`,
};

async function renderModel(main) {
  const p = S.project;
  if (!p.merged) { main.append(stepHead("Model", "Merge your data first."), nextBar("", "Back to Data", "data")); return; }
  const cases = p.cases || [];
  let chain = null;
  if (cases.length) {
    try { chain = await api("GET", `/api/projects/${p.id}/cases/chain`); }
    catch (e) { toast(e.message, true); }
  }
  S.caseChain = chain;
  const newCase = h("button", { class: "ghost small", onclick: async () => {
    try {
      const n = cases.length + 1;
      await api("POST", `/api/projects/${p.id}/cases`, { name: `Case ${n}`, model: p.model });
      S.project = await api("GET", `/api/projects/${p.id}`);
      route();
    } catch (e) { toast(e.message, true); }
  } }, "+ New case");
  main.append(stepHead("Model", cases.length
    ? "Each case has its own model. Fit simple cases first; later cases can reference their parameters."
    : "Write the project model, or create a case to give it a separate model.",
  newCase));
  const blindLab = cases.some((c) => (c.filters || []).some((f) => f.column === "Blind"));
  if (blindLab) main.append(h("div", { class: "note" }, h("p", {},
    "Synthetic sun/blinds lab: Blind 0 = open, 1 = closed. Fit U on C1 at night, then fit G on C2/C3 during the day; C1 supplies U and C.")));

  if (!cases.length) {
    main.append(h("div", { class: "note" }, h("p", {}, "No cases yet. The project model below is the template for new cases; use + New case to create an independent model.")));
    main.append(modelEditor(projectModelRef(), { title: "Project model" }));
  } else {
    const summaries = {};
    await Promise.all(cases.map(async (c) => {
      try { summaries[c.id] = await api("POST", `/api/projects/${p.id}/cases/${c.id}/model/check`, { text: c.model.text, save: false }); }
      catch { summaries[c.id] = null; }
    }));
    const flow = h("section", { class: "panel" },
      h("h2", {}, "One connected model flowchart"),
      h("p", { class: "muted" }, "Fit order runs from top to bottom. SVG arrows connect the models and label inherited or case-qualified parameters; the editable equation panels remain below."),
      chain?.cycle ? h("div", { class: "note bad" }, "A dependency cycle was detected. Edit the case references before running a batch.") : null,
      h("div", { class: "diagram" }, chain ? integratedModelFlowchart(chain, summaries) : h("div", { class: "loading" }, "Loading dependencies…")));
    main.append(flow);
    for (const [i, c] of cases.entries()) {
      main.append(modelEditor(caseModelRef(c.id), {
        title: `C${i + 1} · ${c.name}`,
        case: c,
        description: `${(c.filters || []).length} filter${(c.filters || []).length === 1 ? "" : "s"}${(c.uses || []).length ? ` · inherits from ${(c.uses || []).length} case${(c.uses || []).length === 1 ? "" : "s"}` : ""} · one equation per line, top to bottom.`,
      }));
    }
  }
  main.append(nextBar("", "Continue to Test", "test"));
}

function projectModelRef() {
  const p = S.project;
  return {
    kind: "project",
    get model() { return S.project.model; },
    checkUrl: `/api/projects/${p.id}/model/check`,
    async patch(model) {
      const updated = await api("PATCH", `/api/projects/${p.id}`, { model });
      const current = S.project.model;
      Object.assign(current, updated.model);
      S.project = { ...updated, model: current };
      return current;
    },
  };
}

function caseModelRef(cid) {
  const p = S.project;
  const current = () => S.project.cases.find((c) => c.id === cid);
  return {
    kind: "case", caseId: cid,
    get model() { return current().model; },
    get case() { return current(); },
    checkUrl: `/api/projects/${p.id}/cases/${cid}/model/check`,
    async patch(model) {
      const updated = await api("PATCH", `/api/projects/${p.id}/cases/${cid}`, { model });
      const c = current(), currentModel = c.model;
      Object.assign(currentModel, updated.model);
      Object.assign(c, updated, { model: currentModel });
      return currentModel;
    },
  };
}

function modelEditor(ref, opts = {}) {
  const p = S.project, model = ref.model, cols = p.merged.columns;
  const ta = h("textarea", { class: "code", spellcheck: "false", "aria-label": `${opts.title || "Model"} equations`, rows: 14 }, model.text);
  const gutter = h("div", { class: "gutter", "aria-hidden": "true" });
  const status = h("div", {});
  const paramsBox = h("div", {});
  const diagramBox = h("div", { class: "diagram" });
  let errLine = null;
  const syncGutter = () => {
    const n = ta.value.split("\n").length;
    gutter.replaceChildren(...Array.from({ length: n }, (_, i) => h("div", { class: i + 1 === errLine ? "err" : "" }, i + 1)));
    gutter.scrollTop = ta.scrollTop;
  };
  ta.addEventListener("scroll", () => { gutter.scrollTop = ta.scrollTop; });
  ta.addEventListener("keydown", (e) => {
    if (e.key === "Tab" && !e.shiftKey) { e.preventDefault(); document.execCommand ? document.execCommand("insertText", false, "    ") : null; }
  });
  const check = debounce(async () => {
    try {
      const s = await api("POST", ref.checkUrl, { text: ta.value });
      errLine = null; S.summary = s;
      S.project = await api("GET", `/api/projects/${p.id}`);
      showSummary(s);
    } catch (e) {
      errLine = e.line || null;
      status.replaceChildren(h("div", { class: "note bad" }, e.message));
    }
    syncGutter(); updateRail();
  }, 450);
  ta.addEventListener("input", () => { syncGutter(); check(); });

  const tmplSel = h("select", { "aria-label": "Start from a template", onchange: (e) => {
    if (!e.target.value) return;
    if (ta.value.trim() && !confirm("Replace this model with the template?")) { e.target.value = ""; return; }
    ta.value = TEMPLATES[e.target.value]; e.target.value = ""; syncGutter(); check();
  } }, h("option", { value: "" }, "Start from a template…"), Object.keys(TEMPLATES).map((k) => h("option", { value: k }, k)));

  const panel = h("section", { class: "panel case-model" },
    h("div", { class: "row center" }, h("h2", { style: { margin: 0 } }, opts.title || "Model"),
      opts.case?.fit ? h("span", { class: "tag ok" }, "fitted") : null,
      h("span", { class: "spacer" }), tmplSel),
    h("p", { class: "muted" }, opts.description || "Write one equation per line. They run top to bottom, once per time step."),
    h("p", { class: "muted model-syntax-tip" }, "Quick syntax: $name = fit, *name = fixed constant, &C2_name = reuse a value from case 2. Choose a template if you want a starting point."),
    h("div", { class: "grid2", style: { gridTemplateColumns: "minmax(0, 1.7fr) minmax(260px, 1fr)" } },
      h("div", {}, h("div", { class: "editor-wrap" }, gutter, ta), status),
      h("aside", { class: "panel cheats" },
        h("h3", {}, "How to write it"),
        h("dl", {},
          h("dt", {}, "name = expression"), h("dd", {}, "Calculates a value every step. Later lines can use it."),
          h("dt", {}, "$U"), h("dd", {}, "A parameter to fit in this case."),
          h("dt", {}, "*k"), h("dd", {}, "A fixed constant you set yourself."),
          h("dt", {}, "&C2_kUr"), h("dd", {}, "Use kUr from case 2. &C + case number + _ + variable/constant; the dependency appears in the flowchart."),
          h("dt", {}, "Tobj = Tobj + dTobj"), h("dd", {}, "Using its own name on the right means the previous step: a state."),
          h("dt", {}, "dt"), h("dd", {}, `Time step in seconds (${p.merged.interval} for this data).`),
          h("dt", {}, "a if x > 0 else b"), h("dd", {}, "Conditions, e.g. heating on or off."),
          h("dt", {}, "exp log sqrt min max abs clip"), h("dd", {}, "Available functions, plus sin, cos, tanh, pi, sigma_sb."),
        ),
        h("h3", { style: { marginTop: "1rem" } }, "Your data columns"),
        h("div", { class: "chips" }, cols.map((c) => h("button", { class: "chip", type: "button", title: "Insert at cursor", onclick: () => {
          ta.setRangeText(c, ta.selectionStart, ta.selectionEnd, "end"); ta.focus(); syncGutter(); check();
        } }, h("span", { class: "name mono" }, c)))))),
    h("div", { class: "panel" }, h("h3", {}, "How this model is wired"), diagramBox),
    paramsBox);

  function showSummary(s) {
    const notes = [];
    if (!s.warnings.length) notes.push(h("div", { class: "note good" }, `This model reads ${s.info.inputs.filter((x) => x !== "dt").join(", ") || "no data columns"}${s.case_refs?.length ? ` and references ${s.case_refs.join(", ")}` : ""} and is compared with ${s.target}.`));
    s.warnings.forEach((w) => notes.push(h("div", { class: "note warn" }, w)));
    status.replaceChildren(...notes);
    diagramBox.replaceChildren(modelDiagram(s, { vertical: true }));
    paramsBox.replaceChildren(paramPanel(s, ref));
  }
  syncGutter();
  check();
  return panel;
}

function integratedModelFlowchart(chain, summaries) {
  if (!chain.order.length) return h("p", { class: "muted" }, "Create a case to start the flowchart.");
  const byId = Object.fromEntries(chain.nodes.map((n) => [n.id, n]));
  const casesById = Object.fromEntries((S.project.cases || []).map((c) => [c.id, c]));
  const esc = (t) => String(t ?? "").replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
  const clip = (t, n) => { const s = String(t ?? ""); return s.length > n ? `${s.slice(0, n - 1)}…` : s; };
  const filterLabel = (filters = []) => filters.length ? filters.map((f) => {
    const value = Array.isArray(f.value) ? `[${f.value.join(", ")}]` : (f.value ?? f.threshold ?? "");
    return `${f.column} ${f.op} ${value}`;
  }).join(" AND ") : "all rows";

  // Topological layers keep the fit order visible while allowing branches.
  const depth = {};
  chain.order.forEach((cid) => {
    const incoming = chain.edges.filter((e) => e.to === cid && depth[e.from] != null);
    depth[cid] = incoming.length ? Math.max(...incoming.map((e) => depth[e.from] + 1)) : 0;
  });
  const rows = {};
  chain.order.forEach((cid) => { const d = depth[cid] || 0; (rows[d] = rows[d] || []).push(cid); });
  const rowIds = Object.keys(rows).map(Number).sort((a, b) => a - b);
  const cardW = 400, cardH = 400, gapX = 54, gapY = 100, margin = 28;
  const rowWidth = (ids) => ids.length * cardW + Math.max(0, ids.length - 1) * gapX;
  const contentW = Math.max(...rowIds.map((d) => rowWidth(rows[d])));
  const W = contentW + margin * 2;
  const H = rowIds.length * cardH + (rowIds.length - 1) * gapY + margin * 2;
  const pos = {};
  rowIds.forEach((d, ri) => {
    const ids = rows[d], width = rowWidth(ids);
    const startX = margin + (contentW - width) / 2;
    ids.forEach((cid, ci) => { pos[cid] = { x: startX + ci * (cardW + gapX), y: margin + ri * (cardH + gapY), row: ri }; });
  });

  // One path per case pair, with all of its parameter labels on the path.
  const groups = new Map();
  chain.edges.forEach((e) => {
    if (!pos[e.from] || !pos[e.to]) return;
    const key = `${e.from}->${e.to}`;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(e);
  });
  let edges = "";
  groups.forEach((group) => {
    const A = pos[group[0].from], B = pos[group[0].to];
    let sx, sy, tx, ty, d;
    if (A.row !== B.row) {
      const downward = B.row > A.row;
      sx = A.x + cardW / 2; sy = downward ? A.y + cardH : A.y;
      tx = B.x + cardW / 2; ty = downward ? B.y : B.y + cardH;
      const bend = Math.max(36, Math.abs(ty - sy) * 0.35) * (downward ? 1 : -1);
      d = `M${sx},${sy} C${sx},${sy + bend} ${tx},${ty - bend} ${tx},${ty}`;
    } else {
      sx = A.x + cardW; sy = A.y + cardH / 2;
      tx = B.x; ty = B.y + cardH / 2;
      const bend = Math.max(50, Math.abs(tx - sx) * 0.35) * (tx >= sx ? 1 : -1);
      d = `M${sx},${sy} C${sx + bend},${sy} ${tx - bend},${ty} ${tx},${ty}`;
    }
    const parameterOnly = group.every((e) => e.kind === "parameter");
    const label = [...new Set(group.map((e) => e.kind === "parameter" ? e.ref : "inherits"))].join(" · ");
    edges += `<path d="${d}" fill="none" stroke="var(--ink-3)" stroke-width="1.8"${parameterOnly ? " stroke-dasharray=\"6 4\"" : ""} marker-end="url(#integrated-arr)"/>`;
    edges += `<text x="${(sx + tx) / 2}" y="${(sy + ty) / 2}" text-anchor="middle" font-size="11" style="fill:var(--model);paint-order:stroke;stroke:var(--sheet);stroke-width:4px">${esc(clip(label, 58))}</text>`;
  });

  let cards = "";
  chain.order.forEach((cid, index) => {
    const node = byId[cid], summary = summaries[cid], c = casesById[cid] || {}, at = pos[cid];
    const stroke = node.stale ? "var(--bad)" : node.fitted ? "var(--model)" : "var(--ink-2)";
    cards += `<rect x="${at.x}" y="${at.y}" width="${cardW}" height="${cardH}" rx="10" fill="var(--sheet)" stroke="${stroke}" stroke-width="${node.fitted || node.stale ? 2.5 : 1.5}"/>`;
    cards += `<text x="${at.x + 16}" y="${at.y + 27}" font-size="15" font-weight="700">C${node.number} · ${esc(clip(node.name, 32))}</text>`;
    cards += `<text x="${at.x + 16}" y="${at.y + 49}" font-size="11" style="fill:var(--ink-2)">${esc(clip(filterLabel(c.filters), 54))}</text>`;
    const fit = summary?.info?.fit?.length ? summary.info.fit.map((x) => `$${x}`).join(", ") : "not fitted";
    cards += `<text x="${at.x + 16}" y="${at.y + 68}" font-size="11" style="fill:var(--model)">fit: ${esc(fit)} · target: ${esc(node.target || "–")}</text>`;
    if (summary) {
      const markerId = `case-${index}-arr`;
      const measure = modelDiagramSvg(summary, { vertical: true, markerId });
      const areaW = cardW - 28, areaH = 210;
      const scale = Math.min(areaW / measure.width, areaH / measure.height);
      const dw = measure.width * scale, dh = measure.height * scale;
      const dx = at.x + (cardW - dw) / 2, dy = at.y + 82 + (areaH - dh) / 2;
      cards += modelDiagramSvg(summary, { vertical: true, markerId, nested: true, x: dx, y: dy, width: dw, height: dh }).svg;
      const lines = [];
      Object.entries(summary.params || {}).forEach(([k, v]) => lines.push(`$${k} = ${fmt(v.value, 4)}`));
      Object.entries(summary.fixed || {}).forEach(([k, v]) => lines.push(`*${k} = ${fmt(v, 4)}`));
      if (summary.case_refs?.length) lines.push(`refs: ${summary.case_refs.join(", ")}`);
      lines.slice(0, 4).forEach((line, i) => {
        cards += `<text x="${at.x + 16}" y="${at.y + 318 + i * 18}" font-size="11" style="fill:var(--ink-2)">${esc(clip(line, 58))}</text>`;
      });
    } else {
      cards += `<text x="${at.x + 16}" y="${at.y + 160}" font-size="12" style="fill:var(--bad)">Model could not be loaded</text>`;
    }
    if (node.stale) cards += `<text x="${at.x + cardW - 16}" y="${at.y + 27}" text-anchor="end" font-size="11" style="fill:var(--bad)">stale</text>`;
    else if (node.fitted) cards += `<text x="${at.x + cardW - 16}" y="${at.y + 27}" text-anchor="end" font-size="11" style="fill:var(--model)">fitted</text>`;
  });

  const svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Integrated multi-case model flowchart">
    <title>Connected case models and parameter dependencies</title>
    <defs><marker id="integrated-arr" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="var(--ink-3)"/></marker></defs>
    ${edges}${cards}</svg>`;
  return h("div", { class: "integrated-model-svg" }, h("div", { html: svg }),
    h("p", { class: "legend-inline" },
      h("span", {}, "Solid: case inheritance · dashed: parameter-only connection"),
      h("span", {}, "Arrow labels show shared &C parameters; edit each case below")));
}

function paramPanel(s, ref) {
  const p = S.project;
  const model = ref.model;
  const linked = new Set(ref.kind === "case" && S.caseChain
    ? (S.caseChain.nodes.find((n) => n.id === ref.caseId)?.linked_params || []) : []);
  const targetSel = h("select", { onchange: async (e) => {
    await ref.patch({ target: e.target.value }); updateRail();
  } }, s.targets.map((t) => h("option", { value: t, selected: t === (model.target || s.target) }, t)));
  const save = debounce(async () => {
    await ref.patch({ params: model.params, fixed: model.fixed, initial: model.initial });
    updateRail();
  }, 400);
  const num = (obj, key, ph) => h("input", { type: "number", step: "any", value: obj[key] ?? "", placeholder: ph || "",
    onchange: (e) => { obj[key] = e.target.value === "" ? null : +e.target.value; save(); } });
  const params = model.params = model.params || {};
  Object.keys(s.params).forEach((k) => { params[k] = params[k] || { ...s.params[k] }; });
  const fixed = model.fixed = model.fixed || {};
  const initial = model.initial = model.initial || {};
  return h("section", { class: "panel param-table" },
    h("h2", {}, "Parameters"),
    s.targets.length ? h("label", { class: "field", style: { maxWidth: "24rem", marginBottom: "1rem" } },
      h("span", {}, "Make the model match this measured column"), targetSel) : null,
    Object.keys(s.params).length ? [
      h("p", { class: "muted" }, "Give each parameter a starting guess and the range where its real value must lie. Linked parameters are shared with another case."),
      h("div", { class: "table-scroll" }, h("table", { class: "data" },
        h("thead", {}, h("tr", {}, h("th", {}, "Parameter"), h("th", {}, "Starting guess"), h("th", {}, "Lowest"), h("th", {}, "Highest"), h("th", {}, "Fit it"))),
        h("tbody", {}, Object.keys(s.params).map((k) => h("tr", { class: linked.has(k) ? "linked" : "" },
          h("td", {}, h("code", {}, "$" + k), linked.has(k) ? h("span", { class: "tag linked" }, "linked") : null),
          h("td", {}, num(params[k], "value")), h("td", {}, num(params[k], "lo", "min")),
          h("td", {}, num(params[k], "hi", "max")),
          h("td", {}, h("input", { type: "checkbox", checked: params[k].fit !== false, "aria-label": `Fit ${k}`,
            onchange: (e) => { params[k].fit = e.target.checked; save(); } }))))))),
    ] : h("p", { class: "muted" }, "No $parameters in the model yet. Mark the values you want fitted with $, e.g. $U."),
    Object.keys(s.fixed).length ? [h("h3", { style: { marginTop: "1rem" } }, "Fixed constants"),
      h("div", { class: "row" }, Object.keys(s.fixed).map((k) => h("label", { class: "field" }, h("span", {}, "*" + k),
        (fixed[k] = fixed[k] ?? s.fixed[k], num(fixed, k)))))] : null,
    s.no_initial.length ? [h("h3", { style: { marginTop: "1rem" } }, "Starting values"),
      h("p", { class: "muted" }, "These states are not in your data, so the model needs a value to start from."),
      h("div", { class: "row" }, s.no_initial.map((k) => h("label", { class: "field" }, h("span", {}, k), num(initial, k, "1.0"))))] : null);
}

function modelDiagramSvg(s, opts = {}) {
  // Layered layout; vertical mode rotates the dataflow to top-to-bottom.
  const vertical = !!opts.vertical;
  const markerId = opts.markerId || "arr";
  const outputs = s.info.outputs, inputs = s.info.inputs.filter((x) => x !== "dt");
  const deps = {};
  outputs.forEach((o) => { deps[o] = []; });
  const line = (n) => outputs.indexOf(n);
  const forward = (a, b) => !outputs.includes(a) || line(a) < line(b);
  s.edges.forEach(([a, b]) => { if (a !== b && forward(a, b) && !s.info.fit.includes(a) && !s.info.fixed.includes(a) && a !== "dt") deps[b].push(a); });
  const depth = {};
  inputs.forEach((i) => { depth[i] = 0; });
  const d = (o, seen = new Set()) => {
    if (depth[o] != null) return depth[o];
    if (seen.has(o)) return 1;
    seen.add(o);
    depth[o] = 1 + Math.max(0, ...deps[o].map((x) => (outputs.includes(x) ? d(x, seen) : 0)));
    return depth[o];
  };
  outputs.forEach((o) => d(o));
  const layers = {};
  [...inputs, ...outputs].forEach((n) => { (layers[depth[n]] = layers[depth[n]] || []).push(n); });
  const L = Object.keys(layers).map(Number).sort((a, b) => a - b);
  const colW = 170, rowH = 58, boxW = 132, boxH = 34;
  const maxRows = Math.max(...L.map((l) => layers[l].length));
  const W = vertical ? maxRows * colW + 40 : L.length * colW + 20;
  const H = vertical ? L.length * rowH + 40 : maxRows * rowH + 40;
  const pos = {};
  L.forEach((l, ci) => layers[l].forEach((n, ri) => {
    if (vertical) {
      const off = (maxRows - layers[l].length) * colW / 2;
      pos[n] = { x: 20 + off + ri * colW, y: 10 + ci * rowH };
    } else {
      const off = (maxRows - layers[l].length) * rowH / 2;
      pos[n] = { x: 10 + ci * colW, y: 20 + off + ri * rowH };
    }
  }));
  const params = {};
  s.edges.forEach(([a, b]) => { if (s.info.fit.includes(a) || s.info.fixed.includes(a)) (params[b] = params[b] || []).push((s.info.fit.includes(a) ? "$" : "*") + a); });
  let edges = "", nodes = "";
  s.edges.forEach(([a, b]) => {
    if (!pos[a] || !pos[b]) return;
    if (a === b) {
      const { x, y } = pos[a];
      edges += `<path d="M${x + boxW - 20},${y} c0,-16 28,-16 28,0 l0,8" fill="none" stroke="var(--ink-3)" stroke-width="1.5" marker-end="url(#${markerId})"/>`;
      return;
    }
    const A = pos[a], B = pos[b];
    if (vertical) {
      const back = !forward(a, b) || B.y <= A.y;
      edges += back
        ? `<path d="M${A.x + boxW},${A.y + boxH / 2} L${A.x + boxW + 22},${A.y + boxH / 2} L${A.x + boxW + 22},${B.y + boxH / 2} L${B.x + boxW},${B.y + boxH / 2}" fill="none" stroke="var(--ink-3)" stroke-width="1.2" stroke-dasharray="3 3" marker-end="url(#${markerId})"/>`
        : `<path d="M${A.x + boxW / 2},${A.y + boxH} C${A.x + boxW / 2},${A.y + boxH + 24} ${B.x + boxW / 2},${B.y - 24} ${B.x + boxW / 2},${B.y}" fill="none" stroke="var(--ink-3)" stroke-width="1.2" marker-end="url(#${markerId})"/>`;
    } else {
      const x1 = A.x + boxW, y1 = A.y + boxH / 2, x2 = B.x, y2 = B.y + boxH / 2;
      const back = !forward(a, b) || x2 <= x1;
      edges += back
        ? `<path d="M${A.x + boxW / 2},${A.y + boxH} C${A.x + boxW / 2},${H - 4} ${B.x + boxW / 2},${H - 4} ${B.x + boxW / 2},${B.y + boxH}" fill="none" stroke="var(--ink-3)" stroke-width="1.2" stroke-dasharray="3 3" marker-end="url(#${markerId})"/>`
        : `<path d="M${x1},${y1} C${x1 + 30},${y1} ${x2 - 30},${y2} ${x2 - 2},${y2}" fill="none" stroke="var(--ink-3)" stroke-width="1.2" marker-end="url(#${markerId})"/>`;
    }
  });
  const esc = (t) => t.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
  [...inputs, ...outputs].forEach((n) => {
    const { x, y } = pos[n];
    const isIn = inputs.includes(n), isTarget = n === s.target, isState = s.info.states.includes(n);
    const stroke = isIn ? "var(--measured)" : isTarget ? "var(--model)" : "var(--ink-2)";
    nodes += `<rect x="${x}" y="${y}" width="${boxW}" height="${boxH}" rx="${isIn ? 17 : 4}" fill="var(--sheet)" stroke="${stroke}" stroke-width="${isTarget ? 2.5 : 1.5}"/>`;
    nodes += `<text x="${x + boxW / 2}" y="${y + boxH / 2 + 4}" text-anchor="middle" font-weight="${isTarget || isState ? 700 : 400}">${esc(n)}</text>`;
    if (params[n]) nodes += `<text x="${x + boxW / 2}" y="${y + boxH + 13}" text-anchor="middle" style="fill:var(--model);font-size:11px">${esc(params[n].join(" "))}</text>`;
  });
  const nestedAttrs = opts.nested
    ? ` x="${opts.x ?? 0}" y="${opts.y ?? 0}" width="${opts.width ?? W}" height="${opts.height ?? H}" style="width:${opts.width ?? W}px;height:${opts.height ?? H}px"`
    : ` style="max-height:${H}px"`;
  const svg = `<svg${nestedAttrs} viewBox="0 0 ${W} ${H}" role="img" aria-label="Model dependency diagram">
    <defs><marker id="${markerId}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="var(--ink-3)"/></marker></defs>
    ${edges}${nodes}</svg>`;
  return { svg, width: W, height: H };
}

function modelDiagram(s, opts = {}) {
  const { svg } = modelDiagramSvg(s, opts);
  return h("div", {}, h("div", { html: svg }), h("p", { class: "legend-inline" },
    h("span", {}, h("i", { class: "swatch", style: { background: "var(--measured)", height: ".55rem", borderRadius: "99px" } }), "data column"),
    h("span", {}, h("i", { class: "swatch", style: { background: "var(--ink-2)", height: ".55rem" } }), "equation"),
    h("span", {}, h("i", { class: "swatch", style: { background: "var(--model)", height: ".55rem" } }), "compared with measurements"),
    h("span", {}, "↻ uses its previous value (state)")));
}

// ------------------------------------------------------------------ shared: simulation chart
function drawSim(el, r, opts = {}) {
  const c = r.chart, tgt = r.target, split = r.split_time, caseView = !!r.case;
  const traces = [
    { x: c.x, y: c.series.__measured, name: `measured ${tgt}`, type: "scattergl", mode: "markers", marker: { size: 3.5, color: css("--measured") }, yaxis: "y" },
    { x: c.x, y: c.series[tgt], name: `model ${tgt}`, type: "scattergl", mode: caseView ? "markers" : "lines",
      line: { width: 2.2, color: css("--model") }, ...(caseView ? { marker: { size: 3, color: css("--model") } } : {}), connectgaps: false, yaxis: "y" },
    { x: c.x, y: c.series.__residual, name: "measured − model", type: "scattergl", mode: caseView ? "markers" : "lines",
      line: { width: 1, color: css("--ink-2") }, ...(caseView ? { marker: { size: 2, color: css("--ink-2") } } : {}), connectgaps: false, yaxis: "y2" },
  ];
  if (opts.compare) traces.splice(1, 0, { x: opts.compare.chart.x, y: opts.compare.chart.series[tgt], name: "before fit",
    type: "scattergl", mode: "lines", line: { width: 1.4, color: css("--ink-3"), dash: "dot" }, yaxis: "y" });
  const shapes = [];
  if (split && (opts.showSplit ?? true)) {
    shapes.push({ type: "rect", xref: "x", yref: "paper", x0: split, x1: c.x[c.x.length - 1], y0: 0, y1: 1, fillcolor: css("--measured"), opacity: 0.06, line: { width: 0 } });
    shapes.push({ type: "line", xref: "x", yref: "paper", x0: split, x1: split, y0: 0, y1: 1, line: { color: css("--ink-3"), width: 1, dash: "dot" } });
  }
  const grid = css("--rule-2");
  draw(el, traces, {
    height: 480, shapes,
    annotations: split && (opts.showSplit ?? true) ? [{ x: split, y: 1, xref: "x", yref: "paper", text: "  test period →", showarrow: false, xanchor: "left", yanchor: "top", font: { color: css("--ink-2"), size: 12 } }] : [],
    yaxis: { domain: [0.32, 1], gridcolor: grid, zeroline: false, title: { text: tgt } },
    yaxis2: { domain: [0, 0.24], gridcolor: grid, zeroline: true, zerolinecolor: css("--rule"), title: { text: "error" } },
    xaxis: { gridcolor: grid, anchor: "y2" },
  });
}

function drawMultiSim(el, r) {
  const c = r.chart, target = r.target;
  const traces = [
    { x: c.x, y: c.series.__measured, name: `measured ${target}`, type: "scattergl", mode: "markers",
      marker: { size: 3, color: css("--measured") } },
    { x: c.x, y: c.series[target], name: "combined model", type: "scattergl", mode: "lines",
      line: { width: 2.6, color: css("--ink") }, connectgaps: false },
  ];
  (r.simulations || []).forEach((sim, i) => {
    const mask = sim.case_mask || sim.chart.x.map(() => true);
    const x = sim.chart.x.filter((_, j) => mask[j]);
    const value = (name) => (sim.chart.series[name] || []).filter((_, j) => mask[j]);
    traces.push({ x, y: value(target), name: `C${sim.number} · ${sim.name} · model part`,
      type: "scattergl", mode: "markers", marker: { size: 3.5, color: color(i) }, connectgaps: false });
    (sim.outputs || []).filter((name) => name !== target && !name.startsWith("__")).forEach((name, j) => {
      traces.push({ x, y: value(name), name: `C${sim.number} · ${name}`, type: "scattergl",
        mode: "markers", marker: { size: 2.5, color: color(i + j + 1) }, visible: "legendonly",
        connectgaps: false });
    });
  });
  draw(el, traces, { height: 560, hovermode: "x unified",
    yaxis: { title: { text: target }, gridcolor: css("--rule-2") },
    xaxis: { gridcolor: css("--rule-2") } });
}

function metricCards(m, label = "") {
  const card = (val, name, cls = "") => h("div", { class: "metric " + cls }, h("b", {}, val), h("span", {}, name));
  return h("div", { class: "metrics" },
    card(fmt(m.rmse, 3), `${label}RMSE (typical error)`, "model"),
    card(fmt(m.mae, 3), `${label}mean absolute error`),
    card(fmt(m.bias, 3), `${label}bias (model − measured)`),
    card(m.r2 == null ? "–" : fmt(m.r2, 3), `${label}R² (1 = perfect)`),
    card(fmt(m.max_abs, 3), `${label}largest error`));
}

// ------------------------------------------------------------------ step 3: test
function testInterface(main, case_ = null, opts = {}) {
  const p = S.project;
  const model = case_ ? case_.model : p.model;
  const linked = caseLinkedParams(case_);
  if (!p.merged) { main.append(stepHead("Test", "Merge your data first."), nextBar("", "Back to Data", "data")); return; }
  const chart = h("div", { class: "plot tall" }, h("div", { class: "loading" }, "Running the model…"));
  const metricsBox = h("div", {}), checks = h("div", {});
  const extraBox = h("div", { class: "plot short" });
  const extraSel = h("select", { "aria-label": "Show an intermediate result" });
  const splitIn = h("input", { type: "range", min: 30, max: 95, step: 1, value: Math.round((p.split || 0.7) * 100), "aria-label": "Share of data used for fitting" });
  const splitLbl = h("b", {});
  let last = null;

  const run = debounce(async (params) => {
    try {
      const body = { mode: case_ ? "ahead" : "free", horizon: case_ ? 1 : 12, part: "all", params };
      if (case_) body.case = case_.id;
      const r = await api("POST", `/api/projects/${p.id}/simulate`, body);
      last = r;
      drawSim(chart, r);
      metricsBox.replaceChildren(metricCards(r.metrics_train, "fit period: "));
      checks.replaceChildren(...testChecks(r));
      if (!extraSel.options.length) {
        r.outputs.filter((o) => o !== r.target).forEach((o) => extraSel.append(h("option", { value: o }, o)));
        extraSel.hidden = !extraSel.options.length;
      }
      drawExtra();
      if (!case_ && !p.model.tested) { p.model.tested = true; api("PATCH", `/api/projects/${p.id}`, { model: { tested: true } }).then((q) => { S.project = q; updateRail(); }); }
    } catch (e) {
      chart.replaceChildren(h("div", { class: "note bad" }, e.message, " ", h("a", { href: `#/p/${p.id}/model` }, "Go to Model")));
    }
  }, 180);
  const drawExtra = () => {
    if (!last || !extraSel.value) { extraBox.hidden = true; return; }
    extraBox.hidden = false;
    draw(extraBox, [{ x: last.chart.x, y: last.chart.series[extraSel.value], type: "scattergl", mode: "lines", line: { color: css("--ink-2"), width: 1.4 }, name: extraSel.value }],
      { height: 220, showlegend: false, yaxis: { title: { text: extraSel.value }, gridcolor: css("--rule-2") } });
  };
  extraSel.addEventListener("change", drawExtra);
  const updSplit = () => { splitLbl.textContent = `${splitIn.value}% fit · ${100 - splitIn.value}% test`; };
  splitIn.addEventListener("input", updSplit);
  splitIn.addEventListener("change", async () => {
    S.project = await api("PATCH", `/api/projects/${p.id}`, { split: +splitIn.value / 100 }); run();
  });
  updSplit();

  // manual tuning sliders: the fastest way to build intuition for what each parameter does
  const params = model.params || {};
  const current = {};
  const sliders = Object.entries(params).map(([k, v]) => {
    current[k] = v.value;
    const lo = v.lo ?? v.value * 0.1, hi = v.hi ?? v.value * 10;
    const logScale = lo > 0 && hi / lo >= 50;
    const toPos = (x) => logScale ? (Math.log(x / lo) / Math.log(hi / lo)) * 1000 : ((x - lo) / (hi - lo)) * 1000;
    const fromPos = (t) => logScale ? lo * Math.pow(hi / lo, t / 1000) : lo + (hi - lo) * t / 1000;
    const box = h("input", { type: "number", step: "any", value: v.value });
    const range = h("input", { type: "range", min: 0, max: 1000, value: toPos(v.value), "aria-label": `${k} value` });
    range.addEventListener("input", () => { const x = +fromPos(+range.value).toPrecision(4); box.value = x; current[k] = x; run({ ...current }); });
    box.addEventListener("change", () => { current[k] = +box.value; range.value = toPos(+box.value); run({ ...current }); });
    return h("div", { class: "slider" + (linked.has(k) ? " linked" : "") },
      h("b", {}, "$" + k, linked.has(k) ? h("span", { class: "tag linked" }, "linked") : null), range, box);
  });
  const keep = h("button", { class: "ghost", onclick: async () => {
    for (const [k, v] of Object.entries(current)) model.params[k].value = v;
    if (case_) {
      await api("PATCH", `/api/projects/${p.id}/cases/${case_.id}`, { model: { params: model.params } });
      S.project = await api("GET", `/api/projects/${p.id}`);
    } else {
      S.project = await api("PATCH", `/api/projects/${p.id}`, { model: { params: model.params } });
    }
    toast("Saved as starting guesses");
  } }, "Use these as starting guesses");

  main.append(
    opts.embedded ? h("h2", {}, `Test · ${case_.name}`) : stepHead("Test", "The model runs over your data with the starting guesses. It does not need to fit yet; check that it runs, reacts sensibly and stays in a believable range."),
    h("section", { class: "panel" },
      h("div", { class: "split-range" }, h("label", { class: "field" }, h("span", {}, "Data used for fitting (the rest is kept aside to test the result)"), splitIn), splitLbl),
      metricsBox, chart,
      h("div", { class: "row center", style: { marginTop: ".5rem" } }, h("span", { class: "muted" }, "Show an intermediate result:"), extraSel), extraBox),
    h("div", { class: "grid2" },
      h("section", { class: "panel" }, h("h2", {}, "Checks"), checks),
      h("section", { class: "panel" }, h("h2", {}, "Try values by hand"),
        sliders.length ? [h("p", { class: "muted" }, "Drag to see what each parameter does. The chart updates as you go."), h("div", { class: "sliders" }, sliders),
          h("div", { class: "row", style: { marginTop: "1rem" } }, keep)] : h("p", { class: "muted" }, "No parameters to tune."))),
    opts.embedded ? null : nextBar("Close enough is fine: the fit does the rest.", "Continue to Fit", "fit"),
  );
  run();
}

async function renderTest(main) {
  const p = S.project;
  if (!p.merged) { main.append(stepHead("Test", "Merge your data first."), nextBar("", "Back to Data", "data")); return; }
  const cases = p.cases || [];
  if (!cases.length) { testInterface(main); return; }
  try { S.caseChain = await api("GET", `/api/projects/${p.id}/cases/chain`); }
  catch (e) { toast(e.message, true); }
  main.append(stepHead("Test", "Each case gets its own starting guesses, graph, checks, and results. Data flows from raw outliers → project filters → case filters. Filtered cases use one-step-ahead checks; linked parameters are highlighted."));
  for (const c of cases) {
    const box = h("section", { class: "panel case-test" });
    main.append(box);
    testInterface(box, c, { embedded: true });
  }
  main.append(nextBar("Close enough is fine: the fit does the rest.", "Continue to Fit", "fit"));
}

function testChecks(r) {
  const out = [];
  const meas = r.chart.series.__measured.filter((v) => v != null), mod = r.chart.series[r.target].filter((v) => v != null);
  const range = (a) => (a.length ? Math.max(...a) - Math.min(...a) : 0);
  if (!r.ok) out.push(h("div", { class: "note bad" }, h("p", {}, "The model stopped with a numeric error (division by zero or a value that grew too large). Check for parameters that can be 0 in a division, or lower the starting guesses.")));
  else out.push(h("div", { class: "note good" }, h("p", {}, "The model runs over the whole period without numeric errors.")));
  if (mod.length < meas.length * 0.9) out.push(h("div", { class: "note warn" }, h("p", {}, "The model has missing values. A data input might be empty for part of the period.")));
  if (range(mod) > 10 * Math.max(range(meas), 1e-9)) out.push(h("div", { class: "note warn" }, h("p", {}, "The model swings far more than the measurements. A heat capacity or time constant that is too small often causes this; raise its starting guess.")));
  else if (range(mod) < 0.02 * range(meas)) out.push(h("div", { class: "note warn" }, h("p", {}, "The model barely moves. It may not be connected to the inputs that drive the measurement, or a capacity is far too large.")));
  if (r.metrics_train && r.metrics_train.r2 != null && r.metrics_train.r2 > 0.8) out.push(h("div", { class: "note good" }, h("p", {}, "Already a close match. Fitting will fine-tune it.")));
  else if (r.ok) out.push(h("div", { class: "note" }, h("p", {}, "Not matching yet is normal. The fit will search between the lowest and highest values you set.")));
  return out;
}

// ------------------------------------------------------------------ step 4: fit
const METHOD_NAMES = { differential_evolution: "Global search", least_squares: "Least squares", "Nelder-Mead": "Nelder–Mead",
  Powell: "Powell", "L-BFGS-B": "L-BFGS-B", evolver: "mufit Evolver", grid: "Grid search" };

function fitInterface(main, case_ = null, opts = {}) {
  const p = S.project;
  const model = case_ ? case_.model : p.model;
  const scope = case_ ? case_.id : "project";
  const linked = caseLinkedParams(case_);
  let before = null, pollTimer = null;
  if (!p.merged) { main.append(stepHead("Fit", "Merge your data first."), nextBar("", "Back to Data", "data")); return; }
  const methods = (S.info && S.info.methods) || { differential_evolution: "" };
  const order = ["differential_evolution", "least_squares", "Nelder-Mead", "Powell", "L-BFGS-B", "evolver", "grid"].filter((m) => methods[m]);
  const chosen = localStorage.getItem("fimufit.method") || "differential_evolution";
  const methodBox = h("div", { class: "methods", role: "radiogroup", "aria-label": "Fitting method" }, order.map((m) => h("label", { class: "method" },
    h("input", { type: "radio", name: `${scope}:method`, value: m, checked: m === chosen }),
    h("strong", {}, METHOD_NAMES[m] || m, m === "differential_evolution" ? h("span", { class: "tag ok", style: { marginLeft: ".4rem" } }, "start here") : null),
    h("small", {}, methods[m]))));
  const seg = (name, opts, val) => h("div", { class: "segmented", role: "radiogroup" }, opts.map(([v, l]) => h("label", {},
    h("input", { type: "radio", name, value: v, checked: String(val) === String(v) }), l)));
  const effort = seg(`${scope}:effort`, [["30", "Quick"], ["100", "Normal"], ["300", "Thorough"]], localStorage.getItem("fimufit.effort") || "100");
  const metric = h("select", {}, [["rmse", "RMSE: punishes big misses"], ["mae", "Mean absolute error: robust to outliers"],
    ["sae", "Sum of absolute errors (original mufit)"], ["sse", "Sum of squared errors"]].map(([v, l]) => h("option", { value: v }, l)));
  const defaultFitMode = case_ ? "ahead" : "free";
  const mode = seg(`${scope}:fitmode`, [["free", "Free simulation"], ["ahead", "Short-term prediction"]], defaultFitMode);
  const horizon = h("input", { type: "number", min: 1, value: case_ ? 1 : 12, style: { width: "5rem" } });
  const horizonRow = h("label", { class: "field", hidden: defaultFitMode !== "ahead" }, h("span", {}, `Steps ahead (1 step = ${fmtDuration(p.merged.interval)})`), horizon);
  mode.addEventListener("change", () => { horizonRow.hidden = $(`input[name="${scope}:fitmode"]:checked`, mode).value !== "ahead"; });

  const params = model.params || {};
  const boundsTable = h("table", { class: "data" },
    h("thead", {}, h("tr", {}, ["Fit", "Parameter", "Lowest", "Starting value", "Highest"].map((x) => h("th", {}, x)))),
    h("tbody", {}, Object.entries(params).map(([k, v]) => h("tr", { class: linked.has(k) ? "linked" : "" },
      h("td", {}, h("input", { type: "checkbox", checked: v.fit !== false, "aria-label": `Fit ${k}`, onchange: (e) => { v.fit = e.target.checked; } })),
      h("td", {}, h("code", {}, "$" + k), linked.has(k) ? h("span", { class: "tag linked" }, "linked") : null),
      h("td", {}, h("input", { type: "number", step: "any", value: v.lo ?? "", onchange: (e) => { v.lo = e.target.value === "" ? null : +e.target.value; } })),
      h("td", {}, h("input", { type: "number", step: "any", value: v.value ?? "", onchange: (e) => { v.value = +e.target.value; } })),
      h("td", {}, h("input", { type: "number", step: "any", value: v.hi ?? "", onchange: (e) => { v.hi = e.target.value === "" ? null : +e.target.value; } }))))));

  const runBox = h("section", { class: "panel", hidden: true });
  const resultBox = h("div", {});
  const startBtn = h("button", { onclick: start }, "Start fitting");

  main.append(
    opts.embedded ? h("h2", {}, `Fit · ${case_.name}`) : stepHead("Fit", "fimufit tries many parameter values and keeps the set where the model follows the measurements best. Only the fit period is used; the test period stays unseen."),
    h("section", { class: "panel" }, h("h2", {}, "Method"), methodBox,
      h("div", { class: "row", style: { marginTop: "1rem" } },
        h("label", { class: "field" }, h("span", {}, "Effort"), effort),
        h("label", { class: "field" }, h("span", {}, "What counts as a good fit"), metric),
        h("label", { class: "field" }, h("span", {}, "Fit for"), mode), horizonRow)),
    helpDetails("Free simulation vs short-term prediction?",
      h("p", { class: "muted" }, "Free simulation uses the full time grid and preserves state continuity; case filters mask the score. Short-term prediction resets to measured states at each horizon and is useful for one-step forecasts.")),
    h("section", { class: "panel" }, h("h2", {}, "Search range"), h("div", { class: "table-scroll" }, boundsTable),
      h("div", { class: "row", style: { marginTop: "1rem" } }, startBtn)),
    runBox, resultBox);

  const existingFit = case_ ? case_.fit : p.fit;
  if (existingFit) showResult(existingFit);

  async function start() {
    const method = $(`input[name="${scope}:method"]:checked`, methodBox).value;
    const eff = $(`input[name="${scope}:effort"]:checked`, effort).value;
    localStorage.setItem("fimufit.method", method); localStorage.setItem("fimufit.effort", eff);
    try {
      if (case_) await api("PATCH", `/api/projects/${p.id}/cases/${case_.id}`, { model: { params } });
      else S.project = await api("PATCH", `/api/projects/${p.id}`, { model: { params } });
      const fitMode = $(`input[name="${scope}:fitmode"]:checked`, mode).value;
      const fitHorizon = +horizon.value;
      const simBody = { mode: fitMode, horizon: fitHorizon, part: "all" };
      if (case_) simBody.case = case_.id;
      before = await api("POST", `/api/projects/${p.id}/simulate`, simBody);
      const job = await api("POST", case_ ? `/api/projects/${p.id}/cases/${case_.id}/fit` : `/api/projects/${p.id}/fit`,
        { method, metric: metric.value, maxiter: +eff, mode: fitMode, horizon: fitHorizon });
      watch(job.id);
    } catch (e) { toast(e.message, true); }
  }

  function watch(jid) {
    startBtn.disabled = true;
    resultBox.replaceChildren();
    runBox.hidden = false;
    const bar = h("div", { class: "progress indeterminate" }, h("i"));
    const line = h("div", { class: "status-line" });
    const conv = h("div", { class: "plot short" });
    const ptab = h("div", { class: "table-scroll" });
    const cancel = h("button", { class: "ghost", onclick: () => api("POST", `/api/jobs/${jid}/cancel`) }, "Stop and keep best so far");
    runBox.replaceChildren(h("div", { class: "row center" }, h("h2", { style: { margin: 0 } }, "Fitting…"), h("span", { class: "spacer" }), cancel), bar, line, conv, ptab);
    const tick = async () => {
      let j;
      try { j = await api("GET", `/api/jobs/${jid}`); } catch (e) { clearInterval(pollTimer); toast(e.message, true); return; }
      line.replaceChildren(
        h("span", {}, "Tries ", h("b", {}, j.evals.toLocaleString())),
        h("span", {}, "Best error ", h("b", {}, fmt(j.best, 4))),
        h("span", {}, "Time ", h("b", {}, `${j.elapsed.toFixed(0)} s`)));
      if (j.history.length > 1) draw(conv, [{ x: j.history.map((r) => r[0]), y: j.history.map((r) => r[1]), mode: "lines", line: { color: css("--model"), width: 2, shape: "hv" } }],
        { height: 220, showlegend: false, hovermode: "closest", xaxis: { title: { text: "tries" }, gridcolor: css("--rule-2") }, yaxis: { type: "log", title: { text: "best error" }, gridcolor: css("--rule-2") } });
      ptab.replaceChildren(h("table", { class: "data" }, h("tbody", {}, Object.entries(j.params || {}).map(([k, v]) =>
        h("tr", {}, h("td", {}, h("code", {}, "$" + k)), h("td", { class: "num" }, fmt(v, 5)))))));
      if (j.status !== "running") {
        clearInterval(pollTimer);
        startBtn.disabled = false;
        bar.classList.remove("indeterminate"); bar.firstChild.style.width = "100%";
        runBox.querySelector("h2").textContent = j.status === "error" ? "Fit failed" : j.status === "cancelled" ? "Stopped" : "Done";
        cancel.remove();
        if (j.status === "error") { runBox.append(h("div", { class: "note bad" }, j.error)); return; }
        S.project = await api("GET", `/api/projects/${p.id}`);
        updateRail();
        showResult(j.result, true);
      }
    };
    clearInterval(pollTimer);
    pollTimer = setInterval(tick, 700);
    (S.pollTimers = S.pollTimers || new Set()).add(pollTimer);
    tick();
  }

  async function showResult(res, fresh) {
    const pr = model.params;
    const atBound = new Set(res.at_bound || []);
    const chart = h("div", { class: "plot tall" }, h("div", { class: "loading" }, "Running the fitted model…"));
    const metricsBox = h("div", {});
    const sweepBox = h("div", { class: "grid2" }, h("div", { class: "loading" }, "Checking how sharply each parameter is determined…"));
    resultBox.replaceChildren(
      h("section", { class: "panel" },
        h("h2", {}, fresh ? "Result" : "Last fit"),
        h("p", { class: "muted" }, `${METHOD_NAMES[res.method] || res.method}: ${res.evals.toLocaleString()} tries in ${res.seconds.toFixed(1)} s${res.cancelled ? " (stopped early)" : ""}.`),
        atBound.size ? h("div", { class: "note warn" }, h("p", {}, `${[...atBound].map((k) => "$" + k).join(", ")} ended at the edge of the search range. The best value may lie outside it: widen that range and fit again.`)) : null,
        h("div", { class: "table-scroll" }, h("table", { class: "data" },
          h("thead", {}, h("tr", {}, h("th", {}, "Parameter"), h("th", { class: "num" }, "Fitted value"),
            h("th", { class: "num" }, "Standard error"), h("th", { class: "num" }, "95% interval"), h("th", { class: "num" }, "Search range"))),
          h("tbody", {}, Object.entries(res.params).map(([k, v]) => {
            const u = res.uncertainty, se = u && u.se[k], ci = u && u.ci95[k];
            return h("tr", {},
              h("td", {}, h("code", {}, "$" + k)), h("td", { class: "num" + (atBound.has(k) ? " at-bound" : "") }, fmt(v, 5)),
              h("td", { class: "num" }, se == null ? "–" : `${fmt(se, 3)} (${fmt(Math.abs(100 * se / v), 2)}%)`),
              h("td", { class: "num" }, ci ? `${fmt(ci[0], 4)} … ${fmt(ci[1], 4)}` : "–"),
              h("td", { class: "num muted" }, pr[k] ? `${fmt(pr[k].lo)} … ${fmt(pr[k].hi)}` : ""));
          })))),
        res.uncertainty ? uncertaintyBlock(res.uncertainty) : null,
        h("div", { style: { height: "1rem" } }), metricsBox, chart),
      h("section", { class: "panel" }, h("h2", {}, "How well is each parameter pinned down?"),
        h("p", { class: "muted" }, "Error when one parameter is changed and the others are kept at their fitted value. A sharp valley means the data clearly determines it; a flat line means it barely matters, or another parameter can make up for it."),
        sweepBox),
      opts.embedded ? null : nextBar("", "Continue to Results", "results"));
    try {
      const body = { mode: res.mode || "free", horizon: res.horizon || 12, part: "all" };
      if (case_) body.case = case_.id;
      const r = await api("POST", `/api/projects/${p.id}/simulate`, body);
      drawSim(chart, r, { compare: fresh ? before : null });
      metricsBox.replaceChildren(
        h("h3", {}, "Fit period"), metricCards(r.metrics_train),
        h("h3", {}, "Test period (not used for fitting)"), metricCards(r.metrics_test),
        r.metrics_test.rmse > 2 * r.metrics_train.rmse ? h("div", { class: "note warn" }, h("p", {}, "The model does much worse on the test period. It may be fitting noise (too many parameters) or the test period behaves differently.")) : null);
    } catch (e) { chart.replaceChildren(h("div", { class: "note bad" }, e.message)); }
    try {
      const sw = await api("POST", case_ ? `/api/projects/${p.id}/cases/${case_.id}/sweep` : `/api/projects/${p.id}/sweep`, {});
      sweepBox.replaceChildren(...Object.entries(sw).map(([k, s]) => {
        const el = h("div", { class: "plot short" });
        setTimeout(() => draw(el, [{ x: s.x, y: s.y, mode: "lines", line: { color: css("--model"), width: 2 } }], {
          height: 220, showlegend: false, hovermode: "closest",
          shapes: [{ type: "line", x0: s.value, x1: s.value, yref: "paper", y0: 0, y1: 1, line: { color: css("--ink-3"), dash: "dot" } }],
          xaxis: { title: { text: "$" + k }, gridcolor: css("--rule-2") }, yaxis: { title: { text: "RMSE" }, gridcolor: css("--rule-2") } }));
        return el;
      }));
    } catch (e) { sweepBox.replaceChildren(h("div", { class: "note bad" }, e.message)); }
  }
}

function batchFitPanel(chain) {
  const mode = h("select", { "aria-label": "Batch fit mode" },
    h("option", { value: "chronological" }, "Chronological · one at a time"),
    h("option", { value: "parallel" }, "Parallel · dependency-aware"));
  const methods = Object.keys(METHOD_NAMES).filter((m) => !S.info || S.info.methods[m]);
  const method = h("select", { "aria-label": "Batch fitting method" },
    methods.map((m) => h("option", { value: m }, METHOD_NAMES[m] || m)));
  method.value = localStorage.getItem("fimufit.method") || "least_squares";
  if (!methods.includes(method.value)) method.value = methods[0];
  const fitType = h("select", { "aria-label": "Batch fit type" },
    h("option", { value: "ahead" }, "One-step ahead · forecast-style"),
    h("option", { value: "free" }, "Free simulation · full time grid"));
  const status = h("div", { class: "batch-status" });
  const run = h("button", { onclick: () => runBatchFit(chain, mode.value, method.value, status, run, fitType.value) }, "Run all cases");
  return h("section", { class: "panel batch-fit" },
    h("h2", {}, "Batch fitting"),
    h("p", { class: "muted" }, "Chronological runs one case at a time in dependency order. Parallel starts independent cases together and queues each dependent when its dependencies finish. Free simulation preserves the full grid; one-step ahead is available for forecast-style fitting."),
    h("div", { class: "row" },
      h("label", { class: "field" }, h("span", {}, "Mode"), mode),
      h("label", { class: "field" }, h("span", {}, "Method"), method),
      h("label", { class: "field" }, h("span", {}, "Fit for"), fitType), run),
    status);
}

async function runBatchFit(chain, mode, method, statusBox, runButton, fitType = "ahead") {
  const p = S.project;
  if (!chain?.order?.length) return toast("No cases to fit", true);
  if (chain.cycle) {
    statusBox.replaceChildren(h("div", { class: "note bad" },
      "A dependency cycle prevents batch fitting. Remove the circular case reference first."));
    return;
  }
  const pending = new Set(chain.order), completed = new Set(), running = new Map();
  const rows = {};
  let failed = false, finished = false;
  statusBox.replaceChildren(...chain.order.map((cid) => {
    const c = p.cases.find((x) => x.id === cid);
    const row = h("div", { class: "row center batch-case" },
      h("span", {}, `C${c ? p.cases.indexOf(c) + 1 : "?"} · ${c?.name || cid}`),
      h("span", { class: "spacer" }), h("span", { class: "tag" }, "waiting"));
    rows[cid] = row;
    return row;
  }));
  runButton.disabled = true;
  const setStatus = (cid, text, kind = "") => {
    const tag = rows[cid].querySelector(".tag");
    tag.textContent = text;
    tag.className = `tag ${kind}`;
  };
  const dependencies = (cid) => new Set(chain.edges.filter((e) => e.to === cid).map((e) => e.from));
  const finish = async () => {
    if (finished) return;
    finished = true;
    runButton.disabled = false;
    try { S.project = await api("GET", `/api/projects/${p.id}`); }
    catch (e) { toast(e.message, true); }
    toast(failed ? "Batch finished with errors" : "Batch fitting complete", failed);
    updateRail();
  };
  const pump = () => {
    if (finished) return;
    if (failed) {
      // Let already-running independent jobs finish, but never start dependents.
      if (!running.size) finish();
      return;
    }
    if (mode === "chronological" && running.size) return;
    const ready = chain.order.filter((cid) => pending.has(cid) && !running.has(cid) &&
      [...dependencies(cid)].every((dep) => completed.has(dep)));
    // Chronological means exactly one active case, including independent roots.
    const toStart = mode === "chronological" ? ready.slice(0, 1) : ready;
    for (const cid of toStart) {
      pending.delete(cid);
      running.set(cid, "starting");
      setStatus(cid, "starting");
      void startCase(cid);
    }
    if (!running.size) {
      if (!pending.size) finish();
      else {
        // A malformed or externally changed graph must not leave a spinner forever.
        failed = true;
        statusBox.append(h("div", { class: "note bad" },
          "The batch cannot continue because a dependency is missing or still unresolved."));
        finish();
      }
    }
  };
  const startCase = async (cid) => {
    try {
      const job = await api("POST", `/api/projects/${p.id}/cases/${cid}/fit`,
        { method, maxiter: 20, mode: fitType, horizon: fitType === "ahead" ? 1 : 12 });
      if (finished) return;
      running.set(cid, job.id);
      setStatus(cid, "running");
      void poll(cid, job.id);
    } catch (e) {
      if (finished) return;
      failed = true;
      running.delete(cid);
      setStatus(cid, "error", "bad");
      rows[cid].title = e.message;
      pump();
    }
  };
  const poll = async (cid, jid) => {
    try {
      const j = await api("GET", `/api/jobs/${jid}`);
      if (finished) return;
      if (j.status === "running") {
        setStatus(cid, `running · ${j.evals}`);
        setTimeout(() => void poll(cid, jid), 400);
        return;
      }
      running.delete(cid);
      if (j.status === "done") {
        completed.add(cid);
        setStatus(cid, "done", "ok");
      } else {
        failed = true;
        setStatus(cid, j.status, "bad");
        rows[cid].title = j.error || `Fit ${j.status}`;
      }
      pump();
    } catch (e) {
      if (finished) return;
      failed = true;
      running.delete(cid);
      setStatus(cid, "error", "bad");
      rows[cid].title = e.message;
      pump();
    }
  };
  pump();
}

async function renderFit(main) {
  const p = S.project;
  if (!p.merged) { main.append(stepHead("Fit", "Merge your data first."), nextBar("", "Back to Data", "data")); return; }
  const cases = p.cases || [];
  if (!cases.length) { fitInterface(main); return; }
  try { S.caseChain = await api("GET", `/api/projects/${p.id}/cases/chain`); }
  catch (e) { toast(e.message, true); }
  main.append(stepHead("Fit", "One fit interface per case, in a vertical scroll. Data flows from raw outliers → project filters → case filters. Interrelated parameters are highlighted; run each case when you are ready."),
    S.caseChain ? batchFitPanel(S.caseChain) : null);
  for (const c of cases) {
    const box = h("section", { class: "panel case-fit" });
    main.append(box);
    fitInterface(box, c, { embedded: true });
  }
  main.append(nextBar("", "Continue to Results", "results"));
}

async function renderResults(main) {
  const p = S.project;
  if (!p.merged) { main.append(stepHead("Results", "Merge your data first."), nextBar("", "Back to Data", "data")); return; }
  const cases = p.cases || [];
  const targets = cases.length
    ? cases.map((c, i) => ({ id: c.id, name: c.name, number: i + 1 }))
    : [{ id: null, name: "Project model", number: null }];
  const chart = h("div", { class: "plot tall" }, h("div", { class: "loading" }, "Running all models…"));
  const paramsBox = h("div", { class: "table-scroll" });
  const inputNote = h("p", { class: "muted" }, "Click legend entries to toggle input data, measured traces, and intermediate model outputs. Case traces are points, so filtered gaps are not interpolated.");
  main.append(
    stepHead("Results", "All cases, parameters, and simulations in one interactive chart."),
    h("section", { class: "panel" }, h("h2", {}, "Combined chart"), inputNote, chart),
    h("section", { class: "panel" }, h("h2", {}, "Parameters by case"), paramsBox));
  try {
    const merged = await api("GET", `/api/projects/${p.id}/merged`);
    const simulations = await Promise.all(targets.map(async (target) => {
      const body = { mode: "free", part: "all" };
      if (target.id) body.case = target.id;
      const r = await api("POST", `/api/projects/${p.id}/simulate`, body);
      return { ...target, r };
    }));
    const traces = [];
    Object.entries(merged.chart.series).forEach(([name, values], i) => {
      traces.push({ x: merged.chart.x, y: values, name: `input · ${name}`, type: "scattergl", mode: "lines",
        line: { width: 1, color: color(i) }, visible: "legendonly" });
    });
    const rows = [];
    simulations.forEach((sim, i) => {
      const label = sim.id ? `C${sim.number} · ${sim.name}` : sim.name;
      const c = sim.r.chart, target = sim.r.target;
      traces.push({ x: c.x, y: c.series[target], name: `${label} · model ${target}`, type: "scattergl",
        mode: sim.id ? "markers" : "lines", line: { width: 2.2, color: color(i) },
        ...(sim.id ? { marker: { size: 3, color: color(i) } } : {}), connectgaps: false });
      (sim.r.outputs || []).filter((output) => output !== target && c.series[output] !== undefined).forEach((output, j) => {
        traces.push({ x: c.x, y: c.series[output], name: `${label} · ${output}`, type: "scattergl",
          mode: sim.id ? "markers" : "lines", line: { width: 1.1, color: color(i + j + 1) },
          ...(sim.id ? { marker: { size: 2.5, color: color(i + j + 1) } } : {}), connectgaps: false });
      });
      traces.push({ x: c.x, y: c.series.__measured, name: `${label} · measured ${target}`, type: "scattergl", mode: "markers",
        marker: { size: 3, color: color(i) }, visible: i === 0 ? true : "legendonly" });
      Object.entries(sim.r.parameters || sim.r.params || {}).forEach(([k, v]) => {
        rows.push(h("tr", {}, h("td", {}, label), h("td", {}, h("code", {}, k)), h("td", { class: "num" }, fmt(v, 5))));
      });
    });
    draw(chart, traces, { height: 560, hovermode: "x unified" });
    paramsBox.replaceChildren(h("table", { class: "data" },
      h("thead", {}, h("tr", {}, h("th", {}, "Case"), h("th", {}, "Parameter"), h("th", { class: "num" }, "Value"))),
      h("tbody", {}, rows.length ? rows : [h("tr", {}, h("td", { colspan: 3, class: "muted" }, "No fitted parameters yet."))])));
  } catch (e) { chart.replaceChildren(h("div", { class: "note bad" }, e.message)); }
}

function uncertaintyBlock(u) {
  const strong = [];
  u.names.forEach((a, i) => u.names.forEach((b, j) => { if (j > i && Math.abs(u.corr[i][j]) > 0.9) strong.push(`$${a} and $${b}`); }));
  const cell = (v) => h("td", { class: "num", style: { background: `color-mix(in srgb, var(--model) ${Math.round(Math.abs(v) * 45)}%, transparent)` } }, v.toFixed(2));
  return h("div", { style: { marginTop: "1rem" } },
    h("p", { class: "muted", style: { fontSize: ".85rem" } }, `AIC ${fmt(u.aic, 6)} · BIC ${fmt(u.bic, 6)} (n = ${u.n.toLocaleString()}). Lower is better when comparing models fitted to the same data. The intervals assume independent errors; when the error curve below shows slow waves, the real uncertainty is larger.`),
    u.names.length > 1 ? [h("h3", {}, "Correlation between parameters"),
      h("div", { class: "table-scroll" }, h("table", { class: "data", style: { width: "auto" } },
        h("thead", {}, h("tr", {}, h("th", {}), u.names.map((n) => h("th", { class: "num" }, "$" + n)))),
        h("tbody", {}, u.names.map((n, i) => h("tr", {}, h("th", {}, "$" + n), u.corr[i].map(cell)))))),
      strong.length ? h("div", { class: "note warn" }, h("p", {}, `${strong.join(", ")} are strongly correlated (above 0.9): the data cannot tell them apart well. Fix one of them, or use data where they act differently.`)) : null] : null);
}

// ------------------------------------------------------------------ step 5: predict
async function renderPredict(main) {
  const p = S.project;
  if (!p.merged) { main.append(stepHead("Predict", "Merge your data first."), nextBar("", "Back to Data", "data")); return; }
  const cases = p.cases || [];
  const isMulti = cases.length > 1 && (S.predictCase === "all" || typeof S.predictCase === "undefined");
  const selectedId = isMulti ? null : (S.predictCase && cases.some((c) => c.id === S.predictCase)
    ? S.predictCase
    : (S.predictCase === null ? null : (cases.length ? cases[0].id : null)));
  const selectedCase = selectedId ? cases.find((c) => c.id === selectedId) : null;
  const model = isMulti ? null : (selectedCase ? selectedCase.model : p.model);
  const sourceKey = `${p.id}:${isMulti ? "multi" : selectedCase ? selectedCase.id : "project"}`;
  S.predictSources = S.predictSources || {};
  const sources = S.predictSources[sourceKey] = S.predictSources[sourceKey] || {};
  let inputs = [];
  if (isMulti) {
    try {
      const summaries = await Promise.all(cases.map(async (c) => ({
        case: c,
        summary: await api("POST", `/api/projects/${p.id}/cases/${c.id}/model/check`, { text: c.model.text, save: false }),
      })));
      inputs = [...new Set(summaries.flatMap(({ summary }) => summary.info.inputs))].filter((x) => x !== "dt");
    } catch (e) {
      main.append(stepHead("Predict", "A case model needs attention before it can run."), h("div", { class: "note bad" }, e.message));
      return;
    }
  } else {
    const checkUrl = selectedCase ? `/api/projects/${p.id}/cases/${selectedCase.id}/model/check` : `/api/projects/${p.id}/model/check`;
    try {
      const summary = await api("POST", checkUrl, { text: model.text, save: false });
      inputs = summary.info.inputs.filter((x) => x !== "dt");
    } catch (e) {
      main.append(stepHead("Predict", "The selected model needs attention before it can run."), h("div", { class: "note bad" }, e.message));
      return;
    }
  }
  const defaultScope = isMulti || selectedCase ? "case" : "project";
  const allowedScopes = isMulti || selectedCase ? ["case", "project", "original"] : ["project", "original"];
  let scope = allowedScopes.includes(S.predictScope) ? S.predictScope : defaultScope;
  const scopeDescriptions = {
    case: "Case-filtered scope: project filters plus each model's own case filters.",
    project: "Project-filtered scope: project filters only; case filters do not restrict this run.",
    original: "Original merged scope: every merged row, including rows removed by project and case filters.",
  };
  const iv = p.merged.interval;
  const modeSeg = h("div", { class: "segmented", role: "radiogroup", "aria-label": "Prediction type" },
    [["free", "Simulation"], ["ahead", "Forecast from measurements"]].map(([v, l], i) => h("label", {}, h("input", { type: "radio", name: "pmode", value: v, checked: i === 0 }), l)));
  const partSeg = h("div", { class: "segmented", role: "radiogroup", "aria-label": "Period" },
    [["train", "Trained period"], ["test", "Test period"], ["all", "Whole selected data"]]
      .map(([v, l], i) => h("label", {}, h("input", { type: "radio", name: "ppart", value: v, checked: v === "test" }), l)));
  const scopeLabels = { case: "Case-filtered data", project: "Project-filtered data", original: "Original merged data" };
  const scopeNote = h("p", { class: "muted" }, scopeDescriptions[scope]);
  const scopeSel = h("select", { "aria-label": "Data scope", onchange: (e) => {
    scope = e.target.value; S.predictScope = scope;
    scopeNote.textContent = scopeDescriptions[scope]; run();
  } }, allowedScopes.map((value) => h("option", { value, selected: value === scope }, scopeLabels[value])));
  const horizon = h("input", { type: "number", min: 1, value: Math.max(1, Math.round(3600 / iv)), style: { width: "6rem" } });
  const hLabel = h("small", {});
  const horizonField = h("label", { class: "field", hidden: true }, h("span", {}, "Look ahead (steps)"), horizon, hLabel);
  const explain = h("p", { class: "muted" });
  const sourceNote = h("p", { class: "muted" });
  const chart = h("div", { class: "plot tall" });
  const metricsBox = h("div", {});
  const caseMetricsBox = h("div", {});
  const dl = h("a", { class: "button ghost small" }, "Download merged-data results (CSV)");
  let predictionCsvUrl = null;
  const downloadCurrentPrediction = (r) => {
    const series = r.chart.series || {}, names = Object.keys(series);
    const cell = (value) => {
      const text = value == null ? "" : String(value);
      return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
    };
    const lines = [["time", ...names].map(cell).join(",")];
    r.chart.x.forEach((x, i) => lines.push([x, ...names.map((name) => series[name][i])].map(cell).join(",")));
    if (predictionCsvUrl) URL.revokeObjectURL(predictionCsvUrl);
    predictionCsvUrl = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8" }));
    const caseSuffix = isMulti ? "_multi" : selectedCase ? `_case_${cases.indexOf(selectedCase) + 1}` : "";
    dl.href = predictionCsvUrl;
    dl.setAttribute("download", `${p.name.replace(/[^A-Za-z0-9_-]+/g, "_")}${caseSuffix}_prediction.csv`);
    dl.textContent = isMulti ? "Download combined prediction (CSV)" : "Download current prediction (CSV)";
  };

  const caseSel = cases.length ? h("select", { "aria-label": "Model case", onchange: (e) => {
    S.predictCase = e.target.value || null; delete S.predictScope; route();
  } },
    cases.length > 1 ? h("option", { value: "all", selected: isMulti }, "All cases · combined") : null,
    h("option", { value: "", selected: !isMulti && !selectedCase }, "Project model"),
    cases.map((c, i) => h("option", { value: c.id, selected: c.id === selectedId }, `C${i + 1} · ${c.name}`))) : null;

  const inputRows = inputs.map((name) => {
    const current = sources[name] || { source: "dataset", part: "all" };
    const value = current.source === "generate" ? "generate" : `dataset-${current.part || "all"}`;
    const genBox = h("div", {});
    const sel = h("select", { "aria-label": `Input source for ${name}` }, [
      h("option", { value: "dataset-all", selected: value === "dataset-all" }, "Selected data · whole"),
      h("option", { value: "dataset-train", selected: value === "dataset-train" }, "Selected data · trained"),
      h("option", { value: "dataset-test", selected: value === "dataset-test" }, "Selected data · test"),
      h("option", { value: "generate", selected: value === "generate" }, "Generate profile…"),
    ]);
    sel.addEventListener("change", async () => {
      if (sel.value === "generate") {
        await openGenerator(null, {
          name, key: sourceKey,
          onDone: () => run(),
          onCancel: () => { delete sources[name]; sel.value = "dataset-all"; run(); },
        }, genBox);
      } else {
        sources[name] = { source: "dataset", part: sel.value.replace("dataset-", "") };
        run();
      }
    });
    return h("div", { class: "row center", style: { padding: ".35rem 0", borderBottom: "1px solid var(--rule-2)" } },
      h("code", {}, name), h("span", { class: "spacer" }), sel, genBox);
  });

  const run = debounce(async () => {
    const mode = $("input[name=pmode]:checked", modeSeg).value, part = $("input[name=ppart]:checked", partSeg).value;
    horizonField.hidden = mode !== "ahead";
    hLabel.textContent = `= ${fmtDuration(+horizon.value * iv)}`;
    explain.textContent = isMulti
      ? `Combined ${mode === "free" ? "simulation" : "forecast"}: each case runs with its own model and inputs, then matching rows are merged. Colored traces identify case parts; blank rows are outside every case filter.`
      : mode === "free"
        ? "Simulation: the model only gets the inputs (weather, power, …) and runs on its own from the first measured value. Each input can use a dataset period or its generated profile."
        : `Forecast: every ${fmtDuration(+horizon.value * iv)} the model is reset to the measured state and predicts the next ${fmtDuration(+horizon.value * iv)} ahead.`;
    dl.removeAttribute("href");
    dl.textContent = "Preparing current prediction…";
    chart.replaceChildren(h("div", { class: "loading" }, "Running…"));
    try {
      const body = { mode, horizon: +horizon.value, part, input_sources: sources, extra: inputs, data_scope: scope };
      if (isMulti) body.multi_case = true;
      else if (selectedCase) body.case = selectedCase.id;
      const r = await api("POST", `/api/projects/${p.id}/simulate`, body);
      downloadCurrentPrediction(r);
      chart.replaceChildren();
      if (isMulti) {
        drawMultiSim(chart, r);
        metricsBox.replaceChildren(h("h3", {}, "Combined result"), metricCards(r.metrics, "combined: "));
        caseMetricsBox.replaceChildren(...r.simulations.map((sim) => h("section", { class: "panel" },
          h("h3", {}, `C${sim.number} · ${sim.name}`), metricCards(sim.metrics, "case run: "))));
        const cov = r.coverage;
        const periodLabel = part === "train" ? "trained" : part === "test" ? "test" : "whole selected data";
        sourceNote.textContent = `${scopeDescriptions[scope]} ${periodLabel} coverage in selected scope: ${cov.covered}/${cov.rows} rows; ${cov.uncovered} uncovered; ${cov.overlap} overlapping rows (first case in order wins).${r.strict_inputs ? " Strict input overlap applies." : ""}`;
      } else {
        caseMetricsBox.replaceChildren();
        drawSim(chart, r, { showSplit: part === "all" && !r.strict_inputs });
        if (r.strict_inputs) {
          metricsBox.replaceChildren(metricCards(r.metrics, "selected overlap: "));
          const first = r.chart.x[0] || "start", last = r.chart.x[r.chart.x.length - 1] || "end";
          sourceNote.textContent = `Strict input selection: simulated ${first} → ${last}, the overlap of the requested period and the selected input sources. ${scopeDescriptions[scope]}`;
        } else {
          const periodLabel = part === "train" ? "trained" : part === "test" ? "test" : "whole selected data";
          metricsBox.replaceChildren(metricCards(r.metrics, `${periodLabel}: `));
          sourceNote.textContent = scopeDescriptions[scope];
        }
      }
    } catch (e) {
      chart.replaceChildren(h("div", { class: "note bad" }, e.message));
      caseMetricsBox.replaceChildren(); sourceNote.textContent = ""; dl.textContent = "Prediction unavailable";
    }
  }, 150);
  [modeSeg, partSeg].forEach((x) => x.addEventListener("change", run));
  horizon.addEventListener("input", run);

  const fitted = isMulti ? cases.every((c) => c.fit && !c.fit.stale) : selectedCase ? selectedCase.fit : p.fit;
  const multiParamRows = cases.flatMap((c, i) => Object.entries(c.model.params || {}).map(([k, v]) =>
    h("tr", {},
      h("td", {}, `C${i + 1} · ${c.name}`),
      h("td", {}, h("code", {}, "$" + k)),
      h("td", { class: "num" }, fmt(v.value, 5)))));
  const paramsContent = isMulti
    ? h("div", { class: "table-scroll" }, h("table", { class: "data" },
      h("thead", {}, h("tr", {}, h("th", {}, "Case"), h("th", {}, "Parameter"), h("th", { class: "num" }, "Value"))),
      h("tbody", {}, multiParamRows)))
    : h("table", { class: "data", style: { maxWidth: "32rem" } },
      h("tbody", {}, Object.entries(model.params || {}).map(([k, v]) =>
        h("tr", {}, h("td", {}, h("code", {}, "$" + k)), h("td", { class: "num" }, fmt(v.value, 5))))));
  const fitNote = !fitted ? h("div", { class: "note warn" }, h("p", {},
    isMulti ? "Some cases are using starting guesses. Fit all cases for a fully trained combined result. "
      : "No fit yet for this model. ", h("a", { href: `#/p/${p.id}/fit` }, "Go to Fit"))) : null;
  main.append(
    stepHead("Predict", isMulti ? "Combined prediction for all cases." : selectedCase ? `Prediction for ${selectedCase.name}.` : (p.fit ? "Use the fitted model on data it has not seen." : "These results use the starting guesses; fit first for real predictions."),
      h("a", { class: "button ghost small", href: `/api/projects/${p.id}/export` }, "Export project (.zip)")),
    caseSel ? h("section", { class: "panel" }, h("label", { class: "field", style: { maxWidth: "28rem" } }, h("span", {}, "Model / result"), caseSel)) : null,
    fitNote,
    h("section", { class: "panel" },
      h("h2", {}, "Prediction inputs"),
      h("p", { class: "muted" }, `${isMulti ? "For every input used by any case, each case uses only the inputs its model needs. " : ""}Choose a period within the selected data scope or generate a profile for each input. Generated profiles replace only that input. Original merged includes every merged row, including rows removed by project and case filters. Period-limited inputs use only their actual overlap—disjoint periods show an error instead of filling values from another period.`),
      inputs.length ? inputRows : h("p", { class: "muted" }, "This model has no data inputs.")),
    h("section", { class: "panel" },
      h("div", { class: "row" }, h("label", { class: "field" }, h("span", {}, "Type"), modeSeg),
        h("label", { class: "field" }, h("span", {}, "Data scope"), scopeSel),
        h("label", { class: "field" }, h("span", {}, "Period"), partSeg), horizonField,
        h("span", { class: "spacer" }), dl),
      scopeNote, explain, sourceNote, metricsBox, caseMetricsBox, chart),
    h("section", { class: "panel" }, h("h2", {}, "Parameters"), paramsContent,
      h("p", { class: "muted", style: { marginTop: "1rem" } }, "The project export contains your files, the merged data, the models, these parameters and a small Python script that reruns everything without this interface.")));
  run();
}
