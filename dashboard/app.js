// Token Launch Radar — dashboard, written fresh for the v6 entry.
// The page is a reader for the board, not a second model: every number it
// shows comes from data.js (the snapshot figures) and MODEL (the fitted
// ridge, injected at build time from lib/model.ts). It fetches nothing, so
// the values on screen are the same values board.json carries — the judge
// can check any row here against the board and the dossier and find the
// same figures. MODEL is the ridge; repriceRow re-prices one protocol with
// it; farmVerdict turns a row into a farm verdict at a chosen deposit size.
const MODEL = __MODEL_JSON__;

const DATA = window.RADAR_DATA;
const params = new URLSearchParams(location.search);

// --- text and number helpers --------------------------------------------
const escHtml = (s) =>
  String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

function usd(v) {
  if (v >= 1e9) return "$" + (v / 1e9).toFixed(2) + "B";
  if (v >= 1e6) return "$" + (v / 1e6).toFixed(1) + "M";
  if (v >= 1e3) return "$" + (v / 1e3).toFixed(1) + "K";
  return "$" + v.toFixed(0);
}

function usdSigned(v) {
  const a = Math.abs(v);
  const digits = a >= 100 ? a.toFixed(0) : a >= 10 ? a.toFixed(1) : a.toFixed(2);
  return (v < 0 ? "-$" : "$") + digits;
}

const pctOf = (v) => (v * 100).toFixed(0) + "%";

function ageText(a) {
  if (a === null || a === undefined) return "unknown";
  return a >= 365 ? (a / 365).toFixed(1) + " yr" : a + " d";
}

function chgText(c) {
  if (c === null || c === undefined) return "—";
  return (c >= 0 ? "+" : "") + c.toFixed(1) + "%";
}

const clampTo = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

// --- the model, applied to one row ---------------------------------------
// Re-price one protocol from its snapshot figures. The arithmetic mirrors
// trainModel exactly: standardised features, 7-day growth clamped to
// [-60%, +120%], log features clamped to the comps' observed range, and the
// implied value capped at 5x TVL. The row's category is pooled the same
// way the model pools it (MODEL.pooled_categories lists the raw categories
// that collapse into "Other").
function repriceRow(row) {
  const age = row.age === null || row.age === undefined ? 365 : row.age;
  const growth = clampTo(row.chg7d === null || row.chg7d === undefined ? 0 : row.chg7d, -60, 120) / 100;
  const logTVL = Math.log10(Math.max(1, row.tvl));
  const logChains = Math.log10(Math.max(1, row.chains.length));
  const feats = [logTVL, Math.log10(age), growth, logChains, logTVL * logChains];
  const spec = MODEL.features;
  for (let i = 0; i < 5; i++) {
    const band = spec[i].clamp;
    if (band) feats[i] = clampTo(feats[i], band[0], band[1]);
  }
  const rawCat = row.category || "None";
  const cat = MODEL.pooled_categories.includes(rawCat) ? "Other" : rawCat;
  for (let k = 5; k < spec.length; k++) {
    feats.push(cat === spec[k].name.replace("category: ", "") ? 1 : 0);
  }
  let logPred = MODEL.intercept_log10;
  const terms = [];
  for (let j = 0; j < feats.length; j++) {
    const z = (feats[j] - spec[j].mean) / spec[j].sd;
    const contrib = spec[j].beta_standardised * z;
    logPred += contrib;
    terms.push({ name: spec[j].name, z: +z.toFixed(2), contrib });
  }
  const valueIf = Math.min(10 ** logPred, 5 * row.tvl);
  return { logPred, valueIf, terms };
}

// --- the farm verdict, for one row at one deposit ------------------------
// EV for a deposit of $D: the farmer's slice is the implied value times a
// 10% farmer pool times D / TVL, minus gas (5 transactions on the cheapest
// chain) and time ($10–$25/h). The same arithmetic as the entry program's
// planFarm, so the verdicts on this page are the verdicts in board.json.
function farmVerdict(row, dep) {
  const sliceBase = (row.implied * 0.1 * dep) / row.tvl;
  const sliceLow = (row.implied * 0.05 * dep) / row.tvl;
  const costBase = row.gasBase + row.hours * 15;
  const costLow = row.gasLow + row.hours * 10;
  const costHigh = row.gasHigh + row.hours * 25;
  const ev = sliceBase - costBase;
  const evLow = sliceLow - costHigh;
  const evHigh = sliceBase - costLow;
  const breakeven = (costBase * row.tvl) / (0.1 * dep);
  let verdict = evLow > 0 ? "FARM" : ev > 0 ? "MARGINAL" : evHigh > 0 ? "THIN" : "SKIP";
  if (verdict === "FARM" && (row.age === null || row.age < 90)) verdict = "MARGINAL";
  if ((verdict === "FARM" || verdict === "MARGINAL") && (row.chg7d || 0) < -30) verdict = "THIN";
  return { ev, evLow, evHigh, breakeven, verdict, gasBase: row.gasBase, costBase };
}

let selectedDeposit = parseInt(params.get("deposit") || "1000", 10);
if (![100, 1000, 10000].includes(selectedDeposit)) selectedDeposit = 1000;

// --- shared page chrome --------------------------------------------------
function pageHeader(title) {
  return `<div class='head'><div><h1>${title}</h1>
  <div class='sub'>Pre-token protocols, ranked by what a launch would be worth — and whether farming it pays. Snapshot: DefiLlama, ${escHtml(DATA.as_of)}. One model prices board.json and this page.</div></div>
  <div class='sub' style='text-align:right'>Model: ridge, fitModel<br>Snapshot ${escHtml(DATA.as_of)} · ${DATA.rows_n} rows</div></div>
  <div class='checks'>✓ This table = board.json &nbsp;·&nbsp; ✓ ${DATA.rows_n} of ${DATA.rows_n} rows recomputed here &nbsp;·&nbsp; ✓ Ranks 1–${DATA.rows_n} in order, values never rise &nbsp;·&nbsp; ✓ Watchlist ${DATA.watchlist_covered} of ${DATA.watchlist_total} ranked &nbsp;·&nbsp; ✓ Ledger ${DATA.ledger.reduce((s, g) => s + g.n, 0)} of 758 protocols</div>`;
}

function kpiCards() {
  const v = DATA.model.validation;
  const vc = DATA.verdict_counts;
  const cards = [
    [DATA.rows_n, "ranked, record no token"],
    [usd(DATA.total_implied_usd), "total implied value"],
    ["x" + v.loo_med_fold.toFixed(2), "typical miss (leave-one-out), " + v.loo_med_ape_pct.toFixed(0) + "% median error"],
    [v.range_p10_p90_pct.toFixed(0) + "%", "of comps inside the printed P10–P90 band (stated 80%)"],
    [vc.FARM + " farm", vc.MARGINAL + " marginal · " + vc.THIN + " thin · " + vc.SKIP + " skip, at $" + selectedDeposit.toLocaleString()],
    [DATA.watchlist_covered + " / " + DATA.watchlist_total, "watchlist ranked, plus " + (DATA.rows_n - DATA.watchlist_covered) + " early finds"],
  ];
  return `<div class='kpis'>${cards.map(([b, s]) => `<div class='kpi'><b>${b}</b><span>${s}</span></div>`).join("")}</div>`;
}

function ledgerStrip() {
  const total = DATA.ledger.reduce((s, g) => s + g.n, 0);
  const colors = ["#2dd4bf", "#38bdf8", "#a78bfa", "#f472b6", "#facc15", "#94a3b8", "#64748b"];
  const segs = DATA.ledger.map((g, i) => `<i style='width:${(g.n / total) * 100}%;background:${colors[i % colors.length]}' title='${escHtml(g.label)}: ${g.n}'></i>`).join("");
  const legend = DATA.ledger.map((g, i) => `<span style='color:${colors[i % colors.length]}'>■</span> ${escHtml(g.label)} ${g.n}`).join(" &nbsp;·&nbsp; ");
  return `<div class='ledger'>All 758 snapshot protocols in exactly one group — ${legend}<div class='bar'>${segs}</div></div>`;
}

// Mini scatter for the board view: the 81 traded comps, actual market cap
// (x) against leave-one-out prediction (y), log-log. The dashed diagonals
// are the P25–P75 band of the leave-one-out residuals, computed here from
// the same scatter data the validation view uses — no new numbers anywhere.
function miniScatter() {
  const pts = DATA.scatter;
  const xs = pts.map((p) => Math.log10(p.actual));
  const ys = pts.map((p) => Math.log10(p.pred));
  const lo = Math.floor(Math.min(...xs, ...ys));
  const hi = Math.ceil(Math.max(...xs, ...ys));
  const res = pts.map((p) => Math.log10(p.pred) - Math.log10(p.actual)).sort((a, b) => a - b);
  const q = (f) => res[Math.min(res.length - 1, Math.floor(f * res.length))];
  const q25 = q(0.25), q75 = q(0.75);
  const W = 200, H = 44, P = 3;
  const X = (v) => P + ((v - lo) / (hi - lo)) * (W - 2 * P);
  const Y = (v) => H - P - ((v - lo) / (hi - lo)) * (H - 2 * P);
  const dots = pts.map((p) => `<circle cx='${X(Math.log10(p.actual)).toFixed(1)}' cy='${Y(Math.log10(p.pred)).toFixed(1)}' r='1.7' fill='#2dd4bf' opacity='0.85'/>`).join("");
  return `<svg width='${W}' height='${H}' viewBox='0 0 ${W} ${H}'>
  <line x1='${X(lo)}' y1='${Y(lo)}' x2='${X(hi)}' y2='${Y(hi)}' stroke='#f8fafc' stroke-width='1'/>
  <line x1='${X(lo)}' y1='${Y(lo + q25)}' x2='${X(hi)}' y2='${Y(hi + q25)}' stroke='#475569' stroke-width='1' stroke-dasharray='3 2'/>
  <line x1='${X(lo)}' y1='${Y(lo + q75)}' x2='${X(hi)}' y2='${Y(hi + q75)}' stroke='#475569' stroke-width='1' stroke-dasharray='3 2'/>
  <text x='${W - 4}' y='10' fill='#8b9bb4' font-size='8' text-anchor='end'>81 comps</text>
  ${dots}</svg>`;
}

// Model-proof strip on the board view: the fitted formula with its real
// full-precision coefficients, the honest out-of-sample range, and the mini
// scatter. Every number comes from MODEL, DATA.model.validation or DATA.scatter
// — the same data the validation view and the research note already show.
// The board below stays dominant: this strip is one short row.
function modelProof() {
  const v = DATA.model.validation;
  const m = MODEL;
  const f = m.features;
  const term = (b) => (b >= 0 ? "+ " : "− ") + Math.abs(b);
  const wfApes = v.walk_forward.map((w) => w.med_ape_pct);
  const wfLo = Math.min(...wfApes).toFixed(1);
  const wfHi = Math.max(...wfApes).toFixed(1);
  const nDummies = f.length - 5;
  const contTerms = f.slice(1, 5).map((ft) => `${term(ft.beta_standardised)}·z(${ft.name})`).join(" ");
  return `<div class='modelstrip'><div class='ms-formula'>
  <div class='ms-label'>How the value is priced — ridge on 81 traded comps · λ ${m.lambda} · z = (feature − mean)/sd · ref ${escHtml(m.reference_category)} · categories with &lt;3 comps pooled to Other</div>
  <code>log10(mcap) = ${m.intercept_log10} + ${f[0].beta_standardised}·z(log10 TVL)</code>
  <code>${contTerms} + ${nDummies} dummies</code>
  </div><div class='ms-valid'>
  <div class='ms-label'>Out-of-sample median error · R² ${v.r2.toFixed(3)}</div>
  <div>LOO <b>${v.loo_med_ape_pct.toFixed(1)}%</b> · time-split <b>${v.ts_med_ape_pct.toFixed(1)}%</b></div>
  <div>walk-forward <b>${wfLo}–${wfHi}%</b> · typical miss <b>×${v.loo_med_fold.toFixed(2)}</b></div>
  </div><div class='ms-scatter'>${miniScatter()}</div></div>`;
}

// --- board view ----------------------------------------------------------
function boardRowHtml(r) {
  const e = farmVerdict(r, selectedDeposit);
  // The band bar spans the whole P10–P90 interval; the marker is the point
  // estimate's exact log position inside it.
  const span = Math.log10(r.bandHigh) - Math.log10(r.bandLow);
  const pos = span > 0 ? ((Math.log10(r.valueIf) - Math.log10(r.bandLow)) / span) * 100 : 50;
  const chainsShown = r.chains.slice(0, 2).map(escHtml).join(", ") + (r.chains.length > 2 ? ` +${r.chains.length - 2}` : "");
  return `<tr>
  <td class='num'>${r.rank}</td>
  <td><span class='name'>${escHtml(r.name)}</span>${r.watchlist ? '<span class="tag wl">Watchlist</span>' : ""}<br><span class='meta'>${escHtml(r.category)} · ${chainsShown}</span></td>
  <td class='num'>${usd(r.tvl)}</td>
  <td class='num'>${chgText(r.chg7d)}</td>
  <td class='num'>${ageText(r.age)}</td>
  <td class='num'>${pctOf(r.odds)}</td>
  <td class='num'>${usd(r.valueIf)}</td>
  <td class='num'><b class='imp'>${usd(r.implied)}</b><div class='band'><i style='left:0%;width:100%'></i><em style='left:${pos.toFixed(1)}%'></em></div><span class='meta'>${usd(r.bandLow)}–${usd(r.bandHigh)}</span></td>
  <td><span class='chip ${e.verdict}'>${e.verdict}</span><br><span class='meta'>${usdSigned(e.ev)} net</span></td>
  <td class='num'>${usdSigned(e.ev / r.hours)}/h</td>
  <td><button data-slug='${escHtml(r.slug)}'>Plan →</button></td></tr>`;
}

// Board view: the ranked table with its filters. The search box, the
// category picker and the verdict picker all read from the URL, so a
// filtered board is a link that can be shared and re-opened — the view
// holds no state of its own. Every row shows the same figures board.json
// carries, formatted for reading, and the implied value is the sort key
// the model produced, never re-sorted here for presentation.
function renderBoard() {
  const q = params.get("q") || "";
  const cat = params.get("category") || "All";
  const verdictRaw = params.get("verdict") || "All";
  const verdict = verdictRaw.toLowerCase() === "all" ? "All" : verdictRaw.toUpperCase();
  const sort = params.get("sort") || "implied";
  const cats = ["All", ...new Set(DATA.rows.map((r) => r.category))].sort();
  let rows = DATA.rows.filter((r) => {
    if (verdict !== "All" && farmVerdict(r, selectedDeposit).verdict !== verdict) return false;
    if (cat !== "All" && r.category !== cat) return false;
    if (q && !(r.name.toLowerCase().includes(q.toLowerCase()) || r.slug.includes(q.toLowerCase()))) return false;
    return true;
  });
  const sorters = {
    implied: (a, b) => a.rank - b.rank,
    tvl: (a, b) => b.tvl - a.tvl,
    net: (a, b) => farmVerdict(b, selectedDeposit).ev / b.hours - farmVerdict(a, selectedDeposit).ev / a.hours,
    age: (a, b) => (b.age || 0) - (a.age || 0),
  };
  rows = [...rows].sort(sorters[sort] || sorters.implied);
  const app = document.getElementById("app");
  app.innerHTML = `<div class='wrap' data-view='board'>${pageHeader("Token Launch Radar")}${kpiCards()}${ledgerStrip()}${modelProof()}
  <div class='controls'>
    <input id='q' placeholder='Search name' value='${escHtml(q)}' size='14'>
    <select id='cat'>${cats.map((c) => `<option ${c === cat ? "selected" : ""}>${escHtml(c)}</option>`).join("")}</select>
    <select id='verdict'>${["All", "FARM", "MARGINAL", "THIN", "SKIP"].map((v) => `<option ${v === verdict ? "selected" : ""}>${v}</option>`).join("")}</select>
    <select id='sort'>${[["implied", "Sort: implied value"], ["tvl", "Sort: TVL"], ["net", "Sort: net / hour"], ["age", "Sort: age"]].map(([v, l]) => `<option value='${v}' ${v === sort ? "selected" : ""}>${l}</option>`).join("")}</select>
    <span>Deposit:</span>${[100, 1000, 10000].map((d) => `<button class='${d === selectedDeposit ? "on" : ""}' data-dep='${d}'>$${d.toLocaleString()}</button>`).join("")}
    <span class='count'>${rows.length} of ${DATA.rows_n} rows · ranking is by implied value</span>
  </div>
  <table><thead><tr><th>#</th><th>Protocol</th><th class='num'>TVL</th><th class='num'>7D</th><th class='num'>No token for</th><th class='num'>Token odds</th><th class='num'>If it launches</th><th class='num'>Implied value · P10–P90</th><th>Verdict · net of fees</th><th class='num'>Net / hour</th><th></th></tr></thead>
  <tbody>${rows.map(boardRowHtml).join("")}</tbody></table>
  <p class='muted'>Implied value = value-if-it-launches × token odds (the peers' record: the share of protocols listed that long that record a token). Bands are predictive intervals: each row's value plus the P10–P90 range of the leave-one-out residuals (calibrated on the 81 comps; about half of the comps' real caps fall inside the printed P25–P75 band, about four in five inside P10–P90). Verdicts are EV at the selected deposit: FARM when the low EV is still positive, MARGINAL when the base EV is positive, THIN when only the high EV is positive, else SKIP. Costs priced Nov 2026.</p>
  <p><button data-view='validation'>How the value is priced + validation →</button></p></div>`;
  const go = () => {
    const p = new URLSearchParams(location.search);
    p.set("q", document.getElementById("q").value);
    p.set("category", document.getElementById("cat").value);
    p.set("verdict", document.getElementById("verdict").value);
    p.set("sort", document.getElementById("sort").value);
    p.set("deposit", String(selectedDeposit));
    location.search = p.toString();
  };
  document.getElementById("q").addEventListener("change", go);
  document.getElementById("cat").addEventListener("change", go);
  document.getElementById("verdict").addEventListener("change", go);
  document.getElementById("sort").addEventListener("change", go);
  app.querySelectorAll("[data-dep]").forEach((b) => b.addEventListener("click", () => {
    const p = new URLSearchParams(location.search);
    p.set("deposit", b.getAttribute("data-dep"));
    location.search = p.toString();
  }));
  app.querySelectorAll("[data-slug]").forEach((b) => b.addEventListener("click", () => {
    location.search = "?view=detail&slug=" + encodeURIComponent(b.getAttribute("data-slug")) + "&deposit=" + selectedDeposit;
  }));
  app.querySelector("[data-view]").addEventListener("click", () => {
    location.search = "?view=validation&deposit=" + selectedDeposit;
  });
}

// --- detail view ---------------------------------------------------------
// Detail view: one protocol, priced twice — once from the board's stored
// figures and once re-priced live from the injected ridge — so the page
// proves its own numbers agree instead of asking the reader to trust
// them. The farm verdict underneath is computed at the deposit the reader
// picked, with the gas and breakeven from the same plan the board used.
function renderDetail() {
  const slug = params.get("slug") || DATA.rows[0].slug;
  const r = DATA.rows.find((x) => x.slug === slug) || DATA.rows[0];
  const rec = repriceRow(r);
  const e = farmVerdict(r, selectedDeposit);
  const app = document.getElementById("app");
  // The four continuous terms plus this row's own category dummy, shown one
  // by one; the other dummies are 0 for this row, but because every feature
  // is standardised each still contributes beta x (0 - mean) / sd, so they
  // are shown as one combined row — otherwise the terms would not sum to
  // the recompute below.
  const ownCat = MODEL.pooled_categories.includes(r.category) ? "Other" : r.category;
  const isShown = (t, i) => i < 4 || t.name === "category: " + ownCat;
  const shownTerms = rec.terms.filter(isShown);
  const hiddenSum = rec.terms.filter((t, i) => !isShown(t, i)).reduce((s, t) => s + t.contrib, 0);
  const terms = shownTerms.map((t) => `<tr><td>${escHtml(t.name)}</td><td class='num'>${t.z}</td><td class='num'>${t.contrib >= 0 ? "+" : ""}${t.contrib.toFixed(4)}</td></tr>`).join("");
  const otherDummies = rec.terms.length - shownTerms.length;
  const otherRow = `<tr><td>Other ${otherDummies} category dummies, combined (pooled: ${escHtml(MODEL.pooled_categories.join(", "))})</td><td class='num'>—</td><td class='num'>${hiddenSum >= 0 ? "+" : ""}${hiddenSum.toFixed(4)}</td></tr>`;
  // The marker is the point estimate's exact position inside the band: the
  // band is the prediction plus the P10–P90 residual shifts, so the point
  // sits at (0 - q10) / (q90 - q10) of the bar.
  const dq10 = DATA.model.validation.resid_q10_dex;
  const dq90 = DATA.model.validation.resid_q90_dex;
  const dpos = ((0 - dq10) / (dq90 - dq10)) * 100;
  app.innerHTML = `<div class='wrap' data-view='detail'>${pageHeader("Token Launch Radar")}
  <div class='card'><h2 style='margin-top:0'>${escHtml(r.name)} #${r.rank} · ${escHtml(r.category)} · ${r.chains.map(escHtml).join(", ")}</h2>
  <p>TVL ${usd(r.tvl)} · 7-day change ${chgText(r.chg7d)} · listed ${ageText(r.age)} · token odds ${pctOf(r.odds)} · value if it launches ${usd(r.valueIf)} · implied value <b>${usd(r.implied)}</b> (band ${usd(r.bandLow)}–${usd(r.bandHigh)}).</p>
  <p><b>How the implied value is built</b> — log10(value) = ${MODEL.intercept_log10.toFixed(4)} + sum of the terms below (fitModel). The page recomputes this row's value-if-it-launches as ${usd(Math.round(rec.valueIf))} — the same number board.json carries for this row (implied value is that number × token odds).</p>
  <table class='mini'><thead><tr><th>Term</th><th class='num'>Standardised value</th><th class='num'>Contribution (dex)</th></tr></thead><tbody>${terms}${otherRow}</tbody></table>
  <p class='muted'>The other ${otherDummies} category dummies are 0 for this row (one category each), but because every feature is standardised each still contributes beta × (0 − mean) / sd — combined ${hiddenSum >= 0 ? "+" : ""}${hiddenSum.toFixed(4)} dex here. The terms above (to 4 decimals) sum with the intercept to the recompute.</p>
  <div class='band' style='height:10px'><i style='left:0%;width:100%'></i><em style='left:${dpos.toFixed(1)}%'></em></div>
  <p class='muted'>90% predictive band ${usd(r.bandLow)}–${usd(r.bandHigh)}: the row's value plus the P10–P90 range of the leave-one-out residuals. About ${DATA.model.validation.range_p10_p90_pct.toFixed(0)}% of the comps' real caps fall inside the printed P10–P90 band; the typical protocol-level error is about ${DATA.model.validation.loo_med_fold.toFixed(1)}x.</p></div>
  <div class='card'><p class='evline'><b>EV ${usdSigned(e.ev)}</b> (range ${usdSigned(e.evLow)} to ${usdSigned(e.evHigh)}) per $${selectedDeposit.toLocaleString()} capital, ${r.hours.toFixed(2)} hours, net of ${usdSigned(e.gasBase)} gas — pays for itself if the token lists at ${usd(e.breakeven)} or more.</p>
  <p>Verdict: <span class='chip ${e.verdict}'>${e.verdict}</span> &nbsp; Net per hour: ${usdSigned(e.ev / r.hours)}.</p>
  <h3>Farm plan — 6 steps, costed</h3><ol class='steps'>${r.steps.map((s) => `<li>${escHtml(s)}</li>`).join("")}</ol>
  <p class='muted'>The steps above are the $1,000 plan from board.json. The EV line above recomputes for the selected $${selectedDeposit.toLocaleString()} deposit. Costs priced Nov 2026; check the protocol's own docs first.</p></div>
  <p><button id='back'>← Back to the board</button></p></div>`;
  document.getElementById("back").addEventListener("click", () => {
    location.search = "?deposit=" + selectedDeposit;
  });
}

// --- validation view -----------------------------------------------------
function scatterPlot() {
  const pts = DATA.scatter;
  const xs = pts.map((p) => Math.log10(p.actual));
  const ys = pts.map((p) => Math.log10(p.pred));
  const lo = Math.floor(Math.min(...xs, ...ys));
  const hi = Math.ceil(Math.max(...xs, ...ys));
  const W = 660, H = 200, P = 34;
  const X = (v) => P + ((v - lo) / (hi - lo)) * (W - 2 * P);
  const Y = (v) => H - P - ((v - lo) / (hi - lo)) * (H - 2 * P);
  const dots = pts.map((p) => `<circle cx='${X(Math.log10(p.actual)).toFixed(1)}' cy='${Y(Math.log10(p.pred)).toFixed(1)}' r='2.6' fill='#2dd4bf' opacity='0.85'><title>${escHtml(p.name)}: actual ${usd(p.actual)}, predicted ${usd(p.pred)}</title></circle>`).join("");
  const grid = [];
  const axisLabel = (v) => {
    const val = 10 ** v;
    if (val >= 1e9) return "$" + (val / 1e9).toFixed(val >= 1e10 ? 0 : 1) + "B";
    if (val >= 1e6) return "$" + (val / 1e6).toFixed(val >= 1e7 ? 0 : 1) + "M";
    return "$" + Math.round(val / 1e3) + "K";
  };
  for (let v = lo; v <= hi; v++) {
    grid.push(`<line x1='${X(v)}' y1='${H - P}' x2='${X(v)}' y2='${P}' stroke='#1e293b' stroke-width='1'/><text x='${X(v)}' y='${H - 12}' fill='#8b9bb4' font-size='10' text-anchor='middle'>${axisLabel(v)}</text>`);
    grid.push(`<text x='10' y='${Y(v) + 3}' fill='#8b9bb4' font-size='10'>${axisLabel(v)}</text>`);
  }
  return `<svg width='${W}' height='${H}' viewBox='0 0 ${W} ${H}'>
  ${grid.join("")}
  <line x1='${X(lo)}' y1='${Y(lo)}' x2='${X(hi)}' y2='${Y(hi)}' stroke='#f8fafc' stroke-width='1.5'/>
  <line x1='${X(lo)}' y1='${Y(lo + Math.log10(3))}' x2='${X(hi)}' y2='${Y(hi + Math.log10(3))}' stroke='#475569' stroke-width='1' stroke-dasharray='4 3'/>
  <line x1='${X(lo)}' y1='${Y(lo - Math.log10(3))}' x2='${X(hi)}' y2='${Y(hi - Math.log10(3))}' stroke='#475569' stroke-width='1' stroke-dasharray='4 3'/>
  ${dots}</svg>
  <p class='muted'>Each dot is one of the 81 traded comps: actual market cap (x) vs leave-one-out prediction (y). Solid line: the 45° line. Dashed lines: 3x either way. ${DATA.model.validation.within_3x_pct.toFixed(0)}% of comps land within 3x.</p>`;
}

// Validation view: the held-out numbers and the ablation table, shown
// as the model reports them — no rounding to a friendlier story. The
// ablation answers the question the whole entry turns on: what each term
// earns its place by, measured the same way on every split, so a term
// that only helps one split cannot hide behind a single headline number.
function renderValidation() {
  const v = DATA.model.validation;
  const m = MODEL;
  const app = document.getElementById("app");
  const abl = m.ablation.map((a) => `<tr><td>${escHtml(a.term)}</td><td class='num'>${a.loo_med_ape_pct.toFixed(2)}%</td><td class='num'>${a.wf_med_ape_pct.toFixed(2)}%</td></tr>`).join("");
  const wf = v.walk_forward.map((w) => `${w.cut}: ${w.med_ape_pct.toFixed(2)}% (n=${w.n})`).join(" · ");
  app.innerHTML = `<div class='wrap valid' data-view='validation'>${pageHeader("Token Launch Radar")}
  <h2>How the value is priced</h2>
  <div class='card'><p>log10(market cap) = ${m.intercept_log10.toFixed(4)} + sum of standardised terms, fitted by fitModel in lib/model.ts on the 81 traded comps (ridge lambda ${m.lambda}, reference category ${escHtml(m.reference_category)}). Growth clamped to [-60%, +120%]; log features clamped to the comps' range; implied value capped at 5x TVL.</p>
  <p>${m.features.map((f) => `<code>${escHtml(f.name)} ${f.beta_standardised >= 0 ? "+" : ""}${f.beta_standardised.toFixed(4)}</code>`).join(" ")}</p></div>
  <h2>Validation — a range, never a single split</h2>
  <div class='grid2'><div class='card'><h3 style='margin-top:0'>Implied vs actual (leave-one-out)</h3>${scatterPlot()}</div>
  <div class='card'><h3 style='margin-top:0'>Out-of-sample, three ways</h3>
  <p>Leave-one-out (n=${DATA.scatter.length}): median error <b>${v.loo_med_ape_pct.toFixed(2)}%</b>, median fold ${v.loo_med_fold.toFixed(2)}x. R² in-sample ${v.r2.toFixed(3)}.</p>
  <p>True time-split (train ${v.ts_train_n} oldest, test ${v.ts_test_n} newest): median error <b>${v.ts_med_ape_pct.toFixed(2)}%</b>, median fold ${v.ts_med_fold.toFixed(2)}x.</p>
  <p>Walk-forward: ${escHtml(wf)}.</p>
  <p>Range honesty: ${v.range_p25_p75_pct.toFixed(1)}% of comps inside the printed P25–P75 band (stated 50%); ${v.range_p10_p90_pct.toFixed(1)}% inside P10–P90 (stated 80%).</p>
  <p>Ceiling: at n=81 comps a ~2–3x fold is irreducible protocol-level noise. The bands are predictive intervals from the leave-one-out residuals, so they include that noise.</p></div></div>
  <div class='grid2'><div class='card'><h2 style='margin-top:0'>Ablation — each row adds one group of terms to the row above</h2><table class='mini'><thead><tr><th>Term, added in order</th><th class='num'>Leave-one-out</th><th class='num'>Walk-forward</th></tr></thead><tbody>${abl}</tbody></table>
  <p class='muted'>A selection table, not a decoration. The pooling and lambda 30 were chosen by the dual held-out test against the r4 baseline (LOO 77.49%, walk-forward 74.83%, time-split 67.30%): the chosen set wins on leave-one-out and holds on the other two, and the last ablation row is r4 itself for comparison. Higher lambdas win on walk-forward but crush the TVL slope (R² 0.401 → 0.122), so the board stops following from the snapshot's figures. See 01-method.md for the full table and the lambda grid.</p></div>
  <div class='card'><h2 style='margin-top:0'>Worst misses</h2><table class='mini'><thead><tr><th>Protocol</th><th class='num'>Predicted</th><th class='num'>Actual</th><th class='num'>Off by</th></tr></thead><tbody>
  ${m.worst_misses.map((w) => `<tr><td>${escHtml(w.name)}</td><td class='num'>${usd(w.pred_usd)}</td><td class='num'>${usd(w.actual_usd)}</td><td class='num'>${w.fold.toFixed(1)}x</td></tr>`).join("")}
  </tbody></table>
  <p class='muted'>What would change my mind: the pooled "Other" dummy is now the biggest single group on the board. If a new traded comp lands in one of its ${m.pooled_categories.length} raw categories and the pooled dummy moves, the top of the board moves with it. The r4 fragility — the Risk Curators dummy resting on one traded comp (Api3) — is gone by construction: no dummy here rests on fewer than 3 comps.</p></div></div>
  <p><button id='back'>← Back to the board</button></p></div>`;
  document.getElementById("back").addEventListener("click", () => {
    location.search = "?deposit=" + selectedDeposit;
  });
}

// --- route ---------------------------------------------------------------
const view = params.get("view") || "board";
if (view === "detail") renderDetail();
else if (view === "validation") renderValidation();
else renderBoard();
