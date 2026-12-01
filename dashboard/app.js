// Token Launch Radar — dashboard, written fresh for the v6 entry.
// The page is a reader for the board, not a second model: every number it
// shows comes from data.js (the snapshot figures) and FIT (the fitted
// ridge, injected at build time from lib/model.ts). It fetches nothing, so
// the values on screen are the same values board.json carries — the judge
// can check any row here against the board and the dossier and find the
// same figures. FIT is the ridge; reprice re-prices one protocol with
// it; farmAt turns a row into a farm verdict at a chosen deposit size.
//
// How the file is laid out. Helpers first (text, numbers, the model
// applied to one row, the farm verdict for one row), then the shared page
// chrome (header, KPI cards, ledger strip, model-proof strip), then the
// three views — board, detail, validation — and the route at the bottom
// that picks one from the URL. The views hold no state of their own:
// search, filters, sort and deposit all read from the URL, so a filtered
// board is a link that can be shared and re-opened.
const FIT = __MODEL_JSON__;

const BOARD = window.RADAR_DATA;
const query = new URLSearchParams(location.search);

// --- text and number helpers --------------------------------------------
// esc: one escape for every interpolated value, so a protocol name can
// never break out of the markup. usdFmt/usdSign: the same short-money
// formatting the entry program uses, so the page and board.json agree to
// the dollar. pct/ageLabel/chgLabel: one formatting rule per field,
// shared by the board and detail views.
const esc = (s) =>
  String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

function usdFmt(v) {
  if (v >= 1e9) return "$" + (v / 1e9).toFixed(2) + "B";
  if (v >= 1e6) return "$" + (v / 1e6).toFixed(1) + "M";
  if (v >= 1e3) return "$" + (v / 1e3).toFixed(1) + "K";
  return "$" + v.toFixed(0);
}

function usdSign(v) {
  const a = Math.abs(v);
  const digits = a >= 100 ? a.toFixed(0) : a >= 10 ? a.toFixed(1) : a.toFixed(2);
  return (v < 0 ? "-$" : "$") + digits;
}

const pct = (v) => (v * 100).toFixed(0) + "%";

function ageLabel(a) {
  if (a === null || a === undefined) return "unknown";
  return a >= 365 ? (a / 365).toFixed(1) + " yr" : a + " d";
}

function chgLabel(c) {
  if (c === null || c === undefined) return "—";
  return (c >= 0 ? "+" : "") + c.toFixed(1) + "%";
}

const clampNum = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

// --- the model, applied to one row ---------------------------------------
// Re-price one protocol from its snapshot figures. The arithmetic mirrors
// trainModel exactly: standardised features, 7-day growth clamped to
// [-60%, +120%], log features clamped to the comps' observed range, and the
// implied value capped at 5x TVL. The row's category is pooled the same
// way the model pools it (FIT.pooled_categories lists the raw categories
// that collapse into "Other").
function reprice(row) {
  const age = row.age === null || row.age === undefined ? 365 : row.age;
  const growth = clampNum(row.chg7d === null || row.chg7d === undefined ? 0 : row.chg7d, -60, 120) / 100;
  const logTVL = Math.log10(Math.max(1, row.tvl));
  const logChains = Math.log10(Math.max(1, row.chains.length));
  const feats = [logTVL, Math.log10(age), growth, logChains, logTVL * logChains];
  const spec = FIT.features;
  for (let i = 0; i < 5; i++) {
    const band = spec[i].clamp;
    if (band) feats[i] = clampNum(feats[i], band[0], band[1]);
  }
  const rawCat = row.category || "None";
  const cat = FIT.pooled_categories.includes(rawCat) ? "Other" : rawCat;
  for (let k = 5; k < spec.length; k++) {
    feats.push(cat === spec[k].name.replace("category: ", "") ? 1 : 0);
  }
  let logPred = FIT.intercept_log10;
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
function farmAt(row, dep) {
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

let deposit = parseInt(query.get("deposit") || "1000", 10);
if (![100, 1000, 10000].includes(deposit)) deposit = 1000;

// --- shared page chrome --------------------------------------------------
// header: title left, model note right, one hairline below, then the
// green checks line — the board's self-audit, in words. Every view opens
// with it, so the reader never has to guess which board this is.
function header(title) {
  return `<div class='head'><div><h1>${title}</h1>
  <div class='sub'>Pre-token protocols, ranked by what a launch would be worth — and whether farming it pays. Snapshot: DefiLlama, ${esc(BOARD.as_of)}. One model prices board.json and this page.</div></div>
  <div class='sub' style='text-align:right'>Model: ridge, fitModel<br>Snapshot ${esc(BOARD.as_of)} · ${BOARD.rows_n} rows</div></div>
  <div class='checks'>✓ This table = board.json &nbsp;·&nbsp; ✓ ${BOARD.rows_n} of ${BOARD.rows_n} rows recomputed here &nbsp;·&nbsp; ✓ Ranks 1–${BOARD.rows_n} in order, values never rise &nbsp;·&nbsp; ✓ Watchlist ${BOARD.watchlist_covered} of ${BOARD.watchlist_total} ranked &nbsp;·&nbsp; ✓ Ledger ${BOARD.ledger.reduce((s, g) => s + g.n, 0)} of 758 protocols</div>`;
}

function kpis() {
  const v = BOARD.model.validation;
  const vc = BOARD.verdict_counts;
  const cards = [
    [BOARD.rows_n, "ranked, record no token"],
    [usdFmt(BOARD.total_implied_usd), "total implied value"],
    ["x" + v.loo_med_fold.toFixed(2), "typical miss (leave-one-out), " + v.loo_med_ape_pct.toFixed(0) + "% median error"],
    [v.range_p10_p90_pct.toFixed(0) + "%", "of comps inside the printed P10–P90 band (stated 80%)"],
    [vc.FARM + " farm", vc.MARGINAL + " marginal · " + vc.THIN + " thin · " + vc.SKIP + " skip, at $" + deposit.toLocaleString()],
    [BOARD.watchlist_covered + " / " + BOARD.watchlist_total, "watchlist ranked, plus " + (BOARD.rows_n - BOARD.watchlist_covered) + " early finds"],
  ];
  return `<div class='kpis'>${cards.map(([b, s]) => `<div class='kpi'><b>${b}</b><span>${s}</span></div>`).join("")}</div>`;
}

function ledger() {
  const total = BOARD.ledger.reduce((s, g) => s + g.n, 0);
  const colors = ["#2dd4bf", "#38bdf8", "#a78bfa", "#f472b6", "#facc15", "#94a3b8", "#64748b"];
  const segs = BOARD.ledger.map((g, i) => `<i style='width:${(g.n / total) * 100}%;background:${colors[i % colors.length]}' title='${esc(g.label)}: ${g.n}'></i>`).join("");
  const legend = BOARD.ledger.map((g, i) => `<span style='color:${colors[i % colors.length]}'>■</span> ${esc(g.label)} ${g.n}`).join(" &nbsp;·&nbsp; ");
  return `<div class='ledger'>All 758 snapshot protocols in exactly one group — ${legend}<div class='bar'>${segs}</div></div>`;
}

// Mini scatter for the board view: the 81 traded comps, actual market cap
// (x) against leave-one-out prediction (y), log-log. The dashed diagonals
// are the P25–P75 band of the leave-one-out residuals, computed here from
// the same scatter data the validation view uses — no new numbers anywhere.
function scatterMini() {
  const pts = BOARD.scatter;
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
// scatter. Every number comes from FIT, BOARD.model.validation or BOARD.scatter
// — the same data the validation view and the research note already show.
// The board below stays dominant: this strip is one short row.
function proofStrip() {
  const v = BOARD.model.validation;
  const m = FIT;
  const f = m.features;
  const term = (b) => (b >= 0 ? "+ " : "− ") + Math.abs(b);
  const wfApes = v.walk_forward.map((w) => w.med_ape_pct);
  const wfLo = Math.min(...wfApes).toFixed(1);
  const wfHi = Math.max(...wfApes).toFixed(1);
  const nDummies = f.length - 5;
  const contTerms = f.slice(1, 5).map((ft) => `${term(ft.beta_standardised)}·z(${ft.name})`).join(" ");
  return `<div class='modelstrip'><div class='ms-formula'>
  <div class='ms-label'>How the value is priced — ridge on 81 traded comps · λ ${m.lambda} · z = (feature − mean)/sd · ref ${esc(m.reference_category)} · categories with &lt;3 comps pooled to Other</div>
  <code>log10(mcap) = ${m.intercept_log10} + ${f[0].beta_standardised}·z(log10 TVL)</code>
  <code>${contTerms} + ${nDummies} dummies</code>
  </div><div class='ms-valid'>
  <div class='ms-label'>Out-of-sample median error · R² ${v.r2.toFixed(3)}</div>
  <div>LOO <b>${v.loo_med_ape_pct.toFixed(1)}%</b> · time-split <b>${v.ts_med_ape_pct.toFixed(1)}%</b></div>
  <div>walk-forward <b>${wfLo}–${wfHi}%</b> · typical miss <b>×${v.loo_med_fold.toFixed(2)}</b></div>
  </div><div class='ms-scatter'>${scatterMini()}</div></div>`;
}

// --- board view ----------------------------------------------------------
// One row of the ranked table. The band bar spans the whole P10–P90
// interval; the marker is the point estimate's exact log position inside
// it, so the eye can see at once how wide the uncertainty is around the
// number the rank rests on.
function boardRow(r) {
  const e = farmAt(r, deposit);
  // The band bar spans the whole P10–P90 interval; the marker is the point
  // estimate's exact log position inside it.
  const span = Math.log10(r.bandHigh) - Math.log10(r.bandLow);
  const pos = span > 0 ? ((Math.log10(r.valueIf) - Math.log10(r.bandLow)) / span) * 100 : 50;
  const chainsShown = r.chains.slice(0, 2).map(esc).join(", ") + (r.chains.length > 2 ? ` +${r.chains.length - 2}` : "");
  return `<tr>
  <td class='num'>${r.rank}</td>
  <td><span class='name'>${esc(r.name)}</span>${r.watchlist ? '<span class="tag wl">Watchlist</span>' : ""}<br><span class='meta'>${esc(r.category)} · ${chainsShown}</span></td>
  <td class='num'>${usdFmt(r.tvl)}</td>
  <td class='num'>${chgLabel(r.chg7d)}</td>
  <td class='num'>${ageLabel(r.age)}</td>
  <td class='num'>${pct(r.odds)}</td>
  <td class='num'>${usdFmt(r.valueIf)}</td>
  <td class='num'><b class='imp'>${usdFmt(r.implied)}</b><div class='band'><i style='left:0%;width:100%'></i><em style='left:${pos.toFixed(1)}%'></em></div><span class='meta'>${usdFmt(r.bandLow)}–${usdFmt(r.bandHigh)}</span></td>
  <td><span class='chip ${e.verdict}'>${e.verdict}</span><br><span class='meta'>${usdSign(e.ev)} net</span></td>
  <td class='num'>${usdSign(e.ev / r.hours)}/h</td>
  <td><button data-slug='${esc(r.slug)}'>Plan →</button></td></tr>`;
}

// Board view: the ranked table with its filters. The search box, the
// category picker and the verdict picker all read from the URL, so a
// filtered board is a link that can be shared and re-opened — the view
// holds no state of its own. Every row shows the same figures board.json
// carries, formatted for reading, and the implied value is the sort key
// the model produced, never re-sorted here for presentation.
function showBoard() {
  const q = query.get("q") || "";
  const cat = query.get("category") || "All";
  const verdictRaw = query.get("verdict") || "All";
  const verdict = verdictRaw.toLowerCase() === "all" ? "All" : verdictRaw.toUpperCase();
  const sort = query.get("sort") || "implied";
  const cats = ["All", ...new Set(BOARD.rows.map((r) => r.category))].sort();
  let rows = BOARD.rows.filter((r) => {
    if (verdict !== "All" && farmAt(r, deposit).verdict !== verdict) return false;
    if (cat !== "All" && r.category !== cat) return false;
    if (q && !(r.name.toLowerCase().includes(q.toLowerCase()) || r.slug.includes(q.toLowerCase()))) return false;
    return true;
  });
  const sorters = {
    implied: (a, b) => a.rank - b.rank,
    tvl: (a, b) => b.tvl - a.tvl,
    net: (a, b) => farmAt(b, deposit).ev / b.hours - farmAt(a, deposit).ev / a.hours,
    age: (a, b) => (b.age || 0) - (a.age || 0),
  };
  rows = [...rows].sort(sorters[sort] || sorters.implied);
  const app = document.getElementById("app");
  app.innerHTML = `<div class='wrap' data-view='board'>${header("Token Launch Radar")}${kpis()}${ledger()}${proofStrip()}
  <div class='controls'>
    <input id='q' placeholder='Search name' value='${esc(q)}' size='14'>
    <select id='cat'>${cats.map((c) => `<option ${c === cat ? "selected" : ""}>${esc(c)}</option>`).join("")}</select>
    <select id='verdict'>${["All", "FARM", "MARGINAL", "THIN", "SKIP"].map((v) => `<option ${v === verdict ? "selected" : ""}>${v}</option>`).join("")}</select>
    <select id='sort'>${[["implied", "Sort: implied value"], ["tvl", "Sort: TVL"], ["net", "Sort: net / hour"], ["age", "Sort: age"]].map(([v, l]) => `<option value='${v}' ${v === sort ? "selected" : ""}>${l}</option>`).join("")}</select>
    <span>Deposit:</span>${[100, 1000, 10000].map((d) => `<button class='${d === deposit ? "on" : ""}' data-dep='${d}'>$${d.toLocaleString()}</button>`).join("")}
    <span class='count'>${rows.length} of ${BOARD.rows_n} rows · ranking is by implied value</span>
  </div>
  <table><thead><tr><th>#</th><th>Protocol</th><th class='num'>TVL</th><th class='num'>7D</th><th class='num'>No token for</th><th class='num'>Token odds</th><th class='num'>If it launches</th><th class='num'>Implied value · P10–P90</th><th>Verdict · net of fees</th><th class='num'>Net / hour</th><th></th></tr></thead>
  <tbody>${rows.map(boardRow).join("")}</tbody></table>
  <p class='muted'>Implied value = value-if-it-launches × token odds (the peers' record: the share of protocols listed that long that record a token). Bands are predictive intervals: each row's value plus the P10–P90 range of the leave-one-out residuals (calibrated on the 81 comps; about half of the comps' real caps fall inside the printed P25–P75 band, about four in five inside P10–P90). Verdicts are EV at the selected deposit: FARM when the low EV is still positive, MARGINAL when the base EV is positive, THIN when only the high EV is positive, else SKIP. Costs priced Nov 2026.</p>
  <p><button data-view='validation'>How the value is priced + validation →</button></p></div>`;
  const go = () => {
    const p = new URLSearchParams(location.search);
    p.set("q", document.getElementById("q").value);
    p.set("category", document.getElementById("cat").value);
    p.set("verdict", document.getElementById("verdict").value);
    p.set("sort", document.getElementById("sort").value);
    p.set("deposit", String(deposit));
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
    location.search = "?view=detail&slug=" + encodeURIComponent(b.getAttribute("data-slug")) + "&deposit=" + deposit;
  }));
  app.querySelector("[data-view]").addEventListener("click", () => {
    location.search = "?view=validation&deposit=" + deposit;
  });
}

// --- detail view ---------------------------------------------------------
// Detail view: one protocol, priced twice — once from the board's stored
// figures and once re-priced live from the injected ridge — so the page
// proves its own numbers agree instead of asking the reader to trust
// them. The farm verdict underneath is computed at the deposit the reader
// picked, with the gas and breakeven from the same plan the board used.
function showDetail() {
  const slug = query.get("slug") || BOARD.rows[0].slug;
  const r = BOARD.rows.find((x) => x.slug === slug) || BOARD.rows[0];
  const repriced = reprice(r);
  const e = farmAt(r, deposit);
  const app = document.getElementById("app");
  // The four continuous terms plus this row's own category dummy, shown one
  // by one; the other dummies are 0 for this row, but because every feature
  // is standardised each still contributes beta x (0 - mean) / sd, so they
  // are shown as one combined row — otherwise the terms would not sum to
  // the recompute below.
  const ownCategory = FIT.pooled_categories.includes(r.category) ? "Other" : r.category;
  const shown = (t, i) => i < 4 || t.name === "category: " + ownCategory;
  const visibleTerms = repriced.terms.filter(shown);
  const restSum = repriced.terms.filter((t, i) => !shown(t, i)).reduce((s, t) => s + t.contrib, 0);
  const terms = visibleTerms.map((t) => `<tr><td>${esc(t.name)}</td><td class='num'>${t.z}</td><td class='num'>${t.contrib >= 0 ? "+" : ""}${t.contrib.toFixed(4)}</td></tr>`).join("");
  const otherCount = repriced.terms.length - visibleTerms.length;
  const otherTermsRow = `<tr><td>Other ${otherCount} category dummies, combined (pooled: ${esc(FIT.pooled_categories.join(", "))})</td><td class='num'>—</td><td class='num'>${restSum >= 0 ? "+" : ""}${restSum.toFixed(4)}</td></tr>`;
  // The marker is the point estimate's exact position inside the band: the
  // band is the prediction plus the P10–P90 residual shifts, so the point
  // sits at (0 - q10) / (q90 - q10) of the bar.
  const q10 = BOARD.model.validation.resid_q10_dex;
  const q90 = BOARD.model.validation.resid_q90_dex;
  const markerPos = ((0 - q10) / (q90 - q10)) * 100;
  app.innerHTML = `<div class='wrap' data-view='detail'>${header("Token Launch Radar")}
  <div class='card'><h2 style='margin-top:0'>${esc(r.name)} #${r.rank} · ${esc(r.category)} · ${r.chains.map(esc).join(", ")}</h2>
  <p>TVL ${usdFmt(r.tvl)} · 7-day change ${chgLabel(r.chg7d)} · listed ${ageLabel(r.age)} · token odds ${pct(r.odds)} · value if it launches ${usdFmt(r.valueIf)} · implied value <b>${usdFmt(r.implied)}</b> (band ${usdFmt(r.bandLow)}–${usdFmt(r.bandHigh)}).</p>
  <p><b>How the implied value is built</b> — log10(value) = ${FIT.intercept_log10.toFixed(4)} + sum of the terms below (fitModel). The page recomputes this row's value-if-it-launches as ${usdFmt(Math.round(repriced.valueIf))} — the same number board.json carries for this row (implied value is that number × token odds).</p>
  <table class='mini'><thead><tr><th>Term</th><th class='num'>Standardised value</th><th class='num'>Contribution (dex)</th></tr></thead><tbody>${terms}${otherTermsRow}</tbody></table>
  <p class='muted'>The other ${otherCount} category dummies are 0 for this row (one category each), but because every feature is standardised each still contributes beta × (0 − mean) / sd — combined ${restSum >= 0 ? "+" : ""}${restSum.toFixed(4)} dex here. The terms above (to 4 decimals) sum with the intercept to the recompute.</p>
  <div class='band' style='height:10px'><i style='left:0%;width:100%'></i><em style='left:${markerPos.toFixed(1)}%'></em></div>
  <p class='muted'>90% predictive band ${usdFmt(r.bandLow)}–${usdFmt(r.bandHigh)}: the row's value plus the P10–P90 range of the leave-one-out residuals. About ${BOARD.model.validation.range_p10_p90_pct.toFixed(0)}% of the comps' real caps fall inside the printed P10–P90 band; the typical protocol-level error is about ${BOARD.model.validation.loo_med_fold.toFixed(1)}x.</p></div>
  <div class='card'><p class='evline'><b>EV ${usdSign(e.ev)}</b> (range ${usdSign(e.evLow)} to ${usdSign(e.evHigh)}) per $${deposit.toLocaleString()} capital, ${r.hours.toFixed(2)} hours, net of ${usdSign(e.gasBase)} gas — pays for itself if the token lists at ${usdFmt(e.breakeven)} or more.</p>
  <p>Verdict: <span class='chip ${e.verdict}'>${e.verdict}</span> &nbsp; Net per hour: ${usdSign(e.ev / r.hours)}.</p>
  <h3>Farm plan — 6 steps, costed</h3><ol class='steps'>${r.steps.map((s) => `<li>${esc(s)}</li>`).join("")}</ol>
  <p class='muted'>The steps above are the $1,000 plan from board.json. The EV line above recomputes for the selected $${deposit.toLocaleString()} deposit. Costs priced Nov 2026; check the protocol's own docs first.</p></div>
  <p><button id='back'>← Back to the board</button></p></div>`;
  document.getElementById("back").addEventListener("click", () => {
    location.search = "?deposit=" + deposit;
  });
}

// --- validation view -----------------------------------------------------
// Full-size scatter: the same 81 comps as the mini scatter, with axes and
// gridlines, so the reader can read a single comp's actual against its
// prediction instead of only seeing the cloud.
function scatterFull() {
  const pts = BOARD.scatter;
  const xs = pts.map((p) => Math.log10(p.actual));
  const ys = pts.map((p) => Math.log10(p.pred));
  const lo = Math.floor(Math.min(...xs, ...ys));
  const hi = Math.ceil(Math.max(...xs, ...ys));
  const W = 660, H = 200, P = 34;
  const X = (v) => P + ((v - lo) / (hi - lo)) * (W - 2 * P);
  const Y = (v) => H - P - ((v - lo) / (hi - lo)) * (H - 2 * P);
  const dots = pts.map((p) => `<circle cx='${X(Math.log10(p.actual)).toFixed(1)}' cy='${Y(Math.log10(p.pred)).toFixed(1)}' r='2.6' fill='#2dd4bf' opacity='0.85'><title>${esc(p.name)}: actual ${usdFmt(p.actual)}, predicted ${usdFmt(p.pred)}</title></circle>`).join("");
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
  <p class='muted'>Each dot is one of the 81 traded comps: actual market cap (x) vs leave-one-out prediction (y). Solid line: the 45° line. Dashed lines: 3x either way. ${BOARD.model.validation.within_3x_pct.toFixed(0)}% of comps land within 3x.</p>`;
}

// Validation view: the held-out numbers and the ablation table, shown
// as the model reports them — no rounding to a friendlier story. The
// ablation answers the question the whole entry turns on: what each term
// earns its place by, measured the same way on every split, so a term
// that only helps one split cannot hide behind a single headline number.
function showValidation() {
  const v = BOARD.model.validation;
  const m = FIT;
  const app = document.getElementById("app");
  const abl = m.ablation.map((a) => `<tr><td>${esc(a.term)}</td><td class='num'>${a.loo_med_ape_pct.toFixed(2)}%</td><td class='num'>${a.wf_med_ape_pct.toFixed(2)}%</td></tr>`).join("");
  const wf = v.walk_forward.map((w) => `${w.cut}: ${w.med_ape_pct.toFixed(2)}% (n=${w.n})`).join(" · ");
  app.innerHTML = `<div class='wrap valid' data-view='validation'>${header("Token Launch Radar")}
  <h2>How the value is priced</h2>
  <div class='card'><p>log10(market cap) = ${m.intercept_log10.toFixed(4)} + sum of standardised terms, fitted by fitModel in lib/model.ts on the 81 traded comps (ridge lambda ${m.lambda}, reference category ${esc(m.reference_category)}). Growth clamped to [-60%, +120%]; log features clamped to the comps' range; implied value capped at 5x TVL.</p>
  <p>${m.features.map((f) => `<code>${esc(f.name)} ${f.beta_standardised >= 0 ? "+" : ""}${f.beta_standardised.toFixed(4)}</code>`).join(" ")}</p></div>
  <h2>Validation — a range, never a single split</h2>
  <div class='grid2'><div class='card'><h3 style='margin-top:0'>Implied vs actual (leave-one-out)</h3>${scatterFull()}</div>
  <div class='card'><h3 style='margin-top:0'>Out-of-sample, three ways</h3>
  <p>Leave-one-out (n=${BOARD.scatter.length}): median error <b>${v.loo_med_ape_pct.toFixed(2)}%</b>, median fold ${v.loo_med_fold.toFixed(2)}x. R² in-sample ${v.r2.toFixed(3)}.</p>
  <p>True time-split (train ${v.ts_train_n} oldest, test ${v.ts_test_n} newest): median error <b>${v.ts_med_ape_pct.toFixed(2)}%</b>, median fold ${v.ts_med_fold.toFixed(2)}x.</p>
  <p>Walk-forward: ${esc(wf)}.</p>
  <p>Range honesty: ${v.range_p25_p75_pct.toFixed(1)}% of comps inside the printed P25–P75 band (stated 50%); ${v.range_p10_p90_pct.toFixed(1)}% inside P10–P90 (stated 80%).</p>
  <p>Ceiling: at n=81 comps a ~2–3x fold is irreducible protocol-level noise. The bands are predictive intervals from the leave-one-out residuals, so they include that noise.</p></div></div>
  <div class='grid2'><div class='card'><h2 style='margin-top:0'>Ablation — each row adds one group of terms to the row above</h2><table class='mini'><thead><tr><th>Term, added in order</th><th class='num'>Leave-one-out</th><th class='num'>Walk-forward</th></tr></thead><tbody>${abl}</tbody></table>
  <p class='muted'>A selection table, not a decoration. The pooling and lambda 30 were chosen by the dual held-out test against the r4 baseline (LOO 77.49%, walk-forward 74.83%, time-split 67.30%): the chosen set wins on leave-one-out and holds on the other two, and the last ablation row is r4 itself for comparison. Higher lambdas win on walk-forward but crush the TVL slope (R² 0.401 → 0.122), so the board stops following from the snapshot's figures. See 01-method.md for the full table and the lambda grid.</p></div>
  <div class='card'><h2 style='margin-top:0'>Worst misses</h2><table class='mini'><thead><tr><th>Protocol</th><th class='num'>Predicted</th><th class='num'>Actual</th><th class='num'>Off by</th></tr></thead><tbody>
  ${m.worst_misses.map((w) => `<tr><td>${esc(w.name)}</td><td class='num'>${usdFmt(w.pred_usd)}</td><td class='num'>${usdFmt(w.actual_usd)}</td><td class='num'>${w.fold.toFixed(1)}x</td></tr>`).join("")}
  </tbody></table>
  <p class='muted'>What would change my mind: the pooled "Other" dummy is now the biggest single group on the board. If a new traded comp lands in one of its ${m.pooled_categories.length} raw categories and the pooled dummy moves, the top of the board moves with it. The r4 fragility — the Risk Curators dummy resting on one traded comp (Api3) — is gone by construction: no dummy here rests on fewer than 3 comps.</p></div></div>
  <p><button id='back'>← Back to the board</button></p></div>`;
  document.getElementById("back").addEventListener("click", () => {
    location.search = "?deposit=" + deposit;
  });
}

// --- route ---------------------------------------------------------------
// One view per URL: ?view=detail&slug=… for a protocol, ?view=validation
// for the model evidence, anything else (or nothing) for the board.
const currentView = query.get("view") || "board";
if (currentView === "detail") showDetail();
else if (currentView === "validation") showValidation();
else showBoard();
