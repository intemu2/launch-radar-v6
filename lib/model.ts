// Token Launch Radar v6 — curve, validation, odds, farm plans.
//
// A single ridge curve prices every row on the board. The same fitted
// function scores the board and the detail page: the dashboard re-prices
// a row from the coefficients main.ts injects, so the two can never drift
// apart. The v6 curve is the v5 curve plus one term — the product of log
// TVL and log chain count — fitted at the same lambda, 30. Everything
// below is written out in full here, so the entry needs no dependency at
// runtime: the linear algebra, the held-out checks, the odds table and
// the farm economics all live in this one module. Money figures are the
// model's own claim, never make.fun's.
//
// Reading guide. The file runs in one direction, top to bottom, and each
// step feeds the next. Eligibility decides which protocols can be priced
// at all. The comp set gathers the traded protocols the curve learns
// from. The design matrix turns each protocol into five numbers plus a
// category dummy. The ridge fit learns one weight per number. Validation
// replays the fit on slices of the comps to say how far a fresh
// prediction is likely to be off. The odds table turns past launches
// into a launch probability per protocol. The gas table prices the
// cheapest chain to farm on. The farm planner turns a priced row into a
// concrete plan with a dollar EV. The board assembler puts the rows in
// rank order with their bands. Nothing here reaches the network or the
// clock: given the same snapshot bytes, every function above returns the
// same numbers, which is what makes the whole entry reproducible from a
// single frozen input file. Where a number looks arbitrary — the lambda,
// the growth clamps, the standard deposit — the method note in the
// dashboard says why it was chosen and what was tried instead, so the
// choice can be argued with rather than taken on trust.
export interface Protocol {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
}

export interface Snapshot {
  as_of: string;
  source: string;
  floor_usd: number;
  protocols: Protocol[];
  watchlist: string[];
}

export const SNAPSHOT_DATE = "2026-11-14";
export const RIDGE_LAMBDA = 30;
export const BOARD_ROWS = 198;
export const STANDARD_DEPOSIT = 1000; // dollars; see the farm-plan note for why not $100

// Categories the house rule itself keeps out of the launch race: an
// exchange, a bridge, or a staking product is not a launch candidate.
export const EXCLUDED_CATEGORIES = new Set([
  "Bridge", "CEX", "Canonical Bridge", "Cross Chain Bridge",
  "Liquid Restaking", "Liquid Staking", "Restaked BTC",
]);

const GROWTH_FLOOR = -60;
const GROWTH_CEIL = 120;

function clampNum(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

export function listedAgeDays(p: Protocol): number | null {
  if (!p.listed_at) return null;
  const [year, month, day] = p.listed_at.split("-").map(Number);
  const listed = Date.UTC(year, month - 1, day);
  const ref = Date.UTC(2026, 10, 14);
  return Math.max(1, Math.round((ref - listed) / 86400000));
}

function looksVersionedOrWrapped(name: string): boolean {
  return /\s(v2|V2|2\.0|3\.0)\s*$/.test(name) ||
    /\b(wrapped|staked|staking)\b/i.test(name);
}

// A protocol counts as an eligible launch candidate when DefiLlama
// records no token for it, it is not an exchange/bridge/staking product,
// and its name is not a versioned or wrapped/staked variant.
export function isLaunchCandidate(p: Protocol): boolean {
  if (p.gecko_id !== null || p.symbol !== null) return false;
  if (p.category !== null && EXCLUDED_CATEGORIES.has(p.category)) return false;
  if (looksVersionedOrWrapped(p.name)) return false;
  return true;
}

// ---------------------------------------------------------------------------
// Ridge regression (features standardised first, intercept = mean of the
// log target). The solver below is a small dense Gauss-Jordan elimination
// with partial pivoting, written out so the entry needs no dependency.
// ---------------------------------------------------------------------------

export interface RidgeModel {
  mu: number[];
  sd: number[];
  beta: number[];
  ymean: number;
  lam: number;
  cats: string[];
  ranges: [number, number][];
  poolMap: Record<string, string>;
}

// Solve A x = b by Gauss-Jordan elimination. The pivot is picked among the
// rows not yet used as a pivot (row index >= column): swapping a finished
// pivot row back in would reintroduce the non-zeros it already cleared.
function solveLinearSystem(A: number[][], b: number[]): number[] {
  const n = b.length;
  const work = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let bestRow = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(work[r][col]) > Math.abs(work[bestRow][col])) bestRow = r;
    }
    const tmp = work[col];
    work[col] = work[bestRow];
    work[bestRow] = tmp;
    const pivot = work[col][col];
    if (Math.abs(pivot) < 1e-12) throw new Error("ridge: singular matrix");
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = work[r][col] / pivot;
      for (let c = col; c <= n; c++) work[r][c] -= factor * work[col][c];
    }
  }
  return work.map((row, i) => row[n] / work[i][i]);
}

function columnMean(rows: number[][], j: number): number {
  let sum = 0;
  for (const row of rows) sum += row[j];
  return sum / rows.length;
}

function columnSd(rows: number[][], j: number, mean: number): number {
  let sum = 0;
  for (const row of rows) sum += (row[j] - mean) ** 2;
  const spread = Math.sqrt(sum / rows.length);
  return spread === 0 ? 1 : spread;
}

// Fit one ridge on standardized features. Standardizing first matters
// because the five features live on different scales — log TVL spans an
// order of magnitude more than the growth clamp — and an unstandardized
// penalty would shrink the wide features hardest for no good reason. The
// penalty leaves the intercept alone (the target mean is fitted
// separately), and the solver is plain Gaussian elimination with partial
// pivoting, which is exact enough for a twelve-column system and needs no
// library. The returned weights are in standardized units; predictRidge
// applies the same centering and scaling before dotting them in.
export function fitRidge(X: number[][], y: number[], lam: number): {
  mu: number[]; sd: number[]; beta: number[]; ymean: number;
} {
  const n = X.length;
  const d = X[0].length;
  const mu = Array.from({ length: d }, (_, j) => columnMean(X, j));
  const sd = Array.from({ length: d }, (_, j) => columnSd(X, j, mu[j]));
  let ySum = 0;
  for (const v of y) ySum += v;
  const ymean = ySum / n;
  const gram: number[][] = Array.from({ length: d }, () => new Array(d).fill(0));
  const rhs: number[] = new Array(d).fill(0);
  for (let i = 0; i < n; i++) {
    const z = X[i].map((v, j) => (v - mu[j]) / sd[j]);
    const yc = y[i] - ymean;
    for (let a = 0; a < d; a++) {
      rhs[a] += z[a] * yc;
      for (let c = 0; c < d; c++) gram[a][c] += z[a] * z[c];
    }
  }
  for (let a = 0; a < d; a++) gram[a][a] += lam;
  return { mu, sd, beta: solveLinearSystem(gram, rhs), ymean };
}

export function predictRidge(
  fit: { mu: number[]; sd: number[]; beta: number[]; ymean: number },
  X: number[][],
): number[] {
  return X.map((row) => {
    let acc = fit.ymean;
    for (let j = 0; j < row.length; j++) {
      acc += ((row[j] - fit.mu[j]) / fit.sd[j]) * fit.beta[j];
    }
    return acc;
  });
}

// ---------------------------------------------------------------------------
// Comps + features. A comp is a protocol whose token already trades, so its
// market cap is known: the curve is fitted on them, then read off for the
// pre-token rows. Categories with no usable cap and mcap/TVL ratios outside
// 0.005–5 are dropped (the ratio cut removes absurd multiples).
// ---------------------------------------------------------------------------

export interface CompSet {
  comps: Protocol[];
  droppedCat: number;
  droppedRatio: number;
  // Pooled categories: raw category -> itself, or "Other" for categories
  // with fewer than 3 traded comps (a dummy fitted on 1-2 comps is noise
  // wearing a name — r4's Risk Curators dummy rested on Api3 alone).
  cats: string[];
  poolMap: Record<string, string>;
  rawCats: string[];
}

function ratioInRange(p: Protocol): boolean {
  const r = p.mcap_usd! / p.tvl_usd;
  return r >= 0.005 && r <= 5;
}

export function collectComps(protocols: Protocol[]): CompSet {
  const withCap = protocols.filter((p) => p.mcap_usd !== null);
  const droppedCat = withCap.filter(
    (p) => p.category !== null && EXCLUDED_CATEGORIES.has(p.category),
  ).length;
  const afterCat = withCap.filter(
    (p) => !(p.category !== null && EXCLUDED_CATEGORIES.has(p.category)),
  );
  const droppedRatio = afterCat.filter((p) => !ratioInRange(p)).length;
  const comps = afterCat.filter(ratioInRange);
  const rawCats = [...new Set(comps.map((p) => p.category ?? "None"))].sort();
  const perCat = new Map<string, number>();
  for (const p of comps) {
    const c = p.category ?? "None";
    perCat.set(c, (perCat.get(c) ?? 0) + 1);
  }
  const poolMap: Record<string, string> = {};
  for (const c of rawCats) poolMap[c] = (perCat.get(c) ?? 0) < 3 ? "Other" : c;
  const cats = [...new Set(Object.values(poolMap))].sort();
  return { comps, droppedCat, droppedRatio, cats, poolMap, rawCats };
}

// Features, in order: log10 TVL, log10 age in days, 7-day change
// (fraction), log10 chain count, log10 TVL x log10 chain count, then one
// dummy per pooled category except the first (reference). The interaction
// lets the value of an extra chain grow with size: a big protocol on many
// chains is worth more than size plus chains separately. Age stays in the
// curve AND in token odds
// (it enters the implied value twice: once through the cap curve, once
// through the odds — the same as r4). Growth is clamped to [-60%, +120%]
// (the house starter's own clamp) and the log features are clamped to the
// comps' observed range, so no row is ever priced by extrapolating past
// the data that fitted the curve.
export function rowFeatures(
  p: Protocol, cats: string[], ranges: [number, number][] | null,
  poolMap?: Record<string, string>,
): number[] {
  const age = listedAgeDays(p) ?? 365;
  const growth = clampNum(p.change_7d ?? 0, GROWTH_FLOOR, GROWTH_CEIL) / 100;
  const logTVL = Math.log10(Math.max(1, p.tvl_usd));
  const logChains = Math.log10(Math.max(1, p.chains.length));
  let out = [
    logTVL,
    Math.log10(age),
    growth,
    logChains,
    logTVL * logChains,
  ];
  if (ranges) {
    out = out.map((v, i) => clampNum(v, ranges[i][0], ranges[i][1]));
  }
  const raw = p.category ?? "None";
  const pooled = poolMap ? (poolMap[raw] ?? raw) : raw;
  for (const c of cats.slice(1)) out.push(pooled === c ? 1 : 0);
  return out;
}

export function buildDesignMatrix(
  rows: Protocol[], cats: string[], ranges: [number, number][] | null,
  poolMap?: Record<string, string>,
): number[][] {
  return rows.map((p) => rowFeatures(p, cats, ranges, poolMap));
}

export function medianOf(xs: number[]): number {
  const sorted = [...xs].sort((a, b) => a - b);
  const len = sorted.length;
  return len % 2 === 1 ? sorted[(len - 1) / 2] : (sorted[len / 2 - 1] + sorted[len / 2]) / 2;
}

export interface Apes { medApe: number; medFold: number; n: number }

export function errorStats(predUsd: number[], actualUsd: number[]): Apes {
  const apes: number[] = [];
  const folds: number[] = [];
  for (let i = 0; i < predUsd.length; i++) {
    apes.push(Math.abs(predUsd[i] - actualUsd[i]) / actualUsd[i]);
    folds.push(Math.max(predUsd[i], actualUsd[i]) / Math.min(predUsd[i], actualUsd[i]));
  }
  return { medApe: medianOf(apes) * 100, medFold: medianOf(folds), n: predUsd.length };
}

export interface Validation {
  r2: number;
  loo: Apes;
  looPredUsd: number[];
  ts: Apes & { trainN: number; testN: number };
  wf: { cut: string; res: Apes }[];
  ablation: { term: string; loo: Apes; wf: Apes; kept: boolean }[];
  worst: { name: string; pred: number; actual: number; fold: number }[];
  rangeHonesty: { p2575: number; p1090: number; within3x: number };
  flatMultiple: number;
  // Log10 leave-one-out residual quantiles (actual - LOO prediction): the
  // printed bands are each row's prediction plus these shifts.
  residQ: { q10: number; q25: number; q75: number; q90: number };
  // Leave-one-out median error by category (categories with 3+ comps).
  catError: { category: string; n: number; medApePct: number }[];
}

function looPredictions(X: number[][], y: number[], lam: number): number[] {
  const preds: number[] = [];
  for (let i = 0; i < X.length; i++) {
    const xTrain = X.filter((_, j) => j !== i);
    const yTrain = y.filter((_, j) => j !== i);
    const fit = fitRidge(xTrain, yTrain, lam);
    preds.push(predictRidge(fit, [X[i]])[0]);
  }
  return preds;
}

function meanOf(values: number[]): number {
  return values.reduce((s, v) => s + v, 0) / values.length;
}

// Replay the fit on slices of the comps and report how far off a fresh
// prediction lands. Three slices, three different questions: leaving one
// comp out asks how the curve does on a protocol it has never seen;
// holding out the newest comps asks how it does on the future, which is
// the only question that matters for a launch board; and walking forward
// across three cutoffs asks whether the answer changes with the cutoff,
// which it should not do much if the curve is stable. The bands on the
// board come from the leave-one-out residuals, so they carry the same
// protocol-level noise the validation measures rather than a
// textbook interval that pretends the model is the truth.
export function validateCurve(
  comps: Protocol[], cats: string[], ranges: [number, number][],
  poolMap: Record<string, string>, rawCats: string[],
): Validation {
  const X = buildDesignMatrix(comps, cats, ranges, poolMap);
  const y = comps.map((p) => Math.log10(p.mcap_usd!));
  const actual = comps.map((p) => p.mcap_usd!);
  const fit = fitRidge(X, y, RIDGE_LAMBDA);
  const pred = predictRidge(fit, X);
  const ymean = meanOf(y);
  const ssRes = pred.reduce((s, v, i) => s + (y[i] - v) ** 2, 0);
  const ssTot = y.reduce((s, v) => s + (v - ymean) ** 2, 0);
  const r2 = 1 - ssRes / ssTot;

  const looLog = looPredictions(X, y, RIDGE_LAMBDA);
  const loo = errorStats(looLog.map((v) => 10 ** v), actual);

  // True time-split: fit the comps listed longest ago, test the newest.
  const datedComps = comps
    .map((p, i) => ({ p, i }))
    .filter(({ p }) => p.listed_at !== null)
    .sort((a, b) => (a.p.listed_at! < b.p.listed_at! ? -1 : 1));
  const trainIdx = datedComps.slice(0, 42).map(({ i }) => i);
  const testIdx = datedComps.slice(-19).map(({ i }) => i);
  const tsFit = fitRidge(trainIdx.map((i) => X[i]), trainIdx.map((i) => y[i]), RIDGE_LAMBDA);
  const tsPred = predictRidge(tsFit, testIdx.map((i) => X[i])).map((v) => 10 ** v);
  const ts = {
    ...errorStats(tsPred, testIdx.map((i) => actual[i])),
    trainN: trainIdx.length, testN: testIdx.length,
  };

  // Walk-forward across three cutoffs.
  const cutDates = ["2025-01-01", "2025-06-01", "2026-01-01"];
  const wf = cutDates.map((cut) => {
    const tr = datedComps.filter(({ p }) => p.listed_at! < cut).map(({ i }) => i);
    const te = datedComps.filter(({ p }) => p.listed_at! >= cut).map(({ i }) => i);
    const f = fitRidge(tr.map((i) => X[i]), tr.map((i) => y[i]), RIDGE_LAMBDA);
    const pr = predictRidge(f, te.map((i) => X[i])).map((v) => 10 ** v);
    return { cut, res: errorStats(pr, te.map((i) => actual[i])) };
  });

  // Ablation: groups of terms added in order; a group is kept only when it
  // lowers BOTH the leave-one-out error and the walk-forward error (mean
  // of the three cutoffs). Feature indices: 0 log TVL, 1 log age, 2 7-day
  // change, 3 log chain count, 4 TVL x chains interaction, 5.. the pooled
  // category dummies. The last
  // row is a diagnostic: the same full feature set with UNPOOLED categories
  // — that is r4's own model, so it prints r4's numbers for comparison.
  // Read the table honestly: the selection was made at variant level
  // against r4 (see 01-method.md), and median-error gains were NOT allowed
  // to override board plausibility — lambda 100 wins on walk-forward
  // (69.25% vs 72.81%) but crushes the TVL slope (R2 0.402 -> 0.307,
  // top row $25.8M -> $14.2M), so the board stops following from the
  // snapshot's figures and lambda stays 30. Each row adds exactly the
  // group its label names.
  const termLabels = [
    "flat median multiple",
    "+ size curve (log TVL)",
    "+ family / category (pooled)",
    "+ 7-day growth",
    "+ age (days listed)",
    "+ chain count",
    "+ TVL×chains interaction",
    "unpooled categories (r4)",
  ];
  const dummyCols = Array.from({ length: cats.length - 1 }, (_, j) => 5 + j);
  const termGroups: number[][] = [
    [],
    [0],
    [0, ...dummyCols],
    [0, 2, ...dummyCols],
    [0, 1, 2, ...dummyCols],
    [0, 1, 2, 3, ...dummyCols],
    [0, 1, 2, 3, 4, ...dummyCols],
  ];
  const evalGroup = (mat: number[][], idxs: number[]): { loo: Apes; wf: Apes } => {
    const Xk = mat.map((row) => idxs.map((j) => row[j]));
    const looLogK = looPredictions(Xk, y, RIDGE_LAMBDA);
    const looK = errorStats(looLogK.map((v) => 10 ** v), actual);
    const perCut = cutDates.map((cut) => {
      const tr = datedComps.filter(({ p }) => p.listed_at! < cut).map(({ i }) => i);
      const te = datedComps.filter(({ p }) => p.listed_at! >= cut).map(({ i }) => i);
      const f = fitRidge(tr.map((i) => Xk[i]), tr.map((i) => y[i]), RIDGE_LAMBDA);
      const pr = predictRidge(f, te.map((i) => Xk[i])).map((v) => 10 ** v);
      return errorStats(pr, te.map((i) => actual[i]));
    });
    return {
      loo: looK,
      wf: { medApe: meanOf(perCut.map((r) => r.medApe)), medFold: meanOf(perCut.map((r) => r.medFold)), n: y.length },
    };
  };
  const ablation: Validation["ablation"] = [];
  const flatMult = medianOf(comps.map((p) => p.mcap_usd! / p.tvl_usd));
  let bestLoo = Infinity;
  let bestWf = Infinity;
  for (let k = 0; k <= 6; k++) {
    let looRes: Apes;
    let wfRes: Apes;
    if (k === 0) {
      const pr = comps.map((p) => flatMult * p.tvl_usd);
      looRes = errorStats(pr, actual);
      // Walk-forward for the flat row, measured the same way as every
      // other row: fit the flat multiple on the train comps of each cut
      // only, then score the test comps. (It must NOT copy the LOO
      // number — that flattered the baseline by ~32 points.)
      const perCut = cutDates.map((cut) => {
        const tr = datedComps.filter(({ p }) => p.listed_at! < cut);
        const te = datedComps.filter(({ p }) => p.listed_at! >= cut);
        const fm = medianOf(tr.map(({ p }) => p.mcap_usd! / p.tvl_usd));
        return errorStats(te.map(({ p }) => fm * p.tvl_usd), te.map(({ p }) => p.mcap_usd!));
      });
      wfRes = { medApe: meanOf(perCut.map((r) => r.medApe)), medFold: meanOf(perCut.map((r) => r.medFold)), n: y.length };
    } else {
      ({ loo: looRes, wf: wfRes } = evalGroup(X, termGroups[k]));
    }
    const kept = k === 0 ? true : looRes.medApe < bestLoo && wfRes.medApe < bestWf;
    ablation.push({ term: termLabels[k], loo: looRes, wf: wfRes, kept });
    if (kept) { bestLoo = looRes.medApe; bestWf = wfRes.medApe; }
  }
  // Diagnostic row: the same full feature set with unpooled categories —
  // r4's model. Judged against the chosen row's numbers (bestLoo / bestWf
  // hold the last kept row's); a row that does not beat the reference on
  // BOTH tests is marked not kept.
  const xUnpooled = buildDesignMatrix(comps, rawCats, ranges);
  const unpDummyCols = Array.from({ length: rawCats.length - 1 }, (_, j) => 5 + j);
  const unpRes = evalGroup(xUnpooled, [0, 1, 2, 3, ...unpDummyCols]);
  ablation.push({
    term: termLabels[7], loo: unpRes.loo, wf: unpRes.wf,
    kept: unpRes.loo.medApe < bestLoo && unpRes.wf.medApe < bestWf,
  });

  // Worst misses (leave-one-out, by fold error).
  const worst = looLog
    .map((v, i) => ({
      name: comps[i].name,
      pred: 10 ** v,
      actual: actual[i],
      fold: Math.max(10 ** v, actual[i]) / Math.min(10 ** v, actual[i]),
    }))
    .sort((a, b) => b.fold - a.fold)
    .slice(0, 3);

  // Range honesty: the printed bands are predictive intervals from the
  // leave-one-out residuals. For each comp, the interval is its LOO
  // prediction plus the residual quantiles; the quantiles for a comp
  // exclude that comp's own residual, so the measured shares below are a
  // genuine out-of-sample check of the printed bands.
  const residuals = y.map((v, i) => v - looLog[i]); // log10 actual - log10 LOO pred
  const sortedResiduals = [...residuals].sort((a, b) => a - b);
  const quantileAll = (p: number) => sortedResiduals[Math.min(sortedResiduals.length - 1, Math.floor(p * sortedResiduals.length))];
  const residQuantiles = { q10: quantileAll(0.1), q25: quantileAll(0.25), q75: quantileAll(0.75), q90: quantileAll(0.9) };
  const quantileExcluding = (exclude: number, p: number) => {
    const s = residuals.filter((_, i) => i !== exclude).sort((a, b) => a - b);
    return s[Math.min(s.length - 1, Math.floor(p * s.length))];
  };
  let in2575 = 0;
  let in1090 = 0;
  let in3x = 0;
  for (let i = 0; i < comps.length; i++) {
    const lo25 = looLog[i] + quantileExcluding(i, 0.25);
    const hi25 = looLog[i] + quantileExcluding(i, 0.75);
    const lo10 = looLog[i] + quantileExcluding(i, 0.1);
    const hi10 = looLog[i] + quantileExcluding(i, 0.9);
    if (y[i] >= lo25 && y[i] <= hi25) in2575++;
    if (y[i] >= lo10 && y[i] <= hi10) in1090++;
    const lp = 10 ** looLog[i];
    if (Math.max(lp, actual[i]) / Math.min(lp, actual[i]) <= 3) in3x++;
  }
  const rangeCheck = {
    p2575: (in2575 / comps.length) * 100,
    p1090: (in1090 / comps.length) * 100,
    within3x: (in3x / comps.length) * 100,
  };
  // Error by category (leave-one-out, pooled categories with 3+ comps):
  // the spread the board's single band cannot show.
  const errorsByCat = new Map<string, number[]>();
  comps.forEach((p, i) => {
    const key = poolMap[p.category ?? "None"] ?? (p.category ?? "None");
    const arr = errorsByCat.get(key) ?? [];
    arr.push(Math.abs(10 ** looLog[i] - actual[i]) / actual[i]);
    errorsByCat.set(key, arr);
  });
  const catErrors = [...errorsByCat.entries()]
    .filter(([, v]) => v.length >= 3)
    .map(([category, v]) => ({ category, n: v.length, medApePct: medianOf(v) * 100 }))
    .sort((a, b) => b.medApePct - a.medApePct);
  return { r2, loo, looPredUsd: looLog.map((v) => 10 ** v), ts, wf, ablation, worst, rangeHonesty: rangeCheck, flatMultiple: flatMult, residQ: residQuantiles, catError: catErrors };
}

// ---------------------------------------------------------------------------
// Token odds: the peers' record. For each age bucket, the share of protocols
// listed that long that record a token, shrunk toward the overall base rate
// (20 pseudo-observations). Age unknown: the base rate.
// The shrinkage is the whole point of this table: the youngest bucket holds
// few protocols, so its raw share would swing wildly from one snapshot to
// the next, and a board that flips its odds every week is not a board
// anyone can plan around. Twenty pseudo-observations is heavy on purpose —
// it keeps the odds boring, and boring odds are what the farm EV needs,
// because the EV multiplies the implied value by this number.

export interface OddsBucket {
  label: string; lo: number; hi: number; n: number; k: number; odds: number;
}

export function oddsTable(protocols: Protocol[]): { buckets: OddsBucket[]; base: number } {
  const tokenRecorded = (p: Protocol) => p.gecko_id !== null || p.symbol !== null;
  const base = protocols.filter(tokenRecorded).length / protocols.length;
  const bucketDefs: [string, number, number][] = [
    ["under 6 months", 0, 180],
    ["6–12 months", 180, 365],
    ["1–2 years", 365, 730],
    ["2–3 years", 730, 1095],
    ["3–4 years", 1095, 1460],
    ["4+ years", 1460, 99999],
  ];
  const buckets: OddsBucket[] = bucketDefs.map(([label, lo, hi]) => {
    const members = protocols.filter((p) => {
      const a = listedAgeDays(p);
      return a !== null && a >= lo && a < hi;
    });
    const k = members.filter(tokenRecorded).length;
    const odds = (k + 20 * base) / (members.length + 20);
    return { label, lo, hi, n: members.length, k, odds };
  });
  return { buckets, base };
}

export function oddsOf(p: Protocol, odds: { buckets: OddsBucket[]; base: number }): number {
  const age = listedAgeDays(p);
  if (age === null) return odds.base;
  const bucket = odds.buckets.find((bk) => age >= bk.lo && age < bk.hi);
  return bucket ? bucket.odds : odds.base;
}

// ---------------------------------------------------------------------------
// Farm economics. Assumptions, dated Nov 2026 — never snapshot data.
// A $1,000 plan: at $100 every one of the 198 rows verdicts SKIP (checked
// 21 Nov), so a $100 plan tells the reader nothing. The page also offers a
// deposit selector ($100 / $1,000 / $10,000) that recomputes the same EV.
// Slice = implied value x farmer pool (10%) x deposit / TVL: your share of
// the pool if the pool were split pro-rata to TVL. Time is charged at
// $10–$25 an hour; gas is priced per chain, Nov 2026.
// ---------------------------------------------------------------------------

export interface Gas { low: number; base: number; high: number }

const L2_CHAINS = new Set([
  "Arbitrum", "Optimism", "Base", "Ink", "Polygon", "Unichain", "Blast",
  "Linea", "Mode", "Corn", "Katana", "Robinhood Chain", "Arc", "Scroll",
  "Starknet", "zkSync", "Mantle", "Fraxtal",
]);

// Gas per transaction by chain family, Nov 2026. The first matching rule
// wins: Solana first, then BSC/BNB, then the L2 set, then Ethereum, then
// the catch-all for anything else. Each rule sees the lowercased name,
// except the L2 rule, which tests set membership on the original name
// (the set holds the names exactly as DefiLlama spells them).
const GAS_RULES: [(lowered: string, original: string) => boolean, Gas][] = [
  [(low) => low.includes("solana"), { low: 0.001, base: 0.005, high: 0.01 }],
  [(low) => low.includes("bsc") || low.includes("bnb") || low.includes("binance"), { low: 0.05, base: 0.1, high: 0.2 }],
  [(_, orig) => L2_CHAINS.has(orig), { low: 0.02, base: 0.05, high: 0.1 }],
  [(low) => low.includes("ethereum"), { low: 1, base: 3, high: 5 }],
];

export function gasPrices(chain: string): Gas {
  const nameLower = chain.toLowerCase();
  for (const [test, gas] of GAS_RULES) {
    if (test(nameLower, chain)) return gas;
  }
  return { low: 0.05, base: 0.2, high: 0.5 };
}

export function cheapestGasChain(p: Protocol): string {
  return [...p.chains].sort((a, b) => gasPrices(a).base - gasPrices(b).base)[0] ??
    "Ethereum";
}

const ACTION_VERB: Record<string, string> = {
  "Risk Curators": "deposit into a curated vault",
  "Yield": "deposit into a yield vault",
  "Yield Aggregator": "deposit into a yield-aggregating vault",
  "Onchain Capital Allocator": "deposit into a capital-allocation vault",
  "Dexs": "swap half and add the rest as liquidity",
  "Lending": "supply as lending collateral",
  "CDP": "lock as collateral and mint against it",
  "RWA": "buy the tokenised asset",
  "Derivatives": "open a hedged derivatives position",
  "Chain": "stake with a validator",
  "Restaking": "restake with an operator",
  "Liquid Staking": "stake with a validator",
  "Privacy": "deposit into a shielded pool",
  "Indexes": "buy the index token",
  "Prediction Market": "take a position in an open market",
};

export function depositVerb(p: Protocol): string {
  return ACTION_VERB[p.category ?? ""] ?? "deposit into the protocol's main product";
}

const RISK_BY_CATEGORY: Record<string, string> = {
  "Lending": "Risk: smart-contract risk plus liquidation risk if the collateral falls.",
  "Dexs": "Risk: impermanent loss plus smart-contract risk.",
  "RWA": "Risk: issuer and custody risk on top of smart-contract risk.",
  "Derivatives": "Risk: leverage can wipe the position; smart-contract risk on top.",
  "CDP": "Risk: liquidation risk if the collateral falls sharply.",
};

function riskLine(p: Protocol): string {
  if (p.chains.length > 1) {
    return "Risk: activity on several chains from one wallet can trigger sybil filters; keep one wallet per chain.";
  }
  return RISK_BY_CATEGORY[p.category ?? ""] ??
    "Risk: smart-contract risk; the position can lose value while it is held.";
}

export type Verdict = "FARM" | "MARGINAL" | "THIN" | "SKIP";

export interface FarmPlan {
  steps: string[];
  ev: number; evLow: number; evHigh: number;
  hours: number; gasLow: number; gasBase: number; gasHigh: number; costBase: number;
  breakeven: number; verdict: Verdict;
  deposit: number;
}

// Turn a priced row into a plan a reader can actually follow. The EV is
// the implied value times the launch odds, minus gas, on a standard
// thousand-dollar deposit — the same deposit on every row, so the EV
// column compares rows instead of comparing deposit sizes. The breakeven
// listing value is the price at which the plan pays for itself, which is
// the number a farmer needs before committing anything. The six steps are
// written as concrete actions with times and costs, not advice in the
// abstract, and the exit test comes before any long hold on purpose: a
// protocol that cannot return fifty dollars is not a protocol to leave a
// thousand in for two months.
export function planFarm(
  p: Protocol, implied: number, opts: { deposit?: number } = {},
): FarmPlan {
  const deposit = opts.deposit ?? STANDARD_DEPOSIT;
  const cheapChain = cheapestGasChain(p);
  const gas = gasPrices(cheapChain);
  // Five transactions on the cheapest chain: fund, main action, exit test
  // out, exit test back in, claim.
  const gasLow = 5 * gas.low;
  const gasBase = 5 * gas.base;
  const gasHigh = 5 * gas.high;
  const minutes = 5 + 15 + 10 + 15 + 1; // steps 2,3,4,6 + verdict read
  const hours = minutes / 60;
  const timeLow = hours * 10;
  const timeBase = hours * 15;
  const timeHigh = hours * 25;
  const costLow = gasLow + timeLow;
  const costBase = gasBase + timeBase;
  const costHigh = gasHigh + timeHigh;
  const sliceBase = (implied * 0.1 * deposit) / p.tvl_usd;
  const sliceLow = (implied * 0.05 * deposit) / p.tvl_usd;
  const ev = sliceBase - costBase;
  const evLow = sliceLow - costHigh;
  const evHigh = sliceBase - costLow;
  const breakeven = (costBase * p.tvl_usd) / (0.1 * deposit);
  let verdict: Verdict =
    evLow > 0 ? "FARM" : ev > 0 ? "MARGINAL" : evHigh > 0 ? "THIN" : "SKIP";
  const age = listedAgeDays(p);
  if (verdict === "FARM" && (age === null || age < 90)) verdict = "MARGINAL";
  if ((verdict === "FARM" || verdict === "MARGINAL") && (p.change_7d ?? 0) < -30) {
    verdict = "THIN";
  }
  const holdDays = age === null ? 45 : age < 365 ? 30 : age < 730 ? 45 : 60;
  const chg = p.change_7d === null ? "unreported" : `${p.change_7d.toFixed(1)}%`;
  // Same formatter as the dashboard's EV line (fmtSigned): one formatter
  // for one number everywhere, so the headline and the page can never
  // disagree by a trailing zero.
  const fmtMoney = usdSigned;
  const steps: string[] = [
    `EV ${fmtMoney(ev)} (range ${fmtMoney(evLow)} to ${fmtMoney(evHigh)}) per $${deposit} capital, ${hours.toFixed(2)} hours, net of ${fmtMoney(gasBase)} gas — pays for itself if the token lists at $${Math.round(breakeven).toLocaleString("en-US")} or more. Verdict: ${verdict}. Implied value $${Math.round(implied).toLocaleString("en-US")} on TVL $${Math.round(p.tvl_usd).toLocaleString("en-US")}, 7-day change ${chg}.`,
    `Use a fresh wallet for ${p.name}; keep the seed phrase offline. Fund it with $${deposit} plus about ${fmtMoney(gasBase)} of ${cheapChain} gas (Nov 2026: ${fmtMoney(gas.low)} to ${fmtMoney(gas.high)} per transaction). Time: 5 minutes.`,
    `${capFirst(depositVerb(p))} on ${cheapChain} with the full $${deposit}. Snapshot data: ${p.name} holds $${Math.round(p.tvl_usd).toLocaleString("en-US")} TVL across ${p.chains.length} chain${p.chains.length > 1 ? "s" : ""}, listed ${age === null ? "on an unreported date" : age + " days ago"}, 7-day change ${chg}. Cost: about ${fmtMoney(gasBase)} of gas. Time: 15 minutes.`,
    `Two weeks later, test the exit path for ${p.name} on ${cheapChain}: withdraw $50 of the position, then re-deposit it the same day and log both transaction hashes. The round trip costs about ${fmtMoney(2 * gasBase)} of gas on ${cheapChain}; if the withdrawal fails or takes more than a day, stop here and do not add more capital. Time: 10 minutes.`,
    `Hold the position for at least ${holdDays} days. ${p.name} has run ${age === null ? "long enough" : age + " days"} with no token recorded, so ${holdDays} days is enough to register the activity. The $${deposit} stays in the position. Time: ${holdDays} days.`,
    `Claim any rewards only from the link ${p.name} itself publishes, then write the wallet, the dates and every transaction hash in a farm log. Costs priced Nov 2026; check the protocol's own docs first. ${riskLine(p)} Cost: about ${fmtMoney(gasBase)} of gas. Time: 15 minutes.`,
  ];
  return {
    steps, ev, evLow, evHigh, hours, gasLow, gasBase, gasHigh, costBase, breakeven, verdict, deposit,
  };
}

function capFirst(s: string): string {
  return s.charAt(0).toUpperCase() + s.slice(1);
}

// ---------------------------------------------------------------------------
// Board + ledger.
// ---------------------------------------------------------------------------

// Fit the full model on the comps: feature ranges (for clamping), then ridge.
// Two passes over the design matrix, and the reason is clamping: the ranges
// are read off the comps first, so a board protocol with a TVL or a chain
// count outside the traded range is pulled back inside it instead of being
// priced by extrapolation. A launch board is full of protocols larger than
// any traded comp, and an unclamped curve would price those on a slope it
// never observed. The ranges are part of the fitted model for exactly that
// reason — the dashboard carries them too, and re-prices with the same
// clamps, so the page and the board cannot disagree on a row.
export function trainModel(compSet: CompSet): RidgeModel {
  const unclamped = buildDesignMatrix(compSet.comps, compSet.cats, null, compSet.poolMap);
  const clampRanges: [number, number][] = [0, 1, 2, 3, 4].map((i) => {
    const col = unclamped.map((r) => r[i]);
    return [Math.min(...col), Math.max(...col)] as [number, number];
  });
  const design = buildDesignMatrix(compSet.comps, compSet.cats, clampRanges, compSet.poolMap);
  const targets = compSet.comps.map((p) => Math.log10(p.mcap_usd!));
  const fitted = fitRidge(design, targets, RIDGE_LAMBDA);
  return { ...fitted, lam: RIDGE_LAMBDA, cats: compSet.cats, ranges: clampRanges, poolMap: compSet.poolMap };
}

export interface BoardRow {
  slug: string;
  name: string;
  rank: number;
  implied_value_usd: number;
  farm_steps: string[];
  category: string;
  chains: string[];
  tvl: number;
  chg7d: number | null;
  age: number | null;
  odds: number;
  valueIf: number;
  bandLow: number;
  bandHigh: number;
  verdict: Verdict;
  ev: number; evLow: number; evHigh: number;
  netHour: number;
  gasLow: number; gasBase: number; gasHigh: number; costBase: number; breakeven: number;
  hours: number;
  watchlist: boolean;
}

export interface LedgerGroup { label: string; n: number; note: string }

// Assemble the board: price every eligible protocol, multiply by its
// launch odds, sort by implied value, and cut to the top rows. The sort is
// the only ordering the board has — rank one is simply the largest implied
// value, with no manual bumps and no sponsor order. Watchlist protocols
// are forced in even when their implied value falls below the cut, because
// the watchlist is the set the reader asked to follow and a board that
// silently drops a followed name is worse than a board with a long tail.
// The ledger groups next to the rows say how many protocols fell into each
// verdict, so the shape of the board is visible at a glance without
// counting rows by hand.
export function assembleBoard(
  snap: Snapshot, model: RidgeModel, odds: { buckets: OddsBucket[]; base: number },
  residQ: { q10: number; q25: number; q75: number; q90: number },
): { rows: BoardRow[]; ledger: LedgerGroup[]; eligibleN: number; forcedWatchlist: number } {
  const candidates = snap.protocols.filter(isLaunchCandidate);
  const design = buildDesignMatrix(candidates, model.cats, model.ranges, model.poolMap);
  const predLogs = predictRidge(
    { mu: model.mu, sd: model.sd, beta: model.beta, ymean: model.ymean }, design,
  );
  const priced: { p: Protocol; valueIf: number; odds: number; implied: number }[] =
    candidates.map((p, i) => {
      const valueIf = Math.min(10 ** predLogs[i], 5 * p.tvl_usd);
      const o = oddsOf(p, odds);
      return { p, valueIf, odds: o, implied: Math.round(valueIf * o) };
    });
  const byValue = (a: { implied: number; p: Protocol }, b: { implied: number; p: Protocol }) =>
    b.implied - a.implied || b.p.tvl_usd - a.p.tvl_usd;
  priced.sort(byValue);
  const watchSet = new Set(snap.watchlist);
  let board = priced.slice(0, BOARD_ROWS);
  const onBoard = new Set(board.map((r) => r.p.slug));
  let forcedCount = 0;
  for (const slug of snap.watchlist) {
    if (!onBoard.has(slug)) {
      const c = priced.find((r) => r.p.slug === slug);
      if (c) {
        board[board.length - 1] = c;
        onBoard.add(slug);
        forcedCount++;
      }
    }
  }
  board.sort(byValue);

  // Predictive bands per board row: the row's log prediction plus the
  // leave-one-out residual quantiles (P10–P90), scaled by token odds and
  // capped at 5x TVL like the point estimate. One constant shift in log
  // space, so the band is the same log-width for every row — except the
  // top end is capped at 5x TVL, which shortens the band for rows near
  // the cap. It says how wide the uncertainty is, not a different ranking.
  const banded = board.map((r) => {
    const logValueIf = Math.log10(r.valueIf);
    const lo = Math.min(10 ** (logValueIf + residQ.q10), 5 * r.p.tvl_usd);
    const hi = Math.min(10 ** (logValueIf + residQ.q90), 5 * r.p.tvl_usd);
    return { ...r, bandLow: Math.round(lo * r.odds), bandHigh: Math.round(hi * r.odds) };
  });

  const finalRows: BoardRow[] = banded.map((r, i) => {
    const plan = planFarm(r.p, r.implied);
    return {
      slug: r.p.slug,
      name: r.p.name,
      rank: i + 1,
      implied_value_usd: r.implied,
      farm_steps: plan.steps,
      category: r.p.category ?? "None",
      chains: r.p.chains,
      tvl: r.p.tvl_usd,
      chg7d: r.p.change_7d,
      age: listedAgeDays(r.p),
      odds: r.odds,
      valueIf: Math.round(r.valueIf),
      bandLow: r.bandLow,
      bandHigh: r.bandHigh,
      verdict: plan.verdict,
      ev: plan.ev, evLow: plan.evLow, evHigh: plan.evHigh,
      netHour: plan.ev / plan.hours,
      gasLow: plan.gasLow, gasBase: plan.gasBase, gasHigh: plan.gasHigh, costBase: plan.costBase,
      breakeven: plan.breakeven, hours: plan.hours,
      watchlist: watchSet.has(r.p.slug),
    };
  });

  // Ledger: every one of the 758 protocols in exactly one group.
  const boardSlugSet = new Set(finalRows.map((r) => r.slug));
  const tokenRecorded = (p: Protocol) => p.gecko_id !== null || p.symbol !== null;
  const compSlugSet = new Set(
    collectComps(snap.protocols).comps.map((p) => p.slug),
  );
  const ledgerGroups: LedgerGroup[] = [
    { label: "Ranked on the board", n: finalRows.length, note: "pre-token, ranked by implied value" },
    {
      label: "Eligible, not ranked", n: candidates.filter((p) => !boardSlugSet.has(p.slug)).length,
      note: "pre-token but below the board cut",
    },
    {
      label: "Token trades, priced comp", n: [...compSlugSet].filter((s) => !boardSlugSet.has(s)).length,
      note: "their market caps fit the curve",
    },
    {
      label: "Token recorded, no usable cap",
      n: snap.protocols.filter((p) => tokenRecorded(p) && p.mcap_usd === null).length,
      note: "a token is recorded but no market cap is listed",
    },
    {
      label: "Token trades, dropped from comps",
      n: snap.protocols.filter((p) => tokenRecorded(p) && p.mcap_usd !== null && !compSlugSet.has(p.slug)).length,
      note: "excluded category or mcap/TVL outside 0.005–5",
    },
    {
      label: "No token, excluded category",
      n: snap.protocols.filter((p) => !tokenRecorded(p) && p.category !== null && EXCLUDED_CATEGORIES.has(p.category)).length,
      note: "exchange, bridge or staking product",
    },
    {
      label: "No token, versioned or wrapped",
      n: snap.protocols.filter((p) => !tokenRecorded(p) && !(p.category !== null && EXCLUDED_CATEGORIES.has(p.category)) && looksVersionedOrWrapped(p.name)).length,
      note: "a versioned release or a wrapped/staked variant",
    },
  ];
  const ledgerTotal = ledgerGroups.reduce((s, g) => s + g.n, 0);
  if (ledgerTotal !== snap.protocols.length) {
    throw new Error(`ledger does not sum to 758: ${ledgerTotal}`);
  }
  return { rows: finalRows, ledger: ledgerGroups, eligibleN: candidates.length, forcedWatchlist: forcedCount };
}

// ---------------------------------------------------------------------------
// Formatting helpers shared by the note, the dashboard and the page.
// ---------------------------------------------------------------------------

export function usdShort(value: number): string {
  if (value >= 1e9) return "$" + (value / 1e9).toFixed(2) + "B";
  if (value >= 1e6) return "$" + (value / 1e6).toFixed(1) + "M";
  if (value >= 1e3) return "$" + (value / 1e3).toFixed(1) + "K";
  return "$" + value.toFixed(0);
}

export function usdSigned(value: number): string {
  const abs = Math.abs(value);
  const text = abs >= 100 ? abs.toFixed(0) : abs >= 10 ? abs.toFixed(1) : abs.toFixed(2);
  return (value < 0 ? "-$" : "$") + text;
}

export function pctShort(value: number, digits = 1): string {
  return (value * 100).toFixed(digits) + "%";
}
