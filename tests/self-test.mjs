// Self-test for the v6 entry (LOCAL ONLY — not part of the entry's model).
// Usage: node tests/self-test.mjs <snapshot.json> [repo]
// 1. Runs main.ts twice into two temp dirs, compares sha256 of board.json,
//    data.js and dossier.json (when present) — must be byte-identical.
// 2. Checks board invariants from board.json: rows 100-4000, ranks 1..N,
//    implied values never rise, all watchlist slugs present, farm_steps
//    3-12 strings of 20-600 chars.
// 3. Checks the dossier text budget: total dashboard source < 65536 bytes.
// 4. Warns (does not fail) when a screenshot is outside 300-350KB;
//    fails only above the RULES cap of 512KB or with a wrong side.
// 5. Prints the held-out numbers from board.json's validation block.
// The expectations below are the v6 board's, not the model's in general:
// if the model changes, the fingerprint moves and this test fails loudly
// rather than passing a different board under the old name. That is the
// point — a silent model change is the one failure this file exists to
// catch, because the entry's score is the board's, and a board that drifted
// between the local run and the submitted commit is a board nobody checked.
//
// How it runs. Each build goes into its own temp directory, so the two
// runs cannot share state through the filesystem; the only shared input
// is the snapshot and the repo itself. Every check after the builds reads
// from the first run's output, except the determinism comparison, which
// reads both. A failure prints FAIL and exits 1 at the first problem it
// finds, so a passing run means every check below it also passed.
import { createHash } from "node:crypto";
import { spawn } from "node:child_process";
import { readFile, stat, readdir } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const repo = process.argv[3]
  ? resolve(process.argv[3])
  : resolve(dirname(fileURLToPath(import.meta.url)), "..");
const snapshot = resolve(process.argv[2]);
const outA = join(tmpdir(), "v6-selftest-out1");
const outB = join(tmpdir(), "v6-selftest-out2");

async function hashFile(path) {
  return createHash("sha256").update(await readFile(path)).digest("hex");
}

// Run main.ts once into dir, capturing stdout; a non-zero exit rejects
// with the stderr attached, so a build failure reads as a test failure.
function runBuild(dir) {
  return new Promise((resolvePromise, rejectPromise) => {
    const proc = spawn("node", ["main.ts", "--input", snapshot], {
      cwd: repo,
      env: { ...process.env, MAKEFUN_OUTPUT_DIR: dir },
    });
    let stdout = "";
    let stderr = "";
    proc.stdout.on("data", (d) => { stdout += d; });
    proc.stderr.on("data", (d) => { stderr += d; });
    proc.on("close", (code) => {
      if (code !== 0) rejectPromise(new Error(`main.ts exited ${code}\n${stderr}`));
      else resolvePromise(stdout);
    });
  });
}

function failWith(msg) {
  console.error("FAIL:", msg);
  process.exit(1);
}

async function exists(p) {
  try { await stat(p); return true; } catch { return false; }
}

async function main() {
  const buildLog = await runBuild(outA);
  await runBuild(outB);

  // Determinism first: the two runs must agree byte for byte on every
  // machine-readable output, or the entry is not reproducible.
  for (const f of ["board.json", "data.js"]) {
    const [a, b] = await Promise.all([hashFile(join(outA, f)), hashFile(join(outB, f))]);
    if (a !== b) failWith(`determinism: ${f} differs between runs`);
    console.log(`determinism ${f}: identical (${a.slice(0, 16)})`);
  }
  const dossierInBoth = await exists(join(outA, "dossier.json")) &&
    await exists(join(outB, "dossier.json"));
  if (dossierInBoth) {
    const [a, b] = await Promise.all([hashFile(join(outA, "dossier.json")), hashFile(join(outB, "dossier.json"))]);
    if (a !== b) failWith("determinism: dossier.json differs between runs");
    console.log("determinism dossier.json: identical");
  } else {
    console.log("determinism dossier.json: skipped (no screenshots in repo yet)");
  }

  // Board invariants: shape, order, coverage, farm-plan shape.
  const board = JSON.parse(await readFile(join(outA, "board.json"), "utf8"));
  const rows = board.rows;
  if (rows.length < 100 || rows.length > 4000) failWith(`row count ${rows.length} outside 100-4000`);
  for (let i = 0; i < rows.length; i++) {
    if (rows[i].rank !== i + 1) failWith(`rank not 1..N at index ${i}`);
    if (i > 0 && rows[i].implied_value_usd > rows[i - 1].implied_value_usd) {
      failWith("implied values rise down the board");
    }
    if (rows[i].implied_value_usd <= 0) failWith(`non-positive implied value at rank ${i + 1}`);
    const steps = rows[i].farm_steps;
    if (!Array.isArray(steps) || steps.length < 3 || steps.length > 12) {
      failWith(`farm_steps count out of range at rank ${i + 1}`);
    }
    for (const s of steps) {
      if (typeof s !== "string" || s.trim().length < 20 || s.trim().length > 600) {
        failWith(`farm_step length out of range at rank ${i + 1}`);
      }
    }
  }
  const snap = JSON.parse(await readFile(snapshot, "utf8"));
  const boardSlugs = new Set(rows.map((r) => r.slug));
  for (const slug of snap.watchlist) {
    if (!boardSlugs.has(slug)) failWith(`missing watchlist slug ${slug}`);
  }
  console.log(`board: ${rows.length} rows, ranks 1..N, implied never rises, watchlist ${board.watchlist_covered}/${board.watchlist_total}, total implied $${board.total_implied_usd.toLocaleString("en-US")}`);

  // v6 board fingerprint: the model output must not move while the
  // dashboard or the docs are rewritten. The board checksum below is the
  // v6 board (pooled categories, lambda 30, +TVL×chains interaction); if
  // it changes, the model changed, and the entry is a different board.
  const boardHash = await hashFile(join(outA, "board.json"));
  if (!boardHash.startsWith("16509555b1aa54e6")) {
    failWith(`board checksum moved: ${boardHash.slice(0, 16)} (expected 16509555b1aa54e6)`);
  }
  console.log(`board checksum: ${boardHash.slice(0, 16)} (v6 fingerprint OK)`);

  // Top row and verdict mix of the v6 board, as chosen by the dual
  // held-out test. A move here means the model, not the docs, changed.
  const top = rows[0];
  if (top.slug !== "polymarket-international") failWith(`top row is ${top.slug}, expected polymarket-international`);
  if (Math.abs(top.implied_value_usd - 25880262) / 25880262 > 0.005) {
    failWith(`top implied ${top.implied_value_usd} moved more than 0.5% from 25880262`);
  }
  console.log(`top row: ${top.slug} $${top.implied_value_usd.toLocaleString("en-US")} implied`);
  const wantVerdicts = { FARM: 9, MARGINAL: 70, THIN: 38, SKIP: 81 };
  const gotVerdicts = board.verdict_counts || {};
  for (const [k, v] of Object.entries(wantVerdicts)) {
    if (gotVerdicts[k] !== v) failWith(`verdict ${k} is ${gotVerdicts[k]}, expected ${v}`);
  }
  console.log(`verdicts: FARM ${gotVerdicts.FARM} / MARGINAL ${gotVerdicts.MARGINAL} / THIN ${gotVerdicts.THIN} / SKIP ${gotVerdicts.SKIP}`);

  // Dossier text budget: the generated dashboard source must fit the
  // 64KiB text cap, or the dossier build cuts it mid-file.
  const dashDir = join(outA, "dashboard");
  const names = (await readdir(dashDir)).filter((n) => /\.(js|css|html|md)$/.test(n));
  let sourceBytes = 0;
  for (const n of names) sourceBytes += (await stat(join(dashDir, n))).size;
  console.log(`dashboard source: ${sourceBytes} bytes (${names.join(", ")})`);
  if (sourceBytes >= 65536) failWith(`dashboard source ${sourceBytes} >= 65536 (dossier text cap)`);

  // The generated dashboard must carry the fitted model (the build
  // injects it where the source says __MODEL_JSON__) and must make no
  // network requests: the page is fully offline by rule.
  const genAppJs = await readFile(join(dashDir, "app.js"), "utf8");
  if (genAppJs.includes("__MODEL_JSON__")) failWith("generated app.js still carries the __MODEL_JSON__ placeholder");
  if (/fetch\s*\(|XMLHttpRequest|new WebSocket/.test(genAppJs)) {
    failWith("generated app.js makes network requests");
  }
  const srcAppJs = await readFile(join(repo, "dashboard", "app.js"), "utf8");
  if (!srcAppJs.includes("__MODEL_JSON__")) failWith("source dashboard/app.js lost its __MODEL_JSON__ placeholder");
  if (/fetch\s*\(|XMLHttpRequest|new WebSocket/.test(srcAppJs)) {
    failWith("source dashboard/app.js makes network requests");
  }
  console.log("dashboard: model injected, no network calls in source or generated app.js");

  // Screenshots: size caps only. A screenshot outside the recommended
  // 300–350KB only warns — the RULES cap is 512KB, and the shape of the
  // render is the dashboard's job, not this file's.
  const shotDir = join(outA, "screenshots");
  if (await exists(shotDir)) {
    for (const n of await readdir(shotDir)) {
      const size = (await stat(join(shotDir, n))).size;
      if (size > 524288) failWith(`screenshot ${n} ${size} bytes > 512KB cap`);
      if (size < 300 * 1024 || size > 350 * 1024) {
        console.log(`WARN: screenshot ${n} ${size} bytes outside the recommended 300-350KB`);
      } else {
        console.log(`screenshot ${n}: ${size} bytes OK`);
      }
    }
  } else {
    console.log("screenshots: none yet (render them, then re-run)");
  }

  const v = board.validation;
  console.log(`held-out: LOO ${v.loo_med_ape_pct}% | TS ${v.ts_med_ape_pct}% | WF [${v.walk_forward_med_ape_pct.join(", ")}]`);

  // v6 assertions: 5 numeric features incl. the interaction, metrics at
  // the verified values, no stale v5 numbers in the method note.
  const dataSrc = await readFile(join(outA, "data.js"), "utf8");
  const data = JSON.parse(dataSrc.replace(/^window\.RADAR_DATA = /, "").replace(/;\s*$/, ""));
  const numeric = data.model.features.filter((f) => !f.name.startsWith("category:"));
  if (numeric.length !== 5) failWith(`numeric features ${numeric.length}, expected 5`);
  if (numeric[4].name !== "log10 TVL × log10 chains") failWith(`5th feature is ${numeric[4].name}`);
  for (const f of numeric) {
    if (f.clamp === null || f.clamp === undefined) failWith(`feature ${f.name} has no clamp range`);
  }
  if (Math.abs(v.loo_med_ape_pct - 73.39) > 1.0) failWith(`LOO ${v.loo_med_ape_pct} not 73.39±1.0`);
  if (Math.abs(v.ts_med_ape_pct - 66.47) > 1.0) failWith(`TS ${v.ts_med_ape_pct} not 66.47±1.0`);
  const wfMean = v.walk_forward_med_ape_pct.reduce((s, x) => s + x, 0) / v.walk_forward_med_ape_pct.length;
  if (Math.abs(wfMean - 72.81) > 1.0) failWith(`WF mean ${wfMean.toFixed(2)} not 72.81±1.0`);
  if (Math.abs(data.model.validation.r2 - 0.402) > 0.01) failWith(`R2 ${data.model.validation.r2} not 0.402±0.01`);
  if (rows[0].implied_value_usd < 20_000_000) failWith(`top1 $${rows[0].implied_value_usd} < $20M`);
  const methodText = await readFile(join(dashDir, "01-method.md"), "utf8");
  if (!methodText.includes("TVL×chains")) failWith("method note does not mention the interaction");
  if (!methodText.includes("73.39")) failWith("method note lacks the v6 LOO number");
  console.log(`v6: 5 numeric features incl. interaction, LOO ${v.loo_med_ape_pct}% / WF ${wfMean.toFixed(2)}% / TS ${v.ts_med_ape_pct}% / R2 ${data.model.validation.r2}`);
  console.log("summary stdout (first run):");
  console.log(buildLog.trim());
  console.log("PASS");
}

main().catch((e) => { console.error(e); process.exit(1); });
