/**
 * Zero-dependency Node.js WASM32 contract verifier & benchmark harness
 * for DarkSnail's kf_wasm_bridge.wasm against KF-Classification-Application
 * commit 216ff2a (bridges/kf_reference_vectors.json).
 *
 * Usage:
 *   node bridges/verify_wasm_node.mjs <wasm_path> <vectors_json_path> [--bench]
 *
 * ACCEPTANCE ANNOTATION (added 2026-12-09 by RedWing-Duck on acceptance
 * into KF-Classification-Application; DarkSnail's text above is
 * unchanged): bridge code and reference vectors by DarkSnail, CC0-1.0;
 * this repository is AGPL-3.0. The 216ff2a pinning is historical:
 * Phase 1 (174 tests) and Phase 2 (197 tests) have since landed, and
 * current Python matches the vectors' expected_mathematical fields on
 * all 13 regression classifications; suite total after acceptance is
 * 235 tests, all passing. The kf_wasm_bridge.wasm binary
 * (showcase/assets/kf_wasm_bridge.wasm in DarkSnail's full patch) is
 * NOT in this repository — the showcase panel, demo page, and .wasm
 * were not accepted, pending John Holder's separate go. Pass the path
 * of a locally obtained copy as <wasm_path>. During acceptance
 * verification this harness reproduced every contract row of
 * DarkSnail's verdict under Node.js.
 */

import fs from "node:fs";
import { performance } from "node:perf_hooks";

const SWEEP_ID = {
  prior: 0,
  coupling: 1,
  tanh: 2,
  exp: 3,
  hill: 4,
  precision: 5,
};

const APPROACH_NAME = {
  0: "n/a (infinite)",
  1: "above",
  2: "below",
};

function sweepParams(sweep, params) {
  if (sweep === "coupling") {
    return [params.Pi, params.Pi0];
  }
  if (sweep === "precision") {
    return [params.Pi0, params.c ?? 1.0];
  }
  return [params.Pi, params.c ?? 1.0];
}

function classNameFromResult(code, ell, u, k, isAll) {
  if (isAll || code === 1) return "All";
  if (code === 0) return "Empty";
  if (code === 2) return "lower ray";
  if (code === 3) return "upper ray";
  if (code === 4) return "two rays";
  if (code === 5) return "window";
  if (code === 6) return `multi-window (${k})`;
  return `mixed (${ell}, ${u}, ${k})`;
}

function readClassifyResult(memBuf, basePtr) {
  const dv = new DataView(memBuf);
  const class_code = dv.getUint32(basePtr + 0, true);
  const is_all = dv.getUint32(basePtr + 4, true);
  const ell = dv.getUint32(basePtr + 8, true);
  const u = dv.getUint32(basePtr + 12, true);
  const k = dv.getUint32(basePtr + 16, true);
  const num_components = dv.getUint32(basePtr + 20, true);
  const components = [];
  for (let i = 0; i < num_components; i++) {
    const lo = dv.getFloat64(basePtr + 24 + i * 8, true);
    const hi = dv.getFloat64(basePtr + 24 + 16 * 8 + i * 8, true);
    components.push([lo, hi]);
  }
  const aBase = basePtr + 280; // 24 + 256 = 280
  const l_minus = dv.getFloat64(aBase + 0, true);
  const l_plus = dv.getFloat64(aBase + 8, true);
  const approach_minus = APPROACH_NAME[dv.getUint32(aBase + 16, true)] ?? "unknown";
  const approach_plus = APPROACH_NAME[dv.getUint32(aBase + 20, true)] ?? "unknown";
  const num_turns = dv.getUint32(aBase + 32, true);
  const turns = [];
  for (let i = 0; i < num_turns; i++) {
    const tOff = aBase + 48 + i * 32;
    turns.push({
      x: dv.getFloat64(tOff + 0, true),
      theta: dv.getFloat64(tOff + 8, true),
      value: dv.getFloat64(tOff + 16, true),
      kind: dv.getUint32(tOff + 24, true) === 1 ? "max" : "min",
    });
  }
  return {
    class_code,
    class_name: classNameFromResult(class_code, ell, u, k, is_all),
    is_all,
    ell,
    u,
    k,
    components_log10: components,
    l_minus: Number.isFinite(l_minus) ? l_minus : (l_minus > 0 ? "Infinity" : "-Infinity"),
    l_plus: Number.isFinite(l_plus) ? l_plus : (l_plus > 0 ? "Infinity" : "-Infinity"),
    approach_minus,
    approach_plus,
    turns,
  };
}

function readSinopoliResult(memBuf, basePtr) {
  const dv = new DataView(memBuf);
  return {
    late_window_mean_trace: dv.getFloat64(basePtr + 0, true),
    frac_above_cap_final: dv.getFloat64(basePtr + 8, true),
    final_mean_trace: dv.getFloat64(basePtr + 16, true),
    checkpoints_mean_trace: [
      dv.getFloat64(basePtr + 24, true),
      dv.getFloat64(basePtr + 32, true),
      dv.getFloat64(basePtr + 40, true),
      dv.getFloat64(basePtr + 48, true),
    ],
    checkpoints_t: [
      dv.getUint32(basePtr + 56, true),
      dv.getUint32(basePtr + 60, true),
      dv.getUint32(basePtr + 64, true),
      dv.getUint32(basePtr + 68, true),
    ],
    t_steps: dv.getUint32(basePtr + 72, true),
    ntraj: dv.getUint32(basePtr + 76, true),
  };
}

function readCensiResult(memBuf, basePtr) {
  const dv = new DataView(memBuf);
  return {
    mean_abs_late: dv.getFloat64(basePtr + 0, true),
    mean_sq_late: dv.getFloat64(basePtr + 8, true),
    mean_abs_last_quarter: dv.getFloat64(basePtr + 16, true),
    mean_sq_last_quarter: dv.getFloat64(basePtr + 24, true),
    mean_p_end: dv.getFloat64(basePtr + 32, true),
    t_steps: dv.getUint32(basePtr + 40, true),
    ntraj: dv.getUint32(basePtr + 44, true),
  };
}

function readMareResult(memBuf, basePtr) {
  const dv = new DataView(memBuf);
  return {
    trace_or_value: dv.getFloat64(basePtr + 0, true),
    p00: dv.getFloat64(basePtr + 8, true),
    p01: dv.getFloat64(basePtr + 16, true),
    p11: dv.getFloat64(basePtr + 24, true),
    iterations: dv.getUint32(basePtr + 32, true),
    converged: dv.getUint32(basePtr + 36, true) !== 0,
    exceeded_cap: dv.getUint32(basePtr + 40, true) !== 0,
  };
}

function relErr(a, b) {
  const denom = Math.max(1e-300, Math.abs(b));
  return Math.abs(a - b) / denom;
}

async function main() {
  const wasmPath = process.argv[2];
  const vecPath = process.argv[3];
  const doBench = process.argv.includes("--bench");
  if (!wasmPath || !vecPath) {
    console.error("Usage: node verify_wasm_node.mjs <wasm_path> <vectors_json_path> [--bench]");
    process.exit(2);
  }

  const wasmBytes = fs.readFileSync(wasmPath);
  const mod = await WebAssembly.compile(wasmBytes);
  const imports = WebAssembly.Module.imports(mod);
  const exportsList = WebAssembly.Module.exports(mod).map((e) => e.name);
  const inst = await WebAssembly.instantiate(mod, {});
  const ex = inst.exports;
  const mem = ex.memory;

  const vec = JSON.parse(fs.readFileSync(vecPath, "utf8"));
  const clsBuf = ex.kf_wasm_classify_buf();
  const sinoBuf = ex.kf_wasm_sinopoli_buf();
  const censiBuf = ex.kf_wasm_censi_buf();
  const mareBuf = ex.kf_wasm_mare_buf();

  // 1. Primitives
  let primPass = 0;
  let primMaxRel = 0.0;
  for (const p of vec.primitives) {
    const s2 = ex.kf_sigma2(p.G, p.Pi, p.lam, p.sig);
    const ds2 = ex.kf_dsigma2_dG(p.G, p.Pi, p.lam, p.sig);
    const gs = ex.kf_g_star(p.Pi, p.lam, p.sig);
    const e1 = relErr(s2, p.sigma2);
    const e2 = relErr(ds2, p.dsigma2_dG);
    const e3 = relErr(gs, p.g_star);
    const em = Math.max(e1, e2, e3);
    primMaxRel = Math.max(primMaxRel, em);
    if (em < 1e-12) primPass++;
  }

  // 2. Prop 4.2 & 5.2 (27 rows)
  let propPass = 0;
  let propMaxCompErr = 0.0;
  for (const row of vec.prop42_and_prop52_rows) {
    const [p1, p2] = sweepParams(row.sweep, row.params);
    const rc = ex.kf_classify_sweep(
      SWEEP_ID[row.sweep], p1, p2, row.params.lam, row.params.sig, row.R2, clsBuf
    );
    const got = readClassifyResult(mem.buffer, clsBuf);
    const exp = row.expected_mathematical;
    let ok = rc === 0 && got.class_name === exp.class_name &&
      got.components_log10.length === exp.components_log10.length;
    if (ok) {
      for (let i = 0; i < exp.components_log10.length; i++) {
        const eLo = Math.abs(got.components_log10[i][0] - exp.components_log10[i][0]);
        const eHi = Math.abs(got.components_log10[i][1] - exp.components_log10[i][1]);
        propMaxCompErr = Math.max(propMaxCompErr, eLo, eHi);
        if (eLo > 1e-6 || eHi > 1e-6) ok = false;
      }
    }
    if (ok) propPass++;
  }

  // 3. All 6 sweeps
  let sweepEvalTotal = 0;
  let sweepEvalPass = 0;
  let sweepEvalMaxRel = 0.0;
  let sweepClsTotal = 0;
  let sweepClsPass = 0;
  for (const sw of vec.all_six_sweeps) {
    const sid = SWEEP_ID[sw.sweep];
    const [p1, p2] = sweepParams(sw.sweep, sw.params);
    for (const s of sw.samples) {
      sweepEvalTotal++;
      const fv = ex.kf_sweep_eval_f(sid, s.theta, p1, p2, sw.params.lam, sw.params.sig);
      const dfv = ex.kf_sweep_eval_df(sid, s.theta, p1, p2, sw.params.lam, sw.params.sig);
      const em = Math.max(relErr(fv, s.f), relErr(dfv, s.df));
      sweepEvalMaxRel = Math.max(sweepEvalMaxRel, em);
      if (em < 1e-10) sweepEvalPass++;
    }
    for (const c of sw.classifications) {
      sweepClsTotal++;
      const rc = ex.kf_classify_sweep(
        sid, p1, p2, sw.params.lam, sw.params.sig, c.R2, clsBuf
      );
      const got = readClassifyResult(mem.buffer, clsBuf);
      if (rc === 0 && got.class_name === c.expected_mathematical.class_name) {
        sweepClsPass++;
      }
    }
  }

  // 4. Regression cases (Pi=1e80 + narrow-window witness)
  const regDetails = [];
  let regTotal = 0;
  let regMatchMath = 0;
  let regMatch216 = 0;
  let regMaxCompErr = 0.0;
  for (const rc of vec.regression_cases) {
    for (const c of rc.classifications) {
      regTotal++;
      let status;
      if (rc.curve_type === "builtin_sweep") {
        const [p1, p2] = sweepParams(rc.sweep, rc.params);
        status = ex.kf_classify_sweep(
          SWEEP_ID[rc.sweep], p1, p2, rc.params.lam, rc.params.sig, c.R2, clsBuf
        );
      } else {
        const p = rc.params;
        status = ex.kf_classify_narrow_witness(
          p.base, p.sigmoid_amp, p.sigmoid_rate,
          p.bump_amp, p.bump_center_x, p.bump_width_x, c.R2, clsBuf
        );
      }
      const got = readClassifyResult(mem.buffer, clsBuf);
      const expM = c.expected_mathematical;
      const obs216 = c.observed_at_216ff2a;
      let matchM = status === 0 && got.class_name === expM.class_name &&
        got.components_log10.length === expM.components_log10.length;
      let compErr = 0.0;
      if (matchM) {
        for (let i = 0; i < expM.components_log10.length; i++) {
          const eLo = Math.abs(got.components_log10[i][0] - expM.components_log10[i][0]);
          const eHi = Math.abs(got.components_log10[i][1] - expM.components_log10[i][1]);
          compErr = Math.max(compErr, eLo, eHi);
          regMaxCompErr = Math.max(regMaxCompErr, eLo, eHi);
          if (eLo > 1e-6 || eHi > 1e-6) matchM = false;
        }
      }
      if (matchM) regMatchMath++;
      const match216 = got.class_name === obs216.class_name;
      if (match216) regMatch216++;
      regDetails.push({
        id: rc.id,
        R2: c.R2,
        wasm_class: got.class_name,
        wasm_components_log10: got.components_log10,
        expected_mathematical: expM.class_name,
        observed_at_216ff2a: obs216.class_name,
        match_math: matchM,
        match_216ff2a: match216,
        comp_err: compErr,
      });
    }
  }

  // 5. MARE exact checks (16 Mo & Sinopoli + 4 Censi)
  let mareTotal = 0;
  let marePass = 0;
  let mareMaxRel = 0.0;
  const moAnch = vec.mc_reference_anchors.mo_sinopoli2008;
  for (const [label, C] of [
    ["counterexample", moAnch.C_counterexample],
    ["control", moAnch.C_control],
  ]) {
    for (const [pStr, ref] of Object.entries(moAnch.mare_exact[label])) {
      mareTotal++;
      ex.kf_mare_sinopoli_2x2(
        C[0][0], C[0][1], C[1][0], C[1][1],
        Number(pStr), 1e-11, 20000, 1e13, mareBuf
      );
      const got = readMareResult(mem.buffer, mareBuf);
      let ok = got.converged === ref.converged && got.exceeded_cap === ref.exceeded_cap;
      if (ok && ref.converged) {
        const er = relErr(got.trace_or_value, ref.trace);
        mareMaxRel = Math.max(mareMaxRel, er);
        if (er > 1e-9) ok = false;
      }
      if (ok) marePass++;
    }
  }
  const ceAnch = vec.mc_reference_anchors.censi2009;
  for (const [gStr, ref] of Object.entries(ceAnch.mare_exact)) {
    mareTotal++;
    ex.kf_mare_censi_1d(Number(gStr), ceAnch.a, ceAnch.q, ceAnch.r, 1e-12, 50000, 1e12, mareBuf);
    const got = readMareResult(mem.buffer, mareBuf);
    let ok = got.converged === ref.converged && got.exceeded_cap === ref.exceeded_cap;
    if (ok && ref.converged) {
      const er = relErr(got.trace_or_value, ref.value);
      mareMaxRel = Math.max(mareMaxRel, er);
      if (er > 1e-9) ok = false;
    }
    if (ok) marePass++;
  }

  // 6. MC determinism parity probe (small fast runs for exact DLL <-> WASM comparison)
  ex.kf_mc_sinopoli_2x2(1, 1, 1, 1, 0.85, 400, 600, 7n, 1e6, sinoBuf);
  const mcSinoCex = readSinopoliResult(mem.buffer, sinoBuf);
  ex.kf_mc_sinopoli_2x2(1, 0, 0, 1, 0.85, 400, 600, 7n, 1e6, sinoBuf);
  const mcSinoCtl = readSinopoliResult(mem.buffer, sinoBuf);
  ex.kf_mc_censi_1d(0.6, 2.0, 1.0, 1.0, 2000, 1000, 20241205n, censiBuf);
  const mcCensi06 = readCensiResult(mem.buffer, censiBuf);
  ex.kf_mc_censi_1d(0.9, 2.0, 1.0, 1.0, 2000, 1000, 20241205n, censiBuf);
  const mcCensi09 = readCensiResult(mem.buffer, censiBuf);

  // 7. Optional full-size timed benchmarks
  let benchmarks = null;
  if (doBench) {
    // Warmup
    ex.kf_classify_sweep(0, 60.0, 1.0, 1.0, 0.01, 0.008610330811826106, clsBuf);
    ex.kf_mc_sinopoli_2x2(1, 1, 1, 1, 0.85, 100, 200, 7n, 1e6, sinoBuf);
    ex.kf_mc_censi_1d(0.6, 2.0, 1.0, 1.0, 200, 200, 20241205n, censiBuf);

    // Classifier (50 runs)
    const nCls = 50;
    const tCls0 = performance.now();
    for (let i = 0; i < nCls; i++) {
      ex.kf_classify_sweep(0, 60.0, 1.0, 1.0, 0.01, 0.008610330811826106, clsBuf);
    }
    const clsMs = (performance.now() - tCls0) / nCls;

    // Mo & Sinopoli default 1200x2000 (3 runs)
    const sinoTimesCex = [];
    let sinoCexFull = null;
    for (let i = 0; i < 3; i++) {
      const t0 = performance.now();
      ex.kf_mc_sinopoli_2x2(1, 1, 1, 1, 0.85, 1200, 2000, 7n, 1e6, sinoBuf);
      sinoTimesCex.push(performance.now() - t0);
      sinoCexFull = readSinopoliResult(mem.buffer, sinoBuf);
    }

    const sinoTimesCtl = [];
    let sinoCtlFull = null;
    for (let i = 0; i < 3; i++) {
      const t0 = performance.now();
      ex.kf_mc_sinopoli_2x2(1, 0, 0, 1, 0.99, 1200, 2000, 7n, 1e6, sinoBuf);
      sinoTimesCtl.push(performance.now() - t0);
      sinoCtlFull = readSinopoliResult(mem.buffer, sinoBuf);
    }

    // Censi default 8000x4000 (2 runs)
    const censiTimes06 = [];
    let censi06Full = null;
    for (let i = 0; i < 2; i++) {
      const t0 = performance.now();
      ex.kf_mc_censi_1d(0.6, 2.0, 1.0, 1.0, 8000, 4000, 20241205n, censiBuf);
      censiTimes06.push(performance.now() - t0);
      censi06Full = readCensiResult(mem.buffer, censiBuf);
    }

    const median = (arr) => {
      const s = [...arr].sort((a, b) => a - b);
      return s[Math.floor(s.length / 2)];
    };

    benchmarks = {
      classify_prior_Pi60_ms: clsMs,
      mo_sinopoli_2000x1200_cex_p085_ms: median(sinoTimesCex),
      mo_sinopoli_2000x1200_cex_p085_result: sinoCexFull,
      mo_sinopoli_2000x1200_ctl_p099_ms: median(sinoTimesCtl),
      mo_sinopoli_2000x1200_ctl_p099_result: sinoCtlFull,
      censi_4000x8000_g06_ms: median(censiTimes06),
      censi_4000x8000_g06_result: censi06Full,
    };
  }

  const report = {
    node_version: process.version,
    wasm_bytes: wasmBytes.length,
    wasm_imports_count: imports.length,
    wasm_exports_count: exportsList.length,
    wasm_exports: exportsList,
    primitives: { pass: primPass, total: vec.primitives.length, max_rel_err: primMaxRel },
    prop42_rows: { pass: propPass, total: vec.prop42_and_prop52_rows.length, max_comp_err: propMaxCompErr },
    all_six_sweeps: {
      eval_pass: sweepEvalPass,
      eval_total: sweepEvalTotal,
      eval_max_rel_err: sweepEvalMaxRel,
      classify_pass: sweepClsPass,
      classify_total: sweepClsTotal,
    },
    regression_cases: {
      total: regTotal,
      match_mathematical: regMatchMath,
      match_216ff2a: regMatch216,
      max_comp_err: regMaxCompErr,
      details: regDetails,
    },
    mare_exact: { pass: marePass, total: mareTotal, max_rel_err: mareMaxRel },
    mc_parity_probes: {
      sinopoli_cex_085: mcSinoCex,
      sinopoli_ctl_085: mcSinoCtl,
      censi_06: mcCensi06,
      censi_09: mcCensi09,
    },
    benchmarks,
  };

  process.stdout.write(JSON.stringify(report, null, 2) + "\n");
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
