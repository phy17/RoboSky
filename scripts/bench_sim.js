#!/usr/bin/env node
/**
 * Benchmark a policy on the zero-GPU sorting sim over several seeds (one local cell, reset per seed).
 *
 *   node scripts/bench_sim.js --policy oracle --seeds 0-9                       # keys-only oracle
 *   node scripts/bench_sim.js --policy oracle --pointer-oracle --seeds 0-9      # goto action space
 *   node scripts/bench_sim.js --policy oracle --pointer-oracle --point-noise 20 --seeds 0-9
 *
 *   # a model, A/B: keys only vs pointer vs pointer + fast replies (needs OPENAI_API_KEY, e.g. in .env)
 *   node scripts/bench_sim.js --provider openai --model gpt-6.1-terra --seeds 0-2 --no-pointer
 *   node scripts/bench_sim.js --provider openai --model gpt-6.1-terra --seeds 0-2
 *   node scripts/bench_sim.js --provider openai --model gpt-6.1-terra --seeds 0-2 --fast
 *   # the action menu shown to the model: all (default) | motion (no skills) | keys (v0.3 prompt)
 *   node scripts/bench_sim.js --provider openai --model gpt-6.1-terra --seeds 0-4 --fast --actions keys
 *
 * Takes the same policy options as scripts/screen_agent.js. Writes runs/bench_<time>/ with one
 * trace per seed and bench.json; prints a per-seed table and the totals.
 */

const fs = require("node:fs");
const path = require("node:path");
const { spawn } = require("node:child_process");
const { HttpScreen } = require("../src/cell-screens");
const { ScreenAgent } = require("../src/screen-agent");
const { parseArgs, makePolicy, loadDotEnv, pickActions } = require("./screen_agent");

const ROOT = path.join(__dirname, "..");

function seedList(spec) {
  const out = [];
  for (const part of String(spec).split(",")) {
    const m = /^(\d+)-(\d+)$/.exec(part.trim());
    if (m) for (let s = Number(m[1]); s <= Number(m[2]); s++) out.push(s);
    else if (part.trim()) out.push(Number(part));
  }
  return out;
}

function startCell() {
  const proc = spawn("python3", [path.join(ROOT, "scripts/run_cell.py"), "--port", "0"], { stdio: ["ignore", "pipe", "inherit"] });
  return new Promise((resolve, reject) => {
    let buf = "";
    const timer = setTimeout(() => reject(new Error("cell did not start")), 20000);
    proc.stdout.on("data", (d) => {
      buf += d.toString();
      const m = /http:\/\/[\d.]+:(\d+)/.exec(buf);
      if (m) {
        clearTimeout(timer);
        resolve({ proc, url: `http://127.0.0.1:${m[1]}` });
      }
    });
    proc.on("exit", (code) => reject(new Error(`cell exited (${code})`)));
  });
}

const median = (xs) => {
  if (!xs.length) return null;
  const s = [...xs].sort((a, b) => a - b);
  return s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2;
};

async function main() {
  const args = parseArgs(process.argv.slice(2));
  if (args.help) {
    console.log(fs.readFileSync(__filename, "utf8").split("*/")[0]);
    return;
  }
  loadDotEnv();
  const seeds = seedList(args.seeds || "0-4");
  const actionLevel = args.actions || "all";
  pickActions(actionLevel, []); // fail early on a bad --actions
  const { proc, url } = await startCell();
  const stamp = new Date().toISOString().replace(/[:.]/g, "-");
  const outDir = args["run-dir"] || path.join(ROOT, "runs", `bench_${stamp}`);
  fs.mkdirSync(outDir, { recursive: true });
  const rows = [];
  try {
    for (const seed of seeds) {
      const screen = new HttpScreen({ cellUrl: url, imageWidth: Number(args["image-width"] || 960), imageQuality: Number(args["image-quality"] || 70) });
      await screen.open();
      await screen.reset(seed);
      const st = await screen.state({ privileged: false });
      const policy = makePolicy({ ...args, "noise-seed": args["noise-seed"] || seed + 1 }, screen);
      const tracePath = path.join(outDir, `seed${seed}.jsonl`);
      const modelMs = [];
      const actMs = [];
      const agent = new ScreenAgent({
        screen,
        policy,
        task: st.task,
        pointer: args["no-pointer"] ? false : screen.pointer,
        keysFirst: Boolean(args.fast || args["keys-first"]),
        actions: pickActions(actionLevel, screen.actions || []),
        earlyPress: !args["no-early"],
        maxTurns: Number(args["max-turns"] || 120),
        timeLimitS: Number(args["time-limit"] || 900),
        tracePath,
        onEvent: (row) => {
          if (row.model_ms !== undefined && row.keys) modelMs.push(row.model_ms);
          if (row.act_ms !== undefined) actMs.push(row.act_ms);
        },
      });
      const s = await agent.run();
      const fin = await screen.state({ privileged: false });
      const row = {
        seed,
        status: s.status,
        sorted: `${fin.progress.in_blue_box + fin.progress.in_red_box}/${fin.progress.total}`,
        turns: s.turns,
        keys: s.keys,
        wallS: s.wallS,
        modelMedianS: modelMs.length ? Math.round(median(modelMs)) / 1000 : null,
        actMedianS: actMs.length ? Math.round(median(actMs)) / 1000 : null,
        earlyTurns: s.earlyTurns,
        parseErrors: s.parseErrors,
      };
      rows.push(row);
      console.log(
        `seed ${String(seed).padStart(3)}  ${row.status.padEnd(12)} sorted ${row.sorted}  turns ${String(row.turns).padStart(3)}  keys ${String(row.keys).padStart(4)}  wall ${String(row.wallS).padStart(6)} s` +
          (row.modelMedianS !== null && !policy.name.startsWith("oracle") ? `  model p50 ${row.modelMedianS.toFixed(2)} s  act p50 ${row.actMedianS.toFixed(2)} s` : ""),
      );
    }
  } finally {
    proc.kill();
  }
  const ok = rows.filter((r) => r.status === "success");
  const agg = {
    policy: makePolicy({ ...args }, { state: async () => ({}) }).name,
    pointer: !args["no-pointer"],
    fast: Boolean(args.fast),
    pointNoise: Number(args["point-noise"] || 0),
    actions: actionLevel,
    seeds,
    successRate: `${ok.length}/${rows.length}`,
    meanTurns: Math.round((rows.reduce((a, r) => a + r.turns, 0) / rows.length) * 10) / 10,
    meanTurnsSuccess: ok.length ? Math.round((ok.reduce((a, r) => a + r.turns, 0) / ok.length) * 10) / 10 : null,
    meanWallS: Math.round((rows.reduce((a, r) => a + r.wallS, 0) / rows.length) * 10) / 10,
    rows,
  };
  fs.writeFileSync(path.join(outDir, "bench.json"), JSON.stringify(agg, null, 2));
  console.log(`\n${agg.policy} | pointer ${agg.pointer} | fast ${agg.fast} | actions ${agg.actions} | noise ${agg.pointNoise}: success ${agg.successRate}, mean turns ${agg.meanTurns}, mean wall ${agg.meanWallS} s  -> ${path.relative(ROOT, outDir)}/bench.json`);
}

main().catch((e) => {
  console.error(e.stack || String(e));
  process.exit(1);
});
