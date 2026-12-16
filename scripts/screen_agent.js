#!/usr/bin/env node
/**
 * Run the RoboSky screen agent against a cell (sorting sim or Isaac Lab X-Trainer).
 *
 *   # scripted oracle (privileged state, no model) - checks the cell end to end
 *   node scripts/screen_agent.js --cell http://127.0.0.1:8780 --policy oracle
 *   node scripts/screen_agent.js --policy oracle --pointer-oracle --point-noise 20   # goto action space
 *
 *   # OpenAI, fast mode: streamed keys-first replies, keys pressed as soon as they are complete
 *   node scripts/screen_agent.js --provider openai --model gpt-6.1-terra --fast
 *
 *   # Qwen via Alibaba Cloud Model Studio, reading the cell screen directly
 *   DASHSCOPE_API_KEY=... node scripts/screen_agent.js --provider dashscope --model qwen3-vl-plus
 *
 *   # a local Qwen served by vLLM / Ollama, watching its own headless Chrome screen
 *   node scripts/screen_agent.js --provider local --api-url http://127.0.0.1:8000/v1/chat/completions \
 *        --model Qwen4-35B-A3B --screen chrome
 *
 * Options: --fast (= --stream --keys-first), --no-pointer (keys only, even if the cell has
 * goto), --no-early (stream, but press only after the full reply), --image-width/--image-quality,
 * --max-turns, --time-limit, --reset-seed, --save-frames, --quiet,
 * --actions all|motion|keys (how much of the robot's action menu the model is shown: everything,
 * no skills, or none = the key-only prompt of v0.3), --self-judge (the model alone decides when the task
 * is done and its "done" ends the run; use with a cell started with --hide_progress).
 *
 * Keys are never put on the command line; they come from the provider's environment variable,
 * or from a .env file in the repository root (git-ignored), e.g. OPENAI_API_KEY=...
 */

const fs = require("node:fs");
const path = require("node:path");
const { HttpScreen, CdpScreen } = require("../src/cell-screens");
const { ChatVLM } = require("../src/vlm-client");
const { OraclePolicy } = require("../src/oracle-policy");
const { ScreenAgent } = require("../src/screen-agent");

function loadDotEnv() {
  const file = path.join(__dirname, "..", ".env");
  if (!fs.existsSync(file)) return;
  if (typeof process.loadEnvFile === "function") {
    process.loadEnvFile(file); // never overrides variables that are already set
    return;
  }
  for (const line of fs.readFileSync(file, "utf8").split(/\r?\n/)) {
    const m = /^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$/.exec(line);
    if (m && process.env[m[1]] === undefined) process.env[m[1]] = m[2].replace(/^(['"])(.*)\1$/, "$2");
  }
}

function parseArgs(argv) {
  const out = {};
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (!a.startsWith("--")) continue;
    const key = a.slice(2);
    const next = argv[i + 1];
    if (next === undefined || next.startsWith("--")) out[key] = true;
    else {
      out[key] = next;
      i++;
    }
  }
  return out;
}

/** --actions all (default) | motion | keys: how much of the robot's action menu the model is shown. */
function pickActions(level, menu) {
  if (level === "keys" || level === "none") return [];
  if (level === "motion") return menu.filter((a) => a.level !== "skill");
  if (level !== "all") throw new Error(`--actions must be all, motion or keys (got ${level})`);
  return menu;
}

function makePolicy(args, screen) {
  if ((args.policy || "model") === "oracle") {
    return new OraclePolicy({
      client: screen,
      pointer: Boolean(args["pointer-oracle"]),
      pointNoise: Number(args["point-noise"] || 0),
      seed: Number(args["noise-seed"] || 1),
    });
  }
  const provider = args.provider || "local";
  const keyEnv = args["api-key-env"];
  return new ChatVLM({
    provider,
    model: args.model,
    apiUrl: args["api-url"],
    apiKey: keyEnv ? process.env[keyEnv] || "" : undefined,
    maxTokens: args["max-tokens"] ? Number(args["max-tokens"]) : undefined,
    extra: args["extra-json"] ? JSON.parse(args["extra-json"]) : {},
    stream: Boolean(args.fast || args.stream),
  });
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  if (args.help) {
    console.log(fs.readFileSync(__filename, "utf8").split("*/")[0]);
    return;
  }
  loadDotEnv();
  const cellUrl = args.cell || "http://127.0.0.1:8780";
  const screenKind = args.screen || "http";
  const imageWidth = Number(args["image-width"] || 960); // what the model sees; the cell renders 1280x720
  const imageQuality = Number(args["image-quality"] || 70);
  const screen =
    screenKind === "http"
      ? new HttpScreen({ cellUrl, imageWidth, imageQuality })
      : new CdpScreen({ cellUrl, headless: screenKind !== "chrome-window", imageWidth, imageQuality });
  await screen.open();

  if (args["reset-seed"] !== undefined) await screen.reset(Number(args["reset-seed"]));
  const st = await screen.state({ privileged: false });
  const task = args.task || st.task;
  const policy = makePolicy(args, screen);

  const stamp = new Date().toISOString().replace(/[:.]/g, "-");
  const runDir = args["run-dir"] || path.join("runs", `${stamp}_${policy.name.replace(/[^\w.-]+/g, "_")}`);
  fs.mkdirSync(runDir, { recursive: true });
  const agent = new ScreenAgent({
    screen,
    policy,
    task,
    pointer: args["no-pointer"] ? false : screen.pointer,
    keysFirst: Boolean(args.fast || args["keys-first"]),
    howto: args.task ? "" : st.howto || "",
    howtoExamples: args.task ? [] : st.howto_examples || [],
    actions: pickActions(args.actions || "all", screen.actions || []),
    selfJudge: Boolean(args["self-judge"]),
    earlyPress: !args["no-early"],
    maxTurns: Number(args["max-turns"] || 150),
    timeLimitS: Number(args["time-limit"] || 1800),
    tracePath: path.join(runDir, "trace.jsonl"),
    frameDir: args["save-frames"] ? path.join(runDir, "frames") : null,
    onEvent: (row) => {
      if (args.quiet) return;
      if (row.summary) return;
      if (row.error || row.parse_error) console.log(`t${row.turn} ! ${row.error || row.parse_error}`);
      else if (row.keys) {
        const lat = `model ${(row.model_ms / 1000).toFixed(2)}s${row.early ? ` (keys at ${(row.keys_ms / 1000).toFixed(2)}s)` : ""}`;
        console.log(`t${row.turn} ${lat}  keys "${row.keys}"  -> ${row.result}${row.say ? `   | ${row.say}` : ""}`);
      } else if (row.done) console.log(`t${row.turn} done claimed (verified: ${row.verified})`);
    },
  });

  let interrupted = false;
  process.on("SIGINT", async () => {
    if (interrupted) process.exit(130);
    interrupted = true;
    console.log("\nstopping: agent stop + cell E-STOP");
    agent.stop("ctrl_c");
    try {
      await screen._json("/api/estop", { method: "POST", body: { source: "agent-cli" } });
    } catch {
      // best effort
    }
  });

  console.log(`[robosky-agent] cell ${cellUrl} | screen ${screen.kind} | policy ${policy.name} | pointer ${agent.pointer} | actions ${agent.actions.length} | fast ${Boolean(args.fast)} | run ${runDir}`);
  console.log(`[robosky-agent] task: ${task}`);
  const summary = await agent.run();
  const final = await screen.state({ privileged: false }).catch(() => null);
  if (final) summary.progress = final.progress;
  fs.writeFileSync(path.join(runDir, "summary.json"), JSON.stringify(summary, null, 2));
  console.log(JSON.stringify(summary, null, 2));
  await screen.close();
}

if (require.main === module) {
  main().catch((e) => {
    console.error(e.stack || String(e));
    process.exit(1);
  });
}

module.exports = { parseArgs, makePolicy, loadDotEnv, pickActions };
