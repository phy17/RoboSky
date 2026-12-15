#!/usr/bin/env node
/**
 * Run the RoboSky screen agent against a cell (sorting sim or Isaac Lab X-Trainer).
 *
 *   # scripted oracle (privileged state, no model) - checks the cell end to end
 *   node scripts/screen_agent.js --cell http://127.0.0.1:8780 --policy oracle
 *
 *   # Qwen via Alibaba Cloud Model Studio, reading the cell screen directly
 *   DASHSCOPE_API_KEY=... node scripts/screen_agent.js --provider dashscope --model qwen3-vl-plus
 *
 *   # a local Qwen served by vLLM / Ollama, watching its own headless Chrome screen
 *   node scripts/screen_agent.js --provider local --api-url http://127.0.0.1:8000/v1/chat/completions \
 *        --model Qwen4-35B-A3B --screen chrome
 *
 * Keys are never put on the command line; they come from the provider's environment variable.
 */

const fs = require("node:fs");
const path = require("node:path");
const { HttpScreen, CdpScreen } = require("../src/cell-screens");
const { ChatVLM } = require("../src/vlm-client");
const { OraclePolicy } = require("../src/oracle-policy");
const { ScreenAgent } = require("../src/screen-agent");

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

async function main() {
  const args = parseArgs(process.argv.slice(2));
  if (args.help) {
    console.log(fs.readFileSync(__filename, "utf8").split("*/")[0]);
    return;
  }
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

  let policy;
  if ((args.policy || "model") === "oracle") policy = new OraclePolicy({ client: screen });
  else {
    const provider = args.provider || "local";
    const keyEnv = args["api-key-env"];
    policy = new ChatVLM({
      provider,
      model: args.model,
      apiUrl: args["api-url"],
      apiKey: keyEnv ? process.env[keyEnv] || "" : undefined,
      maxTokens: args["max-tokens"] ? Number(args["max-tokens"]) : undefined,
      extra: args["extra-json"] ? JSON.parse(args["extra-json"]) : {},
    });
  }

  const stamp = new Date().toISOString().replace(/[:.]/g, "-");
  const runDir = args["run-dir"] || path.join("runs", `${stamp}_${policy.name.replace(/[^\w.-]+/g, "_")}`);
  fs.mkdirSync(runDir, { recursive: true });
  const agent = new ScreenAgent({
    screen,
    policy,
    task,
    maxTurns: Number(args["max-turns"] || 150),
    timeLimitS: Number(args["time-limit"] || 1800),
    tracePath: path.join(runDir, "trace.jsonl"),
    frameDir: args["save-frames"] ? path.join(runDir, "frames") : null,
    onEvent: (row) => {
      if (args.quiet) return;
      if (row.summary) return;
      if (row.error || row.parse_error) console.log(`t${row.turn} ! ${row.error || row.parse_error}`);
      else if (row.keys)
        console.log(`t${row.turn} model ${(row.model_ms / 1000).toFixed(2)}s  keys "${row.keys.join(" ")}"  -> ${row.result}${row.say ? `   | ${row.say}` : ""}`);
      else if (row.done) console.log(`t${row.turn} done claimed (verified: ${row.verified})`);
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

  console.log(`[robosky-agent] cell ${cellUrl} | screen ${screen.kind} | policy ${policy.name} | run ${runDir}`);
  console.log(`[robosky-agent] task: ${task}`);
  const summary = await agent.run();
  const final = await screen.state({ privileged: false }).catch(() => null);
  if (final) summary.progress = final.progress;
  fs.writeFileSync(path.join(runDir, "summary.json"), JSON.stringify(summary, null, 2));
  console.log(JSON.stringify(summary, null, 2));
  await screen.close();
}

main().catch((e) => {
  console.error(e.stack || String(e));
  process.exit(1);
});
