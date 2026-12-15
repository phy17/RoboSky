#!/usr/bin/env node
/**
 * RoboSky Interactive / One-Shot CLI Demo.
 *
 * Examples:
 *   node scripts/demo_cli.js --backend mock --scenario support_escape
 *   node scripts/demo_cli.js --provider openai_compat --api-url http://127.0.0.1:8000/v1/chat/completions --model Qwen4-35B-A3B
 */
const { spawn } = require("node:child_process");
const path = require("node:path");
const { RobotBridge } = require("../src/robot-bridge");
const { RoboSkySession } = require("../src/stream-session");

function parseArgs(argv) {
  const out = {
    backend: "mock",
    scenario: "support_escape",
    provider: "support_harness",
    port: 8766,
    apiUrl: process.env.ROBOSKY_API_URL || "http://127.0.0.1:8000/v1/chat/completions",
    apiKey: process.env.ROBOSKY_API_KEY || process.env.OPENAI_API_KEY || "",
    model: process.env.ROBOSKY_MODEL || "Qwen4-35B-A3B",
    prompt: "Sort the part into the instructed bin.",
  };
  for (let i = 2; i < argv.length; i++) {
    const k = argv[i], v = argv[i + 1];
    if (k === "--backend") { out.backend = v; i++; }
    else if (k === "--scenario") { out.scenario = v; i++; }
    else if (k === "--provider") { out.provider = v; i++; }
    else if (k === "--port") { out.port = Number(v); i++; }
    else if (k === "--api-url") { out.apiUrl = v; i++; }
    else if (k === "--api-key") { out.apiKey = v; i++; }
    else if (k === "--model") { out.model = v; i++; }
    else if (k === "--prompt") { out.prompt = v; i++; }
  }
  return out;
}

async function waitHealth(url, tries = 30) {
  for (let i = 0; i < tries; i++) {
    try {
      const r = await fetch(url);
      if (r.ok) return;
    } catch {}
    await new Promise((r) => setTimeout(r, 150));
  }
  throw new Error(`Timed out waiting for robot backend at ${url}`);
}

async function main() {
  const args = parseArgs(process.argv);
  let proc = null;
  const baseUrl = `http://127.0.0.1:${args.port}`;
  try {
    if (args.backend === "mock") {
      proc = spawn("python3", [
        path.join(__dirname, "..", "backend", "mock_robot_server.py"),
        "--port", String(args.port),
        "--scenario", args.scenario,
      ], { stdio: "inherit" });
      await waitHealth(`${baseUrl}/health`);
    }

    const bridge = new RobotBridge({ baseUrl });
    const session = new RoboSkySession({
      bridge,
      provider: args.provider,
      apiUrl: args.apiUrl,
      apiKey: args.apiKey,
      model: args.model,
      onEvent: (ev) => {
        if (ev.type === "step_done") {
          console.log(`[RoboSky] ${ev.step.action} -> ${ev.res.status}`, ev.res.recommendation?.recommended_action ? `(rec: ${ev.res.recommendation.recommended_action})` : "");
        }
      },
    });

    const out = await session.runCommand(args.prompt);
    console.log("\n=== RoboSky Episode Result ===");
    console.log(JSON.stringify({ status: out.status, answer: out.answer, rounds: out.trace?.length ?? 0 }, null, 2));
  } finally {
    if (proc) proc.kill("SIGTERM");
  }
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
