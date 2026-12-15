const test = require("node:test");
const assert = require("node:assert/strict");
const { spawn } = require("node:child_process");
const path = require("node:path");

const { validateSteps, parseLocalCommand } = require("../src/robot-commands");
const { SafetyGuard } = require("../src/safety-guard");
const { SupportProbeDecisionEngine } = require("../src/support-probe-client");
const { RobotBridge } = require("../src/robot-bridge");
const { RoboSkySession } = require("../src/stream-session");

test("robot-commands validates normalized coordinates and local fast-path commands", () => {
  assert.deepEqual(parseLocalCommand("home"), [{ action: "home" }]);
  assert.deepEqual(parseLocalCommand("探针"), [{ action: "probe_support" }]);
  assert.deepEqual(parseLocalCommand("sweep 800 700 500 500"), [
    { action: "sweep", x: 800, y: 700, tx: 500, ty: 500 },
  ]);
  assert.throws(() => validateSteps([{ action: "sweep", x: 1200, y: 500, tx: 500, ty: 500 }]));
  assert.throws(() => validateSteps([{ action: "vla_act", prompt: "" }]));
});

test("SafetyGuard blocks out-of-workspace motion and enforces epoch/E-Stop preemption", () => {
  const guard = new SafetyGuard();
  assert.throws(() => guard.checkWorkspace([{ action: "move_ee", x: 10, y: 500 }]));
  const t1 = guard.beginTurn();
  guard.assertActive(t1);
  guard.interrupt("human_moved");
  assert.throws(() => guard.assertActive(t1), /Cancelled/);
  guard.triggerEStop("emergency");
  assert.throws(() => guard.beginTurn(), /E-STOPPED/);
  guard.resetEStop();
  assert.ok(guard.beginTurn() > t1);
});

test("SupportProbeDecisionEngine covers all 4 cells of the 2x2 framework and cost model", () => {
  const eng = new SupportProbeDecisionEngine();
  // 1. In-support & changed -> vla_act
  const pOk = eng.evaluateProbe({ d_vlm: 0.015, m1: 0.90 });
  assert.equal(eng.recommendAction(pOk, { displacement_mm: 60 }).recommended_action, "vla_act");
  // 2. In-support & unchanged (ICRA local-sticky) -> nudge
  assert.equal(eng.recommendAction(pOk, { displacement_mm: 8 }).recommended_action, "nudge");
  // 3. Out-of-support (motor freeze) & reachable -> sweep
  const pFreeze = eng.evaluateProbe({ d_vlm: 0.08, m1: 0.08 });
  assert.equal(pFreeze.anomaly, "motor_freeze_collapse");
  assert.equal(eng.recommendAction(pFreeze, { reachable: true }).recommended_action, "sweep");
  // 4. Out-of-support (motor thrash jam) & post-sweep -> abort
  const pJam = eng.evaluateProbe({ d_vlm: 0.02, m1: 4.1 });
  assert.equal(pJam.anomaly, "motor_thrash_jam");
  assert.equal(eng.recommendAction(pJam, { post_sweep: true }).recommended_action, "abort");
  // Cost model check: FULL RGB (37.5%, 8.79s) beats Blind 2R (31.6%, 23.49s) at C=60s
  assert.ok(
    SupportProbeDecisionEngine.expectedCost(0.375, 8.79, 60) <
      SupportProbeDecisionEngine.expectedCost(0.316, 23.49, 60),
  );
});

test("End-to-end closed-loop execution against local mock robot server across all 4 scenarios", async () => {
  const port = 18765;
  const baseUrl = `http://127.0.0.1:${port}`;
  const proc = spawn("python3", [
    path.join(__dirname, "..", "backend", "mock_robot_server.py"),
    "--port", String(port),
  ]);

  try {
    for (let i = 0; i < 30; i++) {
      try {
        const r = await fetch(`${baseUrl}/health`);
        if (r.ok) break;
      } catch {}
      await new Promise((r) => setTimeout(r, 120));
    }

    const bridge = new RobotBridge({ baseUrl });
    const session = new RoboSkySession({ bridge, provider: "support_harness" });

    // Scenario A: Support escape -> Pre-Probe -> Sweep -> Re-Probe -> VLA Success
    await fetch(`${baseUrl}/reset`, { method: "POST", body: JSON.stringify({ scenario: "support_escape" }) });
    const resEscape = await session.runCommand("Put part into bin");
    assert.equal(resEscape.status, "task_success");
    const actsEscape = resEscape.trace.flatMap((t) => t.steps.map((s) => s.action));
    assert.deepEqual(actsEscape, ["probe_support", "sweep", "probe_support", "vla_act"]);

    // Scenario B: Dead-zone trap -> Pre-Probe -> Sweep -> Re-Probe flags still-OOD -> Abort (0 wasted VLA retry!)
    await fetch(`${baseUrl}/reset`, { method: "POST", body: JSON.stringify({ scenario: "deadzone_trap" }) });
    const resDead = await session.runCommand("Put part into bin");
    assert.equal(resDead.status, "aborted");
    const actsDead = resDead.trace.flatMap((t) => t.steps.map((s) => s.action));
    assert.deepEqual(actsDead, ["probe_support", "sweep", "probe_support", "abort"]);

    // Scenario C: ICRA local-sticky -> Pre-Probe -> Nudge + VLA Success
    await fetch(`${baseUrl}/reset`, { method: "POST", body: JSON.stringify({ scenario: "in_support_sticky" }) });
    const resSticky = await session.runCommand("Put part into bin");
    assert.equal(resSticky.status, "task_success");
    const actsSticky = resSticky.trace.flatMap((t) => t.steps.map((s) => s.action));
    assert.deepEqual(actsSticky, ["probe_support", "nudge", "vla_act"]);

    // Scenario D: Local fast-path bypass
    const resHome = await session.runCommand("home");
    assert.equal(resHome.mode, "local_fastpath");
    assert.equal(resHome.status, "done");
  } finally {
    proc.kill("SIGTERM");
  }
});
