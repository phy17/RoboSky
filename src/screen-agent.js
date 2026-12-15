/**
 * RoboSky screen agent: a vision-language model operates the robot cell by watching the
 * cell's screen and pressing keys - Opensky's desktop loop, pointed at a robot.
 *
 * Per turn: capture the screen -> one model call (screenshot + short history) -> validate
 * the key batch -> press -> record. Kept from Opensky:
 *   - an epoch token per turn, so an operator stop drops a late model reply (SafetyGuard);
 *   - the whole batch is validated before any key is pressed (<= 8 keys);
 *   - the fresh screen after every batch is what the model sees next, with the result line;
 *   - unchanged-screen and oscillation checks are fed back as warnings, and repeated
 *     failures stop the run instead of thrashing.
 */

const fs = require("node:fs");
const path = require("node:path");
const { SafetyGuard } = require("./safety-guard");
const { parseKeySequence, keyTableText, netMove, MAX_KEYS_PER_BATCH } = require("./cell-keys");

function systemPrompt(task) {
  return `You operate a two-arm robot by LOOKING AT ITS SCREEN and PRESSING KEYS, like playing a game.

TASK: ${task}

THE SCREEN
- TOP CAMERA (large image, left): the table seen from above; the robot base is at the bottom edge.
  The LEFT arm's gripper is the BLUE ring labelled "L", the RIGHT arm's gripper is the ORANGE ring "R".
  The cross at the centre of a ring is where that gripper's fingertips are; the label gives the fingertip
  height above the table in cm, and the ring grows with height. When the camera views the table at an angle,
  a dashed line runs from the ring down to a small FILLED DOT: the point on the table straight below the
  fingertips. To align over a part, put that dot (or, without a dot, the cross) on the centre of the part.
- WRIST CAMERA (top right): the ACTIVE arm's camera looking down past its gripper. Use it for fine alignment
  and to check what the gripper holds.
- Status chips: active arm, Steps, each gripper OPEN/CLOSED ("+ PART" while it holds something), heights,
  number of parts in each box, and "Task done".
- LAST KEYS line at the bottom: what your previous keys did. Red text means a key was refused and why.

KEYS (one key = one step; moves are 2 cm)
${keyTableText()}
w/s/a/d move toward the top/bottom/left/right of the TOP CAMERA image.

HOW TO PICK AND PLACE ONE PART
1. Choose the arm: press 1 (left) or 2 (right). Prefer the arm on the same side as the destination box.
2. Raise to about 12-20 cm (r) before travelling, so you do not knock other parts.
3. Travel in long batches: each move key is 2 cm, so "w*10" covers 20 cm. Put the filled dot (or the cross)
   on the centre of the part, checking the top camera after each batch.
4. Fine-align with 1-2 keys, using the wrist camera: the part must sit BETWEEN the two light-blue fingers,
   not in front of or behind them.
5. Lower with f until the gripper stops at the table (height about 1-2 cm; "blocked: ... at the table" is
   normal there), then press g. The gripper chip must show "CLOSED + PART".
   "grasp caught nothing" or "caught only an edge" means you were not centred: raise 2 cm, re-align (check the
   wrist camera), lower, grasp again.
6. Raise (r) to about 20 cm, move over the middle of the correct box, press o, and check the box count went up.
7. Judge each part from the picture: DIRTY / defective parts are black or carry dark stains or marks; CLEAN parts
   are white or plain and light-coloured all over.

RULES
- Send at most ${MAX_KEYS_PER_BATCH} keys per reply. Use long batches for travel and 1-2 keys near a part.
- Always read LAST KEYS and Steps before deciding; never assume a key worked.
- Do not repeat a refused key without changing something first.
- Move only the active arm; switch arms with 1 / 2 only when you start on the next part.

EXAMPLES OF GOOD REPLIES (the numbers depend on what you see)
{"say": "Right arm is far from the white part; select it and travel left and down the image.", "keys": "2 r*4 a*4 s*3", "done": false}
{"say": "The dot is about 6 cm right of the white part; move left.", "keys": "a*3", "done": false}
{"say": "Dot is on the part; lower to the table and grasp.", "keys": "f*10 g", "done": false}
{"say": "Holding the part; lift and carry it toward the blue box at the top right.", "keys": "r*8 w*4", "done": false}
{"say": "Over the middle of the blue box; release.", "keys": "o", "done": false}
{"say": "Grasp missed; raise, nudge toward the part, lower and retry.", "keys": "r d f g", "done": false}
{"say": "Both parts are in the correct boxes and Task done shows YES.", "keys": "", "done": true}

Reply with ONLY one JSON object, no other text:
{"say": "<one short sentence about what you see and do>", "keys": "<keys, e.g. 'w*3 a f f'>", "done": false}
Set "done": true (with empty keys) only when the "Task done" chip shows YES.`;
}

function turnText({ turn, history, warnings }) {
  const recent = history.slice(-8).map((h) => `- turn ${h.turn}: keys "${h.keys.join(" ")}" -> ${h.result}`);
  const lines = [`Turn ${turn}.`];
  lines.push(recent.length ? `Your recent actions (oldest first):\n${recent.join("\n")}` : "This is your first look at the screen.");
  for (const w of warnings) lines.push(`WARNING: ${w}`);
  lines.push('Look at the current screen and reply with the JSON object {"say", "keys", "done"}.');
  return lines.join("\n");
}

class ScreenAgent {
  constructor({ screen, policy, task, maxTurns = 150, timeLimitS = 1800, maxFailures = 6, guard, onEvent, tracePath, frameDir } = {}) {
    this.screen = screen;
    this.policy = policy;
    this.task = task;
    this.maxTurns = maxTurns;
    this.timeLimitS = timeLimitS;
    this.maxFailures = maxFailures;
    this.guard = guard || new SafetyGuard();
    this.onEvent = onEvent || (() => {});
    this.trace = tracePath ? fs.openSync(tracePath, "a") : null;
    this.frameDir = frameDir || null;
    if (this.frameDir) fs.mkdirSync(this.frameDir, { recursive: true });
    this.stopped = false;
  }

  /** Operator stop: invalidates the turn in flight (a late model reply is dropped). */
  stop(reason = "operator_stop") {
    this.stopped = true;
    this.guard.interrupt(reason);
  }

  _record(row) {
    if (this.trace) fs.writeSync(this.trace, `${JSON.stringify(row)}\n`);
    this.onEvent(row);
  }

  async _isDone() {
    try {
      const st = await this.screen.state({ privileged: false });
      return Boolean(st.success);
    } catch {
      return false;
    }
  }

  async run() {
    const t0 = Date.now();
    const history = [];
    const system = systemPrompt(this.task);
    const totals = { turns: 0, keys: 0, modelMs: 0, captureMs: 0, pressMs: 0, failures: 0, parseErrors: 0 };
    let prevHash = null;
    let lastKeys = [];
    let consecutiveFailures = 0;
    let doneClaims = 0;
    let status = "max_turns";

    for (let turn = 1; turn <= this.maxTurns; turn++) {
      if (this.stopped) {
        status = "stopped";
        break;
      }
      if ((Date.now() - t0) / 1000 > this.timeLimitS) {
        status = "time_limit";
        break;
      }
      let token;
      try {
        token = this.guard.beginTurn();
      } catch {
        status = "estopped";
        break;
      }
      totals.turns = turn;
      const shot = await this.screen.capture();
      totals.captureMs += shot.ms;
      if (this.frameDir) fs.writeFileSync(path.join(this.frameDir, `turn_${String(turn).padStart(4, "0")}.jpg`), Buffer.from(shot.base64, "base64"));

      const warnings = [];
      if (prevHash && shot.hash === prevHash && lastKeys.length) warnings.push("the screen did not change after your last keys.");
      const recentMoves = netMove(history.slice(-4).flatMap((h) => h.keys));
      if (recentMoves.moves >= 10 && Math.abs(recentMoves.x) + Math.abs(recentMoves.y) + Math.abs(recentMoves.z) <= 2) {
        warnings.push("your last moves cancel each other out (oscillation). Stop, re-read the screen, then commit to one direction.");
      }
      prevHash = shot.hash;

      let decision;
      try {
        decision = await this.policy.decide({ system, text: turnText({ turn, history, warnings }), image: shot });
      } catch (e) {
        totals.failures++;
        consecutiveFailures++;
        this._record({ turn, t: Date.now(), error: `model: ${e.message}` });
        if (consecutiveFailures >= this.maxFailures) {
          status = "model_errors";
          break;
        }
        continue;
      }
      totals.modelMs += decision.ms;
      try {
        this.guard.assertActive(token); // operator stopped while the model was thinking
      } catch {
        status = this.stopped ? "stopped" : "interrupted";
        this._record({ turn, t: Date.now(), dropped: "late model reply after operator stop" });
        break;
      }

      const out = decision.json || {};
      const say = typeof out.say === "string" ? out.say.slice(0, 300) : "";
      if (say) this.screen.say(say);
      let keys = [];
      let parseError = decision.parseError || null;
      if (!parseError) {
        try {
          keys = parseKeySequence(out.keys ?? "");
        } catch (e) {
          parseError = e.message;
        }
      }
      if (parseError) {
        totals.parseErrors++;
        consecutiveFailures++;
        history.push({ turn, keys: [], result: `your reply was rejected (${parseError}); nothing was pressed` });
        this._record({ turn, t: Date.now(), model_ms: decision.ms, raw: String(decision.raw).slice(0, 600), parse_error: parseError });
        lastKeys = [];
        if (consecutiveFailures >= this.maxFailures) {
          status = "parse_errors";
          break;
        }
        continue;
      }

      if (out.done === true && keys.length === 0) {
        if (await this._isDone()) {
          status = "success";
          this._record({ turn, t: Date.now(), model_ms: decision.ms, say, done: true, verified: true });
          break;
        }
        doneClaims++;
        history.push({ turn, keys: [], result: 'you said done, but the "Task done" chip says no - keep working' });
        this._record({ turn, t: Date.now(), model_ms: decision.ms, say, done: true, verified: false });
        if (doneClaims >= 3) {
          status = "false_done";
          break;
        }
        continue;
      }
      if (keys.length === 0) {
        history.push({ turn, keys: [], result: "you pressed no keys" });
        consecutiveFailures++;
        if (consecutiveFailures >= this.maxFailures) {
          status = "idle";
          break;
        }
        continue;
      }

      this.guard.assertActive(token);
      const res = await this.screen.press(keys);
      totals.pressMs += res.ms || 0;
      totals.keys += (res.executed || []).length;
      lastKeys = keys;
      consecutiveFailures = res.ok ? 0 : consecutiveFailures + 1;
      history.push({ turn, keys, result: res.result_line || (res.ok ? "ok" : "refused") });
      this._record({
        turn,
        t: Date.now(),
        capture_ms: shot.ms,
        model_ms: decision.ms,
        press_ms: res.ms,
        keys,
        say,
        ok: res.ok,
        result: res.result_line,
        cell_timing: res.timing,
        usage: decision.usage,
      });
      if (await this._isDone()) {
        status = "success";
        break;
      }
      if (consecutiveFailures >= this.maxFailures) {
        status = "stalled";
        break;
      }
    }
    if (this.frameDir) {
      try {
        const last = await this.screen.capture();
        fs.writeFileSync(path.join(this.frameDir, "final.jpg"), Buffer.from(last.base64, "base64"));
      } catch {
        // the final frame is a nicety
      }
    }
    const summary = { status, ...totals, wallS: Math.round((Date.now() - t0) / 100) / 10, policy: this.policy.name, screen: this.screen.kind };
    this._record({ summary });
    if (this.trace) fs.closeSync(this.trace);
    return summary;
  }
}

module.exports = { ScreenAgent, systemPrompt, turnText };
