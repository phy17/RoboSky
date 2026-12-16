/**
 * RoboSky screen agent: a vision-language model operates the robot cell by watching the
 * cell's screen and pressing keys (and, on cells that have one, its mouse: goto(x,y)) -
 * Opensky's desktop loop, pointed at a robot.
 *
 * Per turn: capture the screen -> one model call (screenshot + short history) -> validate
 * the key batch -> press -> record. Kept from Opensky:
 *   - an epoch token per turn, so an operator stop drops a late model reply (SafetyGuard);
 *   - the whole batch is validated before any key is pressed;
 *   - the fresh screen after every batch is what the model sees next, with the result line;
 *   - unchanged-screen and oscillation checks are fed back as warnings, and repeated
 *     failures stop the run instead of thrashing.
 * Added for speed:
 *   - the pointer (goto) lets one reply travel, pick and place instead of stepping 2 cm per key;
 *   - the step reply carries the next frame and the success flag (one round trip per turn);
 *   - with a streaming policy and keysFirst, the batch is pressed as soon as the reply's
 *     "keys" string is complete, while the model is still writing its narration.
 */

const fs = require("node:fs");
const path = require("node:path");
const { SafetyGuard } = require("./safety-guard");
const { parseKeySequence, keyTableText, actionMenuText, netMove, compressKeys, MAX_KEYS_PER_BATCH } = require("./cell-keys");

/**
 * The robot's own action menu (the cell's /api/keys "actions"), or "" for a cell without one,
 * which keeps the prompt byte-identical to the key-only prompt (--actions keys).
 */
function actionsBlock(actions) {
  if (!actions || !actions.length) return "";
  const names = new Set(actions.map((a) => a.name));
  const eg = names.has("pick") && names.has("place")
    ? ` For example "pick(612,548) place(868,452,10)" picks up the object at one point and drops it into a box there from 10 cm.`
    : "";
  return `
MORE ACTIONS: choose freely between these, the keys and goto, whatever finishes the task in the fewest turns;
each one counts as one action in the batch. Positions are ruler points (x,y), distances and heights are cm,
angles are degrees. A skill (pick, place, ...) runs a whole routine and stops at the first surprise (a missed
grasp, a refused move); LAST KEYS then says where it stopped.${eg}
${actionMenuText(actions)}
`;
}

function replyFormat(keysFirst) {
  return keysFirst
    ? `Reply with ONLY one JSON object, keys first, no other text:
{"keys": "<actions, e.g. 'goto(412,233) f*10 g'>", "say": "<one short sentence about what you see and do>", "done": false}`
    : `Reply with ONLY one JSON object, no other text:
{"say": "<one short sentence about what you see and do>", "keys": "<keys, e.g. 'w*3 a f f'>", "done": false}`;
}

function example(keysFirst, say, keys, done = false) {
  return keysFirst ? JSON.stringify({ keys, say, done }) : JSON.stringify({ say, keys, done });
}

/** Prompt for cells without a pointer: keys only (the original RoboSky prompt). */
function keysOnlyPrompt(task, keysFirst, actions = []) {
  const ex = (say, keys, done) => example(keysFirst, say, keys, done);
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
${actionsBlock(actions)}
HOW TO PICK AND PLACE ONE PART
1. Choose the arm: press 1 (left) or 2 (right). Prefer the arm on the same side as the destination box.
2. Raise to about 12-20 cm (r) before travelling, so you do not knock other parts.
3. Travel in long batches: each move key is 2 cm, so "w*10" covers 20 cm. Put the filled dot (or the cross)
   on the centre of the part, checking the top camera after each batch.
4. Fine-align with 1-2 keys, using the wrist camera: the part must sit BETWEEN the two light-blue fingers,
   not in front of or behind them.
5. Lower with f until the gripper stops at the table (height about 1-2 cm; extra f presses there do nothing),
   then press g. The gripper chip must show "CLOSED + PART".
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
${ex("Right arm is far from the white part; select it and travel left and down the image.", "2 r*4 a*4 s*3")}
${ex("The dot is about 6 cm right of the white part; move left.", "a*3")}
${ex("Dot is on the part; lower to the table and grasp.", "f*10 g")}
${ex("Holding the part; lift and carry it toward the blue box at the top right.", "r*8 w*4")}
${ex("Over the middle of the blue box; release.", "o")}
${ex("Grasp missed; raise, nudge toward the part, lower and retry.", "r d f g")}
${ex("Both parts are in the correct boxes and Task done shows YES.", "", true)}

${replyFormat(keysFirst)}
Set "done": true (with empty keys) only when the "Task done" chip shows YES.`;
}

/** Prompt for cells with the goto pointer: travel and align by pointing, keys for corrections. */
function pointerPrompt(task, keysFirst, howto = "", howtoExamples = [], actions = []) {
  const ex = (say, keys, done) => example(keysFirst, say, keys, done);
  if (howto) return pointerPromptWithHowto(task, keysFirst, howto, howtoExamples, actions);
  return `You operate a two-arm robot by LOOKING AT ITS SCREEN and using its KEYBOARD and MOUSE, like playing a game.

TASK: ${task}

THE SCREEN
- TOP CAMERA (large image, left): the table seen from above; the robot base is at the bottom edge.
  The LEFT arm's gripper is the BLUE ring labelled "L", the RIGHT arm's gripper is the ORANGE ring "R".
  The cross at the centre of a ring is where that gripper's fingertips are; the label gives the fingertip height
  above the table in cm. When the camera views the table at an angle, a dashed line runs from the ring down to a
  small FILLED DOT: the point on the table straight below the fingertips. Without a dot, the cross is the dot.
- RULERS on the TOP CAMERA: x runs from 0 (left edge) to 1000 (right edge), labelled along the bottom; y runs from
  0 (top edge) to 1000 (bottom edge), labelled along the right side; faint grid lines every 100. Read every
  position you need off these rulers.
- WRIST CAMERA (top right): the ACTIVE arm's camera looking down past its gripper; use it to check alignment and
  what the gripper holds.
- Status chips: active arm, Steps, each gripper OPEN/CLOSED ("+ PART" while it holds something), each arm's
  height and the ruler position of its dot ("LEFT at 20cm 344,729": 20 cm high, dot at x=344, y=729), the number
  of parts in each box, and "Task done".
- LAST KEYS line at the bottom: what your previous actions did. Red text means an action was refused and why.

ACTIONS (one reply = one batch, run in order)
  goto(x,y)    MOUSE: move the active gripper, at its current height, so that its DOT lands on ruler point (x,y).
               One goto travels the whole way to a part or a box.
${keyTableText()}
w/s/a/d move 2 cm toward the top/bottom/left/right of the TOP CAMERA image: use them only for small corrections.
f at the table and r at the top do nothing, so "f*10" always ends at the table.
${actionsBlock(actions)}
HOW TO SORT A PART
1. Use the arm on the same side as the part's destination box: 1 = left arm, 2 = right arm. Find the BLUE and the
   RED box on the TOP camera first: either box can be on either side, so never assume (the examples below are from
   another layout). An arm cannot reach far into the other half of the table ("could not reach").
2. PICK in one reply: "goto(x,y) f*10 g r*9", with (x,y) = the CENTRE of the part read from the rulers:
   travel there, lower to the table, grasp, lift.
3. PLACE in one reply: "goto(x,y) o", with (x,y) = the MIDDLE of the correct box; then check the box count went up.
   When you are sure of both points, PICK and PLACE in the same reply: "goto(px,py) f*10 g r*9 goto(bx,by) o".
4. A missed grasp stops the batch right after g ("grasp caught nothing", gripper open at the table). Compare the dot
   with the part on the top camera and the wrist camera, then retry with a correction, e.g. "goto(x,y) g r*9"
   (a short goto of up to 6 cm is allowed at the table) or 1-2 move keys and g.
5. CLEAN or DIRTY? Parts look small on the top camera, so decide from the WRIST camera: hovering over a part at
   travel height (a bare "goto(x,y)") shows it large there. A wrong box costs many turns to undo, so when a part
   is not obviously clean or dirty on the top camera, hover first and decide next turn. Save turns by ending a
   batch with a hover over the next part: "... goto(bx,by) o goto(nx,ny)". If the next part needs the other arm,
   start with h (both arms home) so the arms do not block each other.
   DIRTY / defective parts are black or carry dark stains or marks; CLEAN parts are white or plain and light-coloured
   all over. Read the TASK line for details of this cell's parts.

RULES
- At most ${MAX_KEYS_PER_BATCH} actions per reply; goto counts as one, "f*10" as ten.
- A goto longer than 6 cm is refused while the gripper is below 8 cm (it would sweep the table): raise first.
  "r*9" after a grasp takes care of this.
- "too close to the other arm": the idle arm is in the way; press h (both arms home), then select your arm again.
- Always read LAST KEYS and the status chips before deciding; never assume an action worked.
- Do not repeat a refused action without changing something first.

EXAMPLES OF GOOD REPLIES (the coordinates depend on what you see)
${ex("Dirty part at about (612,548), right side: right arm picks it.", "2 goto(612,548) f*10 g r*9")}
${ex("Holding the dirty part; carry it over the middle of the red box and release.", "goto(868,452) o")}
${ex("Clean part at (391,564) and the blue box at (130,452): pick and place in one go with the left arm.", "1 goto(391,564) f*10 g r*9 goto(130,452) o")}
${ex("The wrist camera shows brown blotches on the part under the left arm: dirty, so the right arm takes it; then hover over the next part.", "h 2 goto(390,565) f*10 g r*9 goto(868,452) o goto(612,380)")}
${ex("Grasp missed: the dot is about 3 cm left of the part centre; nudge right and retry.", "goto(640,548) g r*9")}
${ex("All parts are sorted and Task done shows YES.", "", true)}

${replyFormat(keysFirst)}
Set "done": true (with empty keys) only when the "Task done" chip shows YES.`;
}

/**
 * The pointer prompt for a cell whose task is not sorting into boxes (e.g. the Isaac "hi"
 * scene): the screen and action sections are shared, the procedure and examples come from the
 * cell (/api/state howto, howto_examples).
 */
function pointerPromptWithHowto(task, keysFirst, howto, howtoExamples, actions = []) {
  const ex = (say, keys, done) => example(keysFirst, say, keys, done);
  const base = pointerPrompt(task, keysFirst, "", [], actions);
  const head = base.slice(0, base.indexOf("HOW TO SORT A PART"));
  const rules = base.slice(base.indexOf("RULES\n"), base.indexOf("EXAMPLES OF GOOD REPLIES"));
  const examples = howtoExamples.map(([say, keys]) => ex(say, keys));
  examples.push(ex("Every part of the task is finished and Task done shows YES.", "", true));
  return `${head.replace("the number\n  of parts in each box, and", "the task's progress, and")}HOW TO DO THIS TASK
${howto}

${rules.replace('  "r*9" after a grasp takes care of this.\n', "")}EXAMPLES OF GOOD REPLIES (the coordinates depend on what you see)
${examples.join("\n")}

${replyFormat(keysFirst)}
Set "done": true (with empty keys) only when the "Task done" chip shows YES.`;
}

function systemPrompt(task, { pointer = false, keysFirst = false, howto = "", howtoExamples = [], actions = [], selfJudge = false } = {}) {
  const p = pointer ? pointerPrompt(task, keysFirst, howto, howtoExamples, actions) : keysOnlyPrompt(task, keysFirst, actions);
  return selfJudge ? selfJudgePrompt(p) : p;
}

/**
 * Self-judged runs (--self-judge): the cell shows no progress and no "Task done" chip, so the model alone
 * decides when the task is finished; its "done" ends the run (the cell's own check is only logged).
 */
function selfJudgePrompt(p) {
  return p
    .replace(/, the task's progress, and "Task done"\./, ". No chip tells you whether the task is done.")
    .replace(/, the number\n {2}of parts in each box, and "Task done"\./, ". No chip tells you whether the task is done.")
    .replace(/ and (?:Task done shows YES|"Task done" shows YES)\./g, ", as the TOP camera shows.")
    .replace(
      /Set "done": true \(with empty keys\) only when the "Task done" chip shows YES\./,
      'Set "done": true (with empty keys) when you have checked on the TOP camera that the task is complete. Nobody\nchecks it for you, and the run ends there.',
    );
}

function turnText({ turn, history, warnings }) {
  const recent = history.slice(-8).map((h) => `- turn ${h.turn}: keys "${compressKeys(h.keys)}" -> ${h.result}`);
  const lines = [`Turn ${turn}.`];
  lines.push(recent.length ? `Your recent actions (oldest first):\n${recent.join("\n")}` : "This is your first look at the screen.");
  for (const w of warnings) lines.push(`WARNING: ${w}`);
  lines.push('Look at the current screen and reply with the JSON object {"say", "keys", "done"}.');
  return lines.join("\n");
}

class ScreenAgent {
  constructor({ screen, policy, task, maxTurns = 150, timeLimitS = 1800, maxFailures = 6, guard, onEvent, tracePath, frameDir, pointer, keysFirst = false, earlyPress = true, howto = "", howtoExamples = [], actions = [], selfJudge = false } = {}) {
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
    this.pointer = pointer !== undefined ? Boolean(pointer) : Boolean(screen && screen.pointer);
    this.keysFirst = Boolean(keysFirst);
    this.earlyPress = Boolean(earlyPress);
    this.howto = howto || "";
    this.howtoExamples = howtoExamples || [];
    this.actions = actions || [];
    this.selfJudge = Boolean(selfJudge);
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

  async _progress() {
    try {
      const st = await this.screen.state({ privileged: false });
      return st.progress === undefined ? { success: Boolean(st.success) } : st.progress;
    } catch {
      return null;
    }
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
    const system = systemPrompt(this.task, { pointer: this.pointer, keysFirst: this.keysFirst, howto: this.howto, howtoExamples: this.howtoExamples, actions: this.actions, selfJudge: this.selfJudge });
    const totals = { turns: 0, keys: 0, modelMs: 0, captureMs: 0, pressMs: 0, failures: 0, parseErrors: 0, earlyTurns: 0 };
    let prevHash = null;
    let lastKeys = [];
    let consecutiveFailures = 0;
    let doneClaims = 0;
    let status = "max_turns";
    let nextShot = null; // the frame that came back with the last key batch
    const withFrame = typeof this.screen.press === "function" && this.screen.kind === "http";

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
      const tTurn = Date.now();
      const shot = nextShot || (await this.screen.capture());
      nextShot = null;
      totals.captureMs += shot.ms;
      if (this.frameDir) fs.writeFileSync(path.join(this.frameDir, `turn_${String(turn).padStart(4, "0")}.jpg`), Buffer.from(shot.base64, "base64"));

      const warnings = [];
      if (prevHash && shot.hash === prevHash && lastKeys.length) warnings.push("the screen did not change after your last keys.");
      const recentMoves = netMove(history.slice(-4).flatMap((h) => h.keys));
      if (recentMoves.moves >= 10 && Math.abs(recentMoves.x) + Math.abs(recentMoves.y) + Math.abs(recentMoves.z) <= 2) {
        warnings.push("your last moves cancel each other out (oscillation). Stop, re-read the screen, then commit to one direction.");
      }
      prevHash = shot.hash;

      // Early press: a streaming policy reports the keys as soon as they are complete; the
      // batch is validated and pressed right then, while the reply is still being written.
      let early = null;
      const onKeys = this.earlyPress
        ? (keysStr) => {
            if (early) return;
            let keys;
            try {
              keys = parseKeySequence(keysStr);
            } catch {
              return; // the normal path reports the parse error to the model
            }
            if (!keys.length) return;
            try {
              this.guard.assertActive(token);
            } catch {
              return;
            }
            early = { keys, at: Date.now(), promise: this.screen.press(keys, { withFrame }) };
            early.promise.catch(() => {}); // awaited below; avoid an unhandled rejection meanwhile
          }
        : undefined;

      let decision;
      try {
        decision = await this.policy.decide({ system, text: turnText({ turn, history, warnings }), image: shot, onKeys });
      } catch (e) {
        totals.failures++;
        consecutiveFailures++;
        let pressed = null;
        if (early) {
          // the stream broke after the keys had been sent: they ran, so record them
          pressed = await early.promise.catch((err) => ({ ok: false, executed: [], result_line: `REFUSED: ${err.message}` }));
          history.push({ turn, keys: early.keys, result: pressed.result_line || (pressed.ok ? "ok" : "refused") });
          lastKeys = early.keys;
        }
        this._record({ turn, t: Date.now(), error: `model: ${e.message}`, keys: early ? early.keys : undefined, result: pressed ? pressed.result_line : undefined });
        if (consecutiveFailures >= this.maxFailures) {
          status = "model_errors";
          break;
        }
        continue;
      }
      totals.modelMs += decision.ms;
      if (!early) {
        try {
          this.guard.assertActive(token); // operator stopped while the model was thinking
        } catch {
          status = this.stopped ? "stopped" : "interrupted";
          this._record({ turn, t: Date.now(), dropped: "late model reply after operator stop" });
          break;
        }
      }

      const out = decision.json || {};
      const say = typeof out.say === "string" ? out.say.slice(0, 300) : "";
      if (say) this.screen.say(say);
      let keys = early ? early.keys : [];
      let parseError = early ? null : decision.parseError || null;
      if (!early && !parseError) {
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
        if (this.selfJudge) {  // the model decides; the cell's own check is logged for evaluation only
          status = "claimed_done";
          this._record({ turn, t: Date.now(), model_ms: decision.ms, say, done: true, cell_success: await this._isDone() });
          break;
        }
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

      let res;
      let actAt;
      if (early) {
        totals.earlyTurns++;
        actAt = early.at;
        res = await early.promise.catch((e) => ({ ok: false, executed: [], result_line: `REFUSED: ${e.message}`, ms: 0 }));
      } else {
        this.guard.assertActive(token);
        actAt = Date.now();
        res = await this.screen.press(keys, { withFrame });
      }
      totals.pressMs += res.ms || 0;
      totals.keys += (res.executed || []).length;
      lastKeys = keys;
      consecutiveFailures = res.ok ? 0 : consecutiveFailures + 1;
      history.push({ turn, keys, result: res.result_line || (res.ok ? "ok" : "refused") });
      if (res.frame) nextShot = res.frame;
      this._record({
        turn,
        t: Date.now(),
        capture_ms: shot.ms,
        model_ms: decision.ms,
        keys_ms: decision.keysMs ?? null,
        early: Boolean(early),
        act_ms: actAt - tTurn, // turn start -> first key sent: the latency a watcher sees
        press_ms: res.ms,
        turn_ms: Date.now() - tTurn,
        keys: compressKeys(keys),
        say,
        ok: res.ok,
        stopped: res.stopped,
        result: res.result_line,
        cell_timing: res.timing,
        usage: decision.usage,
        ...(this.selfJudge ? { cell_progress: await this._progress() } : {}),  // evaluation only, never in the prompt
      });
      const done = this.selfJudge ? false : typeof res.success === "boolean" ? res.success : await this._isDone();
      if (done) {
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
    const summary = {
      status,
      ...totals,
      wallS: Math.round((Date.now() - t0) / 100) / 10,
      policy: this.policy.name,
      screen: this.screen.kind,
      pointer: this.pointer,
      keysFirst: this.keysFirst,
    };
    if (this.selfJudge) {
      summary.selfJudge = true;
      summary.cellSuccess = await this._isDone();  // the cell's own check of the final state, never shown to the model
    }
    this._record({ summary });
    if (this.trace) fs.closeSync(this.trace);
    return summary;
  }
}

module.exports = { ScreenAgent, systemPrompt, selfJudgePrompt, turnText };
