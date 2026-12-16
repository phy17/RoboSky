/**
 * Scripted oracle for the cell: plays the SAME keys an agent would, but decides from the
 * cell's privileged ground truth (/api/state -> privileged) instead of the screen.
 *
 * It is a test instrument, not an agent: it checks that keys -> action units -> robot
 * (sim or Isaac Lab IK) can finish Task 1 at all, measures the cell's own latency, and
 * gives an upper bound to compare screen-watching models against. It never looks at pixels.
 *
 * pointer: true plays the goto(x,y) action space instead (travel by pointing, a whole pick and
 * place per batch) - the lower bound on turns for that action space. pointNoise (in goto
 * units, 1000 = image width) adds Gaussian error to every point, to see how the action space
 * holds up when the pointing is as imprecise as a real model's.
 */

const { MAX_KEYS_PER_BATCH, MAX_REPEAT } = require("./cell-keys");

const MOVE_KEYS = ["w", "s", "a", "d"];

function dist2(a, b) {
  return Math.hypot(a[0] - b[0], a[1] - b[1]);
}

/** Small seeded PRNG (mulberry32) so noisy runs are reproducible. */
function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

class OraclePolicy {
  constructor({ client, alignTol, pointer = false, pointNoise = 0, seed = 1 } = {}) {
    this.client = client; // anything with state()
    this.alignTol = alignTol; // metres; default 0.6 * step
    this.pointer = pointer;
    this.pointNoise = pointNoise;
    this.rand = rng(seed);
    this.name = pointer ? `oracle-pointer${pointNoise ? `-noise${pointNoise}` : ""}:privileged-state` : "oracle:privileged-state";
    this.attempts = new Map(); // part id -> grasp attempts
  }

  _gauss() {
    const u = Math.max(this.rand(), 1e-12);
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * this.rand());
  }

  _goto(panel) {
    const j = (v) => Math.min(1000, Math.max(0, Math.round(v + this.pointNoise * this._gauss())));
    return `goto(${j(panel[0])},${j(panel[1])})`;
  }

  /** Same interface as ChatVLM.decide(): returns { json: {say, keys, done}, ms, raw }. */
  async decide() {
    const t0 = Date.now();
    const st = await this.client.state({ privileged: true });
    const plan = this.plan(st);
    return { json: plan, raw: JSON.stringify(plan), ms: Date.now() - t0, usage: null };
  }

  /**
   * goto action space: carry = "raise if low, goto box, o"; pick = "goto part, f*10, g, lift"
   * followed by the carry in the same batch when it fits. A missed grasp stops the batch in
   * the cell; the next plan sees the part still on the table and tries again.
   */
  /**
   * "hi" scene (privileged.targets = squares to fill): pick the loose cube nearest an arm that
   * still has squares to fill, lift it to travel height, goto the square, set it down (f*10 o).
   * Each arm fills its own half of the word; the arms home ("h") before the other one starts
   * so they never meet over the letters.
   */
  planTargets(st) {
    const P = st.privileged;
    const arms = st.arms;
    const step = P.step_m;
    const keys = [];
    const rep = (k, n) => {
      for (let i = 0; i < Math.min(n, MAX_REPEAT); i++) keys.push(k);
    };
    const select = (arm) => {
      if (st.active_arm !== arm) keys.push(arm === "left" ? "1" : "2");
    };
    const lowZ = P.low_travel_z;
    const finish = (say) => ({ say, keys: keys.join(" "), done: false });
    const open = P.targets.filter((t) => !t.filled);
    if (open.length === 0) return { say: "Hi is complete", keys: "", done: true };
    const other = (a) => (a === "left" ? "right" : "left");
    const raiseTo = (arm, z) => {
      if (arms[arm].ee[2] < z - 1e-6) rep("r", Math.ceil((z - arms[arm].ee[2]) / step - 1e-6));
    };
    const place = (arm, say, shape) => {
      const fits = open.filter((t) => !shape || !t.shape || t.shape === shape);
      const mine = fits.filter((t) => t.arm === arm);
      const pool = mine.length ? mine : fits.length ? fits : open;
      let t = pool[0];
      for (const c of pool) if (dist2(arms[arm].ee, c.xy) < dist2(arms[arm].ee, t.xy)) t = c;
      keys.push(this._goto(t.panel));
      rep("f", 10);
      keys.push("o");
      return finish(`${say}${say ? ", " : ""}${arm}: set the ${shape || "part"} on spot ${t.id} (${t.cell})`);
    };

    // 1) an arm that holds a cube sets it on its nearest open square
    for (const arm of ["left", "right"]) {
      if (!arms[arm].holding) continue;
      const held = P.parts.find((q) => q.held_by === arm);
      select(arm);
      raiseTo(arm, lowZ);
      return place(arm, "", held && held.shape);
    }

    // 2) the arm with open squares (the active one first) picks its nearest loose cube
    const needed = (q) => open.some((t) => !t.shape || t.shape === q.shape);
    const loose = P.parts.filter((p) => p.on_cell == null && !p.held_by && needed(p) && (this.attempts.get(p.id) || 0) < 8);
    if (loose.length === 0) return { say: "no loose cube left", keys: "", done: true };
    const order = [st.active_arm, other(st.active_arm)];
    const arm = order.find((a) => open.some((t) => t.arm === a)) || st.active_arm;
    const side = (p) => (Math.abs(p.xy[0] - P.bases[arm][0]) <= Math.abs(p.xy[0] - P.bases[other(arm)][0]));
    const cands = loose.filter(side).length ? loose.filter(side) : loose;
    let p = cands[0];
    for (const c of cands) if (dist2(arms[arm].ee, c.xy) < dist2(arms[arm].ee, p.xy)) p = c;
    // the other arm out of the way (it may hover over the letters after its last cube)
    const homeOther = arms[other(arm)].ee[1] > P.home_tip[other(arm)][1] + 0.03 || arms[other(arm)].ee[2] < P.home_tip[other(arm)][2] - 0.05
      || Math.abs(arms[other(arm)].ee[0] - P.home_tip[other(arm)][0]) > 0.05;
    const homed = homeOther && !arms[other(arm)].holding;
    if (homed) keys.push("h");
    select(arm);
    if (arms[arm].gripper === "CLOSED") keys.push("o");
    if (!homed) raiseTo(arm, lowZ);
    const g = p.grasp && p.grasp[arm];
    keys.push(this._goto(g && g.panel ? g.panel : p.panel));
    rep("f", 10);
    keys.push("g");
    rep("r", Math.ceil((lowZ - P.grasp_z) / step - 1e-6));
    this.attempts.set(p.id, (this.attempts.get(p.id) || 0) + 1);
    if (keys.length + 12 <= MAX_KEYS_PER_BATCH) return place(arm, `${arm}: pick ${p.shape || "part"} #${p.id}`, p.shape);
    return finish(`${arm}: pick ${p.shape || "part"} #${p.id}`);
  }

  planPointer(st) {
    const P = st.privileged;
    if (P.targets) return this.planTargets(st);
    const arms = st.arms;
    const step = P.step_m;
    const keys = [];
    const rep = (k, n) => {
      for (let i = 0; i < Math.min(n, MAX_REPEAT); i++) keys.push(k);
    };
    const select = (arm) => {
      if (st.active_arm !== arm) keys.push(arm === "left" ? "1" : "2");
    };
    const boxArm = (box) => {
      if (P.box_arm && P.box_arm[box]) return P.box_arm[box];
      const c = P.boxes[box].center;
      return dist2(P.bases.left, c) <= dist2(P.bases.right, c) ? "left" : "right";
    };
    const floorZ = P.floor_z ?? P.grasp_z;
    const liftN = Math.ceil((P.carry_z - floorZ) / step - 1e-6);
    const lowZ = P.low_travel_z ?? floorZ + 0.06;
    const finish = (say) => ({ say, keys: keys.join(" "), done: false });

    // 1) an arm that holds a part carries it to its box
    for (const arm of ["left", "right"]) {
      if (!arms[arm].holding) continue;
      const part = P.parts.find((p) => p.held_by === arm);
      const box = part ? P.target_box[part.kind] : arm === boxArm("blue") ? "blue" : "red";
      select(arm);
      const z = arms[arm].ee[2];
      if (z < P.carry_z - 1e-6) rep("r", Math.ceil((P.carry_z - z) / step - 1e-6));
      keys.push(this._goto(P.boxes[box].panel), "o");
      return finish(`${arm}: carry the part to the ${box} box and release`);
    }

    // 2) pick the next unsorted part with the arm that serves its box, and place it if it fits
    const todo = P.parts.filter((p) => !p.held_by && p.in_box !== P.target_box[p.kind] && (this.attempts.get(p.id) || 0) < 12);
    if (todo.length === 0) return { say: "nothing left I can sort", keys: "", done: true };
    let best = null;
    for (const p of todo) {
      const arm = boxArm(P.target_box[p.kind]);
      const d = dist2(arms[arm].ee, p.xy);
      if (!best || d < best.d) best = { p, arm, d };
    }
    const { p, arm } = best;
    const box = P.target_box[p.kind];
    const other = arm === "left" ? "right" : "left";
    // the idle arm left low on the table (after a missed grasp) blocks the path: home both arms
    const homed = !arms[other].holding && arms[other].ee[2] < lowZ - 1e-6;
    if (homed) keys.push("h");
    select(arm);
    if (arms[arm].gripper === "CLOSED") keys.push("o");
    // still low (e.g. after a missed grasp): lift to travel height so any goto is allowed
    if (!homed && arms[arm].ee[2] < lowZ - 1e-6) rep("r", Math.ceil((lowZ - arms[arm].ee[2]) / step - 1e-6));
    const g = p.grasp && p.grasp[arm];
    keys.push(this._goto(g && g.panel ? g.panel : p.panel));
    rep("f", 10);
    keys.push("g");
    rep("r", liftN);
    this.attempts.set(p.id, (this.attempts.get(p.id) || 0) + 1);
    if (keys.length + 2 <= MAX_KEYS_PER_BATCH) {
      keys.push(this._goto(P.boxes[box].panel), "o");
      return finish(`${arm}: pick part #${p.id} and drop it into the ${box} box`);
    }
    return finish(`${arm}: pick part #${p.id}`);
  }

  plan(st) {
    const P = st.privileged;
    if (!P) throw new Error("the cell exposes no privileged state");
    if (st.success) return { say: "all parts sorted", keys: "", done: true };
    if (this.pointer) return this.planPointer(st);
    const step = P.step_m;
    const tol = this.alignTol ?? 0.6 * step;
    const arms = st.arms;
    const keys = [];
    const select = (arm) => {
      if (st.active_arm !== arm) keys.push(arm === "left" ? "1" : "2");
    };
    const room = () => MAX_KEYS_PER_BATCH - keys.length;
    const repeat = (k, n) => {
      for (let i = 0; i < Math.min(n, MAX_REPEAT, room()); i++) keys.push(k);
    };
    const moveToward = (delta) => {
      for (const k of MOVE_KEYS) {
        const dir = P.key_world_dirs[k];
        const c = (delta[0] * dir[0] + delta[1] * dir[1]) / step;
        if (c > 0.5) repeat(k, Math.round(c));
      }
    };
    const boxArm = (box) => {
      if (P.box_arm && P.box_arm[box]) return P.box_arm[box];
      const c = P.boxes[box].center;
      return dist2(P.bases.left, c) <= dist2(P.bases.right, c) ? "left" : "right";
    };

    // 1) an arm that holds a part carries it to its box
    for (const arm of ["left", "right"]) {
      if (!arms[arm].holding) continue;
      const part = P.parts.find((p) => p.held_by === arm);
      const box = part ? P.target_box[part.kind] : arm === boxArm("blue") ? "blue" : "red";
      const ee = arms[arm].ee;
      select(arm);
      if (ee[2] < P.carry_z - 1e-6) {
        repeat("r", Math.ceil((P.carry_z - ee[2]) / step - 1e-6));
        return { say: `${arm}: lift the part`, keys: keys.join(" "), done: false };
      }
      const c = P.boxes[box].center;
      const delta = [c[0] - ee[0], c[1] - ee[1]];
      if (Math.max(Math.abs(delta[0]), Math.abs(delta[1])) <= tol) {
        keys.push("o");
        return { say: `${arm}: drop it into the ${box} box`, keys: keys.join(" "), done: false };
      }
      moveToward(delta);
      return { say: `${arm}: carry the part to the ${box} box`, keys: keys.join(" "), done: false };
    }

    // 2) otherwise pick the next unsorted part, with the arm that serves its box
    const todo = P.parts.filter((p) => !p.held_by && p.in_box !== P.target_box[p.kind] && (this.attempts.get(p.id) || 0) < 6);
    if (todo.length === 0) return { say: "nothing left I can sort", keys: "", done: true };
    let best = null;
    for (const p of todo) {
      const arm = boxArm(P.target_box[p.kind]);
      const d = dist2(arms[arm].ee, p.xy);
      if (!best || d < best.d) best = { p, arm, d };
    }
    const { p, arm } = best;
    const ee = arms[arm].ee;
    select(arm);
    if (arms[arm].gripper === "CLOSED") {
      keys.push("o");
      return { say: `${arm}: open the gripper`, keys: keys.join(" "), done: false };
    }
    // bowls are pinched at the rim when the cell provides a per-arm rim grasp point
    const g = p.grasp && p.grasp[arm];
    const goal = g ? g.xy : p.xy;
    const delta = [goal[0] - ee[0], goal[1] - ee[1]];
    const graspZ = g ? g.z : p.grasp_z ?? P.grasp_z;
    if (Math.max(Math.abs(delta[0]), Math.abs(delta[1])) > tol) {
      if (ee[2] < P.carry_z - 1e-6 && Math.hypot(delta[0], delta[1]) > 2.5 * step) {
        repeat("r", Math.ceil((P.carry_z - ee[2]) / step - 1e-6));
        return { say: `${arm}: lift before travelling`, keys: keys.join(" "), done: false };
      }
      moveToward(delta);
      return { say: `${arm}: move over the ${p.kind} part #${p.id}`, keys: keys.join(" "), done: false };
    }
    const stuck = this.lastLower && this.lastLower.arm === arm && this.lastLower.id === p.id && this.lastLower.z - ee[2] < 0.005;
    if (ee[2] > graspZ + 1e-6 && !stuck) {
      this.lastLower = { arm, id: p.id, z: ee[2] };
      repeat("f", Math.ceil((ee[2] - graspZ) / step - 1e-6));
      return { say: `${arm}: lower onto part #${p.id}`, keys: keys.join(" "), done: false };
    }
    this.lastLower = null;
    this.attempts.set(p.id, (this.attempts.get(p.id) || 0) + 1);
    keys.push("g");
    return { say: `${arm}: grasp part #${p.id}`, keys: keys.join(" "), done: false };
  }
}

module.exports = { OraclePolicy };
