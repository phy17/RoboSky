/**
 * Scripted oracle for the cell: plays the SAME keys an agent would, but decides from the
 * cell's privileged ground truth (/api/state -> privileged) instead of the screen.
 *
 * It is a test instrument, not an agent: it checks that keys -> action units -> robot
 * (sim or Isaac Lab IK) can finish Task 1 at all, measures the cell's own latency, and
 * gives an upper bound to compare screen-watching models against. It never looks at pixels.
 */

const { MAX_KEYS_PER_BATCH, MAX_REPEAT } = require("./cell-keys");

const MOVE_KEYS = ["w", "s", "a", "d"];

function dist2(a, b) {
  return Math.hypot(a[0] - b[0], a[1] - b[1]);
}

class OraclePolicy {
  constructor({ client, alignTol } = {}) {
    this.client = client; // anything with state()
    this.alignTol = alignTol; // metres; default 0.6 * step
    this.name = "oracle:privileged-state";
    this.attempts = new Map(); // part id -> grasp attempts
  }

  /** Same interface as ChatVLM.decide(): returns { json: {say, keys, done}, ms, raw }. */
  async decide() {
    const t0 = Date.now();
    const st = await this.client.state({ privileged: true });
    const plan = this.plan(st);
    return { json: plan, raw: JSON.stringify(plan), ms: Date.now() - t0, usage: null };
  }

  plan(st) {
    const P = st.privileged;
    if (!P) throw new Error("the cell exposes no privileged state");
    if (st.success) return { say: "all parts sorted", keys: "", done: true };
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
