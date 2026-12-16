/**
 * Key protocol of the RoboSky cell, mirrored from python/robosky/cell/keys.py
 * (a test keeps the two tables and parsers identical). One key press = one action unit,
 * plus one pointer action, goto(x,y): put the active gripper's dot on point (x, y) of the
 * TOP camera (0..1000 on both rulers). A goto counts as one key in a batch.
 * Actions beyond the keys (move(..), rotate(..), pick(x,y), place(x,y), ...) come from the
 * shared catalog python/robosky/cell/actions.json; each counts as one key, too.
 */

const CATALOG = require("../python/robosky/cell/actions.json");

const ACTIONS = Object.fromEntries(CATALOG.actions.map((a) => [a.name, a]));

const STEP_CM = 2;
// a whole pick ("2 goto(x,y) f*10 g r*9") or pick + place fits in one batch; the cell
// stops a batch early on a refused key, a missed grasp, E-STOP or a human takeover
const MAX_KEYS_PER_BATCH = 32;
const MAX_REPEAT = 10;
const POINTER_RANGE = 1000;

const KEY_TABLE = {
  "1": ["SELECT_LEFT", "make the LEFT arm the active arm"],
  "2": ["SELECT_RIGHT", "make the RIGHT arm the active arm"],
  w: ["MV_FWD", "move the active gripper 2 cm toward the TOP of the top-camera image"],
  s: ["MV_BACK", "move the active gripper 2 cm toward the BOTTOM of the top-camera image"],
  a: ["MV_LEFT", "move the active gripper 2 cm toward the LEFT of the top-camera image"],
  d: ["MV_RIGHT", "move the active gripper 2 cm toward the RIGHT of the top-camera image"],
  r: ["MV_UP", "raise the active gripper 2 cm"],
  f: ["MV_DOWN", "lower the active gripper 2 cm (it stops at the table)"],
  q: ["ROTATE_CCW", "rotate the active gripper 15 degrees counter-clockwise"],
  e: ["ROTATE_CW", "rotate the active gripper 15 degrees clockwise"],
  g: ["GRASP", "close the active gripper (no-op if already closed)"],
  o: ["RELEASE", "open the active gripper (no-op if already open)"],
  h: ["HOME", "move BOTH arms back to their home pose"],
};

const POINTER_HELP =
  "goto(x,y)  move the active gripper, at its current height, so that its DOT lands on point (x,y) " +
  "of the TOP camera; x and y run 0..1000 and are read from the rulers on that image";

const TOKEN_TO_KEY = Object.fromEntries(Object.entries(KEY_TABLE).map(([k, [tok]]) => [tok, k]));
const ITEM = /^([A-Za-z0-9_]+)(?:\*(\d+))?$/;
const TOKENS = /\b[a-z_]+\s*\([^)]*\)|[^\s,]+/gi;
const CALL = /^\s*([A-Za-z_]+)\s*\(([\s\S]*)\)\s*$/;
const NUM = /^-?\d+(?:\.\d+)?$/;
const NAME = /^[A-Za-z][A-Za-z0-9_-]{0,31}$/;
const POINTER = /^(?:goto|click)\s*\(\s*(-?\d+(?:\.\d+)?)\s*[,\s]\s*(-?\d+(?:\.\d+)?)\s*\)$/i;
const CANON_GOTO = /^goto\((\d+),(\d+)\)$/;

function keyFor(item) {
  const raw = String(item).trim();
  const low = raw.toLowerCase();
  if (Object.prototype.hasOwnProperty.call(KEY_TABLE, low)) return low;
  const up = raw.toUpperCase();
  if (Object.prototype.hasOwnProperty.call(TOKEN_TO_KEY, up)) return TOKEN_TO_KEY[up];
  throw new Error(`unknown key "${raw}"; allowed keys: ${Object.keys(KEY_TABLE).join(" ")}`);
}

/** [x, y] of a canonical "goto(x,y)" item, or null for an ordinary key. */
function gotoTarget(key) {
  const m = CANON_GOTO.exec(key);
  return m ? [Number(m[1]), Number(m[2])] : null;
}

/** Canonical number text, identical to actions.py fmt_num (round half up, at most 1 decimal). */
function fmtNum(v, integer) {
  if (integer) return String(Math.floor(v + 0.5));
  const r = Math.floor(v * 10 + 0.5) / 10;
  if (r === 0) return "0";
  return r.toFixed(1).replace(/\.0$/, "");
}

/** One action call checked against the catalog -> its canonical form ("move(0,3.3,-4)"). */
function parseCall(item) {
  const m = CALL.exec(item);
  if (!m) throw new Error(`cannot parse "${item.trim()}"; write an action as name(arg,arg,...)`);
  let name = m[1].toLowerCase();
  if (name === "click") name = "goto";
  const spec = ACTIONS[name];
  if (!spec) throw new Error(`unknown action "${m[1]}"; actions: ${Object.keys(ACTIONS).join(", ")}`);
  let raw = m[2].trim() ? m[2].replace(/;/g, ",").split(",").map((a) => a.trim()) : [];
  if (raw.length === 1 && raw[0].includes(" ")) raw = raw[0].split(/\s+/);
  const params = spec.params;
  const need = params.filter((p) => !p.optional).length;
  if (raw.length < need || raw.length > params.length) {
    const want = params.map((p) => p.name + (p.optional ? "?" : "")).join(",");
    throw new Error(`"${item.trim()}": ${name} takes (${want})`);
  }
  const out = raw.map((a, i) => {
    const p = params[i];
    if (p.type === "name") {
      if (!NAME.test(a)) throw new Error(`"${item.trim()}": ${p.name} must be a name like wrist`);
      return a.toLowerCase();
    }
    if (!NUM.test(a)) throw new Error(`"${item.trim()}": ${p.name} must be a number`);
    const v = Number(a);
    if (!(v >= p.min && v <= p.max)) throw new Error(`"${item.trim()}": ${p.name} must be in ${p.min}..${p.max}`);
    return fmtNum(v, Boolean(p.int));
  });
  return `${name}(${out.join(",")})`;
}

/** A two-number goto keeps its original parser and messages; any other call uses the catalog. */
function callItem(item) {
  return POINTER.test(item.trim()) ? pointerItem(item) : parseCall(item);
}

function pointerItem(item) {
  const m = POINTER.exec(item.trim());
  if (!m) throw new Error(`cannot parse "${item}"; write a pointer move as "goto(x,y)" with x, y in 0..${POINTER_RANGE}`);
  const x = Number(m[1]);
  const y = Number(m[2]);
  if (!(x >= 0 && x <= POINTER_RANGE && y >= 0 && y <= POINTER_RANGE)) {
    throw new Error(`"${item.trim()}" is off the TOP camera; x and y must be in 0..${POINTER_RANGE}`);
  }
  return `goto(${Math.round(x)},${Math.round(y)})`;
}

/**
 * Parse "1 w*3 a f f g goto(412,233)" (or an array) into validated keys. The whole batch is
 * refused if any item is invalid or it expands past the batch limit, so a malformed reply
 * never moves the robot part-way.
 */
function parseKeySequence(input, { maxKeys = MAX_KEYS_PER_BATCH, maxRepeat = MAX_REPEAT } = {}) {
  if (input == null) return [];
  let items;
  if (typeof input === "string") items = input.match(TOKENS) || [];
  else if (Array.isArray(input)) {
    items = [];
    for (const it of input) {
      if (typeof it !== "string") throw new Error(`key items must be strings, got ${typeof it}`);
      items.push(...(it.match(TOKENS) || []));
    }
  } else throw new Error("keys must be a string like 'w*3 a g' or a list of keys");
  const keys = [];
  for (const item of items) {
    if (item.includes("(") || item.includes(")")) {
      keys.push(callItem(item));
      continue;
    }
    const m = ITEM.exec(item);
    if (!m) throw new Error(`cannot parse "${item}"; use forms like "w", "w*3" or "MV_FWD"`);
    const n = Number(m[2] || 1);
    if (!Number.isInteger(n) || n < 1 || n > maxRepeat) throw new Error(`repeat count in "${item}" must be 1..${maxRepeat}`);
    const k = keyFor(m[1]);
    for (let i = 0; i < n; i++) keys.push(k);
  }
  if (keys.length > maxKeys) throw new Error(`batch has ${keys.length} keys; at most ${maxKeys} per turn`);
  return keys;
}

/** ["w","w","w","goto(1,2)","g"] -> "w*3 goto(1,2) g" (for history lines and logs). */
function compressKeys(keys) {
  const out = [];
  let i = 0;
  while (i < keys.length) {
    let j = i + 1;
    if (!keys[i].includes("(")) {
      // calls (goto, pick, ...) are never folded into "goto(..)*n"
      while (j < keys.length && keys[j] === keys[i]) j++;
    }
    const n = j - i;
    out.push(n === 1 ? keys[i] : `${keys[i]}*${n}`);
    i = j;
  }
  return out.join(" ");
}

/**
 * The action menu (rows from the cell's /api/keys "actions") as prompt text; ``only`` limits it
 * to some levels ("motion", "view", "skill").
 */
function actionMenuText(menu, { only = null } = {}) {
  const rows = (menu || []).filter((a) => !only || only.includes(a.level));
  return rows.map((a) => `  ${a.syntax.padEnd(26)} ${a.description}`).join("\n");
}

/** Key table as prompt text. */
function keyTableText() {
  return Object.entries(KEY_TABLE)
    .map(([k, [tok, desc]]) => `  ${k.padEnd(2)} ${tok.padEnd(12)} ${desc}`)
    .join("\n");
}

/** Net planar displacement (in key steps) of a list of keys; used to detect oscillation. */
function netMove(keys) {
  let x = 0;
  let y = 0;
  let z = 0;
  let moves = 0;
  for (const k of keys) {
    if (k === "w") y += 1;
    else if (k === "s") y -= 1;
    else if (k === "d") x += 1;
    else if (k === "a") x -= 1;
    else if (k === "r") z += 1;
    else if (k === "f") z -= 1;
    else continue;
    moves += 1;
  }
  return { x, y, z, moves };
}

module.exports = {
  ACTIONS,
  actionMenuText,
  parseCall,
  KEY_TABLE,
  TOKEN_TO_KEY,
  STEP_CM,
  MAX_KEYS_PER_BATCH,
  MAX_REPEAT,
  POINTER_RANGE,
  POINTER_HELP,
  parseKeySequence,
  gotoTarget,
  compressKeys,
  keyTableText,
  netMove,
};
