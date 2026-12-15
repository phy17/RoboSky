/**
 * RoboSky Robot Primitive Tool Schema & Local Fast-Path Command Parser.
 *
 * Uses a single provider-agnostic normalized [0..1000] x [0..1000] top-view
 * pixel coordinate system (origin top-left), mapped to physical tabletop (x, y)
 * via a fixed camera-to-table homography on the robot backend.
 */

const ACTIONS = [
  "probe_support", // Zero-failure frozen VLA support check (VLM kNN + single-pass two-sided motor commitment)
  "vla_act",       // Invoke frozen VLA policy primitive (e.g., pi0 / pi0.5)
  "sweep",         // Directed non-teleporting contact sweep from [x,y] toward [tx,ty]
  "nudge",         // Small local perturbation around [x,y] for in-support sticky failures
  "move_ee",       // Move end-effector to normalized tabletop [x,y] at height z_mm
  "home",          // Return robot arms smoothly to safe home pose
  "abort",         // Stop futile retries and escalate to human operator (with reason)
  "highlight",     // Draw non-intrusive visual annotation on operator camera overlay
  "wait",          // Brief settle wait (capped)
];

const MAX_STEPS = 6;
const NORM = { type: "number", minimum: 0, maximum: 1000 };

const ROBOT_TOOL = {
  type: "function",
  name: "robot",
  description:
    `Execute 1-${MAX_STEPS} ordered robot actions. Coordinates [x,y,tx,ty] use normalized 0..1000 top-camera space (origin top-left). ` +
    "Always call probe_support before retrying a frozen VLA after failure or after a physical sweep.",
  parameters: {
    type: "object",
    required: ["steps"],
    properties: {
      steps: {
        type: "array",
        minItems: 1,
        maxItems: MAX_STEPS,
        items: {
          type: "object",
          required: ["action"],
          properties: {
            action: { type: "string", enum: ACTIONS },
            x: NORM,
            y: NORM,
            tx: NORM,
            ty: NORM,
            z_mm: { type: "number", minimum: 0, maximum: 400 },
            dx_mm: { type: "number", minimum: -60, maximum: 60 },
            dy_mm: { type: "number", minimum: -60, maximum: 60 },
            prompt: { type: "string", description: "Instruction for frozen VLA primitive (vla_act)" },
            timeout_s: { type: "number", minimum: 1, maximum: 60 },
            reason: { type: "string", description: "Human-readable reason for abort or highlight label" },
            ms: { type: "integer", minimum: 50, maximum: 2000 },
          },
        },
      },
    },
  },
};

function isNorm(n) {
  return Number.isFinite(n) && n >= 0 && n <= 1000;
}

function validateSteps(steps) {
  if (!Array.isArray(steps) || steps.length < 1 || steps.length > MAX_STEPS) {
    throw new Error(`Expected 1-${MAX_STEPS} robot steps.`);
  }
  for (const s of steps) {
    if (!s || typeof s !== "object" || !ACTIONS.includes(s.action)) {
      throw new Error(`Unsupported robot action: ${s?.action}`);
    }
    const a = s.action;
    if (a === "vla_act") {
      if (typeof s.prompt !== "string" || !s.prompt.trim() || s.prompt.length > 400) {
        throw new Error("vla_act requires a non-empty prompt (<=400 chars).");
      }
      if (s.timeout_s != null && (!Number.isFinite(s.timeout_s) || s.timeout_s < 1 || s.timeout_s > 60)) {
        throw new Error("vla_act timeout_s must be within [1, 60].");
      }
    }
    if (a === "sweep") {
      if (![s.x, s.y, s.tx, s.ty].every(isNorm)) {
        throw new Error("sweep requires normalized coordinates x, y, tx, ty in [0, 1000].");
      }
    }
    if (a === "nudge") {
      if (!isNorm(s.x) || !isNorm(s.y)) {
        throw new Error("nudge requires normalized x, y in [0, 1000].");
      }
      if (s.dx_mm != null && (!Number.isFinite(s.dx_mm) || Math.abs(s.dx_mm) > 60)) {
        throw new Error("nudge dx_mm must be within [-60, 60] mm.");
      }
      if (s.dy_mm != null && (!Number.isFinite(s.dy_mm) || Math.abs(s.dy_mm) > 60)) {
        throw new Error("nudge dy_mm must be within [-60, 60] mm.");
      }
    }
    if (a === "move_ee") {
      if (!isNorm(s.x) || !isNorm(s.y)) {
        throw new Error("move_ee requires normalized x, y in [0, 1000].");
      }
      if (s.z_mm != null && (!Number.isFinite(s.z_mm) || s.z_mm < 0 || s.z_mm > 400)) {
        throw new Error("move_ee z_mm must be within [0, 400] mm.");
      }
    }
    if (a === "highlight" && (!isNorm(s.x) || !isNorm(s.y))) {
      throw new Error("highlight requires normalized x, y in [0, 1000].");
    }
    if (a === "wait" && s.ms != null && (!Number.isInteger(s.ms) || s.ms < 50 || s.ms > 2000)) {
      throw new Error("wait ms must be an integer in [50, 2000].");
    }
  }
  return steps;
}

/**
 * Local fast-path parser (0 model latency, 0 camera capture) for deterministic
 * operator commands, inspired by Opensky's local command bypass.
 */
function parseLocalCommand(raw) {
  if (typeof raw !== "string") return null;
  const text = raw.trim().toLowerCase().replace(/[.!?]+$/, "").trim();
  if (!text) return null;
  if (/^(?:home|go home|reset arm|归位|回零)$/.test(text)) {
    return [{ action: "home" }];
  }
  if (/^(?:probe|check support|探针|检测支撑)$/.test(text)) {
    return [{ action: "probe_support" }];
  }
  if (/^(?:abort|stop|estop|e-stop|急停|止损)$/.test(text)) {
    return [{ action: "abort", reason: "operator_command" }];
  }
  const mSweep = /^sweep\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)$/.exec(text);
  if (mSweep) {
    return validateSteps([
      {
        action: "sweep",
        x: Number(mSweep[1]),
        y: Number(mSweep[2]),
        tx: Number(mSweep[3]),
        ty: Number(mSweep[4]),
      },
    ]);
  }
  const mVla = /^(?:vla|run)\s+(.+)$/i.exec(raw.trim());
  if (mVla) {
    return validateSteps([{ action: "vla_act", prompt: mVla[1].trim(), timeout_s: 25 }]);
  }
  return null;
}

module.exports = {
  ACTIONS,
  MAX_STEPS,
  ROBOT_TOOL,
  validateSteps,
  parseLocalCommand,
};
