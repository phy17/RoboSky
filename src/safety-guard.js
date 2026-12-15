/**
 * RoboSky Physical Safety Guard & Epoch-Based Barge-In / E-Stop Controller.
 *
 * Prevents late in-flight LLM responses from moving hardware after an operator
 * interrupt or E-Stop by monotonically advancing `epoch` and checking workspace
 * bounds before dispatching every action step.
 */

class SafetyGuard {
  constructor(options = {}) {
    this.epoch = 0;
    this.estopped = false;
    this.workspaceBounds = options.workspaceBounds || {
      minX: 40,
      maxX: 960,
      minY: 40,
      maxY: 960,
    };
    this.maxBatchSteps = options.maxBatchSteps || 6;
    this.onInterrupt = options.onInterrupt || null;
  }

  /** Start a new execution turn and return its immutable epoch token. */
  beginTurn() {
    if (this.estopped) {
      throw new Error("Robot is E-STOPPED. Call resetEStop() before starting a new turn.");
    }
    this.epoch += 1;
    return this.epoch;
  }

  /** Check whether a turn token is still active (rejects stale/late model replies). */
  assertActive(token) {
    if (this.estopped) {
      throw new Error("Aborted: E-Stop active.");
    }
    if (token !== this.epoch) {
      throw new Error("Cancelled: Superseded by newer operator command or interrupt.");
    }
  }

  /** Operator barge-in / soft interrupt (invalidates all in-flight model turns). */
  interrupt(reason = "operator_takeover") {
    this.epoch += 1;
    if (this.onInterrupt) this.onInterrupt({ reason, estopped: this.estopped, epoch: this.epoch });
    return this.epoch;
  }

  /** Hard E-Stop: invalidates all turns and blocks further motion until explicit reset. */
  triggerEStop(reason = "hard_estop") {
    this.estopped = true;
    this.epoch += 1;
    if (this.onInterrupt) this.onInterrupt({ reason, estopped: true, epoch: this.epoch });
    return this.epoch;
  }

  resetEStop() {
    this.estopped = false;
  }

  /** Validate physical workspace safety before executing a validated step batch. */
  checkWorkspace(steps) {
    if (steps.length > this.maxBatchSteps) {
      throw new Error(`Batch exceeds safety limit (${steps.length} > ${this.maxBatchSteps}).`);
    }
    const { minX, maxX, minY, maxY } = this.workspaceBounds;
    for (const s of steps) {
      for (const [kx, ky] of [
        ["x", "y"],
        ["tx", "ty"],
      ]) {
        if (s[kx] != null && s[ky] != null && s.action !== "highlight") {
          if (s[kx] < minX || s[kx] > maxX || s[ky] < minY || s[ky] > maxY) {
            throw new Error(
              `Safety violation: ${s.action} target (${s[kx]}, ${s[ky]}) lies outside safe workspace [${minX}..${maxX}, ${minY}..${maxY}].`,
            );
          }
        }
      }
    }
  }
}

module.exports = { SafetyGuard };
