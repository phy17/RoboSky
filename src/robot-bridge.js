/**
 * Unified HTTP/JSON-RPC Robot Driver Bridge (replaces Opensky's koffi desktop input driver).
 *
 * Connects the streaming multimodal orchestrator to any backend exposing:
 *   GET  /frame   -> { frame_data_url, timestamp_ms, width, height, state }
 *   POST /execute -> { step } -> { ok, status, metrics, observation }
 *   POST /estop   -> { reason } -> { ok: true }
 *
 * Supported backends:
 *   - mock           : Local zero-GPU simulator (backend/mock_robot_server.py)
 *   - isaac_xtrainer : Isaac Lab X-Trainer + frozen pi0.5 + zero-GT RGB sweep primitive
 *   - real_arm       : Physical bimanual / single-arm controller exposing the same contract
 */

class RobotBridge {
  constructor(options = {}) {
    this.baseUrl = (options.baseUrl || "http://127.0.0.1:8765").replace(/\/+$/, "");
    this.fetchFn = options.fetchFn || globalThis.fetch;
    this.timeoutMs = options.timeoutMs || 65000;
    this.lastFrameHash = null;
  }

  async getFrame({ skipUnchanged = false } = {}) {
    const res = await this.fetchFn(`${this.baseUrl}/frame`, {
      method: "GET",
      signal: AbortSignal.timeout(10000),
    });
    if (!res.ok) throw new Error(`Robot backend /frame failed (${res.status}).`);
    const data = await res.json();
    if (skipUnchanged && data.frame_hash && data.frame_hash === this.lastFrameHash) {
      return null;
    }
    this.lastFrameHash = data.frame_hash || null;
    return data;
  }

  async executeStep(step, signal) {
    const sig = signal
      ? AbortSignal.any([signal, AbortSignal.timeout(this.timeoutMs)])
      : AbortSignal.timeout(this.timeoutMs);
    const res = await this.fetchFn(`${this.baseUrl}/execute`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ step }),
      signal: sig,
    });
    if (!res.ok) {
      const txt = await res.text().catch(() => "");
      throw new Error(`Robot backend /execute failed (${res.status}): ${txt}`);
    }
    return res.json();
  }

  async estop(reason = "operator_estop") {
    try {
      await this.fetchFn(`${this.baseUrl}/estop`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ reason }),
        signal: AbortSignal.timeout(3000),
      });
    } catch {
      // Best-effort hardware stop notification
    }
  }
}

module.exports = { RobotBridge };
