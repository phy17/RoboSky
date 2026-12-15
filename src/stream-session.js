/**
 * RoboSky Real-Time Streaming Multimodal Orchestrator.
 *
 * Combines:
 *   1. Skydive / Opensky-style low-latency streaming control loop
 *      (local fast-path bypass, frame deduplication, thinking-off short JSON,
 *       batched action execution, epoch-based instant barge-in cancellation).
 *   2. Harness-VLA paradigm (frozen VLA exposed as retryable `vla_act` primitive
 *      orchestrated alongside analytic contact primitives).
 *   3. Support-Aware Middleware (zero-failure VLM prefix + two-sided motor commitment
 *      Pre-Probe / Re-Probe preventing blind retry loops & dead-zone waste).
 *
 * Supports any OpenAI-compatible vision-language endpoint (Local Qwen4-35B-A3B /
 * Qwen3-VL via vLLM/Ollama/Studio, DeepSeek-V4.1-Flash, GPT-6.1 Terra, Gemini)
 * plus a built-in zero-API deterministic `support_harness` policy for offline testing.
 */

const { ROBOT_TOOL, validateSteps, parseLocalCommand } = require("./robot-commands");
const { SafetyGuard } = require("./safety-guard");
const { SupportProbeDecisionEngine } = require("./support-probe-client");

const SYSTEM_PROMPT = `You are RoboSky, a real-time multimodal robot harness orchestrating a frozen VLA policy and analytic manipulation primitives.
Reply ONLY with compact JSON: {"answer":"short status","steps":[...]}.
Coordinates [x, y, tx, ty] are normalized 0..1000 in the top-view camera image (origin top-left).
Critical safety & recovery protocol:
1. Never blindly repeat a failed frozen VLA call without first calling probe_support.
2. Follow the 2x2 Support-Aware policy:
   - In-Support & Changed -> vla_act
   - In-Support & Unchanged (local-sticky) -> nudge then vla_act
   - Out-of-Support & Reachable -> directed sweep toward workspace center [500, 500], then Re-Probe (probe_support)
   - Out-of-Support after sweep (dead-zone) or Unreachable -> abort immediately to human operator.
3. Stop immediately on operator interrupt or E-Stop.`;

class RoboSkySession {
  constructor(options = {}) {
    this.bridge = options.bridge;
    this.guard = options.guard || new SafetyGuard({ onInterrupt: () => this.bridge?.estop("interrupt") });
    this.probeEngine = options.probeEngine || new SupportProbeDecisionEngine(options.probeThresholds);
    this.provider = options.provider || "support_harness"; // 'openai_compat' | 'support_harness'
    this.apiUrl = options.apiUrl || "http://127.0.0.1:8000/v1/chat/completions";
    this.apiKey = options.apiKey || "";
    this.model = options.model || "Qwen4-35B-A3B";
    this.fetchFn = options.fetchFn || globalThis.fetch;
    this.maxRounds = options.maxRounds || 8;
    this.memory = []; // Compact episodic memory across retries (Harness-VLA style)
    this.onEvent = options.onEvent || (() => {});
    this.abortController = null;
  }

  interrupt(reason = "operator_barge_in") {
    this.abortController?.abort();
    return this.guard.interrupt(reason);
  }

  estop(reason = "operator_estop") {
    this.abortController?.abort();
    this.guard.triggerEStop(reason);
    return this.bridge?.estop(reason);
  }

  async runCommand(userInstruction) {
    // 1. Local fast-path bypass (0 model call, 0 camera capture)
    const fastSteps = parseLocalCommand(userInstruction);
    if (fastSteps) {
      const token = this.guard.beginTurn();
      if (fastSteps[0].action === "abort") {
        await this.estop(fastSteps[0].reason || "operator_abort");
        return { mode: "local_fastpath", status: "estopped", steps: fastSteps, results: [] };
      }
      this.guard.checkWorkspace(fastSteps);
      const results = await this._executeBatch(fastSteps, token);
      return { mode: "local_fastpath", status: "done", steps: fastSteps, results };
    }

    // 2. Closed-loop streaming orchestration
    const token = this.guard.beginTurn();
    this.abortController = new AbortController();
    const { signal } = this.abortController;
    const historyTrace = [];

    for (let round = 0; round < this.maxRounds; round++) {
      this.guard.assertActive(token);
      const obs = await this.bridge.getFrame();
      this.guard.assertActive(token);

      const plan =
        this.provider === "openai_compat"
          ? await this._queryOpenAICompat(userInstruction, obs, historyTrace, signal)
          : this._deterministicSupportHarness(userInstruction, obs, historyTrace);

      this.guard.assertActive(token);
      this.onEvent({ type: "plan", round, plan });

      if (!plan.steps || plan.steps.length === 0) {
        return { mode: this.provider, status: "done", answer: plan.answer || "Completed.", trace: historyTrace };
      }

      const validated = validateSteps(plan.steps);
      this.guard.checkWorkspace(validated);
      const results = await this._executeBatch(validated, token, signal);
      historyTrace.push({ round, steps: validated, results });
      this.memory.push({ round, actions: validated.map((s) => s.action), outcomes: results.map((r) => r.status) });
      if (this.memory.length > 20) this.memory.shift();

      const terminal = results.find((r) => r.status === "task_success" || r.status === "aborted");
      if (terminal) {
        return {
          mode: this.provider,
          status: terminal.status,
          answer: terminal.message || terminal.status,
          trace: historyTrace,
        };
      }
    }
    return { mode: this.provider, status: "max_rounds_reached", trace: historyTrace };
  }

  async _executeBatch(steps, token, signal) {
    const results = [];
    for (const step of steps) {
      this.guard.assertActive(token);
      this.onEvent({ type: "step_start", step });
      const res = await this.bridge.executeStep(step, signal);
      this.guard.assertActive(token);
      // Attach structured 2x2 support interpretation whenever probe_support runs
      if (step.action === "probe_support" && res.metrics) {
        const probeEval = this.probeEngine.evaluateProbe(res.metrics);
        res.probe = probeEval;
        res.recommendation = this.probeEngine.recommendAction(probeEval, res.context || {});
      }
      this.onEvent({ type: "step_done", step, res });
      results.push(res);
      if (res.status === "task_success" || res.status === "aborted" || res.status === "failed") {
        break;
      }
    }
    return results;
  }

  /**
   * Low-latency OpenAI-compatible vision-language query (Qwen4-35B-A3B, Qwen3-VL,
   * DeepSeek-V4.1-Flash, GPT-6.1 Terra) with thinking disabled and compact JSON schema.
   */
  async _queryOpenAICompat(instruction, obs, trace, signal) {
    const memSummary = trace.map((t) => ({
      round: t.round,
      steps: t.steps,
      results: t.results.map((r) => ({
        status: r.status,
        probe: r.probe,
        recommendation: r.recommendation,
        part_uv: r.part_uv,
      })),
    }));
    const userContent = [];
    if (obs.frame_data_url) {
      userContent.push({ type: "image_url", image_url: { url: obs.frame_data_url } });
    }
    userContent.push({
      type: "text",
      text:
        `Goal: ${instruction}\n` +
        `Tool schema: ${JSON.stringify(ROBOT_TOOL.parameters)}\n` +
        `Execution trace so far: ${JSON.stringify(memSummary)}\n` +
        `Decide the next 1-2 steps and return compact JSON {"answer":"","steps":[...]}.`,
    });

    const headers = { "Content-Type": "application/json" };
    if (this.apiKey) headers.Authorization = `Bearer ${this.apiKey}`;
    const body = {
      model: this.model,
      temperature: 0,
      max_tokens: 256,
      chat_template_kwargs: { enable_thinking: false },
      messages: [
        { role: "system", content: SYSTEM_PROMPT },
        { role: "user", content: userContent },
      ],
    };

    const res = await this.fetchFn(this.apiUrl, {
      method: "POST",
      headers,
      body: JSON.stringify(body),
      signal: AbortSignal.any([signal, AbortSignal.timeout(45000)]),
    });
    if (!res.ok) {
      throw new Error(`Model API error ${res.status}: ${await res.text().catch(() => "")}`);
    }
    const json = await res.json();
    const raw = json.choices?.[0]?.message?.content || "";
    const cleaned = raw.replace(/^```json\s*/i, "").replace(/```\s*$/, "").trim();
    return JSON.parse(cleaned);
  }

  /**
   * Built-in zero-API deterministic Support-Aware 2x2 Harness policy:
   *   Round 0: Pre-Probe -> decide (vla_act / nudge+vla_act / sweep / abort)
   *   Post-Sweep: Re-Probe -> vla_act if restored in-support, else abort immediately.
   */
  _deterministicSupportHarness(instruction, obs, trace) {
    if (trace.length === 0) {
      return { answer: "Running Pre-Probe before VLA retry.", steps: [{ action: "probe_support" }] };
    }
    const lastRound = trace[trace.length - 1];
    const lastRes = lastRound.results[lastRound.results.length - 1];
    const lastStep = lastRound.steps[lastRound.steps.length - 1];

    if (lastStep.action === "sweep") {
      return { answer: "Sweep completed; running Re-Probe.", steps: [{ action: "probe_support" }] };
    }

    if (lastStep.action === "probe_support" && lastRes.recommendation) {
      const rec = lastRes.recommendation.recommended_action;
      const uv = lastRes.part_uv || obs.state?.part_uv || [500, 500];
      if (rec === "vla_act") {
        return {
          answer: lastRes.recommendation.reason,
          steps: [{ action: "vla_act", prompt: instruction, timeout_s: 25 }],
        };
      }
      if (rec === "nudge") {
        return {
          answer: lastRes.recommendation.reason,
          steps: [
            { action: "nudge", x: uv[0], y: uv[1], dx_mm: 25, dy_mm: 0 },
            { action: "vla_act", prompt: instruction, timeout_s: 25 },
          ],
        };
      }
      if (rec === "sweep") {
        return {
          answer: lastRes.recommendation.reason,
          steps: [{ action: "sweep", x: uv[0], y: uv[1], tx: 500, ty: 500 }],
        };
      }
      return {
        answer: lastRes.recommendation.reason,
        steps: [{ action: "abort", reason: lastRes.recommendation.reason }],
      };
    }

    return { answer: "Episode finished.", steps: [] };
  }
}

module.exports = { RoboSkySession, SYSTEM_PROMPT };
