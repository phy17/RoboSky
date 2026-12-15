/**
 * Minimal OpenAI-compatible vision-language client for the screen agent.
 *
 * One request per turn: system prompt + short text + ONE screenshot, reply = small JSON.
 * Thinking is switched off where the provider allows it (Opensky's latency lesson).
 * Presets cover the endpoints reachable from our machines; anything else works through
 * --api-url / --extra-json.
 *
 * With `stream: true` the reply is read as server-sent events and `onKeys(keys)` fires the
 * moment the JSON's "keys" string is complete - with a keys-first reply format the robot
 * starts moving while the model is still writing its one-line narration.
 */

const PRESETS = {
  // Qwen through Alibaba Cloud Model Studio (DashScope), reachable from mainland servers.
  dashscope: {
    apiUrl: "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
    keyEnv: "DASHSCOPE_API_KEY",
    tokenParam: "max_tokens",
    extra: { enable_thinking: false },
  },
  openrouter: {
    apiUrl: "https://openrouter.ai/api/v1/chat/completions",
    keyEnv: "OPENROUTER_API_KEY",
    tokenParam: "max_tokens",
    extra: {},
  },
  openai: {
    apiUrl: "https://api.openai.com/v1/chat/completions",
    keyEnv: "OPENAI_API_KEY",
    tokenParam: "max_completion_tokens",
    extra: { reasoning_effort: "none" },
    jsonMode: true,
    noTemperature: true,
    streamUsage: true,
  },
  gemini: {
    apiUrl: "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
    keyEnv: "GEMINI_API_KEY",
    tokenParam: "max_tokens",
    extra: {},
  },
  // vLLM / SGLang / Ollama / LM Studio / MLX serving a local Qwen model.
  local: {
    apiUrl: "http://127.0.0.1:8000/v1/chat/completions",
    keyEnv: "LOCAL_API_KEY",
    tokenParam: "max_tokens",
    extra: { chat_template_kwargs: { enable_thinking: false } },
  },
};

/** Pull the first JSON object out of a model reply (tolerates code fences and chatter). */
function extractJson(text) {
  if (text && typeof text === "object") return text;
  const s = String(text || "").replace(/```(?:json)?/gi, "").trim();
  const start = s.indexOf("{");
  if (start < 0) throw new Error("reply contains no JSON object");
  let depth = 0;
  let inStr = false;
  let esc = false;
  for (let i = start; i < s.length; i++) {
    const c = s[i];
    if (inStr) {
      if (esc) esc = false;
      else if (c === "\\") esc = true;
      else if (c === '"') inStr = false;
      continue;
    }
    if (c === '"') inStr = true;
    else if (c === "{") depth++;
    else if (c === "}") {
      depth--;
      if (depth === 0) return JSON.parse(s.slice(start, i + 1));
    }
  }
  throw new Error("reply JSON object is not closed");
}

const KEYS_FIELD = /"keys"\s*:\s*"((?:[^"\\]|\\.)*)"/;

/** The value of a COMPLETED "keys" string in a partial JSON reply, or null while it is still being written. */
function completedKeys(partial) {
  const m = KEYS_FIELD.exec(partial);
  if (!m) return null;
  try {
    return JSON.parse(`"${m[1]}"`);
  } catch {
    return null;
  }
}

/** Read an OpenAI-style SSE body; returns { text, usage }, calling onDelta(textSoFar) as it grows. */
async function readSse(body, onDelta) {
  const reader = body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  let text = "";
  let usage = null;
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let nl;
    while ((nl = buf.indexOf("\n")) >= 0) {
      const line = buf.slice(0, nl).trim();
      buf = buf.slice(nl + 1);
      if (!line.startsWith("data:")) continue;
      const payload = line.slice(5).trim();
      if (!payload || payload === "[DONE]") continue;
      let ev;
      try {
        ev = JSON.parse(payload);
      } catch {
        continue;
      }
      if (ev.error) throw new Error(`model stream error: ${JSON.stringify(ev.error).slice(0, 300)}`);
      if (ev.usage) usage = ev.usage;
      let delta = ev.choices?.[0]?.delta?.content;
      if (Array.isArray(delta)) delta = delta.map((p) => p.text || "").join("");
      if (typeof delta === "string" && delta) {
        text += delta;
        onDelta(text);
      }
    }
  }
  return { text, usage };
}

class ChatVLM {
  constructor({ provider = "local", apiUrl, apiKey, model, maxTokens = 220, temperature = 0, extra = {}, jsonMode, stream = false, timeoutMs = 90000, fetchFn = globalThis.fetch } = {}) {
    const preset = PRESETS[provider];
    if (!preset) throw new Error(`unknown provider "${provider}" (choose: ${Object.keys(PRESETS).join(", ")})`);
    if (!model) throw new Error("a model name is required (--model)");
    this.provider = provider;
    this.preset = preset;
    this.apiUrl = apiUrl || preset.apiUrl;
    this.apiKey = apiKey !== undefined ? apiKey : process.env[preset.keyEnv] || "";
    this.model = model;
    this.maxTokens = maxTokens;
    this.temperature = temperature;
    this.extra = { ...preset.extra, ...extra };
    this.jsonMode = jsonMode !== undefined ? jsonMode : Boolean(preset.jsonMode);
    this.stream = Boolean(stream);
    this.timeoutMs = timeoutMs;
    this.fetchFn = fetchFn;
    this.name = `${provider}:${model}`;
  }

  /**
   * One model call. Returns { raw, json, parseError, ms, usage, keysMs }; keysMs is when the
   * "keys" string was complete (streaming only), and onKeys(keys) is called at that moment.
   */
  async decide({ system, text, image, signal, onKeys }) {
    const content = [{ type: "text", text }];
    if (image) content.push({ type: "image_url", image_url: { url: `data:${image.mime};base64,${image.base64}` } });
    const body = {
      model: this.model,
      messages: [
        { role: "system", content: system },
        { role: "user", content },
      ],
      [this.preset.tokenParam]: this.maxTokens,
      ...this.extra,
    };
    if (!this.preset.noTemperature) body.temperature = this.temperature;
    if (this.jsonMode) body.response_format = { type: "json_object" };
    if (this.stream) {
      body.stream = true;
      if (this.preset.streamUsage) body.stream_options = { include_usage: true };
    }
    const headers = { "Content-Type": "application/json" };
    if (this.apiKey) headers.Authorization = `Bearer ${this.apiKey}`;
    const t0 = Date.now();
    const timeout = AbortSignal.timeout(this.timeoutMs);
    const res = await this.fetchFn(this.apiUrl, {
      method: "POST",
      headers,
      body: JSON.stringify(body),
      signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
    });
    let reply;
    let usage = null;
    let keysMs = null;
    const isSse = (res.headers?.get?.("content-type") || "").includes("text/event-stream");
    if (!res.ok) throw new Error(`model API ${res.status}: ${(await res.text()).slice(0, 400)}`);
    if (this.stream && isSse && res.body) {
      const out = await readSse(res.body, (sofar) => {
        if (keysMs !== null) return;
        const keys = completedKeys(sofar);
        if (keys === null) return;
        keysMs = Date.now() - t0;
        if (onKeys) onKeys(keys);
      });
      reply = out.text;
      usage = out.usage;
    } else {
      // not streamed (or the server ignored stream: true): one JSON body
      const data = JSON.parse(await res.text());
      reply = data.choices?.[0]?.message?.content ?? "";
      if (Array.isArray(reply)) reply = reply.map((p) => p.text || "").join("");
      usage = data.usage || null;
    }
    let json = null;
    let parseError = null;
    try {
      json = extractJson(reply);
    } catch (e) {
      parseError = e.message;
    }
    return { raw: reply, json, parseError, ms: Date.now() - t0, usage, keysMs };
  }
}

module.exports = { ChatVLM, PRESETS, extractJson, completedKeys };
