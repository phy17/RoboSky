/**
 * Minimal OpenAI-compatible vision-language client for the screen agent.
 *
 * One request per turn: system prompt + short text + ONE screenshot, reply = small JSON.
 * Thinking is switched off where the provider allows it (Opensky's latency lesson).
 * Presets cover the endpoints reachable from our machines; anything else works through
 * --api-url / --extra-json.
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

class ChatVLM {
  constructor({ provider = "local", apiUrl, apiKey, model, maxTokens = 220, temperature = 0, extra = {}, jsonMode, timeoutMs = 90000, fetchFn = globalThis.fetch } = {}) {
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
    this.timeoutMs = timeoutMs;
    this.fetchFn = fetchFn;
    this.name = `${provider}:${model}`;
  }

  async decide({ system, text, image, signal }) {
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
    const raw = await res.text();
    if (!res.ok) throw new Error(`model API ${res.status}: ${raw.slice(0, 400)}`);
    const data = JSON.parse(raw);
    let reply = data.choices?.[0]?.message?.content ?? "";
    if (Array.isArray(reply)) reply = reply.map((p) => p.text || "").join("");
    let json = null;
    let parseError = null;
    try {
      json = extractJson(reply);
    } catch (e) {
      parseError = e.message;
    }
    return { raw: reply, json, parseError, ms: Date.now() - t0, usage: data.usage || null };
  }
}

module.exports = { ChatVLM, PRESETS, extractJson };
