#!/usr/bin/env node
/**
 * Latency benchmark: one screen-agent decision through the Realtime API (persistent
 * WebSocket session) versus Chat Completions (one HTTPS request per decision).
 *
 *   OPENAI_API_KEY=... node scripts/bench_realtime.js --image runs/<run>/frames/turn_0003.jpg \
 *        --realtime-model gpt-realtime-2.1 --chat-model gpt-6.1-terra --turns 5
 *
 * Realtime: the system prompt is sent once as session instructions; each turn appends one
 * screenshot + a short text and asks for a text-only response, then deletes that turn's items
 * so the context stays small. Reported per turn: time to first text delta and to response.done.
 * Needs Node >= 22 (global WebSocket). The key is read from the environment only.
 */

const fs = require("node:fs");
const { systemPrompt } = require("../src/screen-agent");
const { ChatVLM, extractJson } = require("../src/vlm-client");

function arg(name, dflt) {
  const i = process.argv.indexOf(`--${name}`);
  return i > 0 && process.argv[i + 1] ? process.argv[i + 1] : dflt;
}

const KEY = process.env.OPENAI_API_KEY;
if (!KEY) throw new Error("set OPENAI_API_KEY");
const imagePath = arg("image");
const turns = Number(arg("turns", 5));
const rtModel = arg("realtime-model", "gpt-realtime-2.1");
const chatModel = arg("chat-model", "gpt-6.1-terra");
const task = "Put the WHITE (clean) cube into the BLUE box and the BLACK (dirty) cube into the RED box.";
const system = systemPrompt(task);
const image = fs.readFileSync(imagePath).toString("base64");
const turnText = 'Look at the current screen and reply with the JSON object {"say", "keys", "done"}.';
const median = (a) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)];

function realtimeSession() {
  return new Promise((resolve, reject) => {
    const t0 = Date.now();
    const ws = new WebSocket(`wss://api.openai.com/v1/realtime?model=${encodeURIComponent(rtModel)}`, [
      "realtime",
      `openai-insecure-api-key.${KEY}`,
    ]);
    const waiters = [];
    const seen = new Set();
    ws.onmessage = (ev) => {
      const msg = JSON.parse(typeof ev.data === "string" ? ev.data : Buffer.from(ev.data).toString());
      seen.add(msg.type);
      if (msg.type === "error") console.log("  realtime error:", JSON.stringify(msg.error || msg).slice(0, 300));
      for (const w of [...waiters]) w(msg);
    };
    ws.onerror = (e) => reject(new Error(`websocket error: ${e.message || e.type}`));
    ws.onopen = () => {
      const send = (o) => ws.send(JSON.stringify(o));
      const next = (pred, ms = 60000) =>
        new Promise((res, rej) => {
          const timer = setTimeout(() => rej(new Error("timeout waiting for realtime event")), ms);
          const w = (m) => {
            if (pred(m)) {
              clearTimeout(timer);
              waiters.splice(waiters.indexOf(w), 1);
              res(m);
            }
          };
          waiters.push(w);
        });
      resolve({ ws, send, next, seen, openMs: Date.now() - t0 });
    };
  });
}

async function benchRealtime() {
  const s = await realtimeSession();
  console.log(`realtime: connected to ${rtModel} in ${s.openMs} ms`);
  await s.next((m) => m.type === "session.created", 15000).catch(() => null);
  const t1 = Date.now();
  const extra = process.env.RT_SESSION_EXTRA ? JSON.parse(process.env.RT_SESSION_EXTRA) : {};
  s.send({ type: "session.update", session: { type: "realtime", output_modalities: ["text"], instructions: system, ...extra } });
  await s.next((m) => m.type === "session.updated" || m.type === "error", 15000);
  console.log(`realtime: session configured (instructions sent once) in ${Date.now() - t1} ms`);
  const first = [];
  const total = [];
  for (let k = 0; k < turns; k++) {
    const ids = [`img${k}`];
    const t0 = Date.now();
    s.send({
      type: "conversation.item.create",
      item: {
        id: ids[0],
        type: "message",
        role: "user",
        content: [
          { type: "input_text", text: `Turn ${k + 1}. ${turnText}` },
          { type: "input_image", image_url: `data:image/jpeg;base64,${image}` },
        ],
      },
    });
    s.send({ type: "response.create", response: { output_modalities: ["text"] } });
    let tFirst = null;
    let text = "";
    const onDelta = (m) => {
      if (m.type === "response.output_text.delta" || m.type === "response.text.delta") {
        if (tFirst === null) tFirst = Date.now() - t0;
        text += m.delta || "";
      }
      return m.type === "response.done" || m.type === "error";
    };
    const done = await s.next(onDelta, 60000);
    const tDone = Date.now() - t0;
    if (done.type === "error") break;
    if (!text) {
      // some versions only return the text inside response.done
      const out = done.response?.output?.flatMap((o) => o.content || []) || [];
      text = out.map((c) => c.text || c.transcript || "").join("");
    }
    let keys = "?";
    try {
      keys = extractJson(text).keys;
    } catch {
      keys = `(unparsed: ${text.slice(0, 60)})`;
    }
    first.push(tFirst ?? tDone);
    total.push(tDone);
    const usage = done.response?.usage;
    console.log(
      `realtime turn ${k + 1}: first text ${tFirst ?? "-"} ms, done ${tDone} ms, keys "${keys}"` +
        (usage ? `, tokens in ${usage.input_tokens} (cached ${usage.input_token_details?.cached_tokens ?? "?"}) out ${usage.output_tokens}` : ""),
    );
    // keep the context small: drop this turn's user item and the model's reply
    s.send({ type: "conversation.item.delete", item_id: ids[0] });
    for (const o of done.response?.output || []) if (o.id) s.send({ type: "conversation.item.delete", item_id: o.id });
  }
  s.ws.close();
  return { first, total, events: [...s.seen] };
}

async function benchChat() {
  const vlm = new ChatVLM({ provider: "openai", model: chatModel, apiKey: KEY });
  const total = [];
  for (let k = 0; k < turns; k++) {
    const r = await vlm.decide({ system, text: `Turn ${k + 1}. ${turnText}`, image: { mime: "image/jpeg", base64: image } });
    total.push(r.ms);
    console.log(`chat turn ${k + 1}: done ${r.ms} ms, keys "${r.json?.keys}"`);
  }
  return { total };
}

(async () => {
  console.log(`image ${imagePath} (${Math.round((image.length * 3) / 4 / 1024)} KB), ${turns} turns each\n`);
  const rt = await benchRealtime().catch((e) => {
    console.log("realtime failed:", e.message);
    return null;
  });
  console.log("");
  const ch = await benchChat();
  console.log("\nSUMMARY (median)");
  if (rt && rt.total.length) console.log(`  realtime ${rtModel}: first text ${median(rt.first)} ms, full reply ${median(rt.total)} ms`);
  console.log(`  chat     ${chatModel}: full reply ${median(ch.total)} ms`);
  if (rt) console.log(`  realtime events seen: ${rt.events.join(", ")}`);
})();
