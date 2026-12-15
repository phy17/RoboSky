const test = require("node:test");
const assert = require("node:assert/strict");
const path = require("node:path");
const { spawn, execFileSync } = require("node:child_process");

const { KEY_TABLE, parseKeySequence, netMove } = require("../src/cell-keys");
const { extractJson, ChatVLM } = require("../src/vlm-client");
const { ScreenAgent, systemPrompt } = require("../src/screen-agent");
const { HttpScreen } = require("../src/cell-screens");
const { OraclePolicy } = require("../src/oracle-policy");

const ROOT = path.join(__dirname, "..");

test("key sequences expand, validate and refuse whole batches", () => {
  assert.deepEqual(parseKeySequence("1 w*3 a"), ["1", "w", "w", "w", "a"]);
  assert.deepEqual(parseKeySequence(["MV_FWD", "grasp", "O"]), ["w", "g", "o"]);
  assert.deepEqual(parseKeySequence(""), []);
  for (const bad of ["w x", "w*0", "w*11", "w*5 a*5 d*5", "w+"]) assert.throws(() => parseKeySequence(bad), Error, bad);
  assert.deepEqual(netMove(["w", "s", "d", "d", "g"]), { x: 2, y: 0, z: 0, moves: 4 });
});

test("JS key table matches the Python cell's table", () => {
  const out = execFileSync("python3", ["-c", "import json,sys; sys.path.insert(0,'python'); from robosky.cell.keys import key_table_json; print(json.dumps(key_table_json()))"], {
    cwd: ROOT,
  });
  const py = JSON.parse(out.toString());
  const js = Object.entries(KEY_TABLE).map(([key, [token, description]]) => ({ key, token, description }));
  assert.deepEqual(js, py);
});

test("extractJson tolerates fences and chatter", () => {
  assert.deepEqual(extractJson('```json\n{"keys":"w","done":false}\n```'), { keys: "w", done: false });
  assert.deepEqual(extractJson('Sure! {"say":"a {b} c","keys":"g"} ok'), { say: "a {b} c", keys: "g" });
  assert.throws(() => extractJson("no json here"));
});

test("ChatVLM sends one image, thinking off, and parses the reply", async () => {
  let sent;
  const fetchFn = async (url, init) => {
    sent = { url, body: JSON.parse(init.body), headers: init.headers };
    return new Response(JSON.stringify({ choices: [{ message: { content: '{"say":"hi","keys":"w*2","done":false}' } }], usage: { total_tokens: 10 } }));
  };
  const vlm = new ChatVLM({ provider: "local", model: "qwen-test", apiKey: "", fetchFn });
  const r = await vlm.decide({ system: "sys", text: "turn", image: { mime: "image/jpeg", base64: "AAAA" } });
  assert.equal(r.json.keys, "w*2");
  assert.equal(sent.body.chat_template_kwargs.enable_thinking, false);
  assert.equal(sent.body.messages[1].content[1].image_url.url, "data:image/jpeg;base64,AAAA");
  const oa = new ChatVLM({ provider: "openai", model: "m", apiKey: "k", fetchFn });
  await oa.decide({ system: "s", text: "t" });
  assert.equal(sent.body.max_completion_tokens, 220);
  assert.equal(sent.body.temperature, undefined);
  assert.equal(sent.headers.Authorization, "Bearer k");
});

function fakeScreen({ successAfterKeys = Infinity } = {}) {
  let pressed = 0;
  let frame = 0;
  return {
    kind: "fake",
    said: [],
    async capture() {
      frame++;
      return { mime: "image/jpeg", base64: "AAAA", hash: String(frame), ms: 1 };
    },
    async press(keys) {
      pressed += keys.length;
      return { ok: true, executed: keys, result_line: `${keys.length} key(s)`, ms: 1 };
    },
    async state() {
      return { success: pressed >= successAfterKeys };
    },
    say(t) {
      this.said.push(t);
    },
    get pressed() {
      return pressed;
    },
  };
}

test("agent presses keys until the cell reports success", async () => {
  const screen = fakeScreen({ successAfterKeys: 5 });
  const policy = { name: "fake", decide: async () => ({ json: { say: "go", keys: "w*3", done: false }, ms: 1 }) };
  const s = await new ScreenAgent({ screen, policy, task: "t", maxTurns: 10 }).run();
  assert.equal(s.status, "success");
  assert.equal(screen.pressed, 6);
  assert.deepEqual(screen.said.slice(0, 1), ["go"]);
});

test("agent feeds back bad replies and stops after repeated failures", async () => {
  const screen = fakeScreen();
  const texts = [];
  const policy = {
    name: "bad",
    decide: async ({ text }) => {
      texts.push(text);
      return { json: { keys: "x*9" }, ms: 1 };
    },
  };
  const s = await new ScreenAgent({ screen, policy, task: "t", maxTurns: 20, maxFailures: 3 }).run();
  assert.equal(s.status, "parse_errors");
  assert.equal(screen.pressed, 0);
  assert.match(texts[1], /rejected/);
});

test("a done claim is verified against the cell", async () => {
  const screen = fakeScreen();
  const policy = { name: "liar", decide: async () => ({ json: { keys: "", done: true }, ms: 1 }) };
  const s = await new ScreenAgent({ screen, policy, task: "t", maxTurns: 10 }).run();
  assert.equal(s.status, "false_done");
});

test("an operator stop drops the late model reply", async () => {
  const screen = fakeScreen();
  let agent;
  const policy = {
    name: "slow",
    decide: async () => {
      agent.stop("test");
      return { json: { keys: "w", done: false }, ms: 1 };
    },
  };
  agent = new ScreenAgent({ screen, policy, task: "t", maxTurns: 5 });
  const s = await agent.run();
  assert.equal(s.status, "stopped");
  assert.equal(screen.pressed, 0);
});

test("system prompt carries the task and the full key table", () => {
  const p = systemPrompt("Sort parts");
  assert.match(p, /TASK: Sort parts/);
  for (const k of Object.keys(KEY_TABLE)) assert.ok(p.includes(KEY_TABLE[k][0]));
});

test("oracle sorts all parts in the zero-GPU sim through HTTP keys", { timeout: 60000 }, async () => {
  // port 0: the cell picks a free port and prints it (a fixed or random port can collide with tunnels)
  const proc = spawn("python3", [path.join(ROOT, "scripts/run_cell.py"), "--port", "0", "--seed", "11"], { stdio: ["ignore", "pipe", "ignore"] });
  try {
    const port = await new Promise((resolve, reject) => {
      let buf = "";
      const timer = setTimeout(() => reject(new Error("cell did not start")), 15000);
      proc.stdout.on("data", (d) => {
        buf += d.toString();
        const m = /http:\/\/[\d.]+:(\d+)/.exec(buf);
        if (m) {
          clearTimeout(timer);
          resolve(Number(m[1]));
        }
      });
    });
    const screen = new HttpScreen({ cellUrl: `http://127.0.0.1:${port}` });
    await screen.open();
    const agent = new ScreenAgent({ screen, policy: new OraclePolicy({ client: screen }), task: "sort", maxTurns: 250 });
    const s = await agent.run();
    assert.equal(s.status, "success");
    const st = await screen.state({ privileged: false });
    assert.deepEqual([st.progress.in_blue_box, st.progress.in_red_box], [3, 3]);
  } finally {
    proc.kill();
  }
});
