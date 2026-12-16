const test = require("node:test");
const assert = require("node:assert/strict");
const path = require("node:path");
const { spawn, execFileSync } = require("node:child_process");

const { KEY_TABLE, parseKeySequence, netMove, compressKeys, gotoTarget } = require("../src/cell-keys");
const { extractJson, completedKeys, ChatVLM } = require("../src/vlm-client");
const { ScreenAgent, systemPrompt } = require("../src/screen-agent");
const { HttpScreen } = require("../src/cell-screens");
const { OraclePolicy } = require("../src/oracle-policy");

const ROOT = path.join(__dirname, "..");

test("key sequences expand, validate and refuse whole batches", () => {
  assert.deepEqual(parseKeySequence("1 w*3 a"), ["1", "w", "w", "w", "a"]);
  assert.deepEqual(parseKeySequence(["MV_FWD", "grasp", "O"]), ["w", "g", "o"]);
  assert.deepEqual(parseKeySequence(""), []);
  for (const bad of ["w x", "w*0", "w*11", "w*10 a*10 d*10 s*3", "w+"]) assert.throws(() => parseKeySequence(bad), Error, bad);
  assert.deepEqual(netMove(["w", "s", "d", "d", "g"]), { x: 2, y: 0, z: 0, moves: 4 });
});

test("goto items parse like the Python cell's parser", () => {
  const cases = ["2 goto(412, 233) f*2 g", "CLICK(0.4 999.5),w", "goto(2.5,7.5) o", "goto(412,233", "goto(1001,3)", "goto(1,2)*3", "w*10 a*10 d*10 s*3", "1 r*3 goto(9,9) f*10 g r*9"];
  const js = cases.map((c) => {
    try {
      return parseKeySequence(c);
    } catch {
      return "ERR";
    }
  });
  const code = `import json,sys; sys.path.insert(0,'python'); from robosky.cell.keys import parse_key_sequence as p, KeyParseError as E
out=[]
for c in json.loads(sys.argv[1]):
    try: out.append(p(c))
    except E: out.append("ERR")
print(json.dumps(out))`;
  const py = JSON.parse(execFileSync("python3", ["-c", code, JSON.stringify(cases)], { cwd: ROOT }).toString());
  assert.deepEqual(js, py);
  assert.deepEqual(gotoTarget("goto(4,5)"), [4, 5]);
  assert.equal(gotoTarget("w"), null);
  assert.equal(compressKeys(["2", "goto(1,2)", "f", "f", "f", "g", "goto(1,2)", "goto(1,2)"]), "2 goto(1,2) f*3 g goto(1,2) goto(1,2)");
});

test("completedKeys only reports a finished keys string", () => {
  assert.equal(completedKeys('{"keys": "goto(4'), null);
  assert.equal(completedKeys('{"keys": "goto(4,5) f*10 g", "sa'), "goto(4,5) f*10 g");
  assert.equal(completedKeys('{"say": "x \\"keys\\"", "keys": "w\\"'), null);
  assert.equal(completedKeys('{"say": "ok", "keys": "", "done": tr'), "");
});

function sseResponse(chunks, { delayMs = 0 } = {}) {
  const enc = new TextEncoder();
  const body = new ReadableStream({
    async start(ctrl) {
      for (const c of chunks) {
        if (delayMs) await new Promise((r) => setTimeout(r, delayMs));
        ctrl.enqueue(enc.encode(c));
      }
      ctrl.close();
    },
  });
  return new Response(body, { headers: { "content-type": "text/event-stream" } });
}

const sse = (content) => `data: ${JSON.stringify({ choices: [{ delta: { content } }] })}\n\n`;

test("ChatVLM streaming fires onKeys before the reply is finished", async () => {
  const parts = ['{"keys": "goto(10,', '20) f*10 g", ', '"say": "picking the ', 'white part", "done": false}'];
  let sentBody;
  const fetchFn = async (url, init) => {
    sentBody = JSON.parse(init.body);
    return sseResponse([...parts.map(sse), `data: ${JSON.stringify({ choices: [], usage: { total_tokens: 7 } })}\n\n`, "data: [DONE]\n\n"], { delayMs: 15 });
  };
  const vlm = new ChatVLM({ provider: "openai", model: "m", apiKey: "k", stream: true, fetchFn });
  let keysSeen = null;
  let keysAtChunk = null;
  const r = await vlm.decide({
    system: "s",
    text: "t",
    onKeys: (k) => {
      keysSeen = k;
      keysAtChunk = Date.now();
    },
  });
  assert.equal(sentBody.stream, true);
  assert.deepEqual(sentBody.stream_options, { include_usage: true });
  assert.equal(keysSeen, "goto(10,20) f*10 g");
  assert.ok(r.keysMs !== null && r.keysMs < r.ms, `keys at ${r.keysMs} ms, reply done at ${r.ms} ms`);
  assert.ok(keysAtChunk);
  assert.equal(r.json.say, "picking the white part");
  assert.deepEqual(r.usage, { total_tokens: 7 });
});

test("ChatVLM falls back to a plain JSON body when the server does not stream", async () => {
  const fetchFn = async () => new Response(JSON.stringify({ choices: [{ message: { content: '{"keys":"w","done":false}' } }] }));
  const vlm = new ChatVLM({ provider: "local", model: "m", stream: true, fetchFn });
  let fired = false;
  const r = await vlm.decide({ system: "s", text: "t", onKeys: () => (fired = true) });
  assert.equal(r.json.keys, "w");
  assert.equal(fired, false);
});

test("JS key table matches the Python cell's table", () => {
  const out = execFileSync("python3", ["-c", "import json,sys; sys.path.insert(0,'python'); from robosky.cell.keys import key_table_json; print(json.dumps(key_table_json()))"], {
    cwd: ROOT,
  });
  const py = JSON.parse(out.toString());
  const js = Object.entries(KEY_TABLE).map(([key, [token, description]]) => ({ key, token, description }));
  assert.deepEqual(js, py);
});

test("action calls parse identically in Python and JS (canonical forms and refusals)", () => {
  const inputs = [
    "1 goto(412, 233) f*3 PICK(412,233) move(0,3.25,-4) rotate(-30) look(Front) g",
    "pick_place(10,20,30,40) place(5,6,12) stack(1,2,3,4,5.55)",
    "goto(10,20,12.5) click(3 4) rotate(0,-15.04,0.05) grip(0) grip(7.5)",
    "push(3) pull(2.5) wait(1) zoom(999,0) turn(5,5,-360) wipe(1,2,3,4) push_to(1,2,3,4) handover()",
    "pour(500,500,-120) insert(400,400,6) press(1,1) pull_open(300,300,12,-20,0)",
    "move(0.04,-0.05,0.15)",
    "pick(1)", "fly(1,2)", "move(0,0,99)", "goto(1200,3)", "look(..)", "pick(a,b)", "handover(1)", "stack(1,2,3,4)",
    "rotate()", "zoom(1,2,3)", "w*3 pick(1,2", "place(1,2,41)", "move(1;2;3)", "goto(1,2,)",
  ];
  const script = [
    "import json,sys",
    "sys.path.insert(0,'python')",
    "from robosky.cell.keys import parse_key_sequence",
    "out=[]",
    "for s in json.load(sys.stdin):",
    "    try: out.append(parse_key_sequence(s))",
    "    except Exception: out.append('ERROR')",
    "print(json.dumps(out))",
  ].join("\n");
  const py = JSON.parse(execFileSync("python3", ["-c", script], { cwd: ROOT, input: JSON.stringify(inputs) }).toString());
  const js = inputs.map((s) => {
    try {
      return parseKeySequence(s);
    } catch {
      return "ERROR";
    }
  });
  assert.deepEqual(js, py);
  assert.ok(js.filter((r) => r === "ERROR").length >= 12);
});

test("the action menu reaches the prompt; --actions keys keeps the key-only prompt", () => {
  const { systemPrompt } = require("../src/screen-agent");
  const { pickActions } = require("../scripts/screen_agent");
  const menu = [
    { name: "move", syntax: "move(dx,dy,dz)", level: "motion", description: "move it" },
    { name: "zoom", syntax: "zoom(x,y)", level: "view", description: "look closer" },
    { name: "pick", syntax: "pick(x,y)", level: "skill", description: "pick it up" },
    { name: "place", syntax: "place(x,y[,h])", level: "skill", description: "put it down" },
  ];
  const base = systemPrompt("Sort.", { pointer: true, keysFirst: true });
  assert.equal(systemPrompt("Sort.", { pointer: true, keysFirst: true, actions: pickActions("keys", menu) }), base);
  const full = systemPrompt("Sort.", { pointer: true, keysFirst: true, actions: pickActions("all", menu) });
  assert.match(full, /MORE ACTIONS/);
  assert.match(full, /pick\(x,y\) +pick it up/);
  assert.match(full, /"pick\(612,548\) place\(868,452,10\)"/);
  const motion = systemPrompt("Sort.", { pointer: false, actions: pickActions("motion", menu) });
  assert.match(motion, /move\(dx,dy,dz\) +move it/);
  assert.doesNotMatch(motion, /pick it up/);
  const howto = systemPrompt("Build Hi.", { pointer: true, howto: "Fill the spots.", howtoExamples: [["x", "w"]], actions: menu });
  assert.match(howto, /MORE ACTIONS/);
  assert.throws(() => pickActions("lots", menu));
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

test("self-judged runs: the model's done ends the run, the cell's success neither stops it nor is shown", async () => {
  const screen = fakeScreen({ successAfterKeys: 3 });
  let turn = 0;
  const policy = {
    name: "judge",
    decide: async () => (++turn < 3 ? { json: { keys: "w*3", done: false }, ms: 1 } : { json: { keys: "", done: true }, ms: 1 }),
  };
  const rows = [];
  const s = await new ScreenAgent({ screen, policy, task: "t", maxTurns: 10, selfJudge: true, onEvent: (r) => rows.push(r) }).run();
  assert.equal(s.status, "claimed_done");
  assert.deepEqual(rows.filter((r) => "cell_progress" in r).map((r) => r.cell_progress.success), [true, true]); // logged per turn
  assert.equal(screen.pressed, 6); // the cell's success after 3 keys did not stop it
  assert.equal(s.cellSuccess, true); // logged for evaluation only

  const howto = systemPrompt("Spell Hi.", { pointer: true, howto: "Design it yourself.", howtoExamples: [["x", "w"]], selfJudge: true });
  const base = systemPrompt("Sort.", { pointer: true, selfJudge: true });
  for (const p of [howto, base]) {
    assert.doesNotMatch(p, /Task done/);
    assert.match(p, /No chip tells you whether the task is done/);
    assert.match(p, /Nobody\nchecks it for you/);
  }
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
  for (const opts of [{}, { pointer: true }, { pointer: true, keysFirst: true }]) {
    const p = systemPrompt("Sort parts", opts);
    assert.match(p, /TASK: Sort parts/);
    for (const k of Object.keys(KEY_TABLE)) assert.ok(p.includes(KEY_TABLE[k][0]));
  }
  assert.doesNotMatch(systemPrompt("t"), /goto\(/);
  assert.match(systemPrompt("t", { pointer: true }), /goto\(x,y\)[\s\S]*RULERS|RULERS[\s\S]*goto\(x,y\)/);
  const kf = systemPrompt("t", { pointer: true, keysFirst: true });
  assert.ok(kf.indexOf('{"keys"') >= 0 && kf.indexOf('{"keys"') < kf.lastIndexOf('"say"'));
});

test("the agent presses early keys while the model is still replying, and reuses the step's frame", async () => {
  const events = [];
  let captures = 0;
  const screen = {
    kind: "http",
    said: [],
    async capture() {
      captures++;
      return { mime: "image/jpeg", base64: "AAAA", hash: "c", ms: 1 };
    },
    async press(keys, opts) {
      events.push(["press", keys.join(" "), opts && opts.withFrame]);
      return { ok: true, executed: keys, result_line: "ok", ms: 1, success: events.filter((e) => e[0] === "press").length >= 2, frame: { mime: "image/jpeg", base64: "BBBB", hash: "f", ms: 0 } };
    },
    async state() {
      throw new Error("not needed: the step reply carries success");
    },
    say(t) {
      this.said.push(t);
    },
  };
  const policy = {
    name: "streamer",
    decide: async ({ onKeys, image }) => {
      events.push(["decide-start", image.base64]);
      onKeys("goto(1,2) g");
      await new Promise((r) => setTimeout(r, 20));
      events.push(["decide-end"]);
      return { json: { keys: "goto(1,2) g", say: "go", done: false }, ms: 20, keysMs: 1 };
    },
  };
  const s = await new ScreenAgent({ screen, policy, task: "t", maxTurns: 5, pointer: true, keysFirst: true }).run();
  assert.equal(s.status, "success");
  assert.equal(s.earlyTurns, 2);
  assert.equal(captures, 1, "only the first turn captures; later turns use the frame from the step reply");
  assert.deepEqual(events.slice(0, 3), [["decide-start", "AAAA"], ["press", "goto(1,2) g", true], ["decide-end"]]);
  assert.deepEqual(events[3], ["decide-start", "BBBB"]);
});

test("pointer oracle sorts all six parts in six turns through HTTP", { timeout: 60000 }, async () => {
  const proc = spawn("python3", [path.join(ROOT, "scripts/run_cell.py"), "--port", "0", "--seed", "5"], { stdio: ["ignore", "pipe", "ignore"] });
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
    assert.equal(screen.pointer, true);
    const agent = new ScreenAgent({ screen, policy: new OraclePolicy({ client: screen, pointer: true }), task: "sort", maxTurns: 20 });
    const s = await agent.run();
    assert.equal(s.status, "success");
    assert.equal(s.turns, 6);
  } finally {
    proc.kill();
  }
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

// RBP/1: the same oracle, the same seed, but the robot sits behind a bridge (its own process)
function startAndReadUrl(args, pattern) {
  const proc = spawn("python3", args, { stdio: ["ignore", "pipe", "ignore"] });
  const url = new Promise((resolve, reject) => {
    let buf = "";
    const timer = setTimeout(() => reject(new Error(`${args[0]} did not start`)), 15000);
    proc.stdout.on("data", (d) => {
      buf += d.toString();
      const m = pattern.exec(buf);
      if (m) {
        clearTimeout(timer);
        resolve(m[1]);
      }
    });
  });
  return { proc, url };
}

test("pointer oracle sorts all six parts through the bridge protocol, same turns as in-process", { timeout: 60000 }, async () => {
  const bridge = startAndReadUrl([path.join(ROOT, "scripts/run_bridge.py"), "--port", "0", "--seed", "5"], /(http:\/\/[\d.]+:\d+)\/rbp\/info/);
  let cell;
  try {
    const bridgeUrl = await bridge.url;
    cell = startAndReadUrl([path.join(ROOT, "scripts/run_cell.py"), "--bridge", bridgeUrl, "--port", "0"], /on (http:\/\/[\d.]+:\d+)/);
    const screen = new HttpScreen({ cellUrl: await cell.url });
    await screen.open();
    assert.equal(screen.pointer, true);
    const agent = new ScreenAgent({ screen, policy: new OraclePolicy({ client: screen, pointer: true }), task: "sort", maxTurns: 20 });
    const s = await agent.run();
    assert.equal(s.status, "success");
    assert.equal(s.turns, 6);
  } finally {
    bridge.proc.kill();
    if (cell) cell.proc.kill();
  }
});
