/**
 * The agent's screen: how it sees the cell and how it presses keys.
 *
 *  - HttpScreen: reads the cell's rendered frame (/api/screen.jpg) and posts keys
 *    (/api/step). No browser; the lowest latency, so it is the default when the agent
 *    runs on the same machine as the cell.
 *  - CdpScreen: opens the cell's /agent page in its own Chrome (headless by default, or a
 *    visible window) through the Chrome DevTools Protocol, takes real screenshots and
 *    sends real key events, Opensky-style. Needs Chrome and Node >= 22 (global WebSocket);
 *    no npm dependencies.
 *
 * Both expose: open(), capture(), press(keys), state(), say(text), close().
 */

const crypto = require("node:crypto");
const fs = require("node:fs");
const net = require("node:net");
const os = require("node:os");
const path = require("node:path");
const { spawn } = require("node:child_process");
const { gotoTarget, POINTER_RANGE } = require("./cell-keys");

// the TOP camera inside the 1280 x 720 cell screen (python/robosky/cell/screen.py TOP_BOX)
const TOP_BOX = { x0: 0, y0: 36, x1: 800, y1: 636 };

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const sha1 = (buf) => crypto.createHash("sha1").update(buf).digest("hex");

class CellClient {
  constructor({ cellUrl = "http://127.0.0.1:8780", fetchFn = globalThis.fetch, source = "agent", timeoutMs = 910000 } = {}) {
    this.base = cellUrl.replace(/\/+$/, "");
    this.fetchFn = fetchFn;
    this.source = source;
    this.timeoutMs = timeoutMs;
  }

  async _json(pathname, { method = "GET", body, timeoutMs = 15000 } = {}) {
    const res = await this.fetchFn(`${this.base}${pathname}`, {
      method,
      headers: body ? { "Content-Type": "application/json" } : undefined,
      body: body ? JSON.stringify(body) : undefined,
      signal: AbortSignal.timeout(timeoutMs),
    });
    const text = await res.text();
    let data;
    try {
      data = text ? JSON.parse(text) : {};
    } catch {
      throw new Error(`cell ${pathname} returned non-JSON (${res.status})`);
    }
    if (!res.ok && res.status !== 400) throw new Error(`cell ${pathname} failed (${res.status}): ${data.error || text}`);
    return data;
  }

  state({ privileged = true } = {}) {
    return this._json(`/api/state?privileged=${privileged ? 1 : 0}`);
  }

  async say(text) {
    if (!text) return;
    try {
      await this._json("/api/say", { method: "POST", body: { text, source: this.source }, timeoutMs: 5000 });
    } catch {
      // narration is best-effort
    }
  }

  reset(seed) {
    return this._json("/api/reset", { method: "POST", body: { seed }, timeoutMs: 120000 });
  }

  /** Does this cell take goto(x,y)? (older cells and the Isaac build before it do not) */
  async detectPointer() {
    try {
      const k = await this._json("/api/keys");
      this.pointer = Boolean(k.pointer);
      this.actions = Array.isArray(k.actions) ? k.actions : []; // this robot's action menu (actions.json)
    } catch {
      this.pointer = false;
      this.actions = [];
    }
    return this.pointer;
  }
}

class HttpScreen extends CellClient {
  constructor({ imageWidth = 960, imageQuality = 70, ...opts } = {}) {
    super({ source: "agent-http", ...opts });
    this.kind = "http";
    this.imageWidth = imageWidth;
    this.imageQuality = imageQuality;
  }

  async open() {
    await this._json("/api/version");
    await this.detectPointer();
    return this;
  }

  async capture() {
    const t0 = Date.now();
    const res = await this.fetchFn(`${this.base}/api/screen.jpg?w=${this.imageWidth}&q=${this.imageQuality}`, {
      signal: AbortSignal.timeout(15000),
    });
    if (!res.ok) throw new Error(`cell /api/screen.jpg failed (${res.status})`);
    const buf = Buffer.from(await res.arrayBuffer());
    return {
      mime: "image/jpeg",
      base64: buf.toString("base64"),
      bytes: buf.length,
      hash: sha1(buf),
      version: Number(res.headers.get("x-cell-version") || 0),
      ms: Date.now() - t0,
    };
  }

  /**
   * Press a batch. With { withFrame: true } the cell puts the resulting screen in its reply
   * (`frame`, same shape as capture()) - the agent's next turn needs no capture round trip.
   */
  async press(keys, { withFrame = false } = {}) {
    const t0 = Date.now();
    const body = { keys: keys.join(" "), source: this.source };
    if (withFrame) body.frame = { w: this.imageWidth, q: this.imageQuality };
    const data = await this._json("/api/step", { method: "POST", body, timeoutMs: this.timeoutMs });
    if (data.error) return { ok: false, executed: [], result_line: `REFUSED: ${data.error}`, ms: Date.now() - t0 };
    const out = { ...data, ms: Date.now() - t0 };
    if (data.frame && data.frame.base64) {
      const buf = Buffer.from(data.frame.base64, "base64");
      out.frame = { mime: data.frame.mime || "image/jpeg", base64: data.frame.base64, bytes: buf.length, hash: sha1(buf), version: data.frame.version || 0, ms: 0 };
    } else delete out.frame;
    return out;
  }

  async close() {}
}

function findChrome() {
  const env = process.env.CHROME_PATH;
  const candidates = [
    env,
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "/usr/bin/google-chrome",
    "/usr/bin/google-chrome-stable",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
    "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
  ].filter(Boolean);
  return candidates.find((p) => {
    try {
      return fs.statSync(p).isFile();
    } catch {
      return false;
    }
  });
}

function freePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.once("error", reject);
    srv.listen(0, "127.0.0.1", () => {
      const { port } = srv.address();
      srv.close(() => resolve(port));
    });
  });
}

const KEY_CODES = {
  1: ["Digit1", 49], 2: ["Digit2", 50], w: ["KeyW", 87], a: ["KeyA", 65], s: ["KeyS", 83], d: ["KeyD", 68],
  r: ["KeyR", 82], f: ["KeyF", 70], q: ["KeyQ", 81], e: ["KeyE", 69], g: ["KeyG", 71], o: ["KeyO", 79], h: ["KeyH", 72],
};

class CdpScreen extends CellClient {
  constructor({ chromePath, headless = true, width = 1280, height = 720, imageWidth = 960, imageQuality = 70, ...opts } = {}) {
    super({ source: "agent-screen", ...opts });
    this.imageScale = Math.min(1, imageWidth / width);
    this.imageQuality = imageQuality;
    this.kind = headless ? "cdp-headless" : "cdp-window";
    this.chromePath = chromePath || findChrome();
    this.headless = headless;
    this.width = width;
    this.height = height;
    this.proc = null;
    this.ws = null;
    this.nextId = 1;
    this.pending = new Map();
  }

  async open() {
    if (typeof WebSocket !== "function") throw new Error("the Chrome screen needs Node >= 22 (global WebSocket); use --screen http");
    if (!this.chromePath) throw new Error("Chrome not found; set CHROME_PATH or use --screen http");
    const port = await freePort();
    this.userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), "robosky-agent-chrome-"));
    const args = [
      `--remote-debugging-port=${port}`,
      `--user-data-dir=${this.userDataDir}`,
      "--no-first-run",
      "--no-default-browser-check",
      "--disable-extensions",
      "--disable-background-timer-throttling",
      "--disable-renderer-backgrounding",
      "--hide-scrollbars",
      "--mute-audio",
      `--window-size=${this.width},${this.height + (this.headless ? 0 : 90)}`,
    ];
    if (this.headless) args.push("--headless=new");
    args.push("about:blank");
    this.proc = spawn(this.chromePath, args, { stdio: "ignore" });
    const devtools = `http://127.0.0.1:${port}`;
    let ok = false;
    for (let i = 0; i < 100 && !ok; i++) {
      try {
        ok = (await this.fetchFn(`${devtools}/json/version`, { signal: AbortSignal.timeout(1000) })).ok;
      } catch {
        await sleep(100);
      }
    }
    if (!ok) throw new Error("Chrome DevTools endpoint did not come up");
    const target = await (await this.fetchFn(`${devtools}/json/new?about:blank`, { method: "PUT" })).json();
    await this._connect(target.webSocketDebuggerUrl);
    await this.send("Page.enable");
    await this.send("Runtime.enable");
    await this.send("Emulation.setDeviceMetricsOverride", { width: this.width, height: this.height, deviceScaleFactor: 1, mobile: false });
    await this.send("Page.navigate", { url: `${this.base}/agent?source=${encodeURIComponent(this.source)}` });
    const t0 = Date.now();
    while (Date.now() - t0 < 15000) {
      if (await this.eval("typeof window.__cellIdle === 'function' && document.readyState === 'complete'")) break;
      await sleep(100);
    }
    await this.waitIdle();
    await this.detectPointer();
    return this;
  }

  _connect(url) {
    return new Promise((resolve, reject) => {
      const ws = new WebSocket(url);
      ws.onopen = () => resolve();
      ws.onerror = (e) => reject(new Error(`CDP websocket error: ${e.message || e.type}`));
      ws.onmessage = (ev) => {
        const msg = JSON.parse(typeof ev.data === "string" ? ev.data : Buffer.from(ev.data).toString());
        if (msg.id && this.pending.has(msg.id)) {
          const { resolve: res, reject: rej } = this.pending.get(msg.id);
          this.pending.delete(msg.id);
          if (msg.error) rej(new Error(`${msg.error.message} (${msg.error.code})`));
          else res(msg.result);
        }
      };
      this.ws = ws;
    });
  }

  send(method, params = {}) {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }

  async eval(expression) {
    const r = await this.send("Runtime.evaluate", { expression, returnByValue: true });
    return r.result ? r.result.value : undefined;
  }

  async waitIdle(timeoutMs = 120000) {
    const t0 = Date.now();
    while (Date.now() - t0 < timeoutMs) {
      if (await this.eval("window.__cellIdle && window.__cellIdle()")) return true;
      await sleep(40);
    }
    throw new Error("agent page did not become idle");
  }

  async capture() {
    const t0 = Date.now();
    await this.waitIdle();
    const shot = await this.send("Page.captureScreenshot", {
      format: "jpeg",
      quality: this.imageQuality,
      clip: { x: 0, y: 0, width: this.width, height: this.height, scale: this.imageScale },
    });
    const buf = Buffer.from(shot.data, "base64");
    return { mime: "image/jpeg", base64: shot.data, bytes: buf.length, hash: sha1(buf), version: 0, ms: Date.now() - t0 };
  }

  async press(keys) {
    const t0 = Date.now();
    const executed = [];
    let last = null;
    for (const k of keys) {
      await this.eval("window.__cellLastResult = null; document.body.focus(); true");
      const pt = gotoTarget(k);
      if (pt) {
        // goto(x,y) is a real mouse click on the TOP camera of the agent page
        const x = TOP_BOX.x0 + (pt[0] / POINTER_RANGE) * (TOP_BOX.x1 - TOP_BOX.x0);
        const y = TOP_BOX.y0 + (pt[1] / POINTER_RANGE) * (TOP_BOX.y1 - TOP_BOX.y0);
        await this.send("Input.dispatchMouseEvent", { type: "mouseMoved", x, y });
        await this.send("Input.dispatchMouseEvent", { type: "mousePressed", x, y, button: "left", clickCount: 1 });
        await this.send("Input.dispatchMouseEvent", { type: "mouseReleased", x, y, button: "left", clickCount: 1 });
      } else {
        const [code, vk] = KEY_CODES[k];
        await this.send("Input.dispatchKeyEvent", { type: "keyDown", key: k, code, text: k, windowsVirtualKeyCode: vk });
        await this.send("Input.dispatchKeyEvent", { type: "keyUp", key: k, code, windowsVirtualKeyCode: vk });
      }
      await sleep(5);
      await this.waitIdle();
      last = await this.eval("window.__cellLastResult");
      if (!last || last.ok === false) break; // stop the batch at the first refused key
      executed.push(...(last.executed || []));
      if (last.stopped || last.halt) break; // a missed grasp: the rest of the batch assumed it worked
    }
    return {
      ok: Boolean(last && last.ok !== false),
      executed,
      result_line: last ? last.result_line || last.error || "" : "no response from the agent page",
      ms: Date.now() - t0,
    };
  }

  async close() {
    try {
      this.ws?.close();
    } catch {
      // ignore
    }
    if (this.proc && !this.proc.killed) this.proc.kill("SIGTERM");
    await sleep(150);
    try {
      if (this.userDataDir) fs.rmSync(this.userDataDir, { recursive: true, force: true });
    } catch {
      // ignore
    }
  }
}

module.exports = { CellClient, HttpScreen, CdpScreen, findChrome };
