"""HTML for the agent's own screen (/agent) and the human viewer (/view).

On both pages a click on the TOP camera is the pointer: it sends ``goto(x,y)`` with x, y in
0..1000 across that image (TOP_BOX in screen.py: x 0..800, y 36..636 of the 1280 x 720 frame).
"""

# shared by both pages: screen pixel (of the 1280 x 720 frame) -> goto(x,y) on the TOP camera
_POINTER_JS = r"""
const TOP = {x0: 0, y0: 36, x1: 800, y1: 636};
function gotoAt(img, ev) {
  const r = img.getBoundingClientRect();
  const sx = (ev.clientX - r.left) * 1280 / r.width, sy = (ev.clientY - r.top) * 720 / r.height;
  if (sx < TOP.x0 || sx > TOP.x1 || sy < TOP.y0 || sy > TOP.y1) return null;
  const x = Math.round((sx - TOP.x0) / (TOP.x1 - TOP.x0) * 1000), y = Math.round((sy - TOP.y0) / (TOP.y1 - TOP.y0) * 1000);
  return `goto(${x},${y})`;
}
"""

AGENT_PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>RoboSky cell - agent screen</title>
<style>html,body{margin:0;background:#16181d;overflow:hidden}img{display:block;width:1280px;height:720px}</style>
</head><body tabindex="0">
<img id="screen" alt="cell screen" src="/api/screen.jpg?v=0">
<script>
// The agent's own screen. Real key presses on this page drive the robot, one key = one step.
const SOURCE = new URLSearchParams(location.search).get("source") || "agent-screen";
const ALLOWED = new Set(["1","2","w","a","s","d","r","f","q","e","g","o","h"]);
const screen = document.getElementById("screen");
let shown = -1, latest = 0, busy = 0, chain = Promise.resolve();
window.__cellLastResult = null;
function load(v) {
  const img = new Image();
  img.onload = () => { screen.src = img.src; shown = v; };
  img.src = "/api/screen.jpg?v=" + v + "&t=" + Date.now();
}
async function poll() {
  try {
    const r = await fetch("/api/version", {cache: "no-store"});
    const j = await r.json();
    latest = j.version;
    if (latest !== shown) load(latest);
  } catch (e) {}
}
function send(k) {
  busy++;
  chain = chain.then(() => fetch("/api/key", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({key: k, source: SOURCE})})
    .then(r => r.json()).then(j => { window.__cellLastResult = j; if (j.version) { latest = j.version; load(j.version); } })
    .catch(e => { window.__cellLastResult = {ok: false, error: String(e)}; })
    .finally(() => { busy--; }));
}
document.addEventListener("keydown", (ev) => {
  const k = (ev.key || "").toLowerCase();
  if (!ALLOWED.has(k) || ev.repeat) return;
  ev.preventDefault();
  send(k);
});
// the mouse: a click on the TOP camera moves the active gripper's dot there
screen.addEventListener("mousedown", (ev) => {
  const k = gotoAt(screen, ev);
  if (!k) return;
  ev.preventDefault();
  send(k);
});
__POINTER_JS__
// True once every pressed key has been executed and the newest frame is on screen.
window.__cellIdle = () => busy === 0 && shown === latest;
setInterval(poll, 200);
poll();
document.body.focus();
</script></body></html>
"""

VIEW_PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>RoboSky cell - viewer</title>
<style>
body{margin:0;background:#101216;color:#e6e8ec;font:14px/1.45 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;display:flex;height:100vh}
#left{flex:1;display:flex;align-items:center;justify-content:center;min-width:0;padding:10px}
#left img{max-width:100%;max-height:100%;border-radius:8px;box-shadow:0 0 0 1px #2a2e37}
#side{width:360px;border-left:1px solid #2a2e37;display:flex;flex-direction:column}
#bar{padding:10px;display:flex;gap:8px;flex-wrap:wrap;border-bottom:1px solid #2a2e37}
button{background:#2a2f3a;color:#e6e8ec;border:1px solid #3a404d;border-radius:6px;padding:6px 10px;cursor:pointer}
button.stop{background:#a3262a;border-color:#c33}
#log{flex:1;overflow:auto;padding:8px 10px;font-family:ui-monospace,Menlo,monospace;font-size:12px}
.ev{margin:0 0 6px}.say{color:#9fd0ff}.keys{color:#c8e6c9}.bad{color:#ff9a8f}.sys{color:#aaa}
#hint{padding:8px 10px;color:#8b93a3;font-size:12px;border-top:1px solid #2a2e37}
</style></head><body>
<div id="left"><img id="screen" src="/api/screen.jpg?v=0" alt="cell screen"></div>
<div id="side">
  <div id="bar"><button class="stop" id="estop">E-STOP</button><button id="resume">Resume</button><button id="reset">New episode</button></div>
  <div id="log"></div>
  <div id="hint"></div>
</div>
<script>
const CONTROL = new URLSearchParams(location.search).get("control") === "1";
const ALLOWED = new Set(["1","2","w","a","s","d","r","f","q","e","g","o","h"]);
const img = document.getElementById("screen"), log = document.getElementById("log");
let shown = -1, since = 0;
document.getElementById("hint").textContent = CONTROL
  ? "Takeover ON: your keys (and clicks on the top camera = goto) preempt the agent for a few seconds."
  : "Read-only mirror of the agent's screen. Add ?control=1 to the URL to take over with the keyboard and mouse.";
const post = (p, b) => fetch(p, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(Object.assign({source: "human-viewer"}, b || {}))});
document.getElementById("estop").onclick = () => post("/api/estop");
document.getElementById("resume").onclick = () => post("/api/resume");
document.getElementById("reset").onclick = () => post("/api/reset", {seed: Math.floor(Math.random() * 1e6)});
if (CONTROL) document.addEventListener("keydown", (ev) => {
  const k = (ev.key || "").toLowerCase();
  if (ev.key === "Escape") { post("/api/estop"); return; }
  if (!ALLOWED.has(k) || ev.repeat) return;
  ev.preventDefault(); post("/api/key", {key: k});
});
if (CONTROL) img.addEventListener("mousedown", (ev) => {
  const k = gotoAt(img, ev);
  if (k) { ev.preventDefault(); post("/api/key", {key: k}); }
});
__POINTER_JS__
function add(e) {
  const d = document.createElement("div");
  const t = new Date(e.t * 1000).toLocaleTimeString();
  d.className = "ev " + (e.kind === "say" ? "say" : e.kind === "keys" ? (e.ok === false ? "bad" : "keys") : "sys");
  d.textContent = `${t} [${e.source}] ${e.text}`;
  log.appendChild(d); log.scrollTop = log.scrollHeight;
}
async function tick() {
  try {
    const v = (await (await fetch("/api/version", {cache: "no-store"})).json()).version;
    if (v !== shown) { const n = new Image(); n.onload = () => { img.src = n.src; shown = v; }; n.src = "/api/screen.jpg?v=" + v + "&t=" + Date.now(); }
    const evs = (await (await fetch("/api/log?since=" + since, {cache: "no-store"})).json()).events;
    for (const e of evs) { add(e); since = e.id; }
  } catch (e) {}
}
setInterval(tick, 300); tick();
</script></body></html>
"""

AGENT_PAGE = AGENT_PAGE.replace("__POINTER_JS__", _POINTER_JS)
VIEW_PAGE = VIEW_PAGE.replace("__POINTER_JS__", _POINTER_JS)
