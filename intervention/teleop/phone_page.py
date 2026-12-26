"""The phone page: two touch sticks, gripper + takeover buttons, live pictures."""

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,viewport-fit=cover">
<title>Robot remote</title>
<style>
*{box-sizing:border-box;-webkit-user-select:none;user-select:none;-webkit-touch-callout:none}
html,body{height:100%;margin:0;overflow:hidden;background:#111;color:#eee;font:16px system-ui,sans-serif;touch-action:none}
body{display:flex;flex-direction:column;gap:8px;padding:max(8px,env(safe-area-inset-top)) max(12px,env(safe-area-inset-right)) max(12px,env(safe-area-inset-bottom)) max(12px,env(safe-area-inset-left))}
#top{display:flex;align-items:center;gap:10px;min-height:32px}
#mode{padding:4px 12px;border-radius:6px;background:#555;font-weight:700}
#mode.AUTO{background:#1b7f3b}#mode.PAUSED{background:#b45309}#mode.HUMAN{background:#1d4ed8}#mode.RESYNC{background:#7e22ce}
#ai{height:5.6em;overflow:hidden;border:2px solid #7e22ce}#ai:disabled{opacity:.7}#choices #ai small{color:#ccc}
#choices[hidden]{display:none}#choices button{display:block;width:100%;text-align:left;margin:0 0 6px;padding:10px 14px}#choices small{display:block;color:#fbbf24;font-weight:400}
#choices{position:absolute;inset:0;overflow-y:auto;touch-action:pan-y;background:#111d}
#say{flex:1;font-weight:600;line-height:1.2}#say.bad{color:#f87171}
#mid{flex:1;min-height:0;position:relative}
#pic{width:100%;height:100%;object-fit:contain}#nopic{position:absolute;inset:0;display:grid;place-items:center;text-align:center;color:#aaa}
#buttons{display:grid;grid-template-columns:repeat(5,1fr);gap:6px}
button{font:inherit;font-weight:600;min-height:48px;padding:4px;border:0;border-radius:8px;background:#333;color:#eee}
button:active{background:#555}button:disabled{opacity:.3}
#sticks{display:flex;justify-content:space-between;gap:16px}
.box{text-align:center;color:#aaa;font-size:13px}
.stick{width:min(40vw,190px);height:min(40vw,190px);border-radius:50%;background:#222;border:2px solid #444;position:relative;margin:0 auto 4px;touch-action:none}
.stick.on{border-color:#3b82f6}
.knob{position:absolute;left:30%;top:30%;width:40%;height:40%;border-radius:50%;background:#666;pointer-events:none}
.on .knob{background:#3b82f6}
@media (orientation:landscape){
body{display:grid;grid-template:"top top top" auto "l mid r" 1fr "l btn r" auto/auto 1fr auto}
#top{grid-area:top}#mid{grid-area:mid}#buttons{grid-area:btn}#sticks{display:contents}
.box{align-self:end}.box:first-child{grid-area:l}.box:last-child{grid-area:r}
.stick{width:min(26vw,46vh,190px);height:min(26vw,46vh,190px)}}
</style>
<div id="top"><span id="mode">-</span><span id="say">connecting...</span></div>
<div id="mid"><img id="pic" alt="" hidden><div id="nopic">no pictures yet</div><div id="choices" hidden></div></div>
<div id="buttons">
<button data-do="PAUSE">Pause</button><button data-do="TAKEOVER">Take over</button>
<button data-do="HANDBACK">Hand back</button><button data-do="RESUME">Resume</button>
<button id="grip">Gripper</button></div>
<div id="sticks">
<div class="box"><div class="stick" id="left"><div class="knob"></div></div>left / right, away / near</div>
<div class="box"><div class="stick" id="right"><div class="knob"></div></div>turn, up / down</div></div>
<script>
const $ = id => document.getElementById(id);
const secret = new URLSearchParams(location.search).get("key");
const CAN = {AUTO: ["PAUSE", "TAKEOVER"], PAUSED: ["TAKEOVER", "HANDBACK", "RESUME"], HUMAN: ["PAUSE", "HANDBACK"],
             RESYNC: ["TAKEOVER"]};
const wait = ms => new Promise(done => setTimeout(done, ms));
let state = {}, bad = "", grip = null, wasOn = false;

// ---- sticks: a thumb on a stick drives, lifting it stops the arm ----
const sticks = {left: {x: 0, y: 0, id: null}, right: {x: 0, y: 0, id: null}};
for (const [name, s] of Object.entries(sticks)) {
  const el = $(name), knob = el.firstElementChild;
  const put = (x, y) => { s.x = x; s.y = y; knob.style.transform = `translate(${x * 75}%,${-y * 75}%)`; };
  const read = e => {
    const r = el.getBoundingClientRect(), R = r.width * 0.4;
    let x = (e.clientX - r.left - r.width / 2) / R, y = -(e.clientY - r.top - r.height / 2) / R;
    const n = Math.max(1, Math.hypot(x, y));
    put(x / n, y / n);
  };
  s.release = () => { s.id = null; el.classList.remove("on"); put(0, 0); };
  el.addEventListener("pointerdown", e => {
    if (s.id !== null) return;
    e.preventDefault();
    s.id = e.pointerId; el.setPointerCapture(e.pointerId); el.classList.add("on"); read(e);
  });
  el.addEventListener("pointermove", e => { if (e.pointerId === s.id) read(e); });
  for (const end of ["pointerup", "pointercancel", "lostpointercapture"])
    el.addEventListener(end, e => { if (e.pointerId === s.id) s.release(); });
}
const letGo = () => { sticks.left.release(); sticks.right.release(); };
addEventListener("blur", letGo);
addEventListener("pagehide", letGo);
document.addEventListener("visibilitychange", () => document.hidden && letGo());
document.addEventListener("contextmenu", e => e.preventDefault());

// ---- talking to the laptop ----
async function post(path, body, ms) {
  const r = await fetch(path, {method: "POST", cache: "no-store", signal: AbortSignal.timeout(ms),
    headers: {"X-Key": secret, "Content-Type": "application/json"}, body: JSON.stringify(body)});
  if (!r.ok) throw new Error(r.status === 403 ? "wrong key: open the address from the terminal" : "error " + r.status);
  return r.json();
}
// ---- after a hand-back: where to go on ----
let listed = "";
// The AI's box keeps its size, so the buttons below it stay where they are.
function showSuggestion(list, pick) {
  const box = $("ai"), s = state.suggestion;
  if (!box || !s) return;
  const c = list.find(c => c.id === s.choice);
  box.disabled = !c;
  box.onclick = c ? () => pick(c) : null;
  box.textContent = s.thinking ? "AI is looking at the scene" + (s.automatic ? ", then it goes on by itself..." : ". You can already choose below...")
    : c ? "AI suggests: " + c.label : "AI: no suggestion";
  const why = document.createElement("small");
  why.textContent = s.reason;
  box.append(why);
}
function showChoices(open, pick) {
  const list = open ? state.choices || [] : [], now = JSON.stringify(list);
  if (now === listed) return showSuggestion(list, pick);      // do not rebuild buttons under a finger
  listed = now;
  $("choices").hidden = !list.length;
  $("choices").replaceChildren(...list.map(c => {
    const b = document.createElement("button");
    b.textContent = c.label;
    if (c.warning) {
      const w = document.createElement("small");
      w.textContent = "\\u26a0 " + c.warning;
      b.append(w);
    }
    b.onclick = () => pick(c);
    return b;
  }));
  if (list.length && state.suggestion) {
    const box = document.createElement("button");
    box.id = "ai";
    $("choices").prepend(box);
    showSuggestion(list, pick);
  }
}
function show() {
  const online = state.online, human = online && state.mode === "HUMAN";
  showChoices(online && state.mode === "RESYNC", c => command("CONTINUE", c.id));
  const allowed = !online ? [] : (CAN[state.mode] || []).filter(c =>
    state.mode !== "PAUSED" || (c !== "RESUME" || !state.driven) && (c !== "HANDBACK" || state.driven));
  document.querySelectorAll("[data-do]").forEach(b => b.disabled = !allowed.includes(b.dataset.do));
  $("grip").disabled = !human;
  $("grip").textContent = state.gripper == null ? "Gripper" : state.gripper > 0.5 ? "Close gripper" : "Open gripper";
  $("mode").textContent = $("mode").className = online ? state.mode : "-";
  const waiting = "waiting for GaP to reach its next move...";
  $("say").className = bad || !online ? "bad" : "";
  $("say").textContent = bad || (!online ? "no connection to the robot, trying again..."
    : human ? (state.ready ? "You are driving" : waiting)
    : state.mode === "PAUSED" ? (!state.ready ? waiting : state.driven ? "Paused. Hand back when you are done" : "Paused")
    : state.mode === "RESYNC" ? "Where should GaP go on?" + (state.warning ? " \\u26a0 " + state.warning : "")
    : state.node);
}
async function command(name, choice) {
  letGo();
  try { state = await post("command", {command: name, choice}, 6000); bad = state.ok ? "" : state.why; }
  catch (e) { bad = e.message; }
  show();
}
document.querySelectorAll("[data-do]").forEach(b => b.onclick = () => command(b.dataset.do));
$("grip").onclick = () => { if (state.mode === "HUMAN") grip = state.gripper > 0.5 ? 0 : 1; };
async function drive() {
  for (;;) {
    const t0 = performance.now(), human = state.online && state.mode === "HUMAN";
    const {left, right} = sticks, on = left.id !== null || right.id !== null;
    try {
      if (human && (on || wasOn || grip !== null)) {
        const pad = {left: [left.x, left.y], right: [right.x, right.y], drive: on, gripper: grip, clock: state.clock};
        grip = null; wasOn = on;
        state = await post("sticks", pad, 1000);
      } else {
        state = await post("state", {}, 1000);
        if (!human) await wait(200);
      }
      if (bad.startsWith("no connection") || bad.startsWith("wrong")) bad = "";
    } catch (e) {
      bad = e.message.startsWith("wrong") || e.message.startsWith("error") ? e.message : "no connection to the laptop, trying again...";
      await wait(300);
    }
    show();
    await wait(Math.max(0, 50 - (performance.now() - t0)));
  }
}
async function pictures() {
  let seen = 0, url = null;
  for (;;) {
    try {
      const r = await fetch(`frame.jpg?seen=${seen}&key=${encodeURIComponent(secret)}`, {cache: "no-store", signal: AbortSignal.timeout(6000)});
      if (!r.ok) throw new Error(r.status);
      if (r.status === 200) {
        const next = URL.createObjectURL(await r.blob());
        $("pic").src = next; $("pic").hidden = false; $("nopic").textContent = "";
        await $("pic").decode().catch(() => {});
        if (url) URL.revokeObjectURL(url);
        url = next; seen = r.headers.get("X-Seq");
      }
    } catch (e) {
      $("pic").hidden = true; $("nopic").textContent = "no pictures: watch the live view on the laptop";
      await wait(1000);
    }
  }
}
drive(); pictures();
</script></html>"""
