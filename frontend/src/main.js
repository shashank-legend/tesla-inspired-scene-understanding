// Entry point: wires the WebSocket stream to the 3D world and the HUD.
import { World } from './world.js';
import { Hud } from './hud.js';

const $ = (id) => document.getElementById(id);
const world = new World($('viewport'));
const hud = new Hud();
window.dashboard = { world, hud };   // handy for debugging in the browser console (F12)

const select = (id) => { world.selectedId = id; hud.select(id); };
world.onSelect = select;
hud.onSelect = (id) => select(hud.selectedId === id ? null : id);

// ---- connection --------------------------------------------------------
let ws, playing = true;
const send = (m) => ws?.readyState === 1 && ws.send(JSON.stringify(m));

function connect() {
  ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws`);
  ws.onopen = () => {
    $('status').textContent = 'Connected';
    send({ cmd: 'weather', value: $('weather').value });
    send({ cmd: 'load', source: $('source').value || 'sim' });
  };
  ws.onclose = () => { $('status').textContent = 'Disconnected, retrying…'; setTimeout(connect, 1500); };
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.type === 'scene') {
      world.applyScene(m);
      hud.applyScene(m);
      countFrame(m);
    } else if (m.type === 'status') {
      $('status').textContent = m.text;
    } else if (m.type === 'error') {
      $('status').textContent = `Error: ${m.text}`;
    }
  };
}

async function loadSources() {
  const sel = $('source');
  sel.innerHTML = '<option value="sim">Simulation: highway</option><option value="sim_india">Simulation: Indian street</option>';
  try {
    const vids = await (await fetch('/api/videos')).json();
    for (const v of vids) sel.insertAdjacentHTML('beforeend', `<option value="${v}">${v}</option>`);
    const want = new URLSearchParams(location.search).get('source');
    if (want && [...sel.options].some((o) => o.value === want)) sel.value = want;
    else if (vids.length) sel.value = vids[0];
  } catch { /* backend without videos */ }
}

// ---- stats ---------------------------------------------------------------
let frames = 0, lastStat = performance.now(), lastProc = 0;
function countFrame(m) { frames++; lastProc = m.proc_ms; }
function updateStats(now) {
  if (now - lastStat < 1000) return;
  const fps = (frames * 1000) / (now - lastStat);
  $('fps').textContent = `${fps.toFixed(1)} scene fps${lastProc ? ` · ${lastProc.toFixed(0)} ms/frame` : ''}`;
  frames = 0; lastStat = now;
}

// ---- UI ------------------------------------------------------------------
$('source').onchange = () => { select(null); send({ cmd: 'load', source: $('source').value }); };
const togglePlay = () => {
  playing = !playing;
  send({ cmd: playing ? 'play' : 'pause' });
  $('play').textContent = playing ? 'Pause' : 'Play';
};
$('play').onclick = togglePlay;
const setView = (v) => {
  world.setView(v);
  document.querySelectorAll('#views button').forEach((b) => b.classList.toggle('on', b.dataset.view === v));
};
document.querySelectorAll('#views button').forEach((b) => (b.onclick = () => setView(b.dataset.view)));
$('showField').onchange = (e) => (world.riskField.mesh.visible = e.target.checked);
$('showPaths').onchange = (e) => (world.showPaths = e.target.checked);
$('showLabels').onchange = (e) => (world.showLabels = e.target.checked);
$('showProj').onchange = (e) => (world.projection.enabled = e.target.checked);
const setWeather = (v) => { world.env.set(v); send({ cmd: 'weather', value: v }); };
$('weather').onchange = (e) => setWeather(e.target.value);
addEventListener('keydown', (e) => {
  if (e.target.tagName === 'SELECT') return;
  if (e.code === 'Space') { e.preventDefault(); togglePlay(); }
  if (e.key === '1') setView('chase');
  if (e.key === '2') setView('top');
  if (e.key === '3') setView('orbit');
  if (e.key === 'Escape') select(null);
  if (e.key === 'p' || e.key === 'P') { $('showProj').click(); }
  if (e.key === 'l' || e.key === 'L') { $('showLabels').click(); }
  if (e.key === 'r' || e.key === 'R') { $('showField').click(); }
});

// ---- render loop -----------------------------------------------------------
let last = performance.now();
function loop(now) {
  const dt = Math.min((now - last) / 1000, 0.1);
  last = now;
  world.tick(dt, now / 1000);
  updateStats(now);
  requestAnimationFrame(loop);
}

await loadSources();
connect();
requestAnimationFrame(loop);
