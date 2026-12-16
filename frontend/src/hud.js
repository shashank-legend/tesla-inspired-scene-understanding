// 2D overlay: threat banner, camera feed, explainable alerts, inspector, risk timeline.
const $ = (id) => document.getElementById(id);
const LEVEL_CSS = { safe: '#3ddc84', caution: '#ffb020', danger: '#ff4d4f' };
const TEXT = { safe: 'ALL CLEAR', caution: 'CAUTION', danger: 'COLLISION RISK' };

export class Hud {
  constructor() {
    this.history = [];          // [t, maxRisk, level]
    this.selectedId = null;
    this.onSelect = () => {};
    this.objects = new Map();
    $('alerts').addEventListener('click', (e) => {
      const li = e.target.closest('li[data-id]');
      if (li) this.onSelect(Number(li.dataset.id));
    });
  }

  applyScene(s) {
    this.objects = new Map(s.objects.map((o) => [o.id, o]));
    const lvl = s.summary.level;
    $('threat').className = `threat ${lvl}`;
    const top = s.summary.alerts[0];
    $('threatText').textContent = top && lvl !== 'safe'
      ? `${TEXT[lvl]} · ${top.cls}${top.id != null ? ` #${top.id}` : ''}` : TEXT[lvl];

    if (s.frame) {
      $('frame').src = `data:image/jpeg;base64,${s.frame}`;
      $('frame').hidden = false;
      $('noframe').hidden = true;
    } else {
      $('frame').hidden = true;
      $('noframe').hidden = false;
      $('noframe').textContent = 'Simulation mode, no camera feed';
    }

    const ul = $('alerts');
    if (!s.summary.alerts.length) {
      ul.innerHTML = '<li class="empty">No hazards detected</li>';
    } else {
      ul.innerHTML = s.summary.alerts.map((a) => a.id == null
        ? `<li class="${a.level}"><b>${a.cls}</b><span>${a.reason}</span></li>`
        : `<li class="${a.level}${a.id === this.selectedId ? ' sel' : ''}" data-id="${a.id}">
           <b>${a.cls}</b> #${a.id} · risk ${(a.risk * 100).toFixed(0)}%<span>${a.reason}</span></li>`).join('');
    }

    this._drawSpeedo(s.ego);
    $('edge').className = `edge ${lvl}`;
    const gear = s.ego && s.ego.moving ? 'D' : 'P';
    document.querySelectorAll('#gears span').forEach((g) => g.classList.toggle('on', g.dataset.g === gear));
    const yaw = s.ego ? s.ego.yaw_rate : 0;
    $('turnL').classList.toggle('on', yaw < -0.06);
    $('turnR').classList.toggle('on', yaw > 0.06);
    const real = !!(s.lanes && s.lanes.left && s.lanes.right);
    const virt = !real && !!(s.india && s.india.virtual_lane);
    $('autosteer').className = `autosteer ${s.lanes?.departure ? 'warn' : real ? 'on' : virt ? 'virt' : 'off'}`;
    $('autosteerText').textContent = s.lanes?.departure ? 'Drifting' : real ? 'Lane locked' : virt ? 'Virtual lane' : 'No lane';
    const dep = s.lanes?.departure;
    $('ldw').hidden = !dep;
    if (dep) $('ldw').textContent = dep === 'left' ? '◀ LANE DEPARTURE' : 'LANE DEPARTURE ▶';
    this._drawPipeline(s);
    this._drawIndia(s);

    const maxRisk = s.objects.reduce((m, o) => Math.max(m, o.risk), 0);
    this.history.push([s.t, maxRisk, lvl]);
    while (this.history.length && s.t - this.history[0][0] > 20) this.history.shift();
    if (this.history.length > 1 && this.history.at(-1)[0] < this.history.at(-2)[0]) this.history = [this.history.at(-1)]; // video looped
    this._drawTimeline();
    this._drawInspector();
  }

  _drawSpeedo(ego) {
    if (!ego) return;
    $('speedVal').textContent = Math.round(ego.kmh);
    const turn = Math.abs(ego.yaw_rate) > 0.06 ? (ego.yaw_rate > 0 ? ' · TURNING RIGHT' : ' · TURNING LEFT') : '';
    $('egoState').textContent = ego.moving ? `DRIVING${turn}` : 'STOPPED';
    $('egoState').className = `ego-state${ego.moving ? ' moving' : ''}`;
  }

  _drawPipeline(s) {
    const COLORS = { decode: '#5b6577', lanes: '#3e8bff', detect: '#b48cff', ego: '#2fd4c0', india: '#ff7ab6',
      'track+risk': '#3ddc84', encode: '#ffb020' };
    const t = s.timing || {};
    const total = Object.values(t).reduce((a, b) => a + b, 0);
    if (!total) {
      $('pipeBar').innerHTML = '';
      $('pipeLegend').textContent = 'Simulation: no vision pipeline running';
      $('pipeTotal').textContent = '';
      $('calib').textContent = '';
      return;
    }
    $('pipeTotal').textContent = `${total.toFixed(0)} ms/frame · ${(1000 / total).toFixed(1)} fps max`;
    $('pipeBar').innerHTML = Object.entries(t)
      .map(([k, v]) => `<div style="width:${(v / total) * 100}%;background:${COLORS[k] || '#888'}" title="${k}"></div>`).join('');
    $('pipeLegend').innerHTML = Object.entries(t)
      .map(([k, v]) => `<span><i class="sw" style="background:${COLORS[k] || '#888'}"></i>${k} <b>${v.toFixed(0)}</b></span>`).join('');
    const per = s.perception;
    if (per) {
      const fixes = Object.entries(per.fixes || {}).map(([k, v]) => `${v} ${k}`).join(' · ');
      $('pipeLegend').insertAdjacentHTML('beforeend', `<span style="flex-basis:100%">CLIP verifier: <b>${per.clip ? `on${per.clip_ms ? ` (${per.clip_ms.toFixed(0)} ms/crop, background)` : ''}` : 'off (colour cue)'}</b>${fixes ? ` · ${fixes}` : ''}${per.depth ? ` · depth: <b>${[per.depth.on ? `neural (${per.depth.ms} ms, ${per.depth.device})` : 'geometry only', per.depth.stereo ? 'stereo' : ''].filter(Boolean).join(' + ')}</b>` : ''}${s.skipped ? ` · skipped ${s.skipped} frame${s.skipped > 1 ? 's' : ''} to stay real-time` : ''}</span>`);
    }
    const c = s.camera;
    const lane = s.lanes?.width ? ` · lane width ${s.lanes.width.toFixed(2)} m · offset ${s.lanes.offset >= 0 ? '+' : ''}${s.lanes.offset.toFixed(2)} m` : '';
    $('calib').innerHTML = c.calibrated
      ? `Horizon <b>self-calibrated</b> at ${((c.horizon_y / c.h) * 100).toFixed(1)}% from the lane vanishing point${lane}`
      : `Horizon from preset (${((c.horizon_y / c.h) * 100).toFixed(1)}%): no lane markings found to self-calibrate`;
  }

  _drawIndia(s) {
    const ind = s.india;
    $('chaosCard').hidden = !ind;
    if (!ind) return;
    const c = ind.chaos;
    const col = c.score < 25 ? LEVEL_CSS.safe : c.score < 50 ? '#8fc1ff' : c.score < 75 ? LEVEL_CSS.caution : LEVEL_CSS.danger;
    $('chaosScore').textContent = c.score.toFixed(0);
    $('chaosScore').style.color = col;
    $('chaosLabel').textContent = c.label;
    $('chaosLabel').style.color = col;
    $('chaosBars').innerHTML = Object.entries(c.components)
      .map(([k, v]) => `<span>${k}</span><div class="b"><div style="width:${v * 100}%"></div></div>`).join('');
    $('chaosMix').innerHTML = Object.entries(c.mix).map(([k, v]) => `<span>${v} ${k}</span>`).join('');
    const vl = ind.virtual_lane;
    $('vlaneInfo').innerHTML = vl
      ? `No lane markings: <b>virtual lane</b> planned through traffic${vl.min_gap != null ? ` · tightest gap ${vl.min_gap.toFixed(1)} m` : ''}`
      : 'Lane markings detected: following real lanes';

    // violations: keep a session log, one entry per offending track
    this.violations ??= new Map();
    if (this.lastT != null && s.t < this.lastT) this.violations.clear();   // video looped / source changed
    this.lastT = s.t;
    for (const v of ind.violations) if (!this.violations.has(v.id)) this.violations.set(v.id, { ...v, t: s.t });
    $('violCard').hidden = this.violations.size === 0;
    $('violCount').textContent = `${this.violations.size} this session`;
    $('violList').innerHTML = [...this.violations.values()].slice(-5).reverse()
      .map((v) => `<li><b>Triple riding</b> · ${v.text}<span>t = ${v.t.toFixed(1)} s</span></li>`).join('');
  }

  select(id) {
    this.selectedId = id;
    this._drawInspector();
  }

  _drawInspector() {
    const o = this.selectedId != null && this.objects.get(this.selectedId);
    $('inspect').hidden = !o;
    if (!o) return;
    $('insTitle').textContent = `· ${o.cls} #${o.id}`;
    const closing = -o.vz;
    $('insGrid').innerHTML = [
      ['Distance', `${Math.hypot(o.x, o.z).toFixed(1)} m`],
      ['Lateral', `${o.x >= 0 ? '+' : ''}${o.x.toFixed(1)} m`],
      ['Closing speed', `${closing.toFixed(1)} m/s`],
      ['Time to collision', o.ttc != null ? `${o.ttc.toFixed(1)} s` : '-'],
      ['In ego path', o.in_path ? 'yes' : 'no'],
      ['Ground speed', o.vz_abs != null ? `${(Math.hypot(o.vx_abs, o.vz_abs) * 3.6).toFixed(0)} km/h · ${o.state}` : '-'],
      ['Heading', o.yaw != null ? (Math.abs(o.yaw) > 2.4 ? 'oncoming' : Math.abs(o.yaw) < 0.5 ? 'same way' : o.yaw > 0 ? 'crossing →' : '← crossing') : '-'],
      ['Detector conf.', `${(o.conf * 100).toFixed(0)}%`],
    ].map(([k, v]) => `<div><span>${k}</span><b>${v}</b></div>`).join('');
    $('insBar').style.width = `${o.risk * 100}%`;
    $('insBar').style.background = LEVEL_CSS[o.level];
    $('insReason').textContent = o.reason;
  }

  _drawTimeline() {
    const c = $('timeline');
    const w = (c.width = c.clientWidth * devicePixelRatio);
    const h = (c.height = 70 * devicePixelRatio);
    const g = c.getContext('2d');
    g.clearRect(0, 0, w, h);
    g.strokeStyle = '#262b34';
    for (const y of [0.3, 0.6]) { g.beginPath(); g.moveTo(0, h - y * h); g.lineTo(w, h - y * h); g.stroke(); }
    if (this.history.length < 2) return;
    const t1 = this.history.at(-1)[0];
    const X = (t) => w - ((t1 - t) / 20) * w;
    g.lineWidth = 2 * devicePixelRatio;
    for (let i = 1; i < this.history.length; i++) {
      const [ta, ra] = this.history[i - 1];
      const [tb, rb, lb] = this.history[i];
      g.strokeStyle = LEVEL_CSS[lb];
      g.beginPath(); g.moveTo(X(ta), h - ra * h * 0.95); g.lineTo(X(tb), h - rb * h * 0.95); g.stroke();
    }
  }
}
