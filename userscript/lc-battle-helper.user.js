// ==UserScript==
// @name         LC Battle Helper (Gen 3-8 LC)
// @namespace    https://github.com/Quinn010/lc-battle-helper
// @version      0.1.0
// @description  Live Pokemon Showdown battle overlay for Gen 3, 4, 5, 6, 7, 8 LC powered by a local Rust engine + Bayesian Lv. 5 inference + simultaneous-move search.
// @author       LC Battle Helper
// @match        https://play.pokemonshowdown.com/*
// @match        https://*.psim.us/*
// @match        http://localhost:*/*
// @grant        GM_xmlhttpRequest
// @grant        unsafeWindow
// @connect      127.0.0.1
// @connect      localhost
// ==/UserScript==

(function () {
  'use strict';

  const API_URL = 'http://127.0.0.1:8765/api/analyze';
  const SUPPORTED = ['gen3lc', 'gen4lc', 'gen5lc', 'gen6lc', 'gen7lc', 'gen8lc'];
  let lastSig = '';

  const host = document.createElement('div');
  host.id = 'lc-battle-helper-userscript';
  host.style.cssText = 'position:fixed;top:64px;right:16px;z-index:99999;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;';
  document.body.appendChild(host);
  const shadow = host.attachShadow({ mode: 'open' });

  shadow.innerHTML = `
    <style>
      .hud { width: 310px; background: rgba(15,20,31,0.94); color: #e8edf7; border: 1px solid #2b3650; border-radius: 12px; overflow: hidden; box-shadow: 0 12px 32px rgba(0,0,0,0.45); font-size: 12px; }
      .hdr { display: flex; align-items: center; justify-content: space-between; padding: 8px 11px; background: #161d2d; border-bottom: 1px solid #2b3650; font-weight: 700; }
      .badge { font-size: 10px; padding: 2px 6px; border-radius: 6px; background: rgba(56,189,248,0.18); color: #38bdf8; }
      .body { padding: 10px 11px; }
      .winpct { font-size: 20px; font-weight: 800; color: #34d399; }
      .bar { height: 8px; border-radius: 99px; background: #2d1b22; overflow: hidden; margin: 4px 0 9px; }
      .fill { height: 100%; background: linear-gradient(90deg, #0ea5e9, #34d399); }
      .sec { margin-top: 8px; font-size: 10px; text-transform: uppercase; letter-spacing: 0.6px; color: #93a1be; font-weight: 700; }
      .act { display: flex; justify-content: space-between; padding: 3px 0; border-bottom: 1px solid rgba(255,255,255,0.06); }
      .muted { color: #93a1be; font-size: 11px; }
      .hidden { display: none; }
    </style>
    <div class="hud hidden" id="hud">
      <div class="hdr"><span>LC Helper <span class="badge" id="fmt">LC</span></span></div>
      <div class="body">
        <div style="display:flex;justify-content:space-between;align-items:baseline;">
          <span class="winpct" id="win">—</span><span class="muted" id="meta">Waiting...</span>
        </div>
        <div class="bar"><div class="fill" id="fill" style="width:50%"></div></div>
        <div class="sec">Best Actions</div><div id="acts"></div>
        <div class="sec">Lv. 5 Calcs</div><div id="calcs"></div>
        <div class="sec">Opponent Intel</div><div id="intel" class="muted"></div>
      </div>
    </div>
  `;

  function render(data) {
    shadow.getElementById('hud').classList.remove('hidden');
    shadow.getElementById('fmt').textContent = `${data.label || data.format} T${data.turn}`;
    shadow.getElementById('win').textContent = `${Number(data.win_pct).toFixed(1)}%`;
    shadow.getElementById('fill').style.width = `${Math.max(2, Math.min(98, data.win_pct))}%`;
    shadow.getElementById('meta').textContent = `${data.engine_mode} · ${data.latency_ms}ms`;
    shadow.getElementById('acts').innerHTML = (data.actions || []).slice(0, 5).map(a =>
      `<div class="act"><b>${a.label}</b><span>${a.nash_pct.toFixed(0)}% · ${a.win_pct.toFixed(1)}%</span></div>`
    ).join('');
    const dm = (data.damage_matrix && data.damage_matrix.ours_vs_foe) || [];
    shadow.getElementById('calcs').innerHTML = dm.slice(0, 4).map(c =>
      `<div class="act"><span>${c.move}</span><span class="muted">${c.min_pct}–${c.max_pct}% (${c.ko_chance}% KO)</span></div>`
    ).join('');
    const op = data.opponent_intel && data.opponent_intel.active;
    if (op) {
      const items = (op.items || []).slice(0, 2).map(i => `${i.name} ${(i.prob * 100).toFixed(0)}%`).join(' · ');
      shadow.getElementById('intel').innerHTML = `<b>${op.species}</b> · Spe ${op.effective_speed_range[0]}–${op.effective_speed_range[1]}<br/>${items}`;
    }
  }

  function poll() {
    try {
      const app = unsafeWindow.app;
      const room = app && app.curRoom;
      if (!room || !room.battle) return;
      const log = Array.isArray(room.log) ? room.log.slice() : (room.battle.log || []).slice();
      let fmt = room.tier || '';
      if (!fmt && room.id) {
        const m = room.id.match(/battle-(gen[3-8]lc)/i);
        if (m) fmt = m[1];
      }
      const fid = String(fmt).toLowerCase().replace(/[^a-z0-9]/g, '');
      if (!SUPPORTED.includes(fid)) return;

      const req = room.request || null;
      const mySide = (room.battle.mySide && room.battle.mySide.sideid) || (req && req.side && req.side.id) || 'p1';
      const roomId = room.id || 'showdown-room';
      const sig = `${roomId}|${log.length}|${req ? req.rqid || '' : ''}`;
      if (sig === lastSig) return;
      lastSig = sig;

      GM_xmlhttpRequest({
        method: 'POST',
        url: API_URL,
        headers: { 'Content-Type': 'application/json' },
        data: JSON.stringify({ roomId, format: fid, mySide, log, request: req, nWorlds: 8, deepen: true }),
        onload: (resp) => {
          if (resp.status === 200) {
            const data = JSON.parse(resp.responseText);
            if (!data.waiting) render(data);
          }
        },
      });
    } catch (_e) {}
  }

  setInterval(poll, 700);
})();
