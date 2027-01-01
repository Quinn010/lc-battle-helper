// ==UserScript==
// @name         LC Battle Helper (Gen 3-8 LC)
// @namespace    https://github.com/Quinn010/lc-battle-helper
// @version      0.2.0
// @description  Live Pokemon Showdown battle overlay for Gen 3, 4, 5, 6, 7, 8 LC powered by a local Rust engine + NN v2 + Bayesian Lv. 5 inference + CRN play-out search.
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
  let searchMode = 'fast';

  const host = document.createElement('div');
  host.id = 'lc-battle-helper-userscript';
  host.style.cssText = 'position:fixed;top:64px;right:16px;z-index:99999;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;';
  document.body.appendChild(host);
  const shadow = host.attachShadow({ mode: 'open' });

  shadow.innerHTML = `
    <style>
      .hud { width: 328px; background: rgba(13,18,28,0.95); color: #e8edf7; border: 1px solid #2b3650; border-radius: 12px; overflow: hidden; box-shadow: 0 12px 32px rgba(0,0,0,0.48); font-size: 12px; }
      .hdr { display: flex; align-items: center; justify-content: space-between; padding: 8px 10px; background: #161d2d; border-bottom: 1px solid #2b3650; font-weight: 700; gap: 6px; }
      .badge { font-size: 10px; padding: 2px 6px; border-radius: 6px; background: rgba(56,189,248,0.18); color: #38bdf8; }
      .mbtn { background: #0f1624; border: 1px solid #2b3650; color: #93a1be; border-radius: 6px; font-size: 10px; font-weight: 700; padding: 2px 6px; cursor: pointer; }
      .mbtn.deep { border-color: #34d399; color: #34d399; }
      .body { padding: 10px 11px; }
      .winpct { font-size: 21px; font-weight: 800; color: #34d399; }
      .bar { height: 8px; border-radius: 99px; background: #2d1b22; overflow: hidden; margin: 4px 0 9px; }
      .fill { height: 100%; background: linear-gradient(90deg, #0ea5e9, #34d399); }
      .sec { margin-top: 8px; font-size: 10px; text-transform: uppercase; letter-spacing: 0.6px; color: #93a1be; font-weight: 700; display: flex; justify-content: space-between; }
      .act { display: flex; justify-content: space-between; padding: 3px 5px; border-bottom: 1px solid rgba(255,255,255,0.06); border-radius: 5px; }
      .act.top { background: rgba(52,211,153,0.12); color: #34d399; }
      .act.top b { color: #34d399; }
      .sub { font-size: 10px; color: #7f8ea8; padding: 0 5px 3px; }
      .muted { color: #93a1be; font-size: 11px; }
      .hidden { display: none; }
    </style>
    <div class="hud hidden" id="hud">
      <div class="hdr">
        <span>LC Helper <span class="badge" id="fmt">LC</span></span>
        <button class="mbtn" id="modeBtn">Fast</button>
      </div>
      <div class="body">
        <div style="display:flex;justify-content:space-between;align-items:baseline;">
          <span class="winpct" id="win">—</span><span class="muted" id="meta">Waiting...</span>
        </div>
        <div class="bar"><div class="fill" id="fill" style="width:50%"></div></div>
        <div class="sec"><span>Top Actions</span><span>Win · CRN · Nash</span></div><div id="acts"></div>
        <div class="sec"><span>Lv. 5 Calcs (Ours)</span><span>Dmg / KO%</span></div><div id="calcs"></div>
        <div class="sec"><span>Incoming Threats</span><span>Dmg / KO%</span></div><div id="foecalcs"></div>
        <div class="sec">Opponent Intel</div><div id="intel" class="muted"></div>
      </div>
    </div>
  `;

  const modeBtn = shadow.getElementById('modeBtn');
  modeBtn.addEventListener('click', () => {
    searchMode = searchMode === 'fast' ? 'deep' : 'fast';
    modeBtn.textContent = searchMode === 'deep' ? 'Deep' : 'Fast';
    modeBtn.classList.toggle('deep', searchMode === 'deep');
    lastSig = '';
    poll(true);
  });

  function extractLog(room) {
    if (room.battle && Array.isArray(room.battle.log)) return room.battle.log.slice();
    if (room.battle && typeof room.battle.log === 'string') return room.battle.log.split('\n');
    if (Array.isArray(room.log)) return room.log.slice();
    if (room.log && Array.isArray(room.log.log)) return room.log.log.slice();
    if (typeof room.rawLog === 'string') return room.rawLog.split('\n');
    return [];
  }

  function render(data) {
    shadow.getElementById('hud').classList.remove('hidden');
    shadow.getElementById('fmt').textContent = `${data.label || data.format} T${data.turn}`;
    shadow.getElementById('win').textContent = `${Number(data.win_pct).toFixed(1)}%`;
    shadow.getElementById('fill').style.width = `${Math.max(2, Math.min(98, data.win_pct))}%`;
    const eng = data.arch_version ? `NN v${data.arch_version}+CRN` : data.engine_mode;
    shadow.getElementById('meta').textContent = `${eng} · ${data.latency_ms}ms`;
    shadow.getElementById('acts').innerHTML = (data.actions || []).slice(0, 5).map((a, idx) => {
      const crn = a.playout_win_pct != null ? `${a.playout_win_pct.toFixed(0)}%` : '—';
      const sub = idx < 2 && a.worst_reply
        ? `<div class="sub">Worst: ${a.worst_case_pct.toFixed(1)}% vs ${a.worst_reply} · Pri ${a.prior_pct.toFixed(0)}%</div>`
        : '';
      return `<div class="act ${idx === 0 ? 'top' : ''}"><b>${a.label}</b><span>${a.win_pct.toFixed(1)}% · ${crn} · ${a.nash_pct.toFixed(0)}%</span></div>${sub}`;
    }).join('');
    const dmOurs = (data.damage_matrix && data.damage_matrix.ours_vs_foe) || [];
    shadow.getElementById('calcs').innerHTML = dmOurs.slice(0, 3).map(c =>
      `<div class="act"><span>${c.move}</span><span class="muted">${c.min_pct}–${c.max_pct}% (${c.ko_chance}%)</span></div>`
    ).join('');
    const dmFoe = (data.damage_matrix && data.damage_matrix.foe_vs_ours) || [];
    shadow.getElementById('foecalcs').innerHTML = dmFoe.slice(0, 3).map(c =>
      `<div class="act"><span>${c.move}${c.revealed ? '' : '*'}</span><span class="muted">${c.min_pct}–${c.max_pct}% (${c.ko_chance}%)</span></div>`
    ).join('');
    const op = data.opponent_intel && data.opponent_intel.active;
    if (op) {
      const items = (op.items || []).slice(0, 2).map(i => `${i.name} ${(i.prob * 100).toFixed(0)}%`).join(' · ');
      shadow.getElementById('intel').innerHTML = `<b>${op.species}</b> · Spe ${op.effective_speed_range[0]}–${op.effective_speed_range[1]}<br/>${items}`;
    }
  }

  function poll(force) {
    try {
      const app = unsafeWindow.app;
      const room = app && app.curRoom;
      if (!room || !room.battle) {
        if (lastSig) { lastSig = ''; shadow.getElementById('hud').classList.add('hidden'); }
        return;
      }
      const log = extractLog(room);
      let fmt = room.tier || '';
      if (!fmt && room.id) {
        const m = room.id.match(/battle-(gen[3-8]lc)(?:[-@]|$)/i);
        if (m) fmt = m[1];
      }
      const fid = String(fmt).split('@@@')[0].toLowerCase().replace(/[^a-z0-9]/g, '');
      if (!SUPPORTED.includes(fid)) return;

      const req = room.request || null;
      const mySide = (room.battle.mySide && room.battle.mySide.sideid) || (req && req.side && req.side.id) || 'p1';
      const roomId = room.id || 'showdown-room';
      const sig = `${roomId}|${log.length}|${req ? req.rqid || '' : ''}|${searchMode}`;
      if (!force && sig === lastSig) return;
      lastSig = sig;

      GM_xmlhttpRequest({
        method: 'POST',
        url: API_URL,
        headers: { 'Content-Type': 'application/json' },
        data: JSON.stringify({ roomId, format: fid, mySide, log, request: req, nWorlds: searchMode === 'deep' ? 8 : 6, deepen: true, searchMode }),
        onload: (resp) => {
          if (resp.status === 200) {
            const data = JSON.parse(resp.responseText);
            if (!data.waiting) render(data);
          }
        },
        onerror: () => {
          shadow.getElementById('hud').classList.remove('hidden');
          shadow.getElementById('meta').textContent = 'Offline (run port 8765)';
        },
      });
    } catch (_e) {}
  }

  setInterval(() => poll(false), 700);
})();
