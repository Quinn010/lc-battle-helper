/**
 * Isolated-world Shadow-DOM floating HUD overlay for LC Battle Helper.
 * Receives live snapshots from inject_main.js, relays via background.js to 127.0.0.1:8765,
 * and renders ranked moves (Win%, CRN Playout%, Nash%, Prior%), Lv. 5 damage calcs, and opponent intel.
 */
(function () {
  if (window.__lcBattleHelperContentLoaded) return;
  window.__lcBattleHelperContentLoaded = true;

  let searchMode = 'fast';

  const host = document.createElement('div');
  host.id = 'lc-battle-helper-host';
  host.style.cssText = 'position:fixed;top:64px;right:16px;z-index:99999;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;';
  document.body.appendChild(host);
  const shadow = host.attachShadow({ mode: 'open' });

  shadow.innerHTML = `
    <style>
      .hud {
        width: 328px; background: rgba(13, 18, 28, 0.95); color: #e8edf7;
        border: 1px solid #2b3650; border-radius: 12px; overflow: hidden;
        box-shadow: 0 12px 32px rgba(0,0,0,0.48); backdrop-filter: blur(8px); font-size: 12px;
      }
      .hdr {
        display: flex; align-items: center; justify-content: space-between;
        padding: 8px 10px; background: #161d2d; border-bottom: 1px solid #2b3650;
        cursor: move; user-select: none; font-weight: 700; gap: 6px;
      }
      .badge { font-size: 10px; padding: 2px 6px; border-radius: 6px; background: rgba(56,189,248,0.18); color: #38bdf8; }
      .hbtns { display: flex; align-items: center; gap: 4px; }
      .mbtn {
        background: #0f1624; border: 1px solid #2b3650; color: #93a1be; border-radius: 6px;
        font-size: 10px; font-weight: 700; padding: 2px 6px; cursor: pointer;
      }
      .mbtn.deep { border-color: #34d399; color: #34d399; }
      .toggle { background: none; border: none; color: #93a1be; cursor: pointer; font-size: 13px; padding: 0 4px; }
      .body { padding: 10px 11px; }
      .winrow { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 4px; }
      .winpct { font-size: 21px; font-weight: 800; color: #34d399; }
      .bar { height: 8px; border-radius: 99px; background: #2d1b22; overflow: hidden; margin-bottom: 9px; }
      .fill { height: 100%; background: linear-gradient(90deg, #0ea5e9, #34d399); transition: width 0.2s; }
      .sec { margin-top: 8px; font-size: 10px; text-transform: uppercase; letter-spacing: 0.6px; color: #93a1be; font-weight: 700; display: flex; justify-content: space-between; }
      .act { display: flex; justify-content: space-between; padding: 4px 5px; border-bottom: 1px solid rgba(255,255,255,0.06); border-radius: 5px; }
      .act.top { background: rgba(52,211,153,0.12); color: #34d399; }
      .act.top b { color: #34d399; }
      .act b { color: #f8fafc; }
      .sub { font-size: 10px; color: #7f8ea8; padding: 0 5px 3px; }
      .muted { color: #93a1be; font-size: 11px; }
      .hidden { display: none; }
    </style>
    <div class="hud hidden" id="hud">
      <div class="hdr" id="hdr">
        <span>LC Helper <span class="badge" id="fmt">DPP LC</span></span>
        <div class="hbtns">
          <button class="mbtn" id="modeBtn" title="Toggle Fast/Deep search">Fast</button>
          <button class="toggle" id="refBtn" title="Refresh">↻</button>
          <button class="toggle" id="tog" title="Collapse">−</button>
        </div>
      </div>
      <div class="body" id="body">
        <div class="winrow">
          <span class="winpct" id="win">—</span>
          <span class="muted" id="meta">Waiting...</span>
        </div>
        <div class="bar"><div class="fill" id="fill" style="width:50%"></div></div>
        <div class="sec"><span>Top Actions</span><span>Win · CRN · Nash</span></div>
        <div id="acts"></div>
        <div class="sec"><span>Lv. 5 Calcs (Ours)</span><span>Dmg / KO%</span></div>
        <div id="calcs"></div>
        <div class="sec"><span>Incoming Threats</span><span>Dmg / KO%</span></div>
        <div id="foecalcs"></div>
        <div class="sec">Opponent Intel</div>
        <div id="intel" class="muted"></div>
      </div>
    </div>
  `;

  const hud = shadow.getElementById('hud');
  const hdr = shadow.getElementById('hdr');
  const body = shadow.getElementById('body');
  const tog = shadow.getElementById('tog');
  const modeBtn = shadow.getElementById('modeBtn');
  const refBtn = shadow.getElementById('refBtn');

  let collapsed = false;
  tog.addEventListener('click', () => {
    collapsed = !collapsed;
    body.classList.toggle('hidden', collapsed);
    tog.textContent = collapsed ? '+' : '−';
  });
  modeBtn.addEventListener('click', () => {
    searchMode = searchMode === 'fast' ? 'deep' : 'fast';
    modeBtn.textContent = searchMode === 'deep' ? 'Deep' : 'Fast';
    modeBtn.classList.toggle('deep', searchMode === 'deep');
    window.postMessage({ type: 'LC_BATTLE_HELPER_FORCE_POLL', searchMode }, '*');
  });
  refBtn.addEventListener('click', () => {
    window.postMessage({ type: 'LC_BATTLE_HELPER_FORCE_POLL', searchMode }, '*');
  });

  // Draggable header
  let dragging = false, sx = 0, sy = 0, ox = 0, oy = 0;
  hdr.addEventListener('mousedown', (e) => {
    if (e.target.tagName === 'BUTTON') return;
    dragging = true;
    const r = host.getBoundingClientRect();
    sx = e.clientX; sy = e.clientY; ox = r.left; oy = r.top;
    host.style.right = 'auto';
    host.style.left = `${ox}px`;
    host.style.top = `${oy}px`;
  });
  window.addEventListener('mousemove', (e) => {
    if (!dragging) return;
    host.style.left = `${ox + (e.clientX - sx)}px`;
    host.style.top = `${oy + (e.clientY - sy)}px`;
  });
  window.addEventListener('mouseup', () => { dragging = false; });

  function render(data) {
    hud.classList.remove('hidden');
    shadow.getElementById('fmt').textContent = `${data.label || data.format} T${data.turn}`;
    shadow.getElementById('win').textContent = `${Number(data.win_pct).toFixed(1)}%`;
    shadow.getElementById('fill').style.width = `${Math.max(2, Math.min(98, data.win_pct))}%`;
    const eng = data.arch_version ? `NN v${data.arch_version}+CRN` : (data.engine_mode || 'search');
    shadow.getElementById('meta').textContent = `${eng} · ${data.latency_ms || 0}ms`;

    const acts = (data.actions || []).slice(0, 5);
    shadow.getElementById('acts').innerHTML = acts.map((a, idx) => {
      const crn = a.playout_win_pct != null ? `${a.playout_win_pct.toFixed(0)}%` : '—';
      const sub = idx < 2 && a.worst_reply
        ? `<div class="sub">Worst: ${a.worst_case_pct.toFixed(1)}% vs ${a.worst_reply} · Pri ${a.prior_pct.toFixed(0)}%</div>`
        : '';
      return `<div class="act ${idx === 0 ? 'top' : ''}"><b>${a.label}</b><span>${a.win_pct.toFixed(1)}% · ${crn} · ${a.nash_pct.toFixed(0)}%</span></div>${sub}`;
    }).join('') || '<div class="muted">No actions</div>';

    const dmOurs = (data.damage_matrix && data.damage_matrix.ours_vs_foe) || [];
    shadow.getElementById('calcs').innerHTML = dmOurs.slice(0, 3).map(c =>
      `<div class="act"><span>${c.move}</span><span class="muted">${c.min_pct}–${c.max_pct}% (${c.ko_chance}%)</span></div>`
    ).join('') || '<div class="muted">—</div>';

    const dmFoe = (data.damage_matrix && data.damage_matrix.foe_vs_ours) || [];
    shadow.getElementById('foecalcs').innerHTML = dmFoe.slice(0, 3).map(c =>
      `<div class="act"><span>${c.move}${c.revealed ? '' : '*'}</span><span class="muted">${c.min_pct}–${c.max_pct}% (${c.ko_chance}%)</span></div>`
    ).join('') || '<div class="muted">—</div>';

    const op = data.opponent_intel && data.opponent_intel.active;
    if (op) {
      const topIt = (op.items || []).slice(0, 2).map(i => `${i.name} ${(i.prob * 100).toFixed(0)}%`).join(' · ');
      const bench = (data.opponent_intel.predicted_unrevealed || []).slice(0, 3).map(b => b.species).join(', ');
      shadow.getElementById('intel').innerHTML =
        `<b>${op.species}</b> · Spe ${op.effective_speed_range[0]}–${op.effective_speed_range[1]} · ${op.proven_count}/${op.total_hypotheses}<br/>${topIt}` +
        (bench ? `<br/>Bench? ${bench}` : '');
    } else {
      shadow.getElementById('intel').textContent = '—';
    }
  }

  window.addEventListener('message', (event) => {
    if (event.source !== window || !event.data) return;
    if (event.data.type === 'LC_BATTLE_HELPER_CLEAR') {
      hud.classList.add('hidden');
      return;
    }
    if (event.data.type !== 'LC_BATTLE_HELPER_SNAPSHOT') return;
    chrome.runtime.sendMessage({ type: 'LC_ANALYZE', payload: event.data.payload }, (resp) => {
      if (resp && resp.ok && resp.data && !resp.data.waiting) {
        render(resp.data);
      } else if (resp && !resp.ok) {
        hud.classList.remove('hidden');
        shadow.getElementById('meta').textContent = 'Offline (run port 8765)';
      }
    });
  });
})();
