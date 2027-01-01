/**
 * Isolated-world Shadow-DOM floating HUD overlay for LC Battle Helper.
 * Receives live snapshots from inject_main.js, relays via background.js to 127.0.0.1:8765,
 * and renders ranked moves, win%, Lv. 5 damage calcs, and inferred opponent intel.
 */
(function () {
  if (window.__lcBattleHelperContentLoaded) return;
  window.__lcBattleHelperContentLoaded = true;

  const host = document.createElement('div');
  host.id = 'lc-battle-helper-host';
  host.style.cssText = 'position:fixed;top:64px;right:16px;z-index:99999;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;';
  document.body.appendChild(host);
  const shadow = host.attachShadow({ mode: 'open' });

  shadow.innerHTML = `
    <style>
      .hud {
        width: 310px; background: rgba(15, 20, 31, 0.94); color: #e8edf7;
        border: 1px solid #2b3650; border-radius: 12px; overflow: hidden;
        box-shadow: 0 12px 32px rgba(0,0,0,0.45); backdrop-filter: blur(8px); font-size: 12px;
      }
      .hdr {
        display: flex; align-items: center; justify-content: space-between;
        padding: 8px 11px; background: #161d2d; border-bottom: 1px solid #2b3650;
        cursor: move; user-select: none; font-weight: 700;
      }
      .badge { font-size: 10px; padding: 2px 6px; border-radius: 6px; background: rgba(56,189,248,0.18); color: #38bdf8; }
      .toggle { background: none; border: none; color: #93a1be; cursor: pointer; font-size: 14px; padding: 0 4px; }
      .body { padding: 10px 11px; }
      .winrow { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 4px; }
      .winpct { font-size: 20px; font-weight: 800; color: #34d399; }
      .bar { height: 8px; border-radius: 99px; background: #2d1b22; overflow: hidden; margin-bottom: 9px; }
      .fill { height: 100%; background: linear-gradient(90deg, #0ea5e9, #34d399); transition: width 0.2s; }
      .sec { margin-top: 8px; font-size: 10px; text-transform: uppercase; letter-spacing: 0.6px; color: #93a1be; font-weight: 700; }
      .act { display: flex; justify-content: space-between; padding: 4px 0; border-bottom: 1px solid rgba(255,255,255,0.06); }
      .act b { color: #f8fafc; }
      .muted { color: #93a1be; font-size: 11px; }
      .hidden { display: none; }
    </style>
    <div class="hud hidden" id="hud">
      <div class="hdr" id="hdr">
        <span>LC Helper <span class="badge" id="fmt">DPP LC</span></span>
        <button class="toggle" id="tog" title="Collapse">−</button>
      </div>
      <div class="body" id="body">
        <div class="winrow">
          <span class="winpct" id="win">—</span>
          <span class="muted" id="meta">Waiting...</span>
        </div>
        <div class="bar"><div class="fill" id="fill" style="width:50%"></div></div>
        <div class="sec">Best Actions (Nash / Win%)</div>
        <div id="acts"></div>
        <div class="sec">Lv. 5 Damage Calcs</div>
        <div id="calcs"></div>
        <div class="sec">Opponent Intel</div>
        <div id="intel" class="muted"></div>
      </div>
    </div>
  `;

  const hud = shadow.getElementById('hud');
  const hdr = shadow.getElementById('hdr');
  const body = shadow.getElementById('body');
  const tog = shadow.getElementById('tog');
  let collapsed = false;
  tog.addEventListener('click', () => {
    collapsed = !collapsed;
    body.classList.toggle('hidden', collapsed);
    tog.textContent = collapsed ? '+' : '−';
  });

  // Draggable header
  let dragging = false, sx = 0, sy = 0, ox = 0, oy = 0;
  hdr.addEventListener('mousedown', (e) => {
    if (e.target === tog) return;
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
    shadow.getElementById('meta').textContent = `${data.engine_mode || 'search'} · ${data.latency_ms || 0}ms`;

    const acts = (data.actions || []).slice(0, 5);
    shadow.getElementById('acts').innerHTML = acts.map(a =>
      `<div class="act"><b>${a.label}</b><span>${a.nash_pct.toFixed(0)}% · ${a.win_pct.toFixed(1)}%</span></div>`
    ).join('') || '<div class="muted">No actions</div>';

    const dm = (data.damage_matrix && data.damage_matrix.ours_vs_foe) || [];
    shadow.getElementById('calcs').innerHTML = dm.slice(0, 4).map(c =>
      `<div class="act"><span>${c.move}</span><span class="muted">${c.min_pct}–${c.max_pct}% (${c.ko_chance}% KO)</span></div>`
    ).join('') || '<div class="muted">—</div>';

    const op = data.opponent_intel && data.opponent_intel.active;
    if (op) {
      const topIt = (op.items || []).slice(0, 2).map(i => `${i.name} ${(i.prob * 100).toFixed(0)}%`).join(' · ');
      const bench = (data.opponent_intel.predicted_unrevealed || []).slice(0, 3).map(b => b.species).join(', ');
      shadow.getElementById('intel').innerHTML =
        `<b>${op.species}</b> · Spe ${op.effective_speed_range[0]}–${op.effective_speed_range[1]}<br/>${topIt}` +
        (bench ? `<br/>Bench? ${bench}` : '');
    } else {
      shadow.getElementById('intel').textContent = '—';
    }
  }

  window.addEventListener('message', (event) => {
    if (event.source !== window || !event.data || event.data.type !== 'LC_BATTLE_HELPER_SNAPSHOT') return;
    chrome.runtime.sendMessage({ type: 'LC_ANALYZE', payload: event.data.payload }, (resp) => {
      if (resp && resp.ok && resp.data && !resp.data.waiting) {
        render(resp.data);
      } else if (resp && !resp.ok) {
        hud.classList.remove('hidden');
        shadow.getElementById('meta').textContent = 'Server offline';
      }
    });
  });
})();
