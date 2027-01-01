/**
 * MAIN-world bridge for Pokemon Showdown.
 * Watches window.app.curRoom and posts clean live battle snapshots
 * via window.postMessage to the isolated content script.
 */
(function () {
  if (window.__lcBattleHelperMainLoaded) return;
  window.__lcBattleHelperMainLoaded = true;

  let lastSig = '';

  function extractLogLines(room) {
    if (!room) return [];
    if (Array.isArray(room.log)) return room.log.slice();
    if (room.battle && Array.isArray(room.battle.log)) return room.battle.log.slice();
    if (typeof room.rawLog === 'string') return room.rawLog.split('\n');
    return [];
  }

  function detectFormat(room, logLines) {
    if (room && typeof room.tier === 'string' && room.tier) return room.tier;
    if (room && typeof room.id === 'string') {
      const m = room.id.match(/battle-(gen[3-8]lc)/i);
      if (m) return m[1].toLowerCase();
    }
    for (let i = 0; i < Math.min(logLines.length, 40); i++) {
      if (logLines[i].startsWith('|tier|')) return logLines[i].split('|')[2] || '';
    }
    return '';
  }

  function isSupportedLC(fmt) {
    const id = String(fmt || '').toLowerCase().replace(/[^a-z0-9]/g, '');
    return ['gen3lc', 'gen4lc', 'gen5lc', 'gen6lc', 'gen7lc', 'gen8lc'].includes(id);
  }

  function poll() {
    try {
      const app = window.app;
      const room = app && app.curRoom;
      if (!room || !room.battle) return;

      const logLines = extractLogLines(room);
      const fmt = detectFormat(room, logLines);
      if (!isSupportedLC(fmt)) return;

      const req = room.request || null;
      const mySide = (room.battle.mySide && room.battle.mySide.sideid) || (req && req.side && req.side.id) || 'p1';
      const roomId = room.id || 'showdown-room';
      const sig = `${roomId}|${logLines.length}|${req ? JSON.stringify(req.rqid || req.turn || '') : ''}|${req && req.forceSwitch ? 1 : 0}`;
      if (sig === lastSig) return;
      lastSig = sig;

      window.postMessage({
        type: 'LC_BATTLE_HELPER_SNAPSHOT',
        payload: {
          roomId,
          format: fmt.toLowerCase().replace(/[^a-z0-9]/g, ''),
          mySide,
          log: logLines,
          request: req,
          nWorlds: 8,
          deepen: true,
        },
      }, '*');
    } catch (_err) {
      // Ignore transient Showdown room transition states
    }
  }

  setInterval(poll, 700);
})();
