/* VehicleGPT cockpit strip: decision badges for the last answer and the live Pi 5 HUD.
 * Reads answer.cockpit (set by the server on /api/ask and the stream final event) from the
 * 'answer' event, and polls GET /api/hud every 1.5 s. Text only: no innerHTML, no external URLs.
 * Attaches to window.VG. Never calls the model.
 */
(function () {
  'use strict';
  const VG = (window.VG = window.VG || {});
  const HUD_MS = 1500;
  const $ = VG.$;

  const setText = (id, v) => { const el = $(id); if (el) el.textContent = v; };
  const num = (v, d) => (VG.fmt && VG.fmt.num ? VG.fmt.num(v, d) : String(v));
  const hasNum = (v) => typeof v === 'number' && !isNaN(v);

  function renderBadges(c) {
    const path = $('cp-path');
    const safety = $('cp-safety');
    if (!c || typeof c !== 'object') {
      if (path) { path.dataset.kind = ''; path.textContent = 'Path: not reported by server'; }
      if (safety) { safety.dataset.kind = ''; safety.textContent = 'Safety: not reported by server'; }
      return;
    }
    if (path) {
      const ms = hasNum(c.path_ms) ? ' · measured ' + VG.fmt.ms(c.path_ms) : ' · measured time n/a';
      path.dataset.kind = String(c.path_kind || '');
      path.textContent = String(c.path_label || 'Path') + ms;
    }
    if (safety) {
      safety.dataset.kind = String(c.safety_kind || '');
      safety.textContent = String(c.safety_label || 'NO SAFETY STATUS');
    }
  }

  function renderHud(h) {
    const cur = hasNum(h.cgroup_mem_current_mib) ? h.cgroup_mem_current_mib : null;
    const cap = hasNum(h.cgroup_mem_max_mib) ? h.cgroup_mem_max_mib : null;  // n/a off the Pi cgroup
    setText('hud-lat', hasNum(h.last_latency_ms) ? num(h.last_latency_ms, 0) + ' ms' : '–');
    setText('hud-ram', cur === null ? '–' : num(cur, 0) + ' MiB');
    setText('hud-ram-cap', h.cgroup_uncapped
      ? 'NO CAP ENFORCED (memory.max=max)'
      : (cap === null ? 'cap n/a on this host' : 'of ' + cap + ' MiB cap'));
    const fill = $('hud-ram-fill');
    if (fill) {
      const pct = (cur !== null && cap) ? Math.min(100, Math.max(0, cur / cap * 100)) : 0;
      fill.style.width = pct.toFixed(1) + '%';
      fill.classList.toggle('hot', pct >= 90);
    }
    setText('hud-cpu', hasNum(h.cpu_mhz) ? String(Math.round(h.cpu_mhz)) : '–');
    const thr = typeof h.throttled === 'string' ? h.throttled : null;
    setText('hud-thr', thr === null ? '–' : thr);
    setText('hud-temp', hasNum(h.temp_c) ? num(h.temp_c, 1) : '–');
    const allNull = [h.llama_rss_mib, h.cgroup_mem_current_mib, h.cpu_mhz, h.throttled, h.temp_c].every((v) => v === null || v === undefined);
    let note = '';
    if (allNull) note = 'Hardware counters unavailable on this host. Expected off the Pi 5; figures appear on the Pi.';
    else if (hasNum(h.llama_rss_mib)) note = 'llama-server RSS ' + num(h.llama_rss_mib, 0) + ' MiB';
    setText('hud-note', note);
  }

  async function pollHud() {
    try {
      renderHud(await VG.api.get('/api/hud'));
    } catch (e) {
      setText('hud-note', 'Hardware status unreachable from the server.');
    }
    if (!document.hidden) setTimeout(pollHud, HUD_MS);
    else setTimeout(pollHud, HUD_MS * 4);
  }

  function init() {
    if (!$('cockpit')) return;
    VG.on('answer', (d) => {
      const final = d && d.final;
      renderBadges(final && final.cockpit);
    });
    pollHud();
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
