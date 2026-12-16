/* LedgerGuard background and small motions.
   - A field of dots that rolls slowly, like a ledger seen at an angle.
   - Near the cursor the dots lift and turn into digits. The digits are drawn
     with Benford's first-digit odds, the same odds the digit tests check.
   - A click sends a ring out across the field.
   - Metric values count up when they first come into view.
   - Cards light up a little where the cursor is.
   Runs once per page load; reruns of the Streamlit script find it already there. */
(function () {
  var W = window;
  try { if (window.frameElement && window.parent && window.parent.document) { W = window.parent; } } catch (e) { W = window; }
  var D = W.document;
  if (W.__lgField) { W.__lgField.scan(); return; }

  var reduce = W.matchMedia && W.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var BENFORD = [0.301, 0.176, 0.125, 0.097, 0.079, 0.067, 0.058, 0.051, 0.046];
  var CUM = []; (function () { var s = 0; for (var i = 0; i < 9; i++) { s += BENFORD[i]; CUM.push(s); } })();
  function benford(u) { for (var i = 0; i < 9; i++) { if (u <= CUM[i]) return String(i + 1); } return '9'; }
  function hash(a, b) { var h = (a * 374761393 + b * 668265263) | 0; h = (h ^ (h >>> 13)) * 1274126177 | 0; return ((h ^ (h >>> 16)) >>> 0) / 4294967296; }

  /* ---------- the field ---------- */
  var cvs = D.createElement('canvas');
  cvs.id = 'lg-field';
  cvs.setAttribute('aria-hidden', 'true');
  D.body.insertBefore(cvs, D.body.firstChild);
  var ctx = cvs.getContext('2d');
  var GAP = 24, w = 0, h = 0, dpr = 1, cols = 0, rows = 0;
  var mouse = { x: -9999, y: -9999, sx: -9999, sy: -9999, seen: 0 };
  var rings = [];
  var BUCKETS = 10;

  function resize() {
    dpr = Math.min(W.devicePixelRatio || 1, 1.5);
    w = W.innerWidth; h = W.innerHeight;
    cvs.width = Math.round(w * dpr); cvs.height = Math.round(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    cols = Math.ceil(w / GAP) + 2; rows = Math.ceil(h / GAP) + 2;
    if (reduce) draw(0);
  }

  function draw(t) {
    ctx.clearRect(0, 0, w, h);
    var mx = mouse.sx, my = mouse.sy;
    var idle = Math.min(1, Math.max(0, (t - mouse.seen - 2500) / 2500));
    var near = 1 - idle;
    var R = 170, R2 = R * R, DIG = 78;
    var buckets = [], amber = [], digits = [];
    for (var b = 0; b < BUCKETS; b++) { buckets.push([]); amber.push([]); }
    var tt = t * 0.00022;
    for (var j = 0; j < rows; j++) {
      var y0 = j * GAP - GAP * 0.5;
      var v = y0 / h;
      for (var i = 0; i < cols; i++) {
        var x0 = i * GAP - GAP * 0.5 + ((j & 1) ? GAP * 0.5 : 0);
        var u = x0 / w;
        /* two slow ridges that cross the page, like the folds in a printout */
        var f1 = v - (0.30 + 0.20 * Math.sin(u * 3.1 + tt * 2.0) + 0.08 * Math.sin(u * 7.3 - tt * 3.1));
        var f2 = v - (0.72 + 0.16 * Math.sin(u * 2.3 - tt * 1.6 + 1.7) + 0.06 * Math.cos(u * 6.1 + tt * 2.4));
        var ridge = Math.exp(-f1 * f1 * 90) + 0.7 * Math.exp(-f2 * f2 * 120);
        var swell = 0.5 + 0.5 * Math.sin(u * 4.0 + v * 3.0 - tt * 4.0);
        var a = 0.045 + 0.05 * swell + 0.30 * ridge;
        var x = x0, y = y0 + ridge * 5 * Math.sin(tt * 6 + u * 9);
        var lift = 0;
        if (near > 0) {
          var dx = x - mx, dy = y - my, d2 = dx * dx + dy * dy;
          if (d2 < R2) {
            var d = Math.sqrt(d2), k = 1 - d / R; k = k * k * near;
            if (d > 0.001) { x += dx / d * k * 16; y += dy / d * k * 16; }
            lift = k;
            a += 0.55 * k;
            if (d < DIG * near && d > 4) {
              var cycle = Math.floor(t / 1400 + hash(i, j) * 7);
              digits.push([x, y, benford(hash(i * 31 + cycle, j * 17 - cycle)), Math.min(1, k * 1.6)]);
              continue;
            }
          }
        }
        for (var r = 0; r < rings.length; r++) {
          var ring = rings[r], age = t - ring.t;
          var rad = age * 0.55, band = Math.abs(Math.hypot(x0 - ring.x, y0 - ring.y) - rad);
          if (band < 26) { var kk = (1 - band / 26) * Math.max(0, 1 - age / 1800); a += 0.5 * kk; lift = Math.max(lift, kk * 0.8); }
        }
        if (a > 1) a = 1;
        var q = Math.min(BUCKETS - 1, Math.floor(a * BUCKETS));
        (lift > 0.18 ? amber : buckets)[q].push(x, y);
      }
    }
    var s = 1.6;
    for (var q2 = 0; q2 < BUCKETS; q2++) {
      var al = (q2 + 0.5) / BUCKETS;
      var pts = buckets[q2];
      if (pts.length) {
        ctx.fillStyle = 'rgba(214, 218, 224,' + al.toFixed(3) + ')';
        for (var p = 0; p < pts.length; p += 2) ctx.fillRect(pts[p] - s / 2, pts[p + 1] - s / 2, s, s);
      }
      pts = amber[q2];
      if (pts.length) {
        ctx.fillStyle = 'rgba(242, 176, 53,' + al.toFixed(3) + ')';
        for (var p2 = 0; p2 < pts.length; p2 += 2) ctx.fillRect(pts[p2] - 1, pts[p2 + 1] - 1, 2, 2);
      }
    }
    if (digits.length) {
      ctx.font = '500 10px "Geist Mono", ui-monospace, monospace';
      ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      for (var g = 0; g < digits.length; g++) {
        ctx.fillStyle = 'rgba(242, 176, 53,' + digits[g][3].toFixed(3) + ')';
        ctx.fillText(digits[g][2], digits[g][0], digits[g][1]);
      }
    }
    /* keep the middle of the page calm so tables stay easy to read */
    var grd = ctx.createRadialGradient(w * 0.5, h * 0.55, Math.min(w, h) * 0.15, w * 0.5, h * 0.55, Math.max(w, h) * 0.75);
    grd.addColorStop(0, 'rgba(7, 8, 10, 0.55)');
    grd.addColorStop(1, 'rgba(7, 8, 10, 0)');
    ctx.fillStyle = grd; ctx.fillRect(0, 0, w, h);
    rings = rings.filter(function (rg) { return t - rg.t < 1800; });
  }

  function frame(t) {
    if (!D.hidden) {
      mouse.sx += (mouse.x - mouse.sx) * 0.16;
      mouse.sy += (mouse.y - mouse.sy) * 0.16;
      draw(t);
    }
    W.requestAnimationFrame(frame);
  }

  D.addEventListener('pointermove', function (e) {
    if (mouse.sx < -9000) { mouse.sx = e.clientX; mouse.sy = e.clientY; }
    mouse.x = e.clientX; mouse.y = e.clientY; mouse.seen = W.performance.now();
    var card = e.target && e.target.closest ? e.target.closest('[data-testid="stMetric"], .door, .wp-head, .lg-glow') : null;
    if (card) {
      var r = card.getBoundingClientRect();
      card.style.setProperty('--mx', (e.clientX - r.left) + 'px');
      card.style.setProperty('--my', (e.clientY - r.top) + 'px');
    }
  }, { passive: true });
  D.addEventListener('pointerdown', function (e) {
    rings.push({ x: e.clientX, y: e.clientY, t: W.performance.now() });
    if (rings.length > 4) rings.shift();
  }, { passive: true });
  D.documentElement.addEventListener('mouseleave', function () { mouse.seen = -1e9; });
  W.addEventListener('resize', resize);
  resize();
  if (!reduce) W.requestAnimationFrame(frame);

  /* ---------- the hero ledger: hovering a line shows why it was flagged ---------- */
  D.addEventListener('pointerover', function (e) {
    var row = e.target && e.target.closest ? e.target.closest('.sheet-mini .row') : null;
    if (!row) return;
    var box = row.closest('.sheet-mini').querySelector('.why');
    if (!box) return;
    var why = row.getAttribute('data-why');
    box.innerHTML = '';
    if (why) { var b = D.createElement('b'); b.textContent = 'Flagged: '; box.appendChild(b); box.appendChild(D.createTextNode(why)); }
    else { box.textContent = 'Nothing on this line. It passes every test.'; }
  }, { passive: true });

  /* ---------- numbers that count up ---------- */
  var NUM = /^([^\d\-]*?)(-?\d[\d,]*(?:\.\d+)?)(.*)$/;
  function textNode(el) {
    var walker = D.createTreeWalker(el, 4 /* NodeFilter.SHOW_TEXT */, null);
    var n; while ((n = walker.nextNode())) { if (/\d/.test(n.nodeValue)) return n; }
    return null;
  }
  function fmt(v, dec, comma) {
    var s = Math.abs(v).toFixed(dec);
    if (comma) { var parts = s.split('.'); parts[0] = parts[0].replace(/\B(?=(\d{3})+(?!\d))/g, ','); s = parts.join('.'); }
    return (v < 0 ? '-' : '') + s;
  }
  function animate(el, node, final) {
    var m = final.match(NUM);
    if (!m) return;
    var target = parseFloat(m[2].replace(/,/g, ''));
    if (!isFinite(target) || target === 0) return;
    var dec = (m[2].split('.')[1] || '').length, comma = m[2].indexOf(',') >= 0;
    var lead = final.slice(0, final.indexOf(m[0])), pre = m[1], post = m[3];
    var start = W.performance.now(), dur = 900 + Math.min(600, Math.log10(Math.abs(target) + 1) * 120);
    var last = null;
    el.__lgAnim = true;
    function step(now) {
      if (last !== null && node.nodeValue !== last) { el.__lgAnim = false; scan(); return; }
      var p = Math.min(1, (now - start) / dur), e = 1 - Math.pow(1 - p, 4);
      last = p >= 1 ? final : lead + pre + fmt(target * e, dec, comma) + post;
      node.nodeValue = last;
      if (p < 1) W.requestAnimationFrame(step); else el.__lgAnim = false;
    }
    W.requestAnimationFrame(step);
  }
  var io = ('IntersectionObserver' in W) ? new W.IntersectionObserver(function (entries) {
    entries.forEach(function (en) {
      if (!en.isIntersecting) return;
      io.unobserve(en.target);
      var el = en.target, node = textNode(el);
      if (node && !el.__lgAnim) animate(el, node, node.nodeValue);
    });
  }, { threshold: 0.4 }) : null;

  function scan() {
    if (reduce || !io) return;
    var els = D.querySelectorAll('[data-testid="stMetricValue"], .lg-count');
    for (var i = 0; i < els.length; i++) {
      var el = els[i];
      if (el.__lgAnim) continue;
      var node = textNode(el);
      if (!node) continue;
      var val = node.nodeValue;
      if (el.__lgSeen === val) continue;
      el.__lgSeen = val;
      io.observe(el);
    }
  }
  var pending = false;
  new W.MutationObserver(function () {
    if (pending) return; pending = true;
    W.requestAnimationFrame(function () { pending = false; scan(); });
  }).observe(D.body, { childList: true, subtree: true, characterData: true });
  scan();

  W.__lgField = { scan: scan };
})();
