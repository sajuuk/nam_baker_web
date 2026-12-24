/* ============================================================================
   NAM Baker Release Page Controller
   1. Dynamic Chromatic-Separated Small Blurred Light Orbs (Bokeh Field)
   2. Smooth vertical scroll reveals & chapter dots
   3. Reserved URL & Step-4 image interface via window.NAM_BAKER_CONFIG
   ============================================================================ */

(() => {
  'use strict';

  const cfg = window.NAM_BAKER_CONFIG || { downloads: {} };

  // ==========================================================================
  // 1. Config Binding: Step-4 Image Interface & Reserved Platform Links
  // ==========================================================================

  let toastTimer = null;
  function showToast(msg) {
    const el = document.getElementById('toast');
    if (!el) return;
    el.textContent = msg;
    el.classList.add('visible');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove('visible'), 2600);
  }

  function applyStep4ImageSlot() {
    const slot = document.getElementById('step4-media-slot');
    const url = (cfg.step4Image || '').trim();
    if (!slot || !url) return;

    slot.innerHTML = '';
    const wrap = document.createElement('div');
    wrap.className = 'feathered-media';
    const img = document.createElement('img');
    img.src = url;
    img.alt = cfg.step4ImageAlt || '将 NAM 文件导入到任意设备中使用';
    img.loading = 'lazy';
    wrap.appendChild(img);
    slot.appendChild(wrap);
  }

  function bindDownloadIcons() {
    const dl = cfg.downloads || {};
    const map = [
      { id: 'dl-btn-win', key: 'windows' },
      { id: 'dl-btn-mac', key: 'mac' },
      { id: 'dl-btn-web', key: 'web' },
    ];
    map.forEach(({ id, key }) => {
      const btn = document.getElementById(id);
      if (!btn) return;
      const url = (dl[key] || '').trim();
      if (url) {
        btn.href = url;
        // Same-tab navigation for in-site Web edition; direct download/new tab for external installers
        if (key === 'web' && !/^https?:\/\//i.test(url)) {
          btn.removeAttribute('target');
          btn.removeAttribute('rel');
        } else {
          btn.target = '_blank';
          btn.rel = 'noopener noreferrer';
        }
      } else {
        btn.href = '#download';
        btn.addEventListener('click', (ev) => {
          ev.preventDefault();
          showToast('即将发布');
        });
      }
    });
  }

  applyStep4ImageSlot();
  bindDownloadIcons();

  // ==========================================================================
  // 2. Scroll Reveals & Right Chapter Dots
  // ==========================================================================

  const sections = Array.from(document.querySelectorAll('.story-section'));
  const railDots = Array.from(document.querySelectorAll('.rail-dot'));
  let scrollProgress = 0;

  const revealObserver = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          const rev = entry.target.querySelector('.reveal');
          if (rev) rev.classList.add('is-visible');
        }
      });
    },
    { threshold: 0.22 }
  );
  sections.forEach((s) => revealObserver.observe(s));

  const chapterObserver = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          const idx = Number(entry.target.dataset.chapter || 0);
          railDots.forEach((d, i) => d.classList.toggle('active', i === idx));
        }
      });
    },
    { threshold: 0.52 }
  );
  sections.forEach((s) => chapterObserver.observe(s));

  railDots.forEach((dot) => {
    dot.addEventListener('click', () => {
      const target = document.getElementById(dot.dataset.target);
      if (target) target.scrollIntoView({ behavior: 'smooth', block: 'start' });
    });
  });

  function updateScrollState() {
    const maxScroll = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
    scrollProgress = Math.max(0, Math.min(1, window.scrollY / maxScroll));
  }
  window.addEventListener('scroll', updateScrollState, { passive: true });
  updateScrollState();

  // ==========================================================================
  // 3. Many Small Chromatic-Separated Blurred Light Orbs (Gemini Bokeh Style)
  //
  //    34 crisp-yet-soft blurred micro/medium bokeh orbs drifting across the
  //    dark viewport, each rendered with optical RGB/CMY chromatic aberration
  //    (Cyan-shifted lobe + Core lobe + Magenta/Amber-shifted lobe) so every
  //    small light orb exhibits prismatic color fringing.
  // ==========================================================================

  const canvas = document.getElementById('chroma-bg');
  const ctx = canvas ? canvas.getContext('2d', { alpha: false }) : null;
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  if (canvas && ctx) {
    let w = 0, h = 0;
    const SCALE = 0.72; // Crisp enough for small bokeh orbs while staying silky 60fps

    function resize() {
      w = Math.max(360, Math.round(window.innerWidth * SCALE));
      h = Math.max(280, Math.round(window.innerHeight * SCALE));
      canvas.width = w;
      canvas.height = h;
    }
    resize();
    window.addEventListener('resize', resize, { passive: true });

    let mouseX = 0.5, mouseY = 0.5;
    let smoothMx = 0.5, smoothMy = 0.5;
    window.addEventListener('pointermove', (ev) => {
      mouseX = ev.clientX / Math.max(1, window.innerWidth);
      mouseY = ev.clientY / Math.max(1, window.innerHeight);
    }, { passive: true });

    // Deterministic PRNG so initial bokeh constellation always looks balanced
    let seed = 133742;
    const rand = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 4294967296;
    };

    // Prismatic daylight dispersion triplets tuned for a crisp white studio canvas
    const PALETTES = [
      [[96, 194, 255], [148, 166, 255], [244, 146, 194]],
      [[102, 214, 210], [126, 184, 252], [192, 152, 248]],
      [[120, 192, 252], [216, 152, 238], [250, 188, 140]],
      [[112, 202, 246], [164, 158, 248], [246, 156, 182]],
      [[106, 206, 236], [156, 174, 248], [238, 162, 198]],
    ];

    // 32 small-to-medium chromatic bokeh light orbs distributed across full canvas
    const ORB_COUNT = 32;
    const orbs = [];
    for (let i = 0; i < ORB_COUNT; ++i) {
      const cols = 7;
      const rows = 5;
      const gx = (i % cols) / (cols - 1);
      const gy = Math.floor(i / cols) / (rows - 1);
      const bx = Math.max(0.03, Math.min(0.97, gx * 0.90 + 0.05 + (rand() - 0.5) * 0.14));
      const by = Math.max(0.03, Math.min(0.97, gy * 0.90 + 0.05 + (rand() - 0.5) * 0.16));

      const isMedium = (i % 5 === 0);
      const size = isMedium ? (0.058 + rand() * 0.042) : (0.020 + rand() * 0.030);
      const depth = 0.35 + rand() * 0.85;
      const pal = PALETTES[i % PALETTES.length];

      orbs.push({
        bx, by,
        driftX: 0.032 + rand() * 0.055,
        driftY: 0.028 + rand() * 0.052,
        fx: 0.14 + rand() * 0.24,
        fy: 0.12 + rand() * 0.24,
        ph: rand() * Math.PI * 2,
        size,
        depth,
        sepRatio: 0.22 + rand() * 0.18,
        sepAngleBase: rand() * Math.PI * 2,
        cLeft: pal[0],
        cMid: pal[1],
        cRight: pal[2],
        alpha: isMedium ? (0.20 + rand() * 0.10) : (0.26 + rand() * 0.16),
      });
    }

    function drawBokehLobe(x, y, radius, rgb, alpha) {
      const grad = ctx.createRadialGradient(x, y, 0, x, y, radius);
      const [r, g, b] = rgb;
      // Soft bokeh disc profile on white paper: luminous pastel center -> clean Gaussian blur tail
      grad.addColorStop(0.00, `rgba(${r},${g},${b},${alpha.toFixed(3)})`);
      grad.addColorStop(0.32, `rgba(${r},${g},${b},${(alpha * 0.76).toFixed(3)})`);
      grad.addColorStop(0.60, `rgba(${r},${g},${b},${(alpha * 0.26).toFixed(3)})`);
      grad.addColorStop(0.84, `rgba(${r},${g},${b},${(alpha * 0.05).toFixed(3)})`);
      grad.addColorStop(1.00, `rgba(${r},${g},${b},0)`);
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(x, y, radius, 0, Math.PI * 2);
      ctx.fill();
    }

    let smoothScroll = 0;

    function render(nowMs) {
      const t = nowMs * 0.001;
      smoothMx += (mouseX - smoothMx) * 0.045;
      smoothMy += (mouseY - smoothMy) * 0.045;
      smoothScroll += (scrollProgress - smoothScroll) * 0.06;

      // Crisp bright studio white canvas matching the light-theme app GIFs
      ctx.globalCompositeOperation = 'source-over';
      ctx.fillStyle = '#fafbfe';
      ctx.fillRect(0, 0, w, h);

      // Subtractive optical multiply blending for clean prismatic dispersion on white
      ctx.globalCompositeOperation = 'multiply';

      const minDim = Math.min(w, h);

      for (let i = 0; i < orbs.length; ++i) {
        const o = orbs[i];
        const nx = o.bx
          + Math.sin(t * o.fx + o.ph) * o.driftX
          + (smoothMx - 0.5) * 0.055 * o.depth;

        // Vertical drift + smooth parallax wrap when scrolling down sections
        let ny = o.by
          + Math.cos(t * o.fy + o.ph * 1.25) * o.driftY
          - smoothScroll * 0.48 * o.depth
          + (smoothMy - 0.5) * 0.045 * o.depth;
        ny = ((ny % 1.24) + 1.24) % 1.24 - 0.12;

        const cx = nx * w;
        const cy = ny * h;

        const pulse = 0.86 + 0.20 * Math.sin(t * 0.65 + o.ph);
        const rad = minDim * o.size * pulse;
        const aPulse = o.alpha * (0.78 + 0.22 * Math.sin(t * 0.8 + o.ph * 1.7));

        // Chromatic aberration split direction (angled slightly radially from viewport center + slow rotation)
        const fromCenter = Math.atan2(cy - h * 0.5, cx - w * 0.5);
        const ang = fromCenter * 0.65 + o.sepAngleBase * 0.35 + t * 0.18;
        const sep = rad * o.sepRatio;
        const dx = Math.cos(ang) * sep;
        const dy = Math.sin(ang) * sep;

        // 3 separated color channels creating unmistakable blurred chromatic fringe
        drawBokehLobe(cx - dx, cy - dy, rad * 0.88, o.cLeft,  aPulse * 0.84);
        drawBokehLobe(cx,      cy,      rad * 0.96, o.cMid,   aPulse * 0.72);
        drawBokehLobe(cx + dx, cy + dy, rad * 0.88, o.cRight, aPulse * 0.84);
      }

      if (!reducedMotion) {
        requestAnimationFrame(render);
      }
    }

    requestAnimationFrame(render);
  }
})();
