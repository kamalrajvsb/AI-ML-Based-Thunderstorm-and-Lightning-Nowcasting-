/* ============================================================================
   StormPulse AI - Shared Frontend JavaScript Helpers
   Handles: mobile sidebar, password visibility, modals, flash dismissal,
            animated thunderstorm login canvas, and Chart.js styling defaults.
   ============================================================================ */

document.addEventListener("DOMContentLoaded", () => {
  // 1. Mobile sidebar toggle
  const menuBtn = document.getElementById("mobileMenuBtn");
  const sidebar = document.getElementById("sidebar");
  if (menuBtn && sidebar) {
    menuBtn.addEventListener("click", () => sidebar.classList.toggle("open"));
    document.addEventListener("click", (e) => {
      if (
        window.innerWidth <= 960 &&
        sidebar.classList.contains("open") &&
        !sidebar.contains(e.target) &&
        !menuBtn.contains(e.target)
      ) {
        sidebar.classList.remove("open");
      }
    });
  }

  // 2. Dismiss flash notifications
  document.querySelectorAll(".flash-close").forEach((btn) => {
    btn.addEventListener("click", () => {
      const box = btn.closest(".flash-msg");
      if (box) box.remove();
    });
  });

  // 3. Password show / hide toggle
  document.querySelectorAll(".toggle-pw").forEach((btn) => {
    btn.addEventListener("click", () => {
      const input = document.getElementById(btn.dataset.target);
      if (!input) return;
      const isHidden = input.type === "password";
      input.type = isHidden ? "text" : "password";
      btn.innerHTML = isHidden
        ? '<i class="fa-solid fa-eye-slash"></i>'
        : '<i class="fa-solid fa-eye"></i>';
    });
  });

  // 4. Generic modal open / close
  document.querySelectorAll("[data-modal-open]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const modal = document.getElementById(btn.dataset.modalOpen);
      if (modal) modal.classList.add("open");
    });
  });
  document.querySelectorAll("[data-modal-close]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const modal = btn.closest(".modal-backdrop");
      if (modal) modal.classList.remove("open");
    });
  });
  document.querySelectorAll(".modal-backdrop").forEach((backdrop) => {
    backdrop.addEventListener("click", (e) => {
      if (e.target === backdrop) backdrop.classList.remove("open");
    });
  });

  // 5. Dramatic purple lightning background animation on Login page
  const stormCanvas = document.getElementById("stormCanvas");
  if (stormCanvas) initStormCanvas(stormCanvas);
});

/**
 * Draw subtle rain streaks & occasional purple lightning bolts on the login screen.
 */
function initStormCanvas(canvas) {
  const ctx = canvas.getContext("2d");
  let w, h;
  const resize = () => {
    w = canvas.width = window.innerWidth;
    h = canvas.height = window.innerHeight;
  };
  resize();
  window.addEventListener("resize", resize);

  const raindrops = Array.from({ length: 85 }, () => ({
    x: Math.random() * w,
    y: Math.random() * h,
    len: 12 + Math.random() * 18,
    speed: 4 + Math.random() * 5,
    alpha: 0.08 + Math.random() * 0.18,
  }));

  let bolt = null;
  let flashAlpha = 0;

  function spawnBolt() {
    let x = w * (0.15 + Math.random() * 0.7);
    let y = 0;
    const segments = [{ x, y }];
    while (y < h * 0.72) {
      x += (Math.random() - 0.5) * 48;
      y += 22 + Math.random() * 34;
      segments.push({ x, y });
    }
    bolt = { segments, life: 1.0 };
    flashAlpha = 0.22;
  }

  function frame() {
    ctx.clearRect(0, 0, w, h);

    // Subtle flash glow
    if (flashAlpha > 0.005) {
      ctx.fillStyle = `rgba(168, 85, 247, ${flashAlpha})`;
      ctx.fillRect(0, 0, w, h);
      flashAlpha *= 0.88;
    }

    // Rain streaks
    ctx.lineWidth = 1.1;
    for (const r of raindrops) {
      ctx.strokeStyle = `rgba(168, 196, 255, ${r.alpha})`;
      ctx.beginPath();
      ctx.moveTo(r.x, r.y);
      ctx.lineTo(r.x - 3, r.y + r.len);
      ctx.stroke();
      r.x -= 0.7;
      r.y += r.speed;
      if (r.y > h) {
        r.y = -20;
        r.x = Math.random() * (w + 60);
      }
    }

    // Lightning bolt
    if (bolt) {
      ctx.save();
      ctx.strokeStyle = `rgba(216, 180, 254, ${bolt.life})`;
      ctx.shadowColor = "#A855F7";
      ctx.shadowBlur = 20;
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      bolt.segments.forEach((p, idx) => (idx === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
      ctx.stroke();
      ctx.restore();
      bolt.life -= 0.045;
      if (bolt.life <= 0) bolt = null;
    } else if (Math.random() < 0.006) {
      spawnBolt();
    }

    requestAnimationFrame(frame);
  }
  frame();
}

/**
 * Helper to create consistently themed Chart.js line charts.
 */
function buildTrendChart(canvasId, labels, datasets, yLabel = "") {
  const el = document.getElementById(canvasId);
  if (!el || typeof Chart === "undefined") return null;

  return new Chart(el, {
    type: "line",
    data: { labels, datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: {
          labels: { color: "#D6DAF2", boxWidth: 12, font: { size: 11 } },
        },
        tooltip: {
          backgroundColor: "rgba(11, 11, 36, 0.94)",
          borderColor: "rgba(168, 85, 247, 0.55)",
          borderWidth: 1,
          titleColor: "#FFFFFF",
          bodyColor: "#E2E8F0",
        },
      },
      scales: {
        x: {
          ticks: { color: "#9AA3D1", maxTicksLimit: 8, font: { size: 10 } },
          grid: { color: "rgba(255,255,255,0.05)" },
        },
        y: {
          title: yLabel ? { display: true, text: yLabel, color: "#9AA3D1", font: { size: 10 } } : { display: false },
          ticks: { color: "#9AA3D1", font: { size: 10 } },
          grid: { color: "rgba(255,255,255,0.06)" },
        },
      },
    },
  });
}

/**
 * Map risk label string to badge CSS class.
 */
function riskBadgeClass(risk) {
  const r = String(risk || "").toLowerCase();
  if (r.includes("high") || r.includes("severe") || r.includes("critical")) return "badge-danger";
  if (r.includes("medium") || r.includes("possible") || r.includes("likely") || r.includes("elevated")) return "badge-warning";
  return "badge-success";
}

