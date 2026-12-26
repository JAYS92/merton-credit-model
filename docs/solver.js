(function () {
  "use strict";

  /* Theme toggle (two-state, reverts to OS preference when matching) */
  var schemeMeta = document.querySelector('meta[name="color-scheme"]');
  var themeToggle = document.getElementById("themeToggle");
  var osDark = window.matchMedia("(prefers-color-scheme: dark)");

  function getStored() {
    try {
      var v = localStorage.getItem("color-scheme");
      return v === "light" || v === "dark" ? v : null;
    } catch (e) {
      return null;
    }
  }

  function applyScheme(stored) {
    if (schemeMeta) schemeMeta.content = stored || "light dark";
  }

  if (themeToggle && schemeMeta) {
    themeToggle.addEventListener("click", function () {
      var rendered = getStored() || (osDark.matches ? "dark" : "light");
      var target = rendered === "dark" ? "light" : "dark";
      var os = osDark.matches ? "dark" : "light";
      var next = target === os ? null : target;
      try {
        if (next) localStorage.setItem("color-scheme", next);
        else localStorage.removeItem("color-scheme");
      } catch (e) {}
      applyScheme(next);
    });
    window.addEventListener("storage", function (e) {
      if (e.key === "color-scheme") applyScheme(getStored());
    });
  }

  /* Standard normal PDF & CDF (Abramowitz & Stegun 7.1.26) */
  function normPdf(x) {
    return Math.exp(-0.5 * x * x) / Math.sqrt(2 * Math.PI);
  }

  function normCdf(x) {
    var sign = x < 0 ? -1 : 1;
    var z = Math.abs(x) / Math.SQRT2;
    var t = 1 / (1 + 0.3275911 * z);
    var a1 = 0.254829592, a2 = -0.284496736, a3 = 1.421413741;
    var a4 = -1.453152027, a5 = 1.061405429;
    var erf = 1 - (((((a5 * t + a4) * t + a3) * t + a2) * t + a1) * t) * Math.exp(-z * z);
    return 0.5 * (1 + sign * erf);
  }

  /* Log-space 2x2 Newton-Raphson matching src/merton/solver.py */
  function solveMerton(E, sigmaE, D, r, T, mu) {
    var discD = D * Math.exp(-r * T);
    var V = E + discD;
    var sV = Math.max(0.05, Math.min(1.5, sigmaE * (E / V)));
    var u = Math.log(V);
    var w = Math.log(sV);
    var sqT = Math.sqrt(T);
    var iter = 0;
    var residual = Infinity;

    for (iter = 1; iter <= 80; iter++) {
      V = Math.exp(u);
      sV = Math.exp(w);

      var d1 = (Math.log(V / D) + (r + 0.5 * sV * sV) * T) / (sV * sqT);
      var d2 = d1 - sV * sqT;
      var Nd1 = normCdf(d1);
      var Nd2 = normCdf(d2);
      var nd1 = normPdf(d1);

      var f1 = (V * Nd1 - discD * Nd2 - E) / E;
      var f2 = (Nd1 * sV * V - sigmaE * E) / (sigmaE * E);
      residual = Math.max(Math.abs(f1), Math.abs(f2));

      if (residual < 1e-10) break;

      /* Jacobian w.r.t. (u = log V, w = log sigma_V) via chain rule */
      var J11 = (V * Nd1) / E;
      var J12 = (V * nd1 * sqT * sV) / E;
      var J21 = (sV * V * (Nd1 + nd1 / (sV * sqT))) / (sigmaE * E);
      var J22 = (sV * V * (Nd1 - nd1 * d2)) / (sigmaE * E);

      var det = J11 * J22 - J12 * J21;
      if (!isFinite(det) || Math.abs(det) < 1e-16) {
        return { ok: false, error: "Jacobian became singular. Try less extreme inputs." };
      }

      var du = (-f1 * J22 + f2 * J12) / det;
      var dw = (-J11 * f2 + J21 * f1) / det;

      /* Damp overly large log steps */
      var alpha = 1.0;
      var maxStep = Math.max(Math.abs(du), Math.abs(dw));
      if (maxStep > 1.2) alpha = 1.2 / maxStep;

      u += alpha * du;
      w = Math.max(Math.log(0.001), Math.min(Math.log(3.0), w + alpha * dw));
    }

    V = Math.exp(u);
    sV = Math.exp(w);

    if (!isFinite(V) || !isFinite(sV) || residual > 1e-6) {
      return { ok: false, error: "Solver did not converge within tolerance." };
    }

    var dd = (Math.log(V / D) + (mu - 0.5 * sV * sV) * T) / (sV * sqT);
    var pd = normCdf(-dd);
    var debtMkt = V - E;
    var spreadBps = Math.max(0, ((-Math.log(Math.max(1e-12, debtMkt / D)) / T) - r) * 10000);

    return {
      ok: true,
      V: V,
      sigmaV: sV,
      leverage: D / V,
      dd: dd,
      pd: pd,
      debtMkt: debtMkt,
      spreadBps: spreadBps,
      iter: iter,
      residual: residual
    };
  }

  /* Verified snapshots (2026-12-26) + classic synthetic cases */
  var presets = {
    ford: { E: 50.91, sigmaE: 37.75, D: 110.32, r: 4.5, T: 1.0, mu: 4.5, unit: "B" },
    msft: { E: 3465.29, sigmaE: 34.96, D: 24.76, r: 4.5, T: 1.0, mu: 4.5, unit: "B" },
    aapl: { E: 5023.34, sigmaE: 25.50, D: 46.01, r: 4.5, T: 1.0, mu: 4.5, unit: "B" },
    hy: { E: 48, sigmaE: 58, D: 78, r: 4.5, T: 1.0, mu: 4.5, unit: "M" },
    distressed: { E: 18, sigmaE: 95, D: 85, r: 4.5, T: 1.0, mu: 4.5, unit: "M" }
  };
  var activeUnit = "B";

  var inputs = {
    E: document.getElementById("inpE"),
    sigmaE: document.getElementById("inpSigmaE"),
    D: document.getElementById("inpD"),
    r: document.getElementById("inpR"),
    T: document.getElementById("inpT"),
    mu: document.getElementById("inpMu")
  };

  var out = {
    V: document.getElementById("resV"),
    sigmaV: document.getElementById("resSigmaV"),
    lev: document.getElementById("resLev"),
    dd: document.getElementById("resDD"),
    pd: document.getElementById("resPD"),
    spread: document.getElementById("resSpread"),
    ddCell: document.getElementById("ddCell"),
    pdCell: document.getElementById("pdCell"),
    iter: document.getElementById("diagIter"),
    resid: document.getElementById("diagResid"),
    debtVal: document.getElementById("diagDebtVal"),
    error: document.getElementById("solverError"),
    normalSvg: document.getElementById("normalSvg"),
    sensSvg: document.getElementById("sensSvg")
  };

  function fmtPd(pd) {
    var pct = pd * 100;
    if (pct < 0.0001) return "< 0.0001%";
    if (pct < 0.1) return pct.toFixed(4) + "%";
    return pct.toFixed(2) + "%";
  }

  function drawNormal(dd) {
    var W = 380, H = 195, padL = 22, padR = 20, padT = 24, padB = 28;
    var plotW = W - padL - padR, plotH = H - padT - padB;
    var xMin = -5.5, xMax = 4.2;
    var baseY = padT + plotH;
    var maxY = normPdf(0) * 1.08;

    function sx(x) { return padL + ((x - xMin) / (xMax - xMin)) * plotW; }
    function sy(y) { return padT + plotH - (y / maxY) * plotH; }

    var curve = "";
    for (var i = 0; i <= 140; i++) {
      var x = xMin + (i / 140) * (xMax - xMin);
      curve += (i === 0 ? "M" : "L") + sx(x).toFixed(2) + "," + sy(normPdf(x)).toFixed(2);
    }

    var rawCut = -dd;
    var cut = Math.max(xMin, Math.min(xMax, rawCut));
    var tail = "M" + sx(xMin).toFixed(2) + "," + baseY.toFixed(2);
    for (var j = 0; j <= 60; j++) {
      var tx = xMin + (j / 60) * (cut - xMin);
      tail += "L" + sx(tx).toFixed(2) + "," + sy(normPdf(tx)).toFixed(2);
    }
    tail += "L" + sx(cut).toFixed(2) + "," + baseY.toFixed(2) + "Z";

    var warn = dd < 2.0;
    var accentVar = warn ? "var(--warn)" : "var(--accent)";
    var cutX = sx(cut);
    var anchor = cut < -3.6 ? "start" : cut > 2.6 ? "end" : "middle";
    var labelX = cut < -3.6 ? cutX + 4 : cut > 2.6 ? cutX - 4 : cutX;
    var labelText = rawCut < xMin ? "−DD = " + rawCut.toFixed(2) + " (off-scale left)" : "−DD = " + rawCut.toFixed(2);

    var ticks = [-5, -3, -1, 0, 2, 4].map(function (t) {
      return '<text x="' + sx(t).toFixed(2) + '" y="' + (H - 8) + '" text-anchor="middle" fill="var(--muted)" font-size="9.5" font-family="IBM Plex Mono, monospace">' + t + '</text>';
    }).join("");

    out.normalSvg.innerHTML =
      '<line x1="' + padL + '" y1="' + baseY + '" x2="' + (W - padR) + '" y2="' + baseY + '" stroke="var(--chart-axis)" />' +
      '<line x1="' + sx(0).toFixed(2) + '" y1="' + padT + '" x2="' + sx(0).toFixed(2) + '" y2="' + baseY + '" stroke="var(--chart-grid)" stroke-dasharray="3,3" />' +
      '<path d="' + tail + '" fill="' + accentVar + '" fill-opacity="0.22" />' +
      '<path d="' + curve + '" fill="none" stroke="var(--ink)" stroke-width="1.75" />' +
      '<line x1="' + cutX.toFixed(2) + '" y1="' + (padT + 2) + '" x2="' + cutX.toFixed(2) + '" y2="' + baseY + '" stroke="' + accentVar + '" stroke-width="1.6" stroke-dasharray="4,3" />' +
      '<text x="' + labelX.toFixed(2) + '" y="' + (padT - 6) + '" text-anchor="' + anchor + '" fill="' + accentVar + '" font-size="10" font-family="IBM Plex Mono, monospace">' + labelText + '</text>' +
      ticks;
  }

  function drawSensitivity(V, sigmaV, D, mu, T) {
    var W = 380, H = 195, padL = 44, padR = 18, padT = 22, padB = 28;
    var plotW = W - padL - padR, plotH = H - padT - padB;
    var baseY = padT + plotH;

    var minV = Math.max(0.05, sigmaV - 0.15);
    var maxV = Math.min(0.95, sigmaV + 0.15);
    var pts = [];
    var maxPd = 0.05;

    for (var i = 0; i <= 60; i++) {
      var s = minV + (i / 60) * (maxV - minV);
      var d = (Math.log(V / D) + (mu - 0.5 * s * s) * T) / (s * Math.sqrt(T));
      var p = normCdf(-d) * 100;
      if (p > maxPd) maxPd = p;
      pts.push({ s: s, p: p });
    }
    maxPd = Math.max(0.5, maxPd * 1.18);

    function sx(s) { return padL + ((s - minV) / (maxV - minV)) * plotW; }
    function sy(p) { return padT + plotH - (p / maxPd) * plotH; }

    var pathD = pts.map(function (pt, idx) {
      return (idx === 0 ? "M" : "L") + sx(pt.s).toFixed(2) + "," + sy(pt.p).toFixed(2);
    }).join("");

    var curDd = (Math.log(V / D) + (mu - 0.5 * sigmaV * sigmaV) * T) / (sigmaV * Math.sqrt(T));
    var curPd = normCdf(-curDd) * 100;
    var cx = sx(sigmaV).toFixed(2), cy = sy(curPd).toFixed(2);

    var yTicks = [0, 0.5, 1].map(function (f) {
      var val = maxPd * f;
      var y = sy(val).toFixed(2);
      return '<line x1="' + padL + '" y1="' + y + '" x2="' + (W - padR) + '" y2="' + y + '" stroke="var(--chart-grid)" />' +
        '<text x="' + (padL - 6) + '" y="' + (parseFloat(y) + 3) + '" text-anchor="end" fill="var(--muted)" font-size="9" font-family="IBM Plex Mono, monospace">' + val.toFixed(val < 1 ? 2 : 1) + '%</text>';
    }).join("");

    var xTicks = [minV, sigmaV, maxV].map(function (v) {
      return '<text x="' + sx(v).toFixed(2) + '" y="' + (H - 8) + '" text-anchor="middle" fill="var(--muted)" font-size="9" font-family="IBM Plex Mono, monospace">' + (v * 100).toFixed(0) + '%</text>';
    }).join("");

    out.sensSvg.innerHTML =
      yTicks +
      '<line x1="' + padL + '" y1="' + baseY + '" x2="' + (W - padR) + '" y2="' + baseY + '" stroke="var(--chart-axis)" />' +
      '<path d="' + pathD + '" fill="none" stroke="var(--accent)" stroke-width="2" />' +
      '<line x1="' + cx + '" y1="' + padT + '" x2="' + cx + '" y2="' + baseY + '" stroke="var(--muted)" stroke-dasharray="3,3" stroke-opacity="0.5" />' +
      '<circle cx="' + cx + '" cy="' + cy + '" r="4.5" fill="var(--accent)" stroke="var(--surface)" stroke-width="1.5" />' +
      '<text x="' + cx + '" y="' + (padT - 6) + '" text-anchor="middle" fill="var(--ink)" font-size="9.5" font-family="IBM Plex Mono, monospace">Current σᵥ</text>' +
      xTicks;
  }

  function run() {
    var E = parseFloat(inputs.E.value);
    var sigmaE = parseFloat(inputs.sigmaE.value) / 100;
    var D = parseFloat(inputs.D.value);
    var r = parseFloat(inputs.r.value) / 100;
    var T = parseFloat(inputs.T.value);
    var mu = parseFloat(inputs.mu.value) / 100;

    if (!isFinite(E) || !isFinite(sigmaE) || !isFinite(D) || !isFinite(r) || !isFinite(T) || !isFinite(mu) || E <= 0 || D <= 0 || sigmaE <= 0.01 || T <= 0.05) {
      out.error.style.display = "block";
      out.error.textContent = "Enter positive values for E, D, σE (> 1%), and T (> 0.05 yr).";
      return;
    }

    var res = solveMerton(E, sigmaE, D, r, T, mu);
    if (!res.ok) {
      out.error.style.display = "block";
      out.error.textContent = res.error;
      return;
    }

    out.error.style.display = "none";
    var isWarn = res.dd < 2.0;
    out.ddCell.classList.toggle("is-warn", isWarn);
    out.ddCell.classList.toggle("is-accent", !isWarn);
    out.pdCell.classList.toggle("is-warn", isWarn);
    out.pdCell.classList.toggle("is-accent", !isWarn);

    out.V.textContent = "$" + res.V.toFixed(2) + activeUnit;
    out.sigmaV.textContent = (res.sigmaV * 100).toFixed(2) + "%";
    out.lev.textContent = (res.leverage * 100).toFixed(1) + "%";
    out.dd.textContent = res.dd.toFixed(2) + " σ";
    out.pd.textContent = fmtPd(res.pd);
    out.spread.textContent = res.spreadBps < 1000 ? Math.round(res.spreadBps) + " bps" : (res.spreadBps / 100).toFixed(2) + "%";
    out.iter.textContent = String(res.iter);
    out.resid.textContent = res.residual.toExponential(2);
    out.debtVal.textContent = "$" + res.debtMkt.toFixed(2) + activeUnit;

    drawNormal(res.dd);
    drawSensitivity(res.V, res.sigmaV, D, mu, T);
  }

  Object.keys(inputs).forEach(function (k) {
    inputs[k].addEventListener("input", run);
  });

  var presetBtns = document.querySelectorAll(".preset-btn");
  presetBtns.forEach(function (btn) {
    btn.addEventListener("click", function () {
      var p = presets[btn.getAttribute("data-preset")];
      if (!p) return;
      presetBtns.forEach(function (b) { b.classList.remove("is-active"); });
      btn.classList.add("is-active");
      activeUnit = p.unit;
      inputs.E.value = p.E;
      inputs.sigmaE.value = p.sigmaE;
      inputs.D.value = p.D;
      inputs.r.value = p.r;
      inputs.T.value = p.T;
      inputs.mu.value = p.mu;
      run();
    });
  });

  run();
})();
