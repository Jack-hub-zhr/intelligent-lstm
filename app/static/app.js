/* LSTM ATELIER — front-end. Vanilla, no build step. */
(() => {
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const fmt = n => (n == null ? '—' : n >= 1e6 ? (n / 1e6).toFixed(2) : n >= 1e3 ? (n / 1e3).toFixed(1) + 'k' : String(n));
  const esc = s => String(s).replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));

  const S = {
    trace: [], prompt: '', output: '', stats: null,
    lastQ: '', lastA: '', revealed: false, busy: false,
  };

  /* ---------------------------------------------------------------- status */
  async function boot() {
    try {
      const r = await fetch('/api/status', { cache: 'no-store' });
      if (!r.ok) throw 0;
      const d = await r.json();
      S.stats = d;
      $('#pulse').className = 'dot live';
      $('#statusText').textContent = 'ENGINE LIVE';
      $('#paramText').textContent = `· ${(d.params / 1e6).toFixed(2)}M PARAMS · ${d.vocab_size} CHARS`;
      $('#tVocab').textContent = d.vocab_size;
      $('#tParams').textContent = (d.params / 1e6).toFixed(2) + 'M';
      $('#tUpd').textContent = d.adapt?.updates ?? 0;
      $('#tGen').textContent = d.generations ?? 0;
      $('#emptyParams').textContent = (d.params / 1e6).toFixed(2) + 'M';
      $('#updCount').textContent = `${d.corrections || 0} updates`;
      $('#pParams').innerHTML = `${(d.params / 1e6).toFixed(2)}<small>M</small>`;
      $('#pVocab').innerHTML = `${d.vocab_size}<small>chars</small>`;
      $('#pVal').textContent = d.best_val_loss ?? '—';
      $('#pPpl').textContent = d.best_val_ppl ?? '—';
      drawCurve(d.curve || []);
      $('#pCkpt').textContent = `${(d.curve || []).length}`;
      fetch('/api/corpus').then(r => r.json()).then(c => {
        $('#pCorpus').innerHTML = `${c.zh?.count ?? 0}<small>中 · ${c.en?.count ?? 0} 英</small>`;
        $('#pCkpt').textContent = `${(d.curve || []).length} ckpt`;
      }).catch(() => {});
      fetchHist();
    } catch (e) {
      $('#pulse').className = 'dot err';
      $('#statusText').textContent = 'ENGINE OFFLINE';
      setTimeout(boot, 4000);
    }
  }
  boot();

  /* keep the free instance awake while this tab is open (extra safety net) */
  setInterval(() => fetch('/api/health', { cache: 'no-store' }).catch(() => {}), 8 * 60 * 1000);

  /* ------------------------------------------------------- mode switching */
  const switchEl = $('#switch');
  function placeRail(btn) {
    const rail = $('#rail');
    if (!btn) return;
    rail.style.left = btn.offsetLeft + 'px';
    rail.style.width = btn.offsetWidth + 'px';
  }
  function setView(v) {
    $$('.switch button').forEach(b => {
      const on = b.dataset.view === v;
      b.classList.toggle('on', on);
      b.setAttribute('aria-selected', on);
    });
    document.body.classList.toggle('view-training', v === 'training');
    $('#view-using').classList.toggle('on', v === 'using');
    $('#view-training').classList.toggle('on', v === 'training');
    placeRail($(`.switch button[data-view="${v}"]`));
    if (v === 'training') closeInspector();
  }
  $$('.switch button').forEach(b => b.addEventListener('click', () => setView(b.dataset.view)));
  window.addEventListener('resize', () => placeRail($('.switch button.on')));
  setTimeout(() => placeRail($('.switch button.on')), 60);

  /* --------------------------------------------------------------- canvas */
  const cv = $('#runfield');
  const ctx = cv.getContext('2d');
  let dpr = 1, W = 0, H = 0;
  function resize() {
    dpr = Math.min(devicePixelRatio || 1, 2);
    W = cv.clientWidth; H = cv.clientHeight;
    cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  window.addEventListener('resize', resize);
  setTimeout(resize, 30);

  const IDLE_GLYPHS = '的一次是没有在字符序列记忆门控训练预测概率隐状态模型学习网络输出输入误差梯度权重矩阵向量维度'.split('');
  const idle = [];
  for (let i = 0; i < 26; i++) {
    idle.push({ x: Math.random(), y: Math.random(), ch: IDLE_GLYPHS[Math.floor(Math.random() * IDLE_GLYPHS.length)],
      v: 0.004 + Math.random() * 0.012, a: 0.12 + Math.random() * 0.26, s: 16 + Math.random() * 34 });
  }

  function wrap(text, font, maxW) {
    ctx.font = font;
    const out = []; let line = '';
    for (const ch of text) {
      if (ch === '\n') { out.push(line); line = ''; continue; }
      const t = line + ch;
      if (ctx.measureText(t).width > maxW && line) { out.push(line); line = ch; }
      else line = t;
    }
    if (line) out.push(line);
    return out;
  }

  let t0 = performance.now();
  function frame(now) {
    const t = (now - t0) / 1000;
    ctx.clearRect(0, 0, W, H);

    /* faint measurement grid + slow scan line: gives the blur something to read */
    ctx.globalAlpha = S.revealed ? 0.16 : 0.07;
    ctx.strokeStyle = '#8fe3c2'; ctx.lineWidth = 1;
    for (let gx = 36; gx < W; gx += 72) {
      ctx.beginPath(); ctx.moveTo(gx, H * 0.06); ctx.lineTo(gx, H * 0.94); ctx.stroke();
    }
    ctx.globalAlpha = S.revealed ? 0.30 : 0.14;
    ctx.strokeStyle = '#e7a33e';
    const scan = ((t * 0.05) % 1) * H;
    ctx.beginPath(); ctx.moveTo(0, scan); ctx.lineTo(W, scan); ctx.stroke();

    /* idle drifting glyph field (always present, faint) */
    ctx.textAlign = 'left'; ctx.textBaseline = 'top';
    for (const g of idle) {
      g.y -= g.v; if (g.y < -0.06) { g.y = 1.06; g.x = Math.random(); g.ch = IDLE_GLYPHS[Math.floor(Math.random() * IDLE_GLYPHS.length)]; }
      ctx.globalAlpha = g.a * (S.revealed ? 0.85 : 1.25);
      ctx.fillStyle = '#8fe3c2';
      ctx.font = `${g.s}px ui-serif, Georgia, serif`;
      ctx.fillText(g.ch, g.x * W, g.y * H);
    }

    const has = S.trace.length > 0;
    ctx.globalAlpha = 1;
    if (!has) { requestAnimationFrame(frame); return; }

    /* ---- input / output ghost text (the run itself, blurred by CSS) ----
       sizes are deliberately large: the field is blurred hard, so the text has
       to survive the blur as soft glowing blocks instead of vanishing */
    const colW = Math.min(W * 0.52, 900);
    const x = W * 0.07, y = H * 0.14;
    const fSize = Math.min(46, Math.max(26, W * 0.032));
    const fLine = Math.round(fSize * 1.5);
    ctx.fillStyle = '#ece8de';
    ctx.globalAlpha = S.revealed ? 0.42 : 0.44;
    ctx.font = `500 ${fSize}px ui-serif, Georgia, "Songti SC", serif`;
    let yy = y;
    for (const line of wrap(S.prompt.replace(/\n/g, ' ⏎ '), ctx.font, colW)) { ctx.fillText(line, x, yy); yy += fLine; }
    yy += fLine * 0.5;
    ctx.globalAlpha = S.revealed ? 0.72 : 0.62;
    ctx.fillStyle = '#f4f0e6';
    for (const line of wrap(S.output, ctx.font, colW)) { ctx.fillText(line, x, yy); yy += fLine + 4; }

    /* ---- token spine on the right: char + probability bar ---- */
    const spineX = Math.max(W * 0.62, W - 380);
    const top = H * 0.18, stepY = Math.min(20, (H * 0.62) / 46);
    const offset = Math.floor((t * 1.1) % Math.max(1, S.trace.length));
    const rows = S.trace.slice(offset, offset + 44);
    rows.forEach((r, i) => {
      const ry = top + i * stepY;
      const a = 0.18 + r.p * 0.75;
      ctx.globalAlpha = a;
      ctx.fillStyle = '#e7a33e';
      ctx.font = `600 13px ui-monospace, Menlo, monospace`;
      ctx.fillText(r.ch === ' ' ? '␣' : r.ch, spineX, ry);
      const bw = Math.min(150, r.p * 220);
      ctx.globalAlpha = a * 0.8;
      ctx.fillStyle = '#8fe3c2';
      ctx.fillRect(spineX + 18, ry + 8, bw, 2);
      ctx.globalAlpha = a * 0.35;
      ctx.fillStyle = '#ece8de';
      ctx.fillRect(spineX + 18, ry + 8, 150, 1);
    });

    /* ---- gate waves at the bottom ---- */
    const gy = H * 0.84;
    if (S.gateAvg) {
      const gates = S.gateAvg;
      ['i', 'f', 'o'].forEach((g, gi) => {
        const v = gates[gi] ?? 0.5;
        const amp = 6 + v * 34;
        ctx.beginPath();
        for (let px = 0; px < W; px += 8) {
          const yy2 = gy + gi * 26 + Math.sin(px / (90 + gi * 30) + t * 1.6 + gi) * amp
            + Math.sin(px / 33 - t * 0.9) * amp * 0.22;
          px === 0 ? ctx.moveTo(px, yy2) : ctx.lineTo(px, yy2);
        }
        ctx.strokeStyle = gi === 1 ? 'rgba(236,232,222,.22)' : 'rgba(231,163,62,.30)';
        ctx.lineWidth = 1;
        ctx.globalAlpha = S.revealed ? 0.9 : 0.55;
        ctx.stroke();
      });
    }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);

  /* ---------------------------------------------------------------- chat */
  const thread = $('#thread');
  const msg = $('#msg');

  function addTurn(who, text, meta) {
    const el = document.createElement('div');
    el.className = 'turn ' + who;
    el.innerHTML = `<div class="who"><b>${who === 'user' ? 'YOU' : 'NETWORK'}</b><span>${meta?.stamp || new Date().toLocaleTimeString('en-GB')}</span></div>
      <div class="body"></div>`;
    el.querySelector('.body').textContent = text;
    if (meta?.chips) {
      const m = document.createElement('div');
      m.className = 'meta';
      m.innerHTML = meta.chips;
      el.appendChild(m);
    }
    thread.appendChild(el);
    el.scrollIntoView({ behavior: 'smooth', block: 'end' });
    return el;
  }

  let userHue = 0;
  async function send(text) {
    if (!text.trim() || S.busy) return;
    S.busy = true; $('#sendBtn').disabled = true;
    const empty = $('#empty'); if (empty) empty.remove();
    addTurn('user', text);
    S.lastQ = text;
    msg.value = ''; autoGrow();

    const pending = addTurn('assistant', 'reading your sequence', { stamp: 'inference' });
    pending.classList.add('thinking');

    try {
      const r = await fetch('/api/chat', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: text }),
      });
      if (!r.ok) throw new Error((await r.json()).detail || r.status);
      const d = await r.json();
      pending.classList.remove('thinking');
      pending.querySelector('.body').textContent = d.answer;
      S.lastA = d.answer;
      const chips = `<span>${d.lang.toUpperCase()}</span><span><b>${d.tokens}</b> chars</span><span><b>${d.latency_ms}</b> ms</span><span>match <b>${d.kb_score}</b></span><span>source <b>${(d.mode||'lstm').toUpperCase()}</b></span><span>${d.trace.length} steps</span>`;
      const m = document.createElement('div');
      m.className = 'meta'; m.innerHTML = chips;
      pending.appendChild(m);

      S.trace = d.trace; S.prompt = d.prompt; S.output = d.answer;
      S.gateAvg = avgGates(d.trace);
      updateTelemetry(d);
      if (S.revealed) fillInspector(d);
    } catch (e) {
      pending.classList.remove('thinking');
      pending.querySelector('.body').textContent = `引擎暂时没有响应（${e.message}）。免费实例唤醒需要几十秒，稍后再试一次。`;
    } finally {
      S.busy = false; $('#sendBtn').disabled = false;
    }
  }

  function avgGates(tr) {
    const g = tr.filter(x => x.gates);
    if (!g.length) return null;
    return [0, 1, 2].map(i => g.reduce((a, b) => a + b.gates[i], 0) / g.length);
  }

  function updateTelemetry(d) {
    $('#tToks').textContent = d.tokens;
    $('#tMs').textContent = d.latency_ms;
    const p = d.trace.reduce((a, b) => a + b.p, 0) / Math.max(1, d.trace.length);
    const e = d.trace.reduce((a, b) => a + b.ent, 0) / Math.max(1, d.trace.length);
    $('#tP').textContent = p.toFixed(3);
    $('#tEnt').textContent = e.toFixed(2);
    $('#tGen').textContent = (parseInt($('#tGen').textContent) || 0) + 1;
  }

  $('#chatForm').addEventListener('submit', ev => { ev.preventDefault(); send(msg.value); });
  msg.addEventListener('keydown', ev => {
    if (ev.key === 'Enter' && !ev.shiftKey) { ev.preventDefault(); send(msg.value); }
  });
  function autoGrow() { msg.style.height = 'auto'; msg.style.height = Math.min(160, msg.scrollHeight) + 'px'; }
  msg.addEventListener('input', autoGrow);
  $$('#empty .seeds button').forEach(b => b.addEventListener('click', () => send(b.dataset.seed)));

  /* ------------------------------------------------------------- inspector */
  function openInspector() {
    S.revealed = true;
    document.body.classList.add('revealed');
    $('#inspector').setAttribute('aria-hidden', 'false');
    $('#revealBtn').innerHTML = '<i class="led"></i>BACK TO CHAT';
    if (S.trace.length) fillInspector({ prompt: S.prompt, answer: S.output, trace: S.trace, tokens: S.output.length });
  }
  function closeInspector() {
    S.revealed = false;
    document.body.classList.remove('revealed');
    $('#inspector').setAttribute('aria-hidden', 'true');
    $('#revealBtn').innerHTML = '<i class="led"></i>REVEAL RUN';
  }
  $('#revealBtn').addEventListener('click', () => (S.revealed ? closeInspector() : openInspector()));
  $('#inspClose').addEventListener('click', closeInspector);
  document.addEventListener('keydown', e => { if (e.key === 'Escape' && S.revealed) closeInspector(); });

  function fillInspector(d) {
    $('#insPrompt').textContent = d.prompt;
    $('#insOutput').textContent = d.answer;
    const p = d.trace.reduce((a, b) => a + b.p, 0) / Math.max(1, d.trace.length);
    const e = d.trace.reduce((a, b) => a + b.ent, 0) / Math.max(1, d.trace.length);
    $('#insNums').innerHTML = `
      <div><dt>TOKENS</dt><dd>${d.trace.length}</dd></div>
      <div><dt>MEAN P</dt><dd>${p.toFixed(3)}</dd></div>
      <div><dt>ENTROPY</dt><dd>${e.toFixed(2)}</dd></div>
      <div><dt>VOCAB</dt><dd>${S.stats?.vocab_size ?? '—'}</dd></div>`;
    const g = avgGates(d.trace);
    $('#insGates').innerHTML = g ? [['INPUT i', g[0]], ['FORGET f', g[1]], ['OUTPUT o', g[2]]]
      .map(([n, v]) => `<div class="gate"><span>${n}</span><span class="track"><i style="width:${Math.round(v * 100)}%"></i></span><span class="v">${v.toFixed(2)}</span></div>`).join('')
      : '<div class="gate"><span>—</span></div>';
    $('#tokCount').textContent = `${d.trace.length} steps`;
    const rows = d.trace.map(r => `<div class="tok"><span class="idx">${String(r.i).padStart(3, '0')}</span>
      <span class="ch">${esc(r.ch === ' ' ? '␣' : r.ch)}</span>
      <span class="bar"><i style="width:${Math.max(2, Math.round(r.p * 100))}%"></i></span>
      <span class="p">${(r.p * 100).toFixed(1)}</span><span class="e">${r.ent.toFixed(1)}</span></div>`).join('');
    $('#insTokens').innerHTML = rows || '<div class="tok">no tokens</div>';
  }

  /* --------------------------------------------------------------- curve */
  function drawCurve(curve) {
    const svg = $('#lossCurve');
    if (!curve.length) { svg.innerHTML = ''; return; }
    const Wc = 600, Hc = 60, pad = 8;
    const vals = curve.flatMap(c => [c.train_loss, c.val_loss]);
    const hi = Math.max(...vals) * 1.05, lo = Math.min(...vals) * 0.95;
    const x = i => pad + (Wc - 2 * pad) * (i / (curve.length - 1 || 1));
    const y = v => Hc - pad - (Hc - 2 * pad) * ((v - lo) / Math.max(1e-6, hi - lo));
    const poly = (k, color, dash) => `<polyline fill="none" stroke="${color}" stroke-width="1" ${dash ? 'stroke-dasharray="3 3" opacity=".5"' : ''} points="${curve.map((c, i) => `${x(i)},${y(c[k])}`).join(' ')}"/>`;
    svg.innerHTML =
      `<line x1="0" y1="${y(lo)}" x2="${Wc}" y2="${y(lo)}" stroke="rgba(236,232,222,.08)"/>` +
      poly('train_loss', '#e7a33e', true) + poly('val_loss', '#8fe3c2', false);
    $('#curveNote').textContent = `${curve.length} checkpoints · best ${Math.min(...curve.map(c => c.val_loss))}`;
  }

  /* ---------------------------------------------------- training console */
  const TR = {queue: [], playing: false, pace: 1, steps: 0, hn: [], cn: [],
              done: null, answer: '', q: '', ac: null, ended: false, cells: null};

  const SEL = {
    tape: $('#tape'), map: $('#gateMap'), topk: $('#topk'), spark: $('#spark'),
    status: $('#liveStatus'), dot: $('#liveDot'), run: $('#runBtn'),
  };

  function setStatus(txt, live) {
    SEL.status.textContent = txt;
    SEL.dot.className = 'dot' + (live ? ' live' : '');
  }

  function resetTape() {
    SEL.tape.innerHTML = '';
    SEL.tape.scrollTop = 0;
    TR.steps = 0; TR.hn = []; TR.cn = []; TR.answer = ''; TR.done = null;
    $('#lbSteps').textContent = '0';
    $('#lbP').textContent = '—';
    $('#lbEnt').textContent = '—';
    $('#lbMs').textContent = '—';
    $('#tapeCount').textContent = '0 steps';
    $('#gateStep').textContent = 'step —';
    buildGateMap();
    SEL.topk.innerHTML = '<div class="tk"><b>—</b><span class="bar"></span><span class="p">—</span></div>';
    SEL.spark.innerHTML = '';
  }

  function buildGateMap() {
    const rows = [['1i', 'i'], ['1f', 'f'], ['1g', 'g'], ['1o', 'o'],
                  ['2i', 'i'], ['2f', 'f'], ['2g', 'g'], ['2o', 'o']];
    SEL.map.innerHTML = rows.map(([label, key]) => `
      <span class="gl">${label}</span>
      <span class="grow">${Array.from({ length: 16 }, () => `<i class="gc"></i>`).join('')}</span>`).join('');
    TR.cells = [...SEL.map.querySelectorAll('.gc')];
  }

  function paintGates(layers) {
    if (!TR.cells) buildGateMap();
    layers.forEach((L, li) => {
      ['i', 'f', 'g', 'o'].forEach((k, ki) => {
        const arr = L.u[ki];
        const base = (li * 4 + ki) * 16;
        arr.forEach((v, j) => {
          const a = Math.min(1, Math.abs(v));
          const c = k === 'g'
            ? (v >= 0 ? `rgba(233,166,63,${.05 + .85 * a})` : `rgba(143,227,194,${.05 + .85 * a})`)
            : `rgba(233,166,63,${.05 + .85 * a})`;
          TR.cells[base + j].style.background = c;
        });
      });
    });
  }

  // the net is extremely confident: runner-up probs are often 1e-6, so plain
  // one-decimal percentages would all read 0.0
  const fmtP = (p) => p >= 0.01 ? (p * 100).toFixed(1)
    : p >= 1e-4 ? (p * 100).toFixed(2) : p.toExponential(1);

  function paintTopK(top) {
    if (!top || !top.length) {
      SEL.topk.innerHTML = Array.from({ length: 6 }, () =>
        '<div class="tk"><b>·</b><span class="bar"></span><span class="p">—</span></div>').join('');
      return;
    }
    // runner-ups are often 1e-6, so the bar tracks the *logit gap* against the
    // winner, which is what actually decides the next character.
    const zt = top[0]?.[2] ?? 0;
    const lo = top[top.length - 1]?.[2] ?? zt - 1;
    const span = Math.max(zt - lo, 1e-3);
    SEL.topk.innerHTML = top.map(([ch, p, z]) => {
      const w = Math.max(2, 100 * (1 - (zt - z) / span));
      const gap = zt - z;
      return `<div class="tk"><b>${esc(ch === ' ' ? '␣' : ch)}</b>
        <span class="bar"><i style="width:${w}%"></i></span>
        <span class="p">${gap < 0.005 ? 'top' : '-' + gap.toFixed(2)}</span></div>`;
    }).join('');
  }

  function paintSpark() {
    const N = 140, h = 62;
    const xs = i => (i / Math.max(1, N - 1)) * 220;
    const line = (arr, color) => {
      if (arr.length < 2) return '';
      const hi = Math.max(...arr, 1e-3);
      return `<polyline fill="none" stroke="${color}" stroke-width="1.2" points="${arr.map((v, i) => `${xs(i).toFixed(1)},${(h - 4 - (v / hi) * (h - 8)).toFixed(1)}`).join(' ')}"/>`;
    };
    SEL.spark.innerHTML = line(TR.cn, 'rgba(143,227,194,.55)') + line(TR.hn, 'rgba(233,166,63,.9)');
  }

  function atBottom(el) { return el.scrollHeight - el.scrollTop - el.clientHeight < 60; }

  function addRow(ev) {
    const stick = atBottom(SEL.tape);
    const row = document.createElement('div');
    if (ev.t === 'enc') {
      row.className = 'srow enc';
      row.innerHTML = `<span class="n">${String(ev.i).padStart(3, '0')}</span>
        <span class="io"><i>in</i><b>${esc(ev.ch)}</b></span>
        <span class="bar"><i style="width:${Math.min(100, ((ev.layers[1]?.h ?? 0) / 12) * 100)}%;background:linear-gradient(90deg,rgba(233,166,63,.55),rgba(233,166,63,.3))"></i></span>
        <span class="p" style="color:var(--faint)">h ${(ev.layers[1]?.h ?? 0).toFixed(1)}</span>
        <span class="g">${['i', 'f', 'o'].map((k, j) => {
          const m = (ev.layers[1]?.mean || [0, 0, 0, 0])[j];
          return `<s style="height:${4 + m * 9}px;opacity:${.3 + m * .6}"></s>`;
        }).join('')}</span>`;
    } else {
      row.className = 'srow';
      const m = ev.layers[1]?.mean || [0, 0, 0, 0];
      row.innerHTML = `<span class="n">${String(ev.i).padStart(3, '0')}</span>
        <span class="io"><i>${esc(ev.pin)}</i><span style="color:var(--faint)">→</span><b>${esc(ev.ch === ' ' ? '␣' : ev.ch)}</b></span>
        <span class="bar"><i style="width:${Math.max(2, (ev.p / (ev.top?.[0]?.[1] || 1)) * 100)}%"></i></span>
        <span class="p">${(ev.p * 100).toFixed(1)}</span>
        <span class="g">${['i', 'f', 'o'].map((k, j) => `<s style="height:${4 + m[j] * 9}px;opacity:${.28 + m[j] * .7}"></s>`).join('')}</span>`;
    }
    SEL.tape.appendChild(row);
    if (SEL.tape.children.length > 240) SEL.tape.removeChild(SEL.tape.firstElementChild);
    if (stick) SEL.tape.scrollTop = SEL.tape.scrollHeight;
    return row;
  }

  function render(ev) {
    if (ev.t === 'meta') {
      setStatus(`RUNNING · ${ev.prompt.length} chars in prompt`, true);
      $('#tapeCount').textContent = `0 / ${ev.max_new} steps`;
      return;
    }
    if (ev.t === 'enc') { addRow(ev); return; }
    if (ev.t === 'gen') {
      TR.steps++;
      const row = addRow(ev);
      [...SEL.tape.querySelectorAll('.srow.hot')].forEach(r => r.classList.remove('hot'));
      row.classList.add('hot');
      paintGates(ev.layers);
      paintTopK(ev.top);
      TR.hn.push(ev.hn);
      TR.cn.push(ev.layers?.[1]?.c ?? 0);
      if (TR.hn.length > 160) { TR.hn.shift(); TR.cn.shift(); }
      paintSpark();
      $('#gateStep').textContent = `step ${String(ev.i).padStart(3, '0')}`;
      $('#lbSteps').textContent = TR.steps;
      $('#lbP').textContent = fmtP(ev.p);
      $('#lbEnt').textContent = ev.ent.toFixed(2);
      $('#tapeCount').textContent = `${TR.steps} steps`;
      return;
    }
    if (ev.t === 'done') {
      TR.done = ev;
      TR.answer = ev.text;
      setStatus(`DONE · ${ev.steps} steps · ${ev.ms ?? '—'} ms`, false);
      $('#lbMs').textContent = ev.ms ?? '—';
      $('#modelAnswer').innerHTML = `<span class="tag">MODEL OUTPUT · ${ev.steps} tok · ${ev.ms ?? '—'}ms</span>${esc(ev.text || '（空）')}`;
    }
  }

  /* stream from the server, play it back at the chosen pace */
  async function runStream(q) {
    if (!q) return;
    if (TR.ac) TR.ac.abort();
    TR.ac = new AbortController();
    resetTape();
    TR.queue = []; TR.playing = true; TR.ended = false;
    TR.q = q;
    SEL.run.disabled = true;
    $('#modelAnswer').innerHTML = '<span class="tag">MODEL OUTPUT</span><i style="color:var(--faint)">reading…</i>';
    setStatus('CONNECTING…', true);
    pump();
    try {
      const r = await fetch('/api/infer/stream', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: q }), signal: TR.ac.signal,
      });
      if (!r.ok || !r.body) throw new Error('http ' + r.status);
      const reader = r.body.getReader();
      const dec = new TextDecoder();
      let buf = '';
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        const parts = buf.split('\n');
        buf = parts.pop();
        for (const line of parts) {
          if (!line.trim()) continue;
          try { TR.queue.push(JSON.parse(line)); } catch (e) {}
        }
      }
      TR.ended = true;
    } catch (e) {
      if (e.name !== 'AbortError') {
        TR.ended = true;
        setStatus('ENGINE DID NOT ANSWER · 稍后重试', false);
        $('#modelAnswer').innerHTML = '<span class="tag">MODEL OUTPUT</span>引擎没有响应，免费实例唤醒需要几十秒';
      }
    } finally {
      SEL.run.disabled = false;
    }
  }

  function pump() {
    if (!TR.playing) return;
    const batch = TR.pace === 0 ? 8 : 1;
    for (let i = 0; i < batch; i++) {
      if (!TR.queue.length) break;
      render(TR.queue.shift());
    }
    if (!TR.queue.length && TR.ended) { TR.playing = false; return; }
    const gap = TR.pace === 0 ? 18 : Math.max(4, Math.round(20 / TR.pace));
    setTimeout(pump, gap);
  }

  buildGateMap();
  paintTopK([]);
  $('#tapeCount').textContent = '0 steps';

  $$('.lh-pace button').forEach(b => b.addEventListener('click', () => {
    $$('.lh-pace button').forEach(x => x.classList.remove('on'));
    b.classList.add('on');
    TR.pace = parseFloat(b.dataset.pace);
  }));

  SEL.run.addEventListener('click', () => runStream($('#liveQ').value.trim()));
  $('#liveQ').addEventListener('keydown', e => {
    if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) { e.preventDefault(); runStream($('#liveQ').value.trim()); }
  });
  $$('.seed-row button').forEach(b => b.addEventListener('click', () => {
    $('#liveQ').value = b.dataset.seed;
    runStream(b.dataset.seed);
  }));

  /* --------------------------------------------------------- user training */
  $('#correctA').addEventListener('input', e => {
    $('#corrLen').textContent = `${e.target.value.length} 字`;
  });

  $('#trainBtn').addEventListener('click', async () => {
    const q = ($('#liveQ').value || TR.q).trim();
    const a = $('#correctA').value.trim();
    if (!q) { $('#liveQ').focus(); return; }
    if (a.length < 6) { $('#correctA').focus(); return; }
    const btn = $('#trainBtn'); btn.disabled = true; btn.textContent = 'TRAINING…';
    try {
      const r = await fetch('/api/train/correct', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: q, correct_answer: a, model_answer: TR.answer }),
      });
      if (!r.ok) throw 0;
      const d = await r.json();
      const del = $('#delta'); del.classList.add('on');
      $('#dBefore').textContent = d.loss.before;
      $('#dAfter').textContent = d.loss.after;
      $('#dPpl').textContent = d.loss.chars;
      $('#updCount').textContent = `${d.total_corrections} updates`;
      $('#tUpd').textContent = d.total_corrections;
      if (S.stats) S.stats.corrections = d.total_corrections;
      $('#afterAnswer').innerHTML = `<span class="tag">AFTER TRAINING · ${d.latency_ms}ms</span>${esc(d.sample_answer)}`;
      $('#correctA').value = ''; $('#corrLen').textContent = '0 字';
      fetchHist();
      /* replay the same question so the change is visible, not asserted */
      runStream(q);
    } catch (e) {
      $('#afterAnswer').innerHTML = '<span class="tag">AFTER TRAINING</span>提交失败，请重试';
    } finally { btn.disabled = false; btn.textContent = '提交纠正 / TRAIN'; }
  });

  async function fetchHist() {
    try {
      const d = await (await fetch('/api/train/stats', { cache: 'no-store' })).json();
      const box = $('#hist');
      if (!d.corrections?.length) {
        box.innerHTML = '<div class="item"><span style="color:var(--faint)">尚无纠错记录 —— 每一次提交都会出现在这里</span><span></span></div>';
        return;
      }
      box.innerHTML = d.corrections.slice().reverse().slice(0, 12).map(c => `
        <div class="item"><q>${esc(c.question)}</q>
          <b>−${(c.loss_before - c.loss_after).toFixed(2)}<span style="color:var(--faint)"> loss</span></b>
          <span style="grid-column:1/-1;color:var(--faint)">${esc(c.correct).slice(0, 70)}</span></div>`).join('')
        + `<div class="item" style="border:0;color:var(--faint)"><span>共 ${d.total} 条 · 权重更新 ${d.updates} 次</span><span></span></div>`;
    } catch (e) {}
  }
  })();
