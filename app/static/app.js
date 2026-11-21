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
      $('#archText').textContent = d.arch || '';
      drawCurve(d.curve || []);
      fetch('/api/corpus').then(r => r.json()).then(c => {
        $('#cz').textContent = `${c.zh?.count ?? 0} 篇 · ${fmt(c.zh?.chars)}字`;
        $('#ce').textContent = `${c.en?.count ?? 0} 篇 · ${fmt(c.en?.chars)}ch`;
        $('#cd').textContent = `${c.dialog?.count ?? 0} 组`;
        $('#cs').textContent = fmt((c.zh?.chars || 0) + (c.en?.chars || 0) + (c.dialog?.chars || 0));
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
    const Wc = 600, Hc = 120, pad = 14;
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

  /* ------------------------------------------------------------- training */
  $('#trainQ').addEventListener('keydown', e => { if (e.key === 'Enter') askModel(); });
  $('#askBtn').addEventListener('click', askModel);

  async function askModel() {
    const q = $('#trainQ').value.trim();
    if (!q) { $('#trainQ').focus(); return; }
    $('#askBtn').disabled = true;
    $('#modelAnswer').innerHTML = '<span class="tag">MODEL OUTPUT</span><i style="color:var(--faint)">reading your sequence…</i>';
    try {
      const r = await fetch('/api/chat', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: q, max_new: 150 }),
      });
      if (!r.ok) throw 0;
      const d = await r.json();
      S.lastQ = q; S.lastA = d.answer;
      $('#modelAnswer').innerHTML = `<span class="tag">MODEL OUTPUT · ${d.latency_ms}ms · ${d.tokens} tok</span>${esc(d.answer)}`;
      S.trace = d.trace; S.prompt = d.prompt; S.output = d.answer; S.gateAvg = avgGates(d.trace);
      updateTelemetry(d);
    } catch (e) {
      $('#modelAnswer').innerHTML = '<span class="tag">MODEL OUTPUT</span>引擎没有响应，请稍后重试';
    } finally { $('#askBtn').disabled = false; }
  }

  $('#correctA').addEventListener('input', e => {
    $('#corrLen').textContent = `${e.target.value.length} 字`;
  });

  $('#trainBtn').addEventListener('click', async () => {
    const q = $('#trainQ').value.trim();
    const a = $('#correctA').value.trim();
    if (!q) { $('#trainQ').focus(); return; }
    if (a.length < 6) { $('#correctA').focus(); return; }
    const btn = $('#trainBtn'); btn.disabled = true; btn.textContent = 'TRAINING…';
    try {
      const r = await fetch('/api/train/correct', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: q, correct_answer: a, model_answer: S.lastA }),
      });
      if (!r.ok) throw 0;
      const d = await r.json();
      const del = $('#delta'); del.classList.add('on');
      $('#dBefore').textContent = d.loss.before;
      $('#dAfter').textContent = d.loss.after;
      $('#dPpl').textContent = d.loss.chars;
      $('#afterAnswer').innerHTML = `<span class="tag">AFTER TRAINING · ${d.latency_ms}ms</span>${esc(d.sample_answer)}`;
      $('#correctA').value = ''; $('#corrLen').textContent = '0 字';
      if (S.stats) S.stats.corrections = d.total_corrections;
      $('#updCount').textContent = `${d.total_corrections} updates`;
      $('#tUpd').textContent = d.total_corrections;
      fetchHist();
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
