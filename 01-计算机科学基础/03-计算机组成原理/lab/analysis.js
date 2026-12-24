/* 试验台 v6–v8 的分析图：轮询与中断、缓存、流水线。
   缓存和流水线都直接使用 CPU.run 得到的真实执行轨迹。 */
(function () {
  "use strict";
  const { h } = V;

  /* ---------- 轮询 vs 中断（时间线） ---------- */
  function irq(host) {
    host = V.$(host);
    const KEYS = [23, 71], T = 100;
    const COLORS = { work: ["info", "有用的计算"], poll: ["fill", "轮询（问键盘）"], save: ["violet", "保存 / 恢复现场"], hand: ["hl", "处理按键"] };
    function plan(mode) {
      const seg = []; let lat = [];
      if (mode === "busy") {
        let t = 0;
        KEYS.forEach(k => { seg.push(["poll", t, k + 1]); seg.push(["hand", k + 1, k + 4]); lat.push(1); t = k + 4; });
        seg.push(["poll", t, T]);
      } else if (mode === "timer") {
        let t = 0; const pending = KEYS.slice();
        while (t < T) {
          const w = Math.min(t + 9, T); seg.push(["work", t, w]); t = w; if (t >= T) break;
          seg.push(["poll", t, t + 1]); t += 1;
          if (pending.length && pending[0] < t) { lat.push(t - pending[0]); pending.shift(); seg.push(["hand", t, t + 3]); t += 3; }
        }
      } else {
        let t = 0;
        KEYS.forEach(k => { seg.push(["work", t, k]); seg.push(["save", k, k + 1]); seg.push(["hand", k + 1, k + 4]); seg.push(["save", k + 4, k + 5]); lat.push(1); t = k + 5; });
        seg.push(["work", t, T]);
      }
      const work = seg.filter(s => s[0] === "work").reduce((a, s) => a + s[2] - s[1], 0);
      return { seg, lat, work };
    }
    const row = V.controls(host); row.style.borderTop = "0"; row.style.marginTop = "0"; row.style.paddingTop = "0";
    let mode = "busy";
    V.seg(row, [["busy", "一直轮询"], ["timer", "每 10 个单位问一次"], ["irq", "中断"]], mode, v => { mode = v; draw(); });
    const svg = V.svg(host, 900, 150);
    const lg = h("div", { class: "legend" });
    Object.values(COLORS).forEach(([c, t]) => lg.appendChild(h("span", {}, h("i", { style: `background:${c === "info" ? "var(--info-soft)" : c === "fill" ? "var(--surface-3)" : c === "violet" ? "var(--violet-soft)" : "var(--hl-soft)"};border-color:${c === "info" ? "var(--blue)" : c === "fill" ? "var(--border-strong)" : c === "violet" ? "var(--violet)" : "var(--hl)"}` }), t)));
    host.appendChild(lg);
    const out = h("div", { class: "step-text" });
    host.appendChild(out);
    const X = t => 110 + t * 7.6;
    function draw() {
      V.clear(svg);
      const g = V.g(svg), p = plan(mode);
      V.text(g, 100, 40, "键盘", "sm b", "end");
      V.text(g, 100, 96, "CPU", "sm b", "end");
      V.line(g, X(0), 40, X(T), 40, "thin");
      KEYS.forEach((k, i) => { V.text(g, X(k), 26, "▼", "hl"); V.text(g, X(k), 52, "按键 " + (i + 1), "xs mute"); });
      p.seg.forEach(([k, a, b]) => {
        V.rect(g, X(a), 80, X(b) - X(a), 32, COLORS[k][0], 2);
      });
      [0, 20, 40, 60, 80, 100].forEach(t => { V.line(g, X(t), 118, X(t), 122, "thin"); V.text(g, X(t), 134, t, "xs mute mono"); });
      V.text(g, X(T) + 22, 134, "时间", "xs mute", "start");
      const pct = Math.round(p.work / T * 100), lat = Math.max(...p.lat);
      out.innerHTML = (mode === "busy" ? "CPU 什么都不干，只是一遍遍读键盘端口。按键一来立刻响应，但 <b>有用计算占 0%</b>。"
        : mode === "timer" ? `CPU 大部分时间在计算，每 10 个单位停下来问一次。<b>有用计算占 ${pct}%</b>，但按键要等到下一次询问才被发现，<b>最长延迟 ${lat} 个单位</b>。问得越勤，延迟越小、浪费越多。`
        : `CPU 一直计算；按键时键盘发出<b>中断信号</b>。CPU 在当前指令结束后保存 PC 和寄存器，跳到中断处理程序，处理完再恢复现场、回到原来的位置。<b>有用计算占 ${pct}%</b>，<b>延迟约 ${lat} 个单位</b>。代价是保存 / 恢复现场的开销，以及硬件要多一条中断线。`);
    }
    draw();
    window.addEventListener("cs-theme", draw);
  }

  /* ---------- 缓存 ---------- */
  const CACHE_CFG = {
    none: { name: "无缓存" },
    dm4: { name: "直接映射 4 行 × 2 字", lines: 4, ways: 1, bw: 2 },
    dm4b4: { name: "直接映射 4 行 × 4 字", lines: 4, ways: 1, bw: 4 },
    sa4: { name: "2 路组相联 4 行 × 2 字", lines: 4, ways: 2, bw: 2 }
  };
  const HIT = 1, MISS = 10;
  function simCache(acc, cfg) {
    if (!cfg.lines) return acc.map(a => ({ a, hit: false, cyc: MISS }));
    const sets = cfg.lines / cfg.ways;
    const lines = V.range(cfg.lines).map(() => ({ v: false, tag: 0, blk: 0, used: 0 }));
    const res = [];
    acc.forEach((x, t) => {
      const blk = Math.floor(x.a / cfg.bw), set = blk % sets, tag = Math.floor(blk / sets);
      const ways = V.range(cfg.ways).map(w => set * cfg.ways + w);
      let k = ways.find(i => lines[i].v && lines[i].tag === tag), hit = k != null, ev = null;
      if (!hit) {
        k = ways.find(i => !lines[i].v);
        if (k == null) { k = ways.reduce((b, i) => (lines[i].used < lines[b].used ? i : b), ways[0]); ev = lines[k].blk; }
        lines[k] = { v: true, tag, blk, used: 0 };
      }
      lines[k].used = t + 1;
      res.push({ a: x, hit, blk, set, tag, line: k, ev, cyc: hit ? HIT : HIT + MISS, state: lines.map(l => Object.assign({}, l)) });
    });
    return res;
  }
  function cache(host, o) {
    host = V.$(host);
    let pid = o.programs[0], cfgId = "dm4";
    const row = V.controls(host); row.style.borderTop = "0"; row.style.marginTop = "0"; row.style.paddingTop = "0";
    V.select(row, "程序", o.programs.map(p => [p, CPU.PROGRAMS[p].title]), pid, v => { pid = v; rebuild(); });
    V.seg(row, Object.keys(CACHE_CFG).map(k => [k, CACHE_CFG[k].name]), cfgId, v => { cfgId = v; rebuild(); });
    const svg = V.svg(host, 960, 330);
    let res = [], base = [], st = null;
    const fmtA = a => a.toString(2).padStart(6, "0");
    function render(i) {
      V.clear(svg);
      const g = V.g(svg), cfg = CACHE_CFG[cfgId];
      // 访存序列
      V.text(g, 10, 14, `访存序列（共 ${res.length} 次；I = 取指，R = 读，W = 写）`, "sm b", "start");
      const per = 48, cs = 18;
      res.forEach((r, k) => {
        const x = 10 + (k % per) * (cs + 1.5), y = 26 + Math.floor(k / per) * (cs + 4);
        const cls = !cfg.lines || k > i ? "fill" : r.hit ? "ok" : "bad";   // 还没发生的访存不显示结果
        const rc = V.rect(g, x, y, cs, cs, k === i ? (cfg.lines ? (r.hit ? "ok" : "bad") : "hl") : cls, 3);
        if (k === i) rc.setAttribute("stroke-width", "3");
        if (k > i) rc.setAttribute("opacity", ".45");
        V.text(g, x + cs / 2, y + cs / 2, r.a.k, "xs mono" + (k > i ? " mute" : ""));
      });
      const r = res[i], ty = 26 + Math.ceil(res.length / per) * (cs + 4) + 18;
      if (!r) return;
      // 当前访存的地址拆分
      V.text(g, 10, ty, `第 ${i + 1} 次：${r.a.k === "I" ? "取指" : r.a.k === "R" ? "读数据" : "写数据"}，地址 ${r.a.a}`, "b", "start");
      if (cfg.lines) {
        const sets = cfg.lines / cfg.ways, ob = Math.log2(cfg.bw), ib = Math.log2(sets), tb = 6 - ob - ib, bits = fmtA(r.a.a);
        const parts = [["标记", bits.slice(0, tb), "violet"], ["索引", bits.slice(tb, tb + ib), "info"], ["偏移", bits.slice(tb + ib), "yellow"]].filter(p => p[1].length);
        let x = 10;
        parts.forEach(([nm, b, c]) => {
          const w = b.length * 16 + 16;
          V.rect(g, x, ty + 16, w, 28, c, 4); V.text(g, x + w / 2, ty + 30, b, "mono b");
          V.text(g, x + w / 2, ty + 56, nm + " " + parseInt(b, 2), "xs mute");
          x += w + 4;
        });
        V.text(g, x + 10, ty + 30, `→ 第 ${r.set} 组` + (r.hit ? "，标记相同：命中" : r.ev != null ? `，替换掉块 ${r.ev}（地址 ${r.ev * cfg.bw}–${r.ev * cfg.bw + cfg.bw - 1}）` : "，该行为空：缺失，从内存装入"), "sm " + (r.hit ? "ok" : "bad"), "start");
        // 缓存行
        const cx = 520, cy = ty - 8;
        V.text(g, cx, cy, "缓存内容", "sm b", "start");
        ["组", "路", "有效", "标记", "装着哪几个地址"].forEach((t, k) => V.text(g, cx + [0, 40, 80, 130, 190][k], cy + 20, t, "xs mute", "start"));
        r.state.forEach((l, k) => {
          const y = cy + 30 + k * 24, set = Math.floor(k / cfg.ways), way = k % cfg.ways;
          const on = k === r.line;
          V.rect(g, cx - 6, y, 430, 22, on ? (r.hit ? "ok" : "hl") : set % 2 ? "fill" : "", 3);
          V.text(g, cx, y + 11, way === 0 ? set : "", "sm mono", "start");
          V.text(g, cx + 40, y + 11, way, "sm mono", "start");
          V.text(g, cx + 80, y + 11, l.v ? 1 : 0, "sm mono", "start");
          V.text(g, cx + 130, y + 11, l.v ? l.tag : "–", "sm mono", "start");
          V.text(g, cx + 190, y + 11, l.v ? V.range(cfg.bw).map(j => l.blk * cfg.bw + j).join(", ") : "（空）", "sm mono" + (l.v ? "" : " mute"), "start");
        });
      } else V.text(g, 10, ty + 30, "没有缓存：每一次访存都要等内存（10 个周期）。", "sm mute", "start");
      // 统计（放在内容下方，画布高度随之调整）
      const contentBottom = cfg.lines ? Math.max(ty + 64, ty - 8 + 30 + cfg.lines * 24) : ty + 40;
      const upto = res.slice(0, i + 1), hits = upto.filter(x => x.hit).length, cyc = upto.reduce((a, x) => a + x.cyc, 0), cyc0 = (i + 1) * MISS;
      const all = res.reduce((a, x) => a + x.cyc, 0), allHits = res.filter(x => x.hit).length;
      const sy = contentBottom + 18;
      svg.setAttribute("viewBox", `0 0 960 ${sy + 32}`);
      V.text(g, 10, sy, cfg.lines ? `到目前为止：命中 ${hits} / ${i + 1}（${Math.round(hits / (i + 1) * 100)}%），访存耗时 ${cyc} 周期；没有缓存要 ${cyc0} 周期。` : `到目前为止：访存耗时 ${cyc} 周期。`, "sm", "start");
      V.text(g, 10, sy + 20, cfg.lines ? `整个程序：命中率 ${Math.round(allHits / res.length * 100)}%，平均每次访存 ${(all / res.length).toFixed(2)} 周期（无缓存 ${MISS}），总计 ${all} vs ${res.length * MISS} 周期。` : `整个程序：${res.length} 次访存 × ${MISS} = ${all} 周期。`, "sm b", "start");
    }
    function rebuild() {
      const run = CPU.run(CPU.PROGRAMS[pid].src, 6, []);
      res = simCache(run.acc, CACHE_CFG[cfgId]);
      const steps = res.map((r, k) => ({ k }));
      if (st) st.setSteps(steps, Math.min(st.index, steps.length - 1));
    }
    rebuild();
    st = V.stepper(host, { steps: res.map((r, k) => ({ k })), auto: 450, noText: true, render: (s, i) => render(i) });
    window.addEventListener("cs-theme", () => render(st.index));
  }

  /* ---------- 流水线 ---------- */
  function deps(d) {
    const R = i => "R" + i, m = d.e.m, op = d.op;
    const x = { dst: [], src: [], load: false, br: false, late: false };
    switch (op) {
      case 1: x.dst = [R(d.ra), "F"]; x.load = true; break;
      case 2: x.src = [R(d.ra)]; break;
      case 3: case 4: x.dst = [R(d.ra), "F"]; x.src = [R(d.ra)]; x.load = true; break;
      case 5: x.src = [R(d.ra)]; break;
      case 6: x.dst = [R(d.ra), "F"]; break;
      case 7: x.dst = m === "CMP" ? ["F"] : [R(d.ra), "F"]; x.src = m === "MOV" ? [R(d.rb)] : [R(d.ra), R(d.rb)]; break;
      case 8: x.dst = [R(d.ra), "F"]; x.src = [R(d.ra)]; break;
      case 9: x.src = m === "JMP" ? [] : ["F"]; x.br = true; break;
      case 10: x.dst = [R(d.ra), "F"]; x.src = [R(d.rb)]; x.load = true; break;
      case 11: x.src = [R(d.ra), R(d.rb)]; break;
      case 12: if (m === "PUSH") { x.src = [R(d.ra), "SP"]; x.dst = ["SP"]; } else { x.src = ["SP"]; x.dst = [R(d.ra), "F", "SP"]; x.load = true; } break;
      case 13: x.src = ["SP"]; x.dst = ["SP"]; x.br = true; break;
      case 14: x.src = ["SP"]; x.dst = ["SP"]; x.br = true; x.late = true; x.load = true; break;
    }
    return x;
  }
  function schedule(itr, fwd, pred, prog) {
    const last = {}; // 寄存器 → 最近写它的指令下标
    const S = [];
    let nextIF = 0;
    itr.forEach((t, i) => {
      const dp = deps(t.d);
      const IF = nextIF, ID = IF + 1;
      let EX = ID + 1, why = [];
      if (i > 0) EX = Math.max(EX, S[i - 1].EX + 1);
      dp.src.forEach(r => {
        const j = last[r]; if (j == null) return;
        const p = S[j];
        const need = fwd ? (p.load ? p.EX + 2 : p.EX + 1) : p.EX + 3;
        if (need > EX) { EX = need; why.push(r === "F" ? "标志" : r); }
      });
      const s = EX - (ID + 1);
      const MEM = EX + 1, WB = EX + 2;
      const rec = { i, t, IF, ID, EX, MEM, WB, stall: s, why: s ? why : [], load: dp.load };
      dp.dst.forEach(r => (last[r] = i));
      if (dp.br) {
        const resolve = dp.late ? MEM : EX;
        const taken = !!t.taken;
        if (pred === "stall") { nextIF = resolve + 1; rec.brWait = nextIF - (EX - 1); }
        else if (taken) {
          nextIF = resolve + 1;
          // 预测“不跳”：已经顺序取进来的错误指令
          rec.flush = V.range(resolve - EX + 2).map(k => ({ pc: t.pc + 1 + k, IF: EX - 1 + k }));
        } else nextIF = EX - 1;
        rec.taken = taken;
      } else nextIF = EX - 1;   // 下一条在本条进入 EX 时进入 ID
      S.push(rec);
    });
    return S;
  }
  function pipe(host, o) {
    host = V.$(host);
    let pid = o.programs[0], fwd = true, pred = "predict";
    const row = V.controls(host); row.style.borderTop = "0"; row.style.marginTop = "0"; row.style.paddingTop = "0";
    V.select(row, "程序", o.programs.map(p => [p, CPU.PROGRAMS[p].title]), pid, v => { pid = v; draw(); });
    V.seg(row, [[true, "有转发"], [false, "无转发"]], true, v => { fwd = v; draw(); });
    V.seg(row, [["predict", "预测不跳转"], ["stall", "遇到跳转就等"]], "predict", v => { pred = v; draw(); });
    const stage = h("div", { style: "overflow-x:auto" });
    host.appendChild(stage);
    const out = h("div", { class: "step-text" });
    host.appendChild(out);
    const lg = h("div", { class: "legend" });
    [["var(--surface-2)", "var(--border-strong)", "正常的流水级"], ["var(--hl-soft)", "var(--hl)", "停顿（气泡）"], ["var(--bad-soft)", "var(--bad)", "取错了、被作废的指令"]].forEach(([b, c, t]) => lg.appendChild(h("span", {}, h("i", { style: `background:${b};border-color:${c}` }), t)));
    host.appendChild(lg);
    function draw() {
      stage.innerHTML = "";
      const run = CPU.run(CPU.PROGRAMS[pid].src, 6, []);
      const S = schedule(run.itr, fwd, pred, run.prog);
      // 展示前若干条（含被作废的）
      const rows = [];
      for (const r of S) {
        rows.push({ kind: "ok", r });
        (r.flush || []).forEach(f => rows.push({ kind: "flush", f, by: r }));
        if (rows.length >= 16) break;
      }
      const shown = rows.slice(0, 16);
      const maxC = Math.max(...shown.map(x => x.kind === "ok" ? x.r.WB : x.f.IF + 1)) + 1;
      const LW = 170, CW = 30, RH = 22, W = LW + maxC * CW + 10, H = 26 + shown.length * RH + 6;
      const svg = V.svg(stage, W, H);
      svg.style.maxWidth = W + "px"; svg.style.minWidth = Math.min(W, 640) + "px";
      const g = V.g(svg);
      V.range(maxC).forEach(c => V.text(g, LW + c * CW + CW / 2, 10, c + 1, "xs mute mono"));
      shown.forEach((x, k) => {
        const y = 22 + k * RH;
        if (x.kind === "ok") {
          const r = x.r;
          V.text(g, 8, y + RH / 2, (r.t.asm).slice(0, 18), "sm mono", "start");
          const cell = (c, t, cls) => { V.rect(g, LW + c * CW + 1, y + 1, CW - 2, RH - 2, cls, 3); V.text(g, LW + c * CW + CW / 2, y + RH / 2, t, "xs mono"); };
          cell(r.IF, "IF", "fill"); cell(r.ID, "ID", "fill");
          V.range(r.stall).forEach(s => cell(r.ID + 1 + s, "··", "hl"));
          cell(r.EX, "EX", "fill"); cell(r.MEM, "MEM", "fill"); cell(r.WB, "WB", "fill");
        } else {
          const f = x.f;
          V.text(g, 8, y + RH / 2, CPU.disasm(run.prog.mem[f.pc] || 0, 6).slice(0, 18), "sm mono mute", "start");
          V.rect(g, LW + f.IF * CW + 1, y + 1, CW - 2, RH - 2, "bad", 3); V.text(g, LW + f.IF * CW + CW / 2, y + RH / 2, "IF", "xs mono");
          if (f.IF + 1 < maxC) { V.rect(g, LW + (f.IF + 1) * CW + 1, y + 1, CW - 2, RH - 2, "bad", 3); V.text(g, LW + (f.IF + 1) * CW + CW / 2, y + RH / 2, "✕", "xs bad"); }
        }
      });
      const n = S.length, total = S[n - 1].WB + 1, ideal = n + 4, stalls = S.reduce((a, r) => a + r.stall, 0);
      const flushes = S.reduce((a, r) => a + (r.flush ? r.flush.length : 0), 0), waits = S.reduce((a, r) => a + (r.brWait || 0), 0);
      const firstStall = S.find(r => r.stall), firstFlush = S.find(r => r.flush);
      out.innerHTML = `整个程序执行 <b>${n}</b> 条指令。不分级、一条做完再做下一条：${n} × 5 = <b>${n * 5}</b> 个周期；理想流水线：${n} + 4 = <b>${ideal}</b> 个周期；` +
        `这次实际 <b>${total}</b> 个周期（CPI = ${((total - 4) / n).toFixed(2)}）。其中数据冒险停顿 ${stalls} 个周期` +
        (pred === "predict" ? `，跳转预测错误作废 ${flushes} 条指令。` : `，等待跳转结果 ${waits} 个周期。`) +
        (firstStall ? `<br>例：<code>${firstStall.t.asm}</code> 要用的 ${firstStall.why.join("、")} 还没算好，等了 ${firstStall.stall} 个周期${fwd ? (firstStall.why.length ? "（前一条是访存指令，数据到 MEM 级结束才有）" : "") : "（没有转发，要等前一条写回寄存器）"}。` : "") +
        (firstFlush && pred === "predict" ? ` <code>${firstFlush.t.asm}</code> 在 EX 级才确定要跳，之前按顺序取进来的指令只好作废。` : "");
    }
    draw();
    window.addEventListener("cs-theme", draw);
  }

  window.LAB = { irq, cache, pipe, simCache, schedule };
})();
