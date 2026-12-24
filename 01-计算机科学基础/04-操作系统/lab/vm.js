/* 试验台：从 0 到 1 造虚拟内存
   物理内存 128 字节 = 8 个页框 × 16 字节（页框 0 归内核）；虚拟地址 8 位 = 16 页 × 16 字节。
   版本：v0 直接用物理地址 · v1 基址与界限 · v2 分页与页表 · v3 TLB · v4 缺页与按需调页 · v5 页面置换
   依赖 ../../assets/viz.js 提供的 V。 */
(function () {
  "use strict";
  const PS = 16, NF = 8, NP = 16, PM = 128, TLBN = 4;
  const hx = (v, n = 2) => "0x" + v.toString(16).toUpperCase().padStart(n, "0");
  const clone = o => JSON.parse(JSON.stringify(o));
  const KIND = { code: "代码", data: "数据", stack: "栈", heap: "堆" };

  /* ---------- 脚本 ---------- */
  function parse(src) {
    const ops = [], err = [];
    src.replace(/\r/g, "").split("\n").forEach((raw, i) => {
      const s = raw.replace(/;.*$/, "").trim();
      if (!s) return;
      const t = s.split(/\s+/);
      const num = x => (/^0x[0-9a-f]+$/i.test(x) ? parseInt(x, 16) : /^\d+$/.test(x) ? +x : NaN);
      if (/^exit$/i.test(t[0])) ops.push({ i, k: "exit", p: t[1] });
      else if (/^start$/i.test(t[0])) ops.push({ i, k: "start", p: t[1], size: num(t[2]) });
      else if (/^[A-C]$/.test(t[0]) && /^[RW]$/i.test(t[1])) {
        const va = num(t[2]), val = t[3] != null ? num(t[3]) : null;
        if (isNaN(va) || va < 0 || va > 255) err.push(`第 ${i + 1} 行：虚拟地址要在 0x00–0xFF 之间`);
        else if (/w/i.test(t[1]) && (val == null || isNaN(val) || val < 0 || val > 255)) err.push(`第 ${i + 1} 行：写操作要给出 0–255 的值`);
        else ops.push({ i, k: "acc", p: t[0], op: t[1].toUpperCase(), va, val, note: (raw.match(/;(.*)$/) || [, ""])[1].trim() });
      } else err.push(`第 ${i + 1} 行：看不懂“${s}”`);
    });
    return { ops, err: err[0] || null };
  }

  /* ---------- 初始状态 ---------- */
  // cfg.procs: { A: { regions: [{vpn, kind, w}], frames: {vpn: pfn}(v2/v3 预先装好), base, bound } }
  function init(cfg, ver) {
    const s = { mem: new Array(PM).fill(0), own: new Array(PM).fill(null), frames: new Array(NF).fill(null), pt: {}, swap: {}, file: {},
      tlb: [], cur: null, regs: {}, alive: {}, wrote: {}, cnt: { u: 0, m: 0, th: 0, tm: 0, pf: 0, dr: 0, dw: 0 }, t: 0, hand: 1, reads: [] };
    s.frames[0] = { kernel: true };
    for (let a = 0; a < PS; a++) { s.own[a] = "K"; s.mem[a] = [0x4F, 0x53][a % 2]; }
    Object.entries(cfg.procs).forEach(([p, pc]) => {
      s.alive[p] = true;
      if (ver <= 1) {
        if (pc.base != null) { s.regs[p] = { base: pc.base, bound: pc.bound }; for (let a = pc.base; a < pc.base + pc.bound; a++) s.own[a] = p; }
        return;
      }
      s.pt[p] = V.range(NP).map(() => ({ v: 0, p: 0, pfn: null, w: 0, d: 0, a: 0, kind: null, src: null }));
      (pc.regions || []).forEach(r => {
        const e = s.pt[p][r.vpn];
        Object.assign(e, { v: 1, w: r.w ? 1 : 0, kind: r.kind, src: r.kind === "code" ? "file" : "zero" });
        if (r.kind === "code") s.file[p + ":" + r.vpn] = V.range(PS).map(k => 20 + ((r.vpn * 5 + k * 3) % 16) * 4);   // 虚构的机器码，取两位数便于显示
        const f = pc.frames && pc.frames[r.vpn];
        if (f != null) load(s, p, r.vpn, f, true);
      });
    });
    (cfg.reserved || []).forEach(f => { s.frames[f] = { other: true }; });
    return s;
  }
  function load(s, p, vpn, f, quiet) {
    const e = s.pt[p][vpn], key = p + ":" + vpn;
    const data = e.src === "file" ? s.file[key].slice() : e.src === "swap" ? s.swap[key].slice() : new Array(PS).fill(0);
    for (let k = 0; k < PS; k++) s.mem[f * PS + k] = data[k];
    s.frames[f] = { p, vpn, t: s.t, last: s.t, ref: 1 };
    Object.assign(e, { p: 1, pfn: f, d: 0 });
  }

  /* ---------- 执行：生成逐步轨迹 ---------- */
  function run(cfg, ver, src, opt) {
    opt = Object.assign({ policy: "lru", asid: true }, opt || {});
    const P = parse(src);
    const s = init(cfg, ver);
    const steps = [{ s: clone(s), act: { ph: "init" }, text: cfg.intro || "准备就绪。点“下一步”开始执行第一条访存。" }];
    if (P.err) return { steps, err: P.err };
    const push = (act, text) => steps.push({ s: clone(s), act, text });
    const pg = (va) => [va >> 4, va & 15];
    let base = {};
    const kill = (p, why, act) => { s.alive[p] = false; push(Object.assign({ fault: "kill" }, act, base), why + ` <b class="bad">内核终止进程 ${p}</b>。`); };
    P.ops.forEach((o, n) => {
      base = { line: o.i, n };
      if (o.k === "acc") base.op = o.op;
      if (o.k === "exit") {
        s.alive[o.p] = false;
        if (ver <= 1 && s.regs[o.p]) { const r = s.regs[o.p]; for (let a = r.base; a < r.base + r.bound; a++) { s.own[a] = null; s.mem[a] = 0; } delete s.regs[o.p]; push(Object.assign({ ph: "exit", p: o.p, range: [r.base, r.base + r.bound - 1] }, base), `进程 ${o.p} 结束，释放物理内存 ${hx(r.base)}–${hx(r.base + r.bound - 1)}（${r.bound} 字节）。`); }
        else push(Object.assign({ ph: "exit", p: o.p }, base), `进程 ${o.p} 结束。`);
        return;
      }
      if (o.k === "start") {
        if (ver > 1) { push(base, "分页版本不需要 start 命令：进程的页在第一次访问时分配。"); return; }
        // 首次适应：找第一个足够大的连续空洞
        const holes = []; let a = 0;
        while (a < PM) { if (s.own[a] === null) { let b = a; while (b < PM && s.own[b] === null) b++; holes.push([a, b - a]); a = b; } else a++; }
        const free = holes.reduce((x, h) => x + h[1], 0), big = Math.max(0, ...holes.map(h => h[1]));
        const h = holes.find(h => h[1] >= o.size);
        if (!h) { push(Object.assign({ ph: "start", fail: true, holes, p: o.p }, base), `进程 ${o.p} 需要 <b>${o.size} 字节连续</b>的物理内存。空闲内存一共 ${free} 字节，但它们被分成了 ${holes.length} 块，最大的一块只有 ${big} 字节：<b class="bad">装不下</b>。这就是<b>外部碎片</b>。`); return; }
        s.regs[o.p] = { base: h[0], bound: o.size }; s.alive[o.p] = true;
        for (let k = h[0]; k < h[0] + o.size; k++) s.own[k] = o.p;
        push(Object.assign({ ph: "start", p: o.p, range: [h[0], h[0] + o.size - 1] }, base), `进程 ${o.p} 需要 ${o.size} 字节，放进从 ${hx(h[0])} 开始的空洞：基址 = ${hx(h[0])}，界限 = ${hx(o.size)}。`);
        return;
      }
      // ---- 一次访存 ----
      const { p, op, va, val } = o;
      if (!s.alive[p]) { push(Object.assign({ ph: "skip", p }, base), `进程 ${p} 已经不在运行，这一行跳过。`); return; }
      if (s.cur !== p) {
        const prev = s.cur; s.cur = p;
        if (prev) {
          let t = `<b>切换进程</b>：从 ${prev} 切换到 ${p}。`;
          if (ver === 1) t += `内核把 ${p} 的基址、界限装进 MMU 的两个寄存器。`;
          if (ver >= 2) t += `内核把页表基址寄存器改为指向 ${p} 的页表。`;
          if (ver >= 3) { if (opt.asid) t += "TLB 不用清空：每条记录都带着进程号（ASID），不会被别的进程误用。"; else { s.tlb = []; t += "TLB 全部清空，否则 " + p + " 会用到 " + prev + " 的翻译。"; } }
          push(Object.assign({ ph: "switch", p }, base), t);
        }
      }
      s.t++; s.cnt.u++;
      const W = op === "W", key = p + "@" + va;
      const [vpn, off] = pg(va);
      const what = `进程 ${p} ${W ? "向" : "读"}虚拟地址 <b>${hx(va)}</b>${W ? " 写入 " + val : ""}`;
      const finish = (pa, act) => {
        s.cnt.m++;
        let t;
        if (W) { s.mem[pa] = val; s.wrote[key] = val; t = `写入物理地址 <b>${hx(pa)}</b>：${val}。`; }
        else {
          const v = s.mem[pa], exp = s.wrote[key];
          s.reads.push({ p, va, v });
          t = `从物理地址 <b>${hx(pa)}</b> 读到 <b>${v}</b>。`;
          if (exp != null) t += v === exp ? ` <b class="ok">✓ 正是 ${p} 之前写进去的值</b>。` : ` <b class="bad">✗ ${p} 之前写的是 ${exp}，数据被别的进程改掉了！</b>`;
          act.got = v; act.bad = exp != null && v !== exp;
        }
        if (ver <= 1 && W && s.own[pa] === "K") { t += ` <b class="bad">这个地址属于操作系统：${p} 刚刚改写了内核的数据。</b>`; act.bad = true; }
        if (ver <= 1 && W && s.own[pa] && s.own[pa] !== p && s.own[pa] !== "K") t += ` 这个字节之前是进程 ${s.own[pa]} 写的。`;
        if (ver === 0 && W && s.own[pa] !== "K") s.own[pa] = p;
        push(Object.assign({ ph: "mem", pa, w: W }, act, base), t);
      };
      if (ver === 0) {
        push(Object.assign({ ph: "va", p, va }, base), `${what}。<br>没有任何翻译：虚拟地址就是物理地址。`);
        if (va >= PM) { push(Object.assign({ ph: "err", p }, base), `物理内存只有 ${PM} 字节，地址 ${hx(va)} 不存在。`); return; }
        finish(va, { p, va });
        return;
      }
      if (ver === 1) {
        const r = s.regs[p];
        push(Object.assign({ ph: "va", p, va }, base), `${what}。<br>MMU 先比较：${hx(va)} ${va < r.bound ? "<" : "≥"} 界限 ${hx(r.bound)}${va < r.bound ? "，没有越界" : ""}。`);
        if (va >= r.bound) { kill(p, `${hx(va)} 超出了 ${p} 的界限 ${hx(r.bound)}：<b>越界</b>，CPU 触发异常，控制权交给内核。`, { p, va, bb: "bad" }); return; }
        const pa = r.base + va;
        push(Object.assign({ ph: "xlate", p, va, pa, bb: "ok" }, base), `再相加：物理地址 = 基址 ${hx(r.base)} + ${hx(va)} = <b>${hx(pa)}</b>。`);
        finish(pa, { p, va });
        return;
      }
      // ---- 分页 ----
      const pt = s.pt[p];
      push(Object.assign({ ph: "va", p, va, vpn, off }, base), `${what}。<br>MMU 把地址拆成两半：高 4 位是<b>虚拟页号 VPN = ${vpn}</b>，低 4 位是<b>页内偏移 = ${off}</b>。`);
      let pfn = null, wok = null;
      if (ver >= 3) {
        const ti = s.tlb.findIndex(e => e.vpn === vpn && (!opt.asid || e.asid === p));
        if (ti >= 0) {
          s.cnt.th++; const e = s.tlb[ti]; e.last = s.t; pfn = e.pfn; wok = e.w;
          push(Object.assign({ ph: "tlb", p, va, vpn, off, tlb: ti, hit: true }, base), `查 TLB：<b class="ok">命中</b>，VPN ${vpn} → PFN ${pfn}。不用访问内存里的页表。`);
        } else { s.cnt.tm++; push(Object.assign({ ph: "tlb", p, va, vpn, off, hit: false }, base), `查 TLB：<b class="bad">未命中</b>，只好去内存里查页表。`); }
      }
      if (pfn == null) {
        // 页表遍历（可能缺页后重试）
        for (let tries = 0; tries < 2; tries++) {
          s.cnt.m++;
          const e = pt[vpn];
          push(Object.assign({ ph: "walk", p, va, vpn, off, pte: vpn, retry: tries > 0 }, base), (tries ? "<b>重新执行</b>这条访存，" : "") + `读 ${p} 的页表第 ${vpn} 项（这本身就是<b>一次访存</b>）：` +
            (e.v ? `有效${ver >= 4 ? "，" + (e.p ? "在内存" : "<b>不在内存</b>") : ""}${e.p ? "，PFN = " + e.pfn : ""}，${e.w ? "可写" : "只读"}。` : "<b>无效</b>，这一页不属于进程的任何区域。"));
          if (!e.v) { kill(p, `访问了没有分配的地址 ${hx(va)}：<b>段错误</b>（segmentation fault）。`, { p, va, vpn, pte: vpn }); return; }
          if (W && !e.w) { kill(p, `第 ${vpn} 页是${KIND[e.kind] || ""}页，只读，却要写入：<b>保护错误</b>。`, { p, va, vpn, pte: vpn }); return; }
          if (e.p) { pfn = e.pfn; wok = e.w; break; }
          if (ver < 4) { kill(p, "这一页没有装入内存，而这一版还不会按需调页。", { p, va, vpn, pte: vpn }); return; }
          // ---- 缺页处理 ----
          s.cnt.pf++;
          push(Object.assign({ ph: "pf", p, va, vpn, pte: vpn }, base), `<b class="bad">缺页异常</b>：这一页合法，但还不在物理内存里。CPU 停下这条访存，陷入内核的缺页处理程序。`);
          let f = s.frames.findIndex(x => x === null);
          if (f < 0) {
            if (ver < 5) { kill(p, "没有空闲页框了。这一版还不会腾出页框，只能报告内存不足。", { p, va }); return; }
            f = victim(s, opt.policy);
            const v = s.frames[f], ve = s.pt[v.p][v.vpn], vk = v.p + ":" + v.vpn;
            push(Object.assign({ ph: "victim", p, va, frame: f, vowner: v.p, vvpn: v.vpn }, base), `没有空闲页框。按<b>${{ fifo: "FIFO（最早装入）", lru: "LRU（最久没用）", clock: "时钟（第二次机会）" }[opt.policy]}</b>选中页框 ${f}，里面是 ${v.p} 的第 ${v.vpn} 页。`);
            if (ve.d) {
              s.swap[vk] = V.range(PS).map(k => s.mem[f * PS + k]); ve.src = "swap"; s.cnt.dw++;
              push(Object.assign({ ph: "wb", p, frame: f, disk: vk }, base), `这一页被改过（<b>脏</b>），磁盘上没有最新的副本：先把它<b>写回交换区</b>（磁盘写 1 次）。`);
            } else push(Object.assign({ ph: "drop", p, frame: f }, base), `这一页没被改过（干净），磁盘上${ve.src === "file" ? "的程序文件" : ve.src === "swap" ? "的交换区" : ""}${ve.src === "zero" ? "不需要保存：它全是 0，下次用时重新清零即可" : "已经有一样的副本"}，直接丢弃，不用写盘。`);
            Object.assign(ve, { p: 0, pfn: null, d: 0 });
            const had = s.tlb.findIndex(x => x.vpn === v.vpn && (x.asid === v.p || !opt.asid));
            if (had >= 0) s.tlb.splice(had, 1);
            s.frames[f] = null;
            push(Object.assign({ ph: "unmap", p, frame: f, vowner: v.p, vvpn: v.vpn }, base), `把 ${v.p} 第 ${v.vpn} 页的页表项改成“不在内存”${had >= 0 ? "，并删掉 TLB 里那条旧翻译" : ""}。页框 ${f} 空出来了。`);
          }
          const src = pt[vpn].src;
          if (src !== "zero") s.cnt.dr++;
          load(s, p, vpn, f);
          push(Object.assign({ ph: "load", p, frame: f, disk: src === "zero" ? null : p + ":" + vpn, src }, base),
            src === "file" ? `从磁盘上的<b>程序文件</b>读入这一页，放进页框 ${f}（磁盘读 1 次）。` : src === "swap" ? `从<b>交换区</b>读回这一页，放进页框 ${f}（磁盘读 1 次）。之前写进去的数据原样回来了。` : `这是第一次使用的${KIND[pt[vpn].kind]}页：分配页框 ${f} 并<b>清零</b>，不用读磁盘。`);
          push(Object.assign({ ph: "fix", p, pte: vpn, frame: f }, base), `更新页表项：在内存 = 1，PFN = ${f}。缺页处理结束，返回用户态。`);
        }
        if (ver >= 3) {
          let ti = s.tlb.length, replaced = null;
          if (ti >= TLBN) { ti = s.tlb.reduce((b, e, k) => (e.last < s.tlb[b].last ? k : b), 0); replaced = s.tlb[ti]; }
          s.tlb[ti] = { asid: p, vpn, pfn, w: wok, last: s.t };
          push(Object.assign({ ph: "fill", p, tlb: ti, vpn }, base), `把这条翻译存进 TLB${replaced ? `（TLB 满了，替换最久没用的一条：${replaced.asid} 的 VPN ${replaced.vpn}）` : ""}，下次访问同一页就不用查页表了。`);
        }
      }
      if (W && !wok) { kill(p, `第 ${vpn} 页只读，却要写入：<b>保护错误</b>。`, { p, va, vpn }); return; }
      const e = pt[vpn]; e.a = 1; if (W) e.d = 1;
      const fr = s.frames[pfn]; fr.last = s.t; fr.ref = 1;
      const pa = pfn * PS + off;
      push(Object.assign({ ph: "xlate", p, va, vpn, off, pa, frame: pfn }, base), `物理地址 = PFN ${pfn} × 16 + 偏移 ${off} = <b>${hx(pa)}</b>。`);
      finish(pa, { p, va, vpn, off, frame: pfn });
    });
    steps.push({ s: clone(s), act: { ph: "end" }, text: "脚本执行完毕。" + summary(s, ver) });
    return { steps, err: null };
  }
  function victim(s, policy) {
    const cand = s.frames.map((f, i) => (f && f.p ? i : -1)).filter(i => i >= 0);
    if (policy === "fifo") return cand.reduce((b, i) => (s.frames[i].t < s.frames[b].t ? i : b), cand[0]);
    if (policy === "lru") return cand.reduce((b, i) => (s.frames[i].last < s.frames[b].last ? i : b), cand[0]);
    // 时钟：指针转一圈，引用位为 1 的清零跳过
    for (let k = 0; k < 2 * NF + 2; k++) {
      const i = s.hand; s.hand = s.hand % (NF - 1) + 1;
      const f = s.frames[i]; if (!f || !f.p) continue;
      if (f.ref) f.ref = 0; else return i;
    }
    return cand[0];
  }
  function summary(s, ver) {
    const c = s.cnt;
    if (ver <= 1) return ` 共 ${c.u} 次访存。`;
    return ` 用户访存 ${c.u} 次，实际访问内存 ${c.m} 次（含页表）` + (ver >= 3 ? `，TLB 命中 ${c.th} 次 / 未命中 ${c.tm} 次` : "") + (ver >= 4 ? `，缺页 ${c.pf} 次，磁盘读 ${c.dr} 次、写 ${c.dw} 次` : "") + "。";
  }

  /* ---------- 渲染 ---------- */
  const PC = { A: "info", B: "violet", C: "yellow" };
  const W = 1000;
  function draw(svg, st, act, ver, cfg, opt) {
    V.clear(svg);
    const g = V.g(svg);
    act = act || {};
    const s = st;
    const p = act.p || s.cur || Object.keys(s.pt)[0];
    // ---------- 左：进程与地址 ----------
    const lx = 10;
    V.text(g, lx, 14, "CPU 发出的访存", "sm b", "start");
    V.rect(g, lx, 24, 270, 50, act.va != null ? (act.fault === "kill" ? "bad" : "hl") : "", 8);
    if (act.va != null) {
      V.text(g, lx + 12, 42, `进程 ${act.p}`, "sm b", "start");
      V.text(g, lx + 12, 62, `${act.op === "W" ? "写" : "读"} 虚拟地址 ${hx(act.va)}`, "b", "start");
    } else V.text(g, lx + 135, 49, act.ph === "switch" ? `切换到进程 ${act.p}` : act.ph === "start" ? `装入进程 ${act.p}` : act.ph === "exit" ? `进程 ${act.p} 结束` : "（等待）", "sm mute");
    // 当前进程
    const procs = Object.keys(s.alive);
    procs.forEach((q, k) => {
      const x = lx + k * 90, y = 84;
      V.rect(g, x, y, 84, 24, q === s.cur ? PC[q] : "fill", 12);
      V.text(g, x + 42, y + 12, `进程 ${q}${s.alive[q] ? (q === s.cur ? " · 运行" : "") : " · 结束"}`, "xs" + (s.alive[q] ? (q === s.cur ? " b" : "") : " mute"));
    });
    if (ver >= 2 && act.va != null) {
      // 地址拆分
      const bits = act.va.toString(2).padStart(8, "0"), y = 128;
      V.text(g, lx, y - 6, "虚拟地址的 8 位", "xs mute", "start");
      for (let k = 0; k < 8; k++) {
        const on = act.ph === "va";
        V.rect(g, lx + k * 24, y, 22, 24, k < 4 ? (on ? "violet" : "fill") : (on ? "yellow" : "fill"), 3);
        V.text(g, lx + k * 24 + 11, y + 12, bits[k], "sm mono");
      }
      V.text(g, lx + 47, y + 38, `VPN = ${act.vpn}`, "xs b violet");
      V.text(g, lx + 143, y + 38, `偏移 = ${act.off}`, "xs b");
      if (act.pa != null) V.text(g, lx + 200, y + 12, `→ ${hx(act.pa)}`, "sm mono b hl", "start");
    }
    if (ver <= 1 && act.va != null && ver === 1 && s.regs[act.p]) {
      const r = s.regs[act.p], y = 128;
      V.text(g, lx, y - 6, `MMU：${act.p} 的两个寄存器`, "xs mute", "start");
      V.box(g, lx, y, 128, 40, { cls: act.bb === "bad" ? "bad" : "", label: "界限 " + hx(r.bound), sub: `${hx(act.va)} ${act.va < r.bound ? "<" : "≥"} ${hx(r.bound)} ${act.va < r.bound ? "✓" : "✗"}`, labelCls: "sm b mono" });
      V.box(g, lx + 140, y, 128, 40, { cls: act.bb === "ok" ? "ok" : "", label: "基址 " + hx(r.base), sub: act.pa != null ? `+${hx(act.va)} = ${hx(act.pa)}` : "相加得到物理地址", labelCls: "sm b mono" });
    }
    if (ver === 0) {
      V.box(g, lx, 124, 270, 50, { cls: "ghost", label: "没有 MMU", sub: "程序给出的地址直接送到内存" });
      if (act.va != null) V.text(g, lx, 192, `物理地址 = 虚拟地址 = ${hx(act.va)}`, "sm b", "start");
    }
    // TLB
    if (ver >= 3) {
      const ty = 196;
      V.text(g, lx, ty, `TLB（${TLBN} 项${opt && opt.asid ? "，带进程号" : ""}）`, "sm b", "start");
      if (cfg && cfg.newMark && ver === 3) { V.rect(g, lx + 150, ty - 8, 24, 16, "hl", 8); V.text(g, lx + 162, ty, "新", "xs b hl"); }
      ["进程", "VPN", "PFN", "可写"].forEach((h, k) => V.text(g, lx + 14 + k * 64, ty + 18, h, "xs mute", "start"));
      for (let k = 0; k < TLBN; k++) {
        const e = s.tlb[k], y = ty + 26 + k * 22;
        const on = act.tlb === k;
        V.rect(g, lx, y, 270, 20, on ? (act.ph === "fill" ? "hl" : "ok") : "", 3);
        if (e) [e.asid, e.vpn, e.pfn, e.w ? "是" : "否"].forEach((v, j) => V.text(g, lx + 14 + j * 64, y + 10, v, "sm mono" + (j === 0 ? " b" : ""), "start"));
        else V.text(g, lx + 14, y + 10, "（空）", "xs mute", "start");
      }
      if (act.ph === "tlb" && !act.hit) V.text(g, lx + 135, ty + 26 + TLBN * 22 + 12, "未命中 → 查页表", "sm bad");
    }

    // ---------- 中：页表 / 寄存器 ----------
    const mx = 300;
    if (ver >= 2 && p && s.pt[p]) {
      const pt = s.pt[p], cols = ver >= 4 ? ["VPN", "有效", "在内存", "PFN", "可写", "脏"] : ["VPN", "有效", "PFN", "可写"];
      const cw = ver >= 4 ? 40 : 58;
      V.text(g, mx, 14, `进程 ${p} 的页表`, "sm b", "start");
      if (cfg && cfg.newMark && ver === 2) { V.rect(g, mx + 100, 6, 24, 16, "hl", 8); V.text(g, mx + 112, 14, "新", "xs b hl"); }
      const cx = j => mx + 8 + j * cw + (j ? cw / 2 - 4 : 0);
      cols.forEach((h, k) => V.text(g, cx(k), 32, h, "xs mute", k ? "middle" : "start"));
      pt.forEach((e, k) => {
        const y = 40 + k * 19;
        const on = act.pte === k;
        const cls = on ? (act.ph === "pf" || act.fault === "kill" ? "bad" : act.ph === "fix" ? "ok" : "hl") : e.v ? (e.p || ver < 4 ? "" : "fill") : "dim";
        V.rect(g, mx, y, cols.length * cw + 8, 17, cls, 3);
        const vals = ver >= 4 ? [k, e.v, e.v ? e.p : "", e.p ? e.pfn : "–", e.v ? e.w : "", e.v ? e.d : ""] : [k, e.v, e.p ? e.pfn : "–", e.v ? e.w : ""];
        vals.forEach((v, j) => V.text(g, cx(j), y + 9, v, "xs mono" + (j === 0 ? " b" : "") + (!e.v ? " mute" : ""), j ? "middle" : "start"));
        if (e.v && e.kind) V.text(g, mx + cols.length * cw + 14, y + 9, KIND[e.kind], "xs mute", "start");
      });
    } else if (ver === 1) {
      V.text(g, mx, 14, "每个进程的基址与界限", "sm b", "start");
      Object.entries(s.regs).forEach(([q, r], k) => {
        const y = 30 + k * 50;
        V.rect(g, mx, y, 240, 42, q === s.cur ? PC[q] : "fill", 6);
        V.text(g, mx + 12, y + 14, `进程 ${q}`, "sm b", "start");
        V.text(g, mx + 12, y + 31, `基址 ${hx(r.base)} · 界限 ${hx(r.bound)}（${r.bound} 字节）`, "xs", "start");
      });
      if (act.holes) {
        const y = 30 + Object.keys(s.regs).length * 50 + 10;
        V.text(g, mx, y + 10, "空闲的连续空洞：", "xs b", "start");
        act.holes.forEach((h, k) => V.text(g, mx, y + 28 + k * 16, `${hx(h[0])}–${hx(h[0] + h[1] - 1)}：${h[1]} 字节`, "xs mono bad", "start"));
      }
    }

    // ---------- 右：物理内存 ----------
    const px = 580, py = 30, RP = 28, RH = 24;            // 每行一个页框
    const bx = px + (ver >= 2 ? 130 : 48), cp = ver >= 2 ? 17 : 22, cw = cp - 2;   // 字节格子的起点、间距、宽度
    V.text(g, px, 14, `物理内存（${PM} 字节 = ${NF} 个页框 × ${PS} 字节${ver <= 1 ? "；0x00–0x0F 是内核" : ""}）`, "sm b", "start");
    for (let f = 0; f < NF; f++) {
      const y = py + f * RP;
      const fr = s.frames[f];
      let tag = "", tcls = "fill";
      if (ver >= 2) {
        if (fr && fr.kernel) { tag = "内核"; tcls = "fill"; }
        else if (fr && fr.other) { tag = "其他进程"; tcls = "dim"; }
        else if (fr) { tag = `${fr.p} · 页 ${fr.vpn}`; tcls = PC[fr.p]; }
        else tag = "空闲";
      }
      const on = act.frame === f;
      V.text(g, px + 2, y + RH / 2, ver >= 2 ? `页框 ${f}` : hx(f * PS), ver >= 2 ? "xs mute" : "xs mono mute", "start");
      if (ver >= 2) { V.rect(g, px + 46, y, 78, RH, on ? (act.ph === "victim" || act.ph === "wb" ? "bad" : "hl") : tcls, 4); V.text(g, px + 85, y + RH / 2, tag, "xs" + (fr && fr.p ? " b" : " mute")); }
      for (let k = 0; k < PS; k++) {
        const a = f * PS + k, v = s.mem[a];
        const own = ver <= 1 ? s.own[a] : fr && fr.kernel ? "K" : fr && fr.p ? fr.p : null;
        let cls = own === "K" ? "fill" : own ? PC[own] : "";
        if (ver >= 2 && fr && fr.other) cls = "dim";
        if (act.pa === a && act.ph === "mem") cls = act.bad ? "bad" : "hl";
        if (act.range && a >= act.range[0] && a <= act.range[1]) cls = act.ph === "exit" ? "dim" : "ok";
        const r = V.rect(g, bx + k * cp, y, cw, RH, cls, 2);
        const kern = own === "K" && v === [0x4F, 0x53][a % 2];   // 内核原来的内容不显示，被改写过才显示
        if (v && !kern && !(fr && fr.other)) V.text(g, bx + k * cp + cw / 2, y + RH / 2, String(v), "xs mono");
        const tt = V.s("title", {}, r); tt.textContent = `物理地址 ${hx(a)} = ${v}` + (own === "K" ? "（内核）" : own ? `（进程 ${own}）` : "");
      }
    }
    // 磁盘
    if (ver >= 4) {
      const dy = py + NF * RP + 16;
      V.text(g, px, dy, "磁盘", "sm b", "start");
      if (cfg && cfg.newMark && ver === 4) { V.rect(g, px + 36, dy - 8, 24, 16, "hl", 8); V.text(g, px + 48, dy, "新", "xs b hl"); }
      const items = Object.keys(s.file).map(k => ["程序文件", k]).concat(Object.keys(s.swap).map(k => ["交换区", k]));
      items.forEach(([where, k], j) => {
        const y = dy + 12 + j * 26;
        const on = act.disk === k && ((where === "交换区" && (act.ph === "wb" || (act.ph === "load" && act.src === "swap"))) || (where === "程序文件" && act.ph === "load" && act.src === "file"));
        const [q, vp] = k.split(":");
        V.rect(g, px, y, 124, 22, on ? "hl" : "fill", 4);
        V.text(g, px + 8, y + 11, `${where} · ${q} 页 ${vp}`, "xs" + (on ? " b" : ""), "start");
        const data = where === "交换区" ? s.swap[k] : s.file[k];
        data.forEach((v, m) => { V.rect(g, bx + m * cp, y, cw, 22, where === "交换区" ? PC[q] : "ghost", 2); if (v) V.text(g, bx + m * cp + cw / 2, y + 11, String(v), "xs mono" + (where === "交换区" ? "" : " mute")); });
      });
      if (!items.length) V.text(g, px, dy + 22, "（空）", "xs mute", "start");
    }
    // 连线：当前步骤从哪里到哪里
    const fy = f => py + f * RP + RH / 2;
    if (act.ph === "xlate" && act.frame != null && ver >= 2) V.arrow(g, mx + (ver >= 4 ? 240 : 232) + 46, 40 + act.vpn * 19 + 8, px + 44, fy(act.frame), { cls: "hl", curve: -10 });
    if (act.ph === "walk" && s.pt[act.p] && s.pt[act.p][act.vpn].p) V.arrow(g, mx + (ver >= 4 ? 240 : 232) + 46, 40 + act.vpn * 19 + 8, px + 44, fy(s.pt[act.p][act.vpn].pfn), { cls: "thin", dash: true, curve: -10 });
    if (ver >= 2 && (act.ph === "walk" || act.ph === "pf" || act.ph === "fix") && act.pte != null) V.arrow(g, lx + 270, 140, mx - 4, 40 + act.pte * 19 + 8, { cls: act.ph === "pf" ? "bad" : "hl" });
    if (ver === 0 && act.ph === "mem") V.arrow(g, lx + 270, 49, bx - 4, fy(Math.floor(act.pa / PS)), { cls: act.bad ? "bad" : "hl", curve: -14 });
    if (ver === 1 && act.ph === "mem") {
      const k = Object.keys(s.regs).indexOf(act.p);
      if (k >= 0) V.arrow(g, mx + 242, 30 + k * 50 + 21, bx - 4, fy(Math.floor(act.pa / PS)), { cls: act.bad ? "bad" : "hl", curve: -10 });
    }
  }

  /* ---------- 试验台组件 ---------- */
  function bench(host, o) {
    host = V.$(host);
    const ver = o.ver;
    let opt = Object.assign({ policy: "lru", asid: true }, o.opt || {});
    let presetIdx = 0, src = o.presets[0].src, cfg = o.presets[0].cfg, res = null, i = 0, timer = null;
    const row1 = V.controls(host); row1.style.borderTop = "0"; row1.style.marginTop = "0"; row1.style.paddingTop = "0";
    if (o.presets.length > 1) V.select(row1, "场景", o.presets.map((p, k) => [String(k), p.title]), "0", v => { presetIdx = +v; src = o.presets[presetIdx].src; cfg = o.presets[presetIdx].cfg; ta.value = src; build(); });
    else row1.appendChild(V.h("span", { class: "muted", style: "font-size:13.5px" }, "场景：" + o.presets[0].title));
    if (ver === 3) V.seg(row1, [[true, "TLB 带进程号"], [false, "切换进程时清空 TLB"]], true, v => { opt.asid = v; build(); });
    if (ver >= 5) V.seg(row1, [["fifo", "FIFO"], ["lru", "LRU"], ["clock", "时钟"]], opt.policy, v => { opt.policy = v; build(); });
    row1.appendChild(V.h("span", { class: "grow" }));
    const bEdit = V.button(row1, "✎ 改脚本", () => { ed.hidden = !ed.hidden; bEdit.classList.toggle("on", !ed.hidden); });
    const grid = V.h("div", { class: "lab-grid vm" });
    host.appendChild(grid);
    const stage = V.h("div", { class: "lab-stage" }), side = V.h("div", { class: "lab-side" });
    grid.append(stage, side);
    const svg = V.svg(stage, W, 420);
    const listing = V.h("div", { class: "lab-listing" }), stats = V.h("div", { class: "lab-stats" });
    side.append(listing, stats);
    const row2 = V.controls(host);
    V.button(row2, "⟲ 复位", () => { stop(); go(0); });
    const bPrev = V.button(row2, "◀ 上一步", () => { stop(); go(i - 1); });
    const bPlay = V.button(row2, "▶ 播放", () => (timer ? stop() : play()), "primary");
    const bNext = V.button(row2, "下一步 ▶", () => { stop(); go(i + 1); });
    const bAcc = V.button(row2, "完成这次访存 ⏭", () => {
      stop();
      const S = res.steps, L = S.length, same = (a, b) => S[a].act.n != null && S[a].act.n === S[b].act.n;
      let k = i;
      if (k + 1 < L && same(k + 1, k)) { while (k + 1 < L && same(k + 1, k)) k++; }
      else { k = Math.min(i + 1, L - 1); while (k + 1 < L && same(k + 1, k)) k++; }
      go(k);
    });
    const count = V.h("span", { class: "step-count" });
    row2.appendChild(count);
    const txt = V.stepText(host);
    const ed = V.h("div", { class: "lab-editor", hidden: "" });
    const ta = V.h("textarea", { spellcheck: "false", rows: "10" }); ta.value = src;
    const edRow = V.h("div", { class: "viz-controls" }), msg = V.h("span", { class: "lab-msg" });
    ed.append(ta, edRow);
    V.button(edRow, "重新运行", () => { src = ta.value; build(true); }, "primary");
    V.button(edRow, "恢复原脚本", () => { src = o.presets[presetIdx].src; ta.value = src; build(); });
    edRow.appendChild(msg);
    edRow.appendChild(V.h("span", { class: "muted", style: "font-size:12.5px" }, "格式：A R 0x24 读 · A W 0x24 11 写 · exit A · start C 64；分号后是注释"));
    host.appendChild(ed);
    let rows = [];
    function build(fromEd) {
      stop();
      res = run(cfg, ver, src, opt);
      msg.textContent = res.err ? "✗ " + res.err : fromEd ? "✓ 已重新运行" : "";
      msg.className = "lab-msg " + (res.err ? "bad" : "ok");
      listing.innerHTML = ""; rows = [];
      listing.appendChild(V.h("div", { class: "lr head", style: "grid-template-columns:22px 1fr" }, V.h("span", {}, "#"), V.h("span", {}, "访存脚本")));
      src.replace(/\r/g, "").split("\n").forEach((raw, li) => {
        const code = raw.replace(/;.*$/, "").trim(), cm = (raw.match(/;(.*)$/) || [, ""])[1].trim();
        if (!code && !cm) return;
        const r = V.h("div", { class: "lr " + (code ? "k-code" : "k-cmt"), style: "grid-template-columns:22px 1fr" }, V.h("span", {}, code ? String(li + 1) : ""), V.h("span", { style: "white-space:normal" }, code || cm));
        if (code && cm) { r.lastChild.appendChild(V.h("small", { style: "display:block;font:11.5px/1.4 var(--font);color:var(--text-3)" }, cm)); }
        r._line = li; listing.appendChild(r); rows.push(r);
      });
      go(0);
    }
    function go(k) {
      i = V.clamp(k, 0, res.steps.length - 1);
      const st = res.steps[i];
      draw(svg, st.s, st.act, ver, { newMark: o.newMark !== false }, opt);
      // 画布高度：有磁盘时更高
      const nDisk = ver >= 4 ? Object.keys(st.s.file).length + Object.keys(st.s.swap).length : 0;
      svg.setAttribute("viewBox", `0 0 ${W} ${Math.max(ver >= 2 ? 352 : 262, ver >= 4 ? 30 + NF * 28 + 28 + Math.max(1, nDisk) * 26 : 0) + 6}`);
      txt.innerHTML = st.text;
      rows.forEach(r => { r.classList.toggle("cur", st.act.line === r._line); });
      const c = st.s.cnt;
      stats.innerHTML = ver <= 1 ? `<span>访存 <b>${c.u}</b></span>` :
        `<span>用户访存 <b>${c.u}</b></span><span>实际访问内存 <b>${c.m}</b></span>` + (ver >= 3 ? `<span>TLB 命中 <b>${c.th}</b> / 未命中 <b>${c.tm}</b></span>` : "") + (ver >= 4 ? `<span>缺页 <b>${c.pf}</b></span><span>磁盘读 <b>${c.dr}</b> 写 <b>${c.dw}</b></span>` : "");
      count.textContent = (i + 1) + " / " + res.steps.length;
      bPrev.disabled = i === 0; bNext.disabled = bAcc.disabled = i >= res.steps.length - 1;
      if (i >= res.steps.length - 1 && timer) stop();
    }
    function play() { if (i >= res.steps.length - 1) go(0); bPlay.textContent = "❚❚ 暂停"; timer = setInterval(() => go(i + 1), 900); }
    function stop() { clearInterval(timer); timer = null; bPlay.textContent = "▶ 播放"; }
    window.addEventListener("cs-theme", () => go(i));
    build();
    return { go, get res() { return res; } };
  }

  window.VM = { run, bench, parse, init, PS, NF, NP, PM, hx };
})();
