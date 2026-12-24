/* 虚拟内存试验台的补充图：置换算法对比（Belady 异常）、两级页表遍历、页表大小计算。 */
(function () {
  "use strict";
  const { h } = V;
  const hx = VM.hx;

  /* ---------- 置换算法：缺页次数 vs 页框数 ---------- */
  function faults(ref, n, pol) {
    let mem = [], f = 0;
    const last = {}, first = {};
    ref.forEach((p, t) => {
      if (mem.includes(p)) { last[p] = t; return; }
      f++;
      if (mem.length < n) mem.push(p);
      else {
        let v;
        if (pol === "fifo") v = mem.reduce((b, q) => (first[q] < first[b] ? q : b), mem[0]);
        else if (pol === "lru") v = mem.reduce((b, q) => (last[q] < last[b] ? q : b), mem[0]);
        else { // OPT：将来最晚才用到（或再也不用）的那页
          const nxt = q => { const k = ref.indexOf(q, t + 1); return k < 0 ? Infinity : k; };
          v = mem.reduce((b, q) => (nxt(q) > nxt(b) ? q : b), mem[0]);
        }
        mem[mem.indexOf(v)] = p;
      }
      first[p] = t; last[p] = t;
    });
    return f;
  }
  function belady(host) {
    host = V.$(host);
    const row = V.controls(host); row.style.borderTop = "0"; row.style.marginTop = "0"; row.style.paddingTop = "0";
    let ref = "1 2 3 4 1 2 5 1 2 3 4 5";
    const inp = V.input(row, "页面访问序列", ref, v => { ref = v; draw(); }, { style: "width:260px" });
    V.button(row, "经典序列", () => { inp.value = ref = "1 2 3 4 1 2 5 1 2 3 4 5"; draw(); });
    V.button(row, "有循环的序列", () => { inp.value = ref = "1 2 3 4 5 1 2 3 4 5 1 2 3 4 5"; draw(); });
    V.button(row, "局部性强的序列", () => { inp.value = ref = "1 2 1 3 1 2 1 4 1 2 1 3 5 1 2 1"; draw(); });
    const ch = V.chart(host, { w: 760, h: 280, x: { min: 1, max: 7, label: "页框数", name: "页框数", ticks: [1, 2, 3, 4, 5, 6, 7], fmt: v => v }, y: { min: 0, max: 16, label: "缺页次数", fmt: v => Math.round(v) }, series: [] });
    const out = h("div", { class: "step-text" });
    host.appendChild(out);
    function draw() {
      const r = ref.trim().split(/[\s,]+/).filter(Boolean);
      if (!r.length) return;
      const ns = [1, 2, 3, 4, 5, 6, 7];
      const S = [["fifo", "FIFO", 2], ["lru", "LRU", 1], ["opt", "OPT（最优）", 3]].map(([k, name, slot]) => ({ name, slot, dash: k === "opt", pts: ns.map(n => [n, faults(r, n, k)]), marks: ns.map(n => [n, faults(r, n, k)]) }));
      const ymax = Math.ceil(Math.max(4, ...S[0].pts.map(p => p[1])) / 2) * 2 + 2;
      ch.rescale(null, { max: ymax, ticks: V.range(ymax / 2 + 1).map(k => k * 2) });
      ch.update(S);
      const anom = ns.slice(1).filter(n => faults(r, n, "fifo") > faults(r, n - 1, "fifo"));
      const distinct = new Set(r).size;
      out.innerHTML = `序列共 ${r.length} 次访问、${distinct} 个不同的页。页框数 ≥ ${distinct} 时，三种算法都只剩第一次访问时的 ${distinct} 次缺失。` +
        (anom.length ? ` <b class="bad">注意 FIFO：页框从 ${anom[0] - 1} 个加到 ${anom[0]} 个，缺页反而从 ${faults(r, anom[0] - 1, "fifo")} 次增加到 ${faults(r, anom[0], "fifo")} 次</b>。这就是 <b>Belady 异常</b>：FIFO 只看“谁先来”，不看“谁常用”。LRU 和 OPT 不会出现这种情况。` : " 这个序列上没有出现 Belady 异常。") +
        ` OPT 需要知道将来的访问，实际做不到，只用来衡量其他算法离最优还有多远。`;
    }
    draw();
  }

  /* ---------- 两级页表遍历（8 位地址：2 位一级索引 | 2 位二级索引 | 4 位偏移） ---------- */
  function walk2(host) {
    host = V.$(host);
    // 进程 A 使用虚拟页 0、2（代码与数据，都在一级第 0 项之下）和 15（栈，在一级第 3 项之下）
    const L1 = [{ t: "T0" }, null, null, { t: "T3" }];
    const L2 = { T0: [{ pfn: 3 }, null, { pfn: 6 }, null], T3: [null, null, null, { pfn: 1 }] };
    const where = { L1: 2, T0: 5, T3: 4 };   // 页表本身也放在页框里
    const row = V.controls(host); row.style.borderTop = "0"; row.style.marginTop = "0"; row.style.paddingTop = "0";
    let va = 0x24;
    V.seg(row, [[0x24, "0x24（数据）"], [0xF8, "0xF8（栈）"], [0x05, "0x05（代码）"], [0x80, "0x80（未分配）"]], va, v => { va = v; st.setSteps(steps(), 0); });
    const svg = V.svg(host, 980, 272);
    function steps() {
      const i1 = va >> 6, i2 = (va >> 4) & 3, off = va & 15;
      const s = [{ k: 0, text: `虚拟地址 ${hx(va)} = <code>${va.toString(2).padStart(8, "0")}</code>，拆成三段：一级索引 ${i1}、二级索引 ${i2}、页内偏移 ${off}。` },
        { k: 1, text: `页表基址寄存器指向一级页表（在页框 ${where.L1}）。读它的第 ${i1} 项——<b>第 1 次访存</b>。` + (L1[i1] ? `这一项有效，指向二级页表 ${L1[i1].t}（在页框 ${where[L1[i1].t]}）。` : ` <b class="bad">这一项无效</b>：地址空间的这一整段（4 个虚拟页）都没有分配，连二级页表都不存在。→ 段错误。`) }];
      if (L1[i1]) {
        const e = L2[L1[i1].t][i2];
        s.push({ k: 2, text: `读二级页表 ${L1[i1].t} 的第 ${i2} 项——<b>第 2 次访存</b>。` + (e ? `得到 PFN = ${e.pfn}。` : `<b class="bad">无效</b>：这一页没有分配。→ 段错误。`) });
        if (e) s.push({ k: 3, text: `物理地址 = PFN ${e.pfn} × 16 + ${off} = <b>${hx(e.pfn * 16 + off)}</b>，再访问它——<b>第 3 次访存</b>。翻译花了 2 次，比单级页表多 1 次，这正是 TLB 更重要的原因。` });
      }
      return s;
    }
    function render(S, k) {
      V.clear(svg);
      const g = V.g(svg);
      const i1 = va >> 6, i2 = (va >> 4) & 3, off = va & 15, bits = va.toString(2).padStart(8, "0");
      // 地址
      V.text(g, 10, 16, "虚拟地址", "sm b", "start");
      [[0, 2, "violet", "一级 " + i1], [2, 2, "info", "二级 " + i2], [4, 4, "yellow", "偏移 " + off]].forEach(([a, n, c, t]) => {
        for (let j = 0; j < n; j++) { V.rect(g, 10 + (a + j) * 26, 26, 24, 26, c, 3); V.text(g, 22 + (a + j) * 26, 39, bits[a + j], "mono"); }
        V.text(g, 10 + a * 26 + n * 13, 66, t, "xs b");
      });
      // 一级页表
      const x1 = 250, x2 = 480, x3 = 730;
      V.text(g, x1, 16, `一级页表（页框 ${where.L1}）`, "sm b", "start");
      L1.forEach((e, j) => {
        const on = S.k >= 1 && j === i1;
        V.rect(g, x1, 26 + j * 30, 160, 26, on ? (e ? "hl" : "bad") : e ? "" : "dim", 4);
        V.text(g, x1 + 10, 39 + j * 30, j, "sm mono b", "start");
        V.text(g, x1 + 34, 39 + j * 30, e ? `→ 二级表 ${e.t}` : "无效", "sm" + (e ? "" : " mute"), "start");
      });
      V.text(g, x1, 160, "只有第 0、3 项有效：中间两段", "xs mute", "start");
      V.text(g, x1, 175, "地址空间没用，不分配二级表", "xs mute", "start");
      // 二级页表
      let y = 26;
      ["T0", "T3"].forEach(t => {
        V.text(g, x2, y - 10 + (t === "T0" ? 0 : 0), `二级页表 ${t}（页框 ${where[t]}）`, "sm b", "start");
        L2[t].forEach((e, j) => {
          const on = S.k >= 2 && L1[i1] && L1[i1].t === t && j === i2;
          V.rect(g, x2, y + j * 26, 160, 22, on ? (e ? "hl" : "bad") : e ? "" : "dim", 4);
          V.text(g, x2 + 10, y + 11 + j * 26, j, "sm mono b", "start");
          V.text(g, x2 + 34, y + 11 + j * 26, e ? `PFN ${e.pfn}` : "无效", "sm" + (e ? "" : " mute"), "start");
        });
        y += 4 * 26 + 30;
      });
      // 物理地址
      if (S.k >= 3) {
        const e = L2[L1[i1].t][i2];
        V.box(g, x3, 60, 220, 60, { cls: "ok", label: `物理地址 ${hx(e.pfn * 16 + off)}`, sub: `页框 ${e.pfn} 的第 ${off} 个字节` });
      }
      // 连线
      if (S.k >= 1) V.arrow(g, 220, 40, x1 - 4, 39 + i1 * 30, { cls: L1[i1] ? "hl" : "bad" });
      if (S.k >= 2 && L1[i1]) { const ty = L1[i1].t === "T0" ? 26 : 26 + 4 * 26 + 30; V.arrow(g, x1 + 162, 39 + i1 * 30, x2 - 4, ty + 11 + i2 * 26, { cls: L2[L1[i1].t][i2] ? "hl" : "bad", curve: -12 }); }
      if (S.k >= 3) { const ty = L1[i1].t === "T0" ? 26 : 26 + 4 * 26 + 30; V.arrow(g, x2 + 162, ty + 11 + i2 * 26, x3 - 4, 90, { cls: "hl" }); }
      // 统计
      V.text(g, 10, 110, "页表一共多大？", "sm b", "start");
      V.text(g, 10, 134, "单级：16 项，用没用到都要分配", "xs", "start");
      V.text(g, 10, 154, "两级：一级 4 项 + 两张二级表", "xs", "start");
      V.text(g, 10, 172, "× 4 项 = 12 项", "xs", "start");
      V.text(g, 10, 196, "地址空间越大、越稀疏，省得越多", "xs mute", "start");
    }
    const st = V.stepper(host, { steps: steps(), render, auto: 1400 });
    window.addEventListener("cs-theme", () => st.go(st.index));
  }

  /* ---------- 页表有多大 ---------- */
  function sizes(host) {
    host = V.$(host);
    const row = V.controls(host); row.style.borderTop = "0"; row.style.marginTop = "0"; row.style.paddingTop = "0";
    let arch = "32", heap = 64;
    V.seg(row, [["32", "32 位：两级（10 | 10 | 12）"], ["48", "64 位：四级（9 | 9 | 9 | 9 | 12）"]], arch, v => { arch = v; draw(); });
    V.slider(row, "堆大小", 1, 2048, heap, 1, v => { heap = v; draw(); }, v => v + " MB");
    const out = h("div");
    host.appendChild(out);
    const nf = x => (Number.isInteger(x) || x >= 10 ? Math.round(x) : x.toFixed(1));
    const fmt = b => b >= 2 ** 30 ? nf(b / 2 ** 30) + " GB" : b >= 2 ** 20 ? nf(b / 2 ** 20) + " MB" : Math.round(b / 1024) + " KB";
    function draw() {
      out.innerHTML = "";
      const MB = 2 ** 20;
      // 进程：代码 4 MB（低地址）、堆 heap MB（紧随其后）、栈 8 MB（地址空间顶端）
      if (arch === "32") {
        const flat = 2 ** 20 * 4;
        const per = 4 * MB; // 每张二级表覆盖 4 MB
        const lo = Math.ceil((4 + heap) * MB / per), hi = Math.ceil(8 * MB / per);
        const n2 = Math.min(1024, lo + hi);
        const two = 4096 + n2 * 4096;
        V.table(out, ["方案", "要分配的页表", "大小"], [
          ["单级页表", "2<sup>20</sup> 项 × 4 字节", "<b>" + fmt(flat) + "</b>"],
          ["两级页表", `1 张一级表 + ${n2} 张二级表，每张 4 KB`, "<b>" + fmt(two) + "</b>"]
        ], { caption: `32 位地址、4 KB 页；进程用了代码 4 MB + 堆 ${heap} MB + 栈 8 MB` });
      } else {
        const flat = 2 ** 36 * 8;
        // 四级：每张表 512 项 × 8 B = 4 KB；L1 每张覆盖 2 MB，L2 覆盖 1 GB，L3 覆盖 512 GB
        const r1 = (4 + heap) * MB, r2 = 8 * MB;
        const pt = Math.ceil(r1 / (2 * MB)) + Math.ceil(r2 / (2 * MB));
        const pd = Math.ceil(r1 / 2 ** 30) + 1;
        const pdpt = 2, pml4 = 1;
        const four = (pt + pd + pdpt + pml4) * 4096;
        V.table(out, ["方案", "要分配的页表", "大小"], [
          ["单级页表", "2<sup>36</sup> 项 × 8 字节", "<b>" + fmt(flat) + "</b>"],
          ["四级页表", `${pml4} + ${pdpt} + ${pd} + ${pt} 张表，每张 4 KB`, "<b>" + fmt(four) + "</b>"]
        ], { caption: `48 位地址、4 KB 页；进程用了代码 4 MB + 堆 ${heap} MB + 栈 8 MB` });
      }
      out.appendChild(h("div", { class: "step-text" }, arch === "32" ? "单级页表的大小只取决于地址空间有多大，和进程用了多少无关；多级页表只为用到的区域分配下一级表，大小跟着实际用量走。代价是每多一级，翻译就多一次访存。" : "48 位地址空间如果用单级页表，每个进程要 512 GB，根本放不下。x86-64 和 ARMv8 都用四级页表（较新的 CPU 支持五级），一次 TLB 缺失最多要访问 4 次内存，所以处理器还会缓存中间几级的页表项。"));
    }
    draw();
  }

  window.VMX = { belady, walk2, sizes, faults };
})();
