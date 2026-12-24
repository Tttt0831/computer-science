/* 试验台：从 0 到 1 造一台计算机
   一个 16 位字长、64 个字内存的教学机。同一个引擎按“版本”开放部件：
   v0 手动 · v1 存储程序 · v2 寄存器组 · v3 跳转与标志 · v4 间接寻址 · v5 栈与调用 · v6 内存映射设备
   v7 缓存、v8 流水线是对同一程序执行轨迹的分析（见 lab.html）。
   依赖 ../../assets/viz.js 提供的 V。 */
(function () {
  "use strict";
  const N = 64, KBD = 48, SCR = 56, SP0 = 48, LIMIT = 3000;
  const wrap16 = x => { x = ((x % 65536) + 65536) % 65536; return x >= 32768 ? x - 65536 : x; };
  const hex4 = w => ((w & 0xFFFF) >>> 0).toString(16).toUpperCase().padStart(4, "0");
  const s8 = x => (x & 0x80 ? (x & 0xFF) - 256 : x & 0xFF);

  const VERS = [
    { v: 0, name: "手动计算器", key: "内存 · ALU" },
    { v: 1, name: "存储程序", key: "PC · IR · 控制器" },
    { v: 2, name: "寄存器组", key: "R0–R3" },
    { v: 3, name: "跳转与标志", key: "标志 Z/N" },
    { v: 4, name: "间接寻址", key: "地址加法器" },
    { v: 5, name: "栈与调用", key: "栈指针 SP" },
    { v: 6, name: "设备", key: "屏幕 · 键盘" },
    { v: 7, name: "缓存", key: "4 行缓存" },
    { v: 8, name: "流水线", key: "五级流水" }
  ];

  /* ---------------- 指令集 ----------------
     机器字 16 位：操作码 4 | ra 2 | rb 2 | imm 8 */
  const ISA = [
    { m: "HALT", op: 0, v: 1, f: "", d: "停机" },
    { m: "LOAD", op: 1, v: 1, f: "r,[a]", d: "寄存器 ← 内存[a]" },
    { m: "STORE", op: 2, v: 1, f: "r,[a]", d: "内存[a] ← 寄存器" },
    { m: "ADD", op: 3, v: 1, f: "r,[a]", d: "寄存器 ← 寄存器 + 内存[a]" },
    { m: "SUB", op: 4, v: 1, f: "r,[a]", d: "寄存器 ← 寄存器 − 内存[a]" },
    { m: "OUT", op: 5, v: 1, f: "r", d: "把寄存器的值送到输出" },
    { m: "LDI", op: 6, v: 2, f: "r,#i", d: "寄存器 ← 立即数（−128…127）" },
    { m: "MOV", op: 7, fn: 0, v: 2, f: "r,r", d: "rd ← rs" },
    { m: "ADD", op: 7, fn: 1, v: 2, f: "r,r", d: "rd ← rd + rs" },
    { m: "SUB", op: 7, fn: 2, v: 2, f: "r,r", d: "rd ← rd − rs" },
    { m: "CMP", op: 7, fn: 3, v: 3, f: "r,r", d: "按 rd − rs 设置 Z/N，不写回" },
    { m: "ADDI", op: 8, v: 3, f: "r,#i", d: "寄存器 ← 寄存器 + 立即数" },
    { m: "JMP", op: 9, c: 0, v: 3, f: "a", d: "无条件跳到 a" },
    { m: "JZ", op: 9, c: 1, v: 3, f: "a", d: "Z=1（结果为 0）时跳" },
    { m: "JNZ", op: 9, c: 2, v: 3, f: "a", d: "Z=0（结果非 0）时跳" },
    { m: "JN", op: 9, c: 3, v: 3, f: "a", d: "N=1（结果为负）时跳" },
    { m: "LDR", op: 10, v: 4, f: "r,[r+o]", d: "rd ← 内存[rs + 偏移]" },
    { m: "STR", op: 11, v: 4, f: "r,[r+o]", d: "内存[rb + 偏移] ← ra" },
    { m: "PUSH", op: 12, fn: 0, v: 5, f: "r", d: "SP ← SP−1；内存[SP] ← 寄存器" },
    { m: "POP", op: 12, fn: 1, v: 5, f: "r", d: "寄存器 ← 内存[SP]；SP ← SP+1" },
    { m: "CALL", op: 13, v: 5, f: "a", d: "压入返回地址，跳到 a" },
    { m: "RET", op: 14, v: 5, f: "", d: "弹出返回地址到 PC" },
    { m: "NOP", op: 15, v: 1, f: "", d: "什么也不做" }
  ];
  const enc = (op, ra, rb, imm) => wrap16((op << 12) | ((ra & 3) << 10) | ((rb & 3) << 8) | (imm & 0xFF));

  function decode(word) {
    const w = word & 0xFFFF, op = w >> 12, ra = (w >> 10) & 3, rb = (w >> 8) & 3, imm = w & 0xFF;
    let e = null;
    if (op === 0) e = w === 0 ? ISA[0] : null;
    else if (op === 7) e = ISA.find(x => x.op === 7 && x.fn === (imm & 3));
    else if (op === 9) e = ISA.find(x => x.op === 9 && x.c === ra);
    else if (op === 12) e = ISA.find(x => x.op === 12 && x.fn === (imm & 1));
    else e = ISA.find(x => x.op === op);
    return { w, op, ra, rb, imm, simm: s8(imm), e };
  }
  function disasm(word, ver) {
    const d = decode(word);
    if (!d.e) return "（不是指令）";
    const R = i => (ver <= 1 ? "A" : "R" + i), m = d.e.m;
    switch (d.e.f) {
      case "": return m;
      case "r,[a]": return ver <= 1 ? `${m} [${d.imm}]` : `${m} R${d.ra}, [${d.imm}]`;
      case "r": return ver <= 1 ? m : `${m} R${d.ra}`;
      case "r,#i": return `${m} ${R(d.ra)}, #${d.simm}`;
      case "r,r": return `${m} R${d.ra}, R${d.rb}`;
      case "a": return `${m} ${d.imm}`;
      case "r,[r+o]": return `${m} R${d.ra}, [R${d.rb}${d.simm ? (d.simm > 0 ? "+" : "") + d.simm : ""}]`;
    }
    return m;
  }

  /* ---------------- 汇编器 ---------------- */
  function assemble(src, ver) {
    const lines = src.replace(/\r/g, "").split("\n");
    const labels = {}, items = [];
    let pc = 0, err = null;
    const fail = (i, msg) => { if (!err) err = `第 ${i + 1} 行：${msg}`; };
    const splitOps = s => s.split(",").map(x => x.trim()).filter(x => x !== "");
    // 第一遍：地址与标签
    lines.forEach((raw, i) => {
      let s = raw.replace(/;.*$/, "");
      const it = { i, raw, addr: null, kind: "blank" };
      const lm = s.match(/^\s*([A-Za-z_]\w*)\s*:/);
      if (lm) {
        if (labels[lm[1]] != null) fail(i, `标签 ${lm[1]} 重复定义`);
        labels[lm[1]] = pc; s = s.slice(lm[0].length); it.label = lm[1];
      }
      s = s.trim();
      if (!s) { it.addr = it.label ? pc : null; items.push(it); return; }
      const mm = s.match(/^(\.?[A-Za-z]+)\s*(.*)$/);
      if (!mm) { fail(i, "看不懂这一行"); items.push(it); return; }
      it.mn = mm[1].toUpperCase(); it.ops = splitOps(mm[2]);
      if (it.mn === ".ORG") { const v = +it.ops[0]; if (!(v >= 0 && v < N)) fail(i, ".org 的地址要在 0–63 之间"); else pc = v; it.addr = pc; items.push(it); return; }
      it.addr = pc;
      if (it.mn === ".WORD") { it.kind = "data"; it.n = Math.max(1, it.ops.length); pc += it.n; }
      else { it.kind = "code"; pc += 1; }
      if (pc > N) fail(i, "程序超出了 64 个字的内存");
      items.push(it);
    });
    const val = (tok, i) => {
      tok = tok.trim();
      const m = tok.match(/^([A-Za-z_]\w*)?\s*([+-]\s*\d+)?$/i);
      if (/^[+-]?\d+$/.test(tok)) return parseInt(tok, 10);
      if (/^0b[01]+$/i.test(tok)) return parseInt(tok.slice(2), 2);
      if (/^[+-]?0x[0-9a-f]+$/i.test(tok)) return (tok[0] === "-" ? -1 : 1) * parseInt(tok.replace(/^[+-]/, ""), 16);
      if (m && m[1]) {
        if (labels[m[1]] == null) { fail(i, `找不到标签 ${m[1]}`); return 0; }
        return labels[m[1]] + (m[2] ? parseInt(m[2].replace(/\s/g, ""), 10) : 0);
      }
      fail(i, `看不懂 “${tok}”`); return 0;
    };
    const isReg = t => /^([Rr][0-3]|A)$/.test(t);   // A（大写）是 R0 的别名；小写 a 留给标签
    const regNo = t => (t === "A" ? 0 : +t[1]);
    const mem = new Array(N).fill(0), lineOf = {};
    let end = 0;
    // 第二遍：编码
    items.forEach(it => {
      if (it.kind === "data") {
        (it.ops.length ? it.ops : ["0"]).forEach((t, k) => { mem[it.addr + k] = wrap16(val(t, it.i)); lineOf[it.addr + k] = it.i; });
        end = Math.max(end, it.addr + it.n);
        return;
      }
      if (it.kind !== "code") return;
      const i = it.i, ops = it.ops, mn = it.mn;
      lineOf[it.addr] = i; end = Math.max(end, it.addr + 1);
      const cands = ISA.filter(x => x.m === mn);
      if (!cands.length) { fail(i, `没有 ${mn} 这条指令`); return; }
      const kinds = ops.map(t => isReg(t) ? "r" : /^#/.test(t) ? "#" : /^\[\s*([Rr][0-3]|A)\s*([+-].*)?\]$/.test(t) ? "[r]" : /^\[.*\]$/.test(t) ? "[a]" : "a");
      const sig = kinds.join(",");
      const want = { "": [""], "r,[a]": ["r,[a]", "[a]"], "r": ["r", ""], "r,#i": ["r,#"], "r,r": ["r,r"], "a": ["a"], "r,[r+o]": ["r,[r]"] };
      const e = cands.find(x => want[x.f].includes(sig));
      if (!e) { fail(i, `${mn} 的操作数写法不对（${ISA.filter(x => x.m === mn).map(x => x.f || "无操作数").join(" 或 ")}）`); return; }
      if (e.v > ver) { fail(i, `${mn}${e.f === "r,r" ? "（寄存器之间）" : ""} 是 v${e.v} 才加入的指令，这台 v${ver} 机器还没有它`); return; }
      let ra = 0, rb = 0, imm = 0;
      const R = t => { const n = regNo(t); if (ver <= 1 && n !== 0) fail(i, "v1 只有一个累加器 A"); return n; };
      switch (e.f) {
        case "r,[a]": { const t = sig === "[a]" ? ops[0] : ops[1]; if (sig !== "[a]") ra = R(ops[0]); imm = val(t.slice(1, -1), i); if (imm < 0 || imm >= N) fail(i, `地址 ${imm} 超出 0–63`); break; }
        case "r": ra = ops.length ? R(ops[0]) : 0; if (e.op === 12) imm = e.fn; break;
        case "r,#i": ra = R(ops[0]); imm = val(ops[1].slice(1), i); if (imm < -128 || imm > 127) fail(i, `立即数 ${imm} 超出 −128…127`); break;
        case "r,r": ra = R(ops[0]); rb = R(ops[1]); imm = e.fn; break;
        case "a": imm = val(ops[0], i); if (imm < 0 || imm >= N) fail(i, `地址 ${imm} 超出 0–63`); if (e.op === 9) ra = e.c; break;
        case "r,[r+o]": {
          ra = R(ops[0]);
          const mm = ops[1].match(/^\[\s*([Rr][0-3]|A)\s*(?:([+-])\s*(.+))?\]$/);
          rb = regNo(mm[1]); imm = mm[3] ? val(mm[3], i) * (mm[2] === "-" ? -1 : 1) : 0;
          if (imm < -128 || imm > 127) fail(i, "偏移超出 −128…127");
          break;
        }
      }
      mem[it.addr] = enc(e.op, ra, rb, imm);
    });
    return { err, mem, labels, items, lineOf, end, src, ver, lines };
  }

  /* ---------------- 执行引擎 ---------------- */
  function snap(m) {
    return { pc: m.pc, cur: m.cur, ir: m.ir, r: m.r.slice(), sp: m.sp, z: m.z, n: m.n, mem: m.mem.slice(), out: m.out.slice(),
      kq: m.kq.slice(), halted: m.halted, err: m.err, ni: m.ni, cnt: Object.assign({}, m.cnt), wait: m.wait };
  }
  function Trace(prog, ver, events) {
    const m = { ver, mem: prog.mem.slice(), pc: 0, cur: null, ir: 0, r: [0, 0, 0, 0], sp: SP0, z: 0, n: 0, out: [], kq: [],
      halted: false, err: null, ni: 0, cnt: { i: 0, r: 0, w: 0 }, acc: [], itr: [], end: prog.end, wait: false };
    const ev = (events || []).slice();
    const steps = [{ s: snap(m), act: { ph: "init" }, text: "程序已经装入内存，PC = 0。点“下一步”开始：控制器会从 PC 指向的地址取出第一条指令。" }];
    let done = false;
    const deliver = () => { while (ev.length && ev[0].t < steps.length) m.kq.push(ev.shift().v); };
    const push = (act, text) => { deliver(); steps.push({ s: snap(m), act, text }); };
    function more() {
      if (done) return false;
      deliver();
      execInstr(m, push);
      if (m.halted || m.err) done = true;
      else if (m.ni >= LIMIT) { done = true; steps[steps.length - 1].text += `<br>（已执行 ${LIMIT} 条指令，达到观察上限，模拟停止。）`; }
      return true;
    }
    return {
      steps, m,
      ensure(i) { while (steps.length <= i && more()); return Math.min(i, steps.length - 1); },
      all() { while (more()); return steps.length - 1; },
      get done() { return done; }
    };
  }
  // 一次性完整运行，返回访存与指令轨迹（供缓存 / 流水线分析）
  function run(src, ver, events) {
    const p = assemble(src, ver);
    if (p.err) return { err: p.err };
    const t = Trace(p, ver, events); t.all();
    return { prog: p, acc: t.m.acc, itr: t.m.itr, out: t.m.out, err: t.m.err, halted: t.m.halted, ni: t.m.ni };
  }

  function execInstr(m, push) {
    const fault = msg => { m.err = msg; push({ ph: "X" }, `<b class="bad">故障</b>：${msg}。机器停了下来。`); };
    const inRange = a => a >= 0 && a < N;
    const rd = (a, k) => {
      m.acc.push({ k, a });
      if (k === "I") m.cnt.i++; else m.cnt.r++;
      if (m.ver >= 6 && a === KBD) { m.kbd = true; if (!m.kq.length) { m.wait = true; return 0; } return m.kq.shift(); }
      return m.mem[a];
    };
    const wr = (a, v) => { m.acc.push({ k: "W", a }); m.cnt.w++; if (m.ver >= 6 && a === KBD) return; m.mem[a] = wrap16(v); };
    const setR = (i, v) => { m.r[i] = wrap16(v); m.z = m.r[i] === 0 ? 1 : 0; m.n = m.r[i] < 0 ? 1 : 0; };
    const Rn = i => (m.ver <= 1 ? "A" : "R" + i);
    m.kbd = false; m.wait = false;
    const pc = m.pc;
    if (!inRange(pc)) return fault(`PC = ${pc}，超出了 0–63 的内存范围`);
    const w = rd(pc, "I");
    m.ir = w; m.pc = pc + 1; m.cur = pc;
    push({ ph: "F", a: { from: "pc", to: "mem", v: pc }, d: { from: "mem", to: "ir", v: "0x" + hex4(w) }, cell: pc, hot: ["pc", "ir"] },
      `<b>取指</b>：PC = ${pc} 送上地址总线，内存[${pc}] 里的 0x${hex4(w)} 经数据总线进入 IR；同时 PC 加 1，变成 ${pc + 1}。`);
    const d = decode(w);
    if (!d.e) return fault(`0x${hex4(w)} 不是一条合法指令（程序是不是跑进了数据区？）`);
    if (d.e.v > m.ver) return fault(`${d.e.m} 需要 v${d.e.v} 的硬件，这台 v${m.ver} 机器做不了`);
    const asm = disasm(w, m.ver);
    m.itr.push({ pc, d, asm });
    const it = m.itr[m.itr.length - 1];
    push({ ph: "D", hot: ["ir", "ctl"], dec: d }, `<b>译码</b>：高 4 位操作码 = ${d.op}，控制器认出这是 <code>${asm}</code>：${d.e.d}。`);
    m.ni++;
    const E = (act, text) => push(Object.assign({ ph: "E" }, act), "<b>执行</b>：" + text);
    const { ra, rb, imm, simm } = d;
    switch (d.e.m + (d.op === 7 ? "rr" : "")) {
      case "HALT": m.halted = true; m.pc = pc; E({ hot: ["ctl"] }, "HALT。控制器不再取指，程序结束。"); break;
      case "NOP": E({ hot: ["ctl"] }, "NOP，什么都不做。"); break;
      case "LOAD": { const v = rd(imm, "R"); setR(ra, v); E({ a: { from: "ir", to: "mem", v: imm }, d: { from: "mem", to: "reg", v }, cell: imm, reg: ra, kbd: m.kbd },
        `地址 ${imm}（来自 IR）送上地址总线，内存[${imm}] = ${v} 经数据总线写入 ${Rn(ra)}。` + (m.kbd ? (v ? " 这个地址其实是键盘：读出一个按键值，键盘缓冲随之少一个。" : " 这个地址其实是键盘：缓冲是空的，读到 0。") : "")); break; }
      case "STORE": { const v = m.r[ra]; wr(imm, v); E({ a: { from: "ir", to: "mem", v: imm }, d: { from: "reg", to: "mem", v }, cell: imm, reg: ra },
        `地址 ${imm} 送上地址总线，${Rn(ra)} = ${v} 经数据总线写入内存[${imm}]。` + (m.ver >= 6 && imm >= SCR ? " 这一格是屏幕的一行：低 8 位的每个 1 点亮一个像素。" : "")); break; }
      case "ADD": case "SUB": {
        const v = rd(imm, "R");
        E({ a: { from: "ir", to: "mem", v: imm }, d: { from: "mem", to: "alu", v }, cell: imm }, `地址 ${imm} 送上地址总线，内存[${imm}] = ${v} 经数据总线送进 ALU 的一个输入端。`);
        const x = m.r[ra], res = d.e.m === "ADD" ? x + v : x - v; setR(ra, res);
        E({ alu: { x, y: v, op: d.e.m === "ADD" ? "+" : "−", r: m.r[ra] }, reg: ra, flags: true }, `ALU 计算 ${x} ${d.e.m === "ADD" ? "+" : "−"} ${v} = ${m.r[ra]}${m.r[ra] !== res ? "（超出 16 位范围，回绕了）" : ""}，结果写回 ${Rn(ra)}。`);
        break;
      }
      case "OUT": m.out.push(m.r[ra]); E({ out: true, reg: ra }, `${Rn(ra)} = ${m.r[ra]} 送到输出设备。`); break;
      case "LDI": setR(ra, simm); E({ d: { from: "ir", to: "reg", v: simm }, reg: ra }, `立即数 ${simm} 就在指令里，直接从 IR 写入 R${ra}，不用访问内存。`); break;
      case "MOVrr": setR(ra, m.r[rb]); E({ reg: ra, src: rb }, `R${rb} = ${m.r[rb]} 复制到 R${ra}。寄存器之间的传送不经过内存。`); break;
      case "ADDrr": case "SUBrr": case "CMPrr": {
        const x = m.r[ra], y = m.r[rb], sub = d.e.m !== "ADD", res = sub ? x - y : x + y;
        if (d.e.m === "CMP") { const r = wrap16(res); m.z = r === 0 ? 1 : 0; m.n = r < 0 ? 1 : 0; E({ alu: { x, y, op: "−", r }, src: rb, src2: ra, flags: true }, `ALU 计算 R${ra} − R${rb} = ${x} − ${y} = ${r}，只更新标志：Z=${m.z}，N=${m.n}，结果丢弃。`); }
        else { setR(ra, res); E({ alu: { x, y, op: sub ? "−" : "+", r: m.r[ra] }, reg: ra, src: rb, flags: true }, `ALU 计算 R${ra} ${sub ? "−" : "+"} R${rb} = ${x} ${sub ? "−" : "+"} ${y} = ${m.r[ra]}，写回 R${ra}。两个操作数都在寄存器里，没有访存。`); }
        break;
      }
      case "ADDI": { const x = m.r[ra]; setR(ra, x + simm); E({ alu: { x, y: simm, op: "+", r: m.r[ra] }, reg: ra, flags: true }, `ALU 计算 R${ra} + (${simm}) = ${x} + (${simm}) = ${m.r[ra]}，写回 R${ra}；Z=${m.z}，N=${m.n}。`); break; }
      case "JMP": case "JZ": case "JNZ": case "JN": {
        const ok = d.e.m === "JMP" || (d.e.m === "JZ" && m.z) || (d.e.m === "JNZ" && !m.z) || (d.e.m === "JN" && m.n);
        it.taken = !!ok; it.target = imm;
        if (ok) m.pc = imm;
        const cond = d.e.m === "JMP" ? "无条件" : d.e.m === "JZ" ? `Z = ${m.z}` : d.e.m === "JNZ" ? `Z = ${m.z}` : `N = ${m.n}`;
        E(ok ? { a: { from: "ir", to: "pc", v: imm }, jump: true, flags: d.e.m !== "JMP" } : { flags: true, hot: ["ctl"] },
          ok ? `${cond}，条件成立：把目标地址 ${imm} 写进 PC。下一次取指就从 ${imm} 开始。` : `${cond}，条件不成立：PC 保持 ${m.pc}，顺序往下执行。`);
        break;
      }
      case "LDR": case "STR": {
        const base = m.r[rb], addr = base + simm;
        E({ adder: { base, off: simm, r: addr, rb } }, `地址加法器计算 R${rb} + ${simm} = ${base} + ${simm} = ${addr}。地址不再写死在指令里，而是运行时算出来的。`);
        if (!inRange(addr)) return fault(`算出的地址 ${addr} 不在 0–63 之内`);
        it.addr = addr;
        if (d.e.m === "LDR") { const v = rd(addr, "R"); setR(ra, v); E({ a: { from: "adder", to: "mem", v: addr }, d: { from: "mem", to: "reg", v }, cell: addr, reg: ra, kbd: m.kbd }, `地址 ${addr} 送上地址总线，内存[${addr}] = ${v} 写入 R${ra}。`); }
        else { const v = m.r[ra]; wr(addr, v); E({ a: { from: "adder", to: "mem", v: addr }, d: { from: "reg", to: "mem", v }, cell: addr, reg: ra }, `地址 ${addr} 送上地址总线，R${ra} = ${v} 写入内存[${addr}]。` + (m.ver >= 6 && addr >= SCR ? " 这一格是屏幕的一行。" : "")); }
        break;
      }
      case "PUSH": {
        if (m.sp - 1 < m.end) return fault(`栈溢出：SP 将降到 ${m.sp - 1}，撞上了程序和数据（它们占用 0–${m.end - 1}）`);
        m.sp--; const v = m.r[ra]; wr(m.sp, v);
        E({ a: { from: "sp", to: "mem", v: m.sp }, d: { from: "reg", to: "mem", v }, cell: m.sp, reg: ra, spc: true }, `SP 先减 1 变成 ${m.sp}，再把 R${ra} = ${v} 写进内存[${m.sp}]。栈向低地址生长。`);
        break;
      }
      case "POP": {
        if (m.sp >= SP0) return fault("栈是空的，没有东西可以弹出");
        const v = rd(m.sp, "R"); setR(ra, v); m.sp++;
        E({ a: { from: "sp", to: "mem", v: m.sp - 1 }, d: { from: "mem", to: "reg", v }, cell: m.sp - 1, reg: ra, spc: true }, `读出内存[${m.sp - 1}] = ${v} 写入 R${ra}，SP 加 1 变成 ${m.sp}。`);
        break;
      }
      case "CALL": {
        if (m.sp - 1 < m.end) return fault(`栈溢出：SP 将降到 ${m.sp - 1}，撞上了程序和数据（它们占用 0–${m.end - 1}）`);
        m.sp--; wr(m.sp, m.pc); it.taken = true; it.target = imm;
        E({ a: { from: "sp", to: "mem", v: m.sp }, d: { from: "pc", to: "mem", v: m.pc }, cell: m.sp, spc: true }, `SP 减 1 变成 ${m.sp}，把返回地址 ${m.pc}（CALL 的下一条）压进内存[${m.sp}]。`);
        m.pc = imm;
        E({ a: { from: "ir", to: "pc", v: imm }, jump: true }, `再把子程序地址 ${imm} 写进 PC，跳过去执行。`);
        break;
      }
      case "RET": {
        if (m.sp >= SP0) return fault("RET 时栈是空的：没有返回地址");
        const v = rd(m.sp, "R"); m.sp++; m.pc = v; it.taken = true; it.target = v;
        E({ a: { from: "sp", to: "mem", v: m.sp - 1 }, d: { from: "mem", to: "pc", v }, cell: m.sp - 1, spc: true, jump: true }, `从栈顶内存[${m.sp - 1}] 弹出返回地址 ${v} 写进 PC，SP 加 1 变成 ${m.sp}。回到调用者。`);
        break;
      }
      default: return fault("未实现的指令");
    }
  }

  /* ---------------- 数据通路渲染 ---------------- */
  const W = 716, H = 446;
  // 各部件在地址总线（XA）与数据总线（XD）上的接口横坐标
  const XA = { pc: 192, ir: 290, sp: 34, adder: 418, mem: 466, you: 85 };
  const XD = { pc: 222, ir: 380, reg: 96, alu: 330, mem: 466 };
  const Y = { a: 112, d: 140 };

  function draw(svg, st, act, ver, prog, opt) {
    V.clear(svg);
    const g = V.g(svg);
    act = act || {};
    const hot = new Set(act.hot || []);
    const isNew = v => opt && opt.newMark && ver === v;
    const badge = (x, y) => { V.rect(g, x, y - 8, 24, 16, "hl", 8); V.text(g, x + 12, y, "新", "xs b hl"); };
    const ph = act.ph;
    // ---- 总线 ----
    const busLine = (y, name) => {
      V.s("line", { x1: 18, y1: y, x2: XA.mem, y2: y, cls: "v-line", "stroke-width": 5, "stroke-linecap": "round", opacity: 0.28 }, g);
      V.text(g, 22, y - 9, name, "xs mute", "start");
    };
    busLine(Y.a, "地址总线");
    busLine(Y.d, "数据总线");
    const stub = (x, y1, y2, on) => V.line(g, x, y1, x, y2, on ? "hl" : "thin");
    const flow = (b, y, map) => { // 在总线上画出本步的传送
      if (!b) return;
      const x1 = map[b.from], x2 = map[b.to];
      if (x1 == null || x2 == null) return;
      if (x1 === x2) return;
      V.arrow(g, x1, y, x2 + (x2 > x1 ? -4 : 4), y, { cls: "hl" });
      const mx = (x1 + x2) / 2, txt = String(b.v), w = Math.max(30, txt.length * 7.4 + 14);
      V.rect(g, mx - w / 2, y - 9, w, 18, "hl", 9);
      V.text(g, mx, y, txt, "sm mono b");
    };
    const busUse = (k) => [act.a, act.d].some(b => b && (b.from === k || b.to === k));

    // ---- 控制器 / PC / IR ----
    if (ver === 0) {
      V.box(g, 10, 14, 150, 70, { cls: act.a ? "hl" : "ghost", label: "控制：你", sub: "按按钮决定每一步" });
      stub(XA.you, 84, Y.a, act.a && act.a.from === "you");
    } else {
      V.rect(g, 10, 14, 150, 70, hot.has("ctl") || ph === "D" ? "accent" : "", 8);
      V.text(g, 22, 30, "控制器", "sm b", "start");
      if (isNew(1)) badge(128, 30);
      ["取指", "译码", "执行"].forEach((t, k) => {
        const on = (ph === "F" && k === 0) || (ph === "D" && k === 1) || (ph === "E" && k === 2);
        V.rect(g, 18 + k * 46, 46, 42, 24, on ? "hl" : "fill", 12);
        V.text(g, 39 + k * 46, 58, t, "xs" + (on ? " b" : " mute"));
      });
      // PC
      const pcOn = busUse("pc") || hot.has("pc");
      V.rect(g, 168, 14, 76, 70, pcOn ? "hl" : "", 8);
      V.text(g, 178, 30, "PC", "sm b", "start");
      if (isNew(1)) badge(214, 30);
      V.text(g, 206, 60, st.pc, "lg mono b");
      stub(XA.pc, 84, Y.a, act.a && (act.a.from === "pc" || act.a.to === "pc"));
      if (ver >= 5) stub(XD.pc, 84, Y.d, act.d && (act.d.from === "pc" || act.d.to === "pc"));
      // IR
      const irOn = busUse("ir") || hot.has("ir");
      V.rect(g, 252, 14, 186, 70, irOn ? "hl" : "", 8);
      V.text(g, 262, 30, "IR 指令寄存器", "sm b", "start");
      if (isNew(1)) badge(406, 30);
      if (ph === "init") V.text(g, 345, 56, "（还没有取指）", "sm mute");
      else {

        const hx = hex4(st.ir);
        // 字段：操作码 | ra | rb | imm
        const fx = 262, fy = 46;
        const parts = [["操作码", hx[0], 30], ["ra rb", ((st.ir >> 8) & 15).toString(2).padStart(4, "0"), 44], ["地址 / 立即数", hx.slice(2), 52]];
        let xx = fx;
        parts.forEach(([nm, v, w], k) => {
          V.rect(g, xx, fy, w, 18, ph === "D" ? (k === 0 ? "accent" : "fill") : "fill", 3);
          V.text(g, xx + w / 2, fy + 9, v, "sm mono");
          xx += w + 3;
        });
        V.text(g, 262, 75, disasm(st.ir, ver), "sm mono", "start");
      }
      stub(XA.ir, 84, Y.a, act.a && act.a.from === "ir");
      stub(XD.ir, 84, Y.d, act.d && (act.d.from === "ir" || act.d.to === "ir"));
    }

    // ---- 寄存器组 ----
    const nr = ver <= 1 ? 1 : 4;
    const rows = nr + (ver >= 5 ? 1 : 0);
    const rx = 10, ry = 172, rw = 172, rh = 30 + rows * 30;
    const regOn = busUse("reg") || act.reg != null || act.src != null;
    V.rect(g, rx, ry, rw, rh, "", 8);
    V.text(g, rx + 12, ry + 15, ver <= 1 ? "累加器" : "寄存器组", "sm b", "start");
    if (isNew(2)) badge(rx + rw - 32, ry + 15);
    for (let k = 0; k < nr; k++) {
      const y = ry + 28 + k * 30;
      const on = act.reg === k || act.src === k || act.src2 === k;
      V.rect(g, rx + 8, y, rw - 16, 26, on ? (act.reg === k ? "hl" : "info") : "fill", 5);
      V.text(g, rx + 18, y + 13, ver <= 1 ? "A" : "R" + k, "sm b mono", "start");
      V.text(g, rx + rw - 18, y + 13, st.r[k], "mono b", "end");
    }
    if (ver >= 5) {
      const y = ry + 28 + nr * 30;
      V.rect(g, rx + 8, y, rw - 16, 26, act.spc ? "hl" : "violet", 5);
      V.text(g, rx + 18, y + 13, "SP", "sm b mono", "start");
      V.text(g, rx + 62, y + 13, "栈指针", "xs mute", "start");
      V.text(g, rx + rw - 18, y + 13, st.sp, "mono b", "end");
      if (isNew(5)) badge(rx + rw - 72, y + 13);
      stub(XA.sp, ry, Y.a, act.a && act.a.from === "sp");
    }
    stub(XD.reg, ry, Y.d, act.d && (act.d.from === "reg" || act.d.to === "reg"));

    // ---- ALU ----
    const ax = 214, ay = 176, aw = 170, ah = 82;
    const aluOn = !!act.alu || (act.d && act.d.to === "alu");
    V.path(g, `M${ax},${ay} L${ax + aw},${ay} L${ax + aw - 34},${ay + ah} L${ax + 34},${ay + ah} Z`, aluOn ? "hl" : "");
    const aluShape = g.lastChild; aluShape.setAttribute("class", "v-box " + (aluOn ? "hl" : ""));
    V.text(g, ax + aw / 2, ay + 22, "ALU", "b");
    if (act.alu) {
      V.text(g, ax + aw / 2, ay + 48, `${act.alu.x} ${act.alu.op} ${act.alu.y < 0 ? "(" + act.alu.y + ")" : act.alu.y}`, "sm mono");
      V.text(g, ax + aw / 2, ay + 68, "= " + act.alu.r, "mono b hl");
    } else V.text(g, ax + aw / 2, ay + 50, "加 · 减 · 比较", "xs mute");
    stub(XD.alu, Y.d, ay, act.d && act.d.to === "alu");
    // 寄存器 ↔ ALU
    V.arrow(g, rx + rw, ay + 22, ax + 12, ay + 22, { cls: act.alu ? "hl" : "thin", head: true });
    V.arrow(g, ax + aw / 2, ay + ah, ax + aw / 2, ay + ah + 16, { cls: act.alu && act.reg != null ? "hl" : "thin", head: false });
    V.arrow(g, ax + aw / 2, ay + ah + 16, rx + rw + 2, ay + ah + 16, { cls: act.alu && act.reg != null ? "hl" : "thin" });
    // 标志位
    if (ver >= 3) {
      const fy = ay + ah + 30;
      const on = act.flags;
      V.rect(g, ax + 18, fy, aw - 36, 26, on ? "hl" : "yellow", 5);
      V.text(g, ax + 30, fy + 13, "标志位", "xs b", "start");
      V.text(g, ax + aw - 30, fy + 13, `Z=${st.z}  N=${st.n}`, "sm mono b", "end");
      if (isNew(3)) badge(ax + aw - 14, fy + 13);
    }
    // 地址加法器
    if (ver >= 4) {
      const on = !!act.adder || (act.a && act.a.from === "adder");
      V.box(g, 392, 172, 52, 44, { cls: on ? "hl" : "info", label: "+", sub: act.adder ? `${act.adder.base}+${act.adder.off}` : "地址", labelCls: "b" });
      stub(XA.adder, 172, Y.a, act.a && act.a.from === "adder");
      if (isNew(4)) badge(406, 230);
    }
    // ---- 内存 ----
    const mx0 = 470, my0 = 22, cw = 28, chh = 30;
    V.text(g, mx0, 10, "内存（64 个 16 位字）", "sm b", "start");
    const codeEnd = prog ? prog.end : 0;
    for (let k = 0; k < N; k++) {
      const r = Math.floor(k / 8), c = k % 8, x = mx0 + c * cw, y = my0 + r * chh;
      const dev = ver >= 6 && k >= KBD && (k === KBD || k >= SCR);
      const inStack = ver >= 5 && k >= st.sp && k < SP0;
      const isCode = prog && prog.items.some(it => it.kind === "code" && it.addr === k);
      let cls = isCode ? "info" : inStack ? "violet" : dev ? "yellow" : k < codeEnd ? "" : "fill";
      if (act.cell === k) cls = "hl";
      const rect = V.rect(g, x + 1, y + 1, cw - 2, chh - 2, cls, 3);
      const val = st.mem[k];
      const txt = isCode || (act.cell === k && ph === "F") ? hex4(val) : String(val);
      V.text(g, x + cw / 2, y + chh / 2, txt.length > 4 ? txt : txt, (txt.length > 4 ? "xs" : "xs") + " mono" + (val === 0 && !isCode && act.cell !== k ? " mute" : ""));
      const tt = V.s("title", {}, rect);
      tt.textContent = `内存[${k}] = ${val}（0x${hex4(val)}）` + (decode(val).e ? `；按指令解读：${disasm(val, Math.max(ver, 1))}` : "") + (dev ? (k === KBD ? "；键盘数据口" : "；屏幕第 " + (k - SCR + 1) + " 行") : "");
    }
    for (let r = 0; r < 8; r++) V.text(g, mx0 + 8 * cw + 4, my0 + r * chh + chh / 2, r * 8, "xs mute mono", "start");
    if (ver >= 5) { // SP 指针
      const k = st.sp; if (k < SP0) { const r = Math.floor(Math.min(k, 63) / 8), c = Math.min(k, 63) % 8; if (k < N && k >= 0) V.text(g, mx0 + c * cw + cw / 2, my0 + r * chh + chh - 4, "▲", "xs violet"); }
    }
    // 图例
    const lg = [["info", "指令"], ["", "数据"], ver >= 5 ? ["violet", "栈"] : null, ver >= 6 ? ["yellow", "设备"] : null].filter(Boolean);
    lg.forEach(([c, t], k) => { V.rect(g, mx0 + k * 58, my0 + 8 * chh + 8, 12, 12, c, 2); V.text(g, mx0 + k * 58 + 16, my0 + 8 * chh + 14, t, "xs mute", "start"); });

    // ---- 设备 ----
    const dy0 = Math.max(ry + rh + 6, ver >= 3 ? 316 : 276);
    const Hv = Math.max(dy0 + 66, ver >= 6 ? 396 : 292) + 22;
    svg.setAttribute("viewBox", `0 0 ${W} ${Hv}`);
    // 输出
    V.rect(g, 10, dy0 + 14, 200, 52, act.out ? "hl" : "", 8);
    V.text(g, 20, dy0 + 28, "输出（OUT）", "sm b", "start");
    const outs = st.out.slice(-8);
    V.text(g, 20, dy0 + 50, outs.length ? (st.out.length > 8 ? "… " : "") + outs.join("  ") : "（还没有输出）", "mono" + (outs.length ? " b" : " xs mute"), "start");
    V.arrow(g, rx + 30, ry + rh, rx + 30, dy0 + 14, { cls: act.out ? "hl" : "thin" });
    if (ver >= 6) {
      // 屏幕：内存 56–63 的低 8 位
      const sx = 478, sy = 300, px = 11;
      V.rect(g, sx - 6, sy - 4, 8 * px + 12, 8 * px + 8, act.cell >= SCR ? "hl" : "fill", 6);
      for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) {
        const on = (st.mem[SCR + r] >> (7 - c)) & 1;
        V.s("rect", { x: sx + c * px, y: sy + r * px, width: px - 1.5, height: px - 1.5, rx: 1.5, fill: on ? "var(--accent)" : "var(--surface-3)" }, g);
      }
      V.text(g, sx + 8 * px + 12, sy + 6, "屏幕", "sm b", "start");
      V.text(g, sx + 8 * px + 12, sy + 24, "地址 56–63", "xs mute", "start");
      V.text(g, sx + 8 * px + 12, sy + 40, "每行 8 个像素", "xs mute", "start");
      if (isNew(6)) badge(sx + 8 * px + 46, sy + 6);
      // 键盘
      const kx = sx + 8 * px + 10, ky = sy + 50;
      V.rect(g, kx, ky, 120, 40, act.kbd ? "hl" : "yellow", 8);
      V.text(g, kx + 8, ky + 12, "键盘 · 地址 48", "xs b", "start");
      V.text(g, kx + 8, ky + 29, st.kq.length ? "缓冲：" + st.kq.join(" ") : "缓冲：空", "xs mono", "start");
      // 设备区连到内存最后两行

    }
    if (st.err) V.text(g, 10, Hv - 8, "⚠ " + st.err.replace(/<[^>]+>/g, ""), "sm bad", "start");
    else if (st.halted) V.text(g, 10, Hv - 8, "● 已停机", "sm ok", "start");
    else if (st.wait) V.text(g, 10, Hv - 8, "… 程序在等键盘输入（缓冲为空）", "sm hl", "start");
    // 总线传送放最后画，叠在最上层
    flow(act.a, Y.a, XA); flow(act.d, Y.d, XD);
  }

  /* ---------------- 试验台组件 ---------------- */
  const PROGRAMS = {};
  function def(id, ver, title, src, note) { PROGRAMS[id] = { id, ver, title, src: src.replace(/^\n/, ""), note }; }

  function bench(host, o) {
    host = V.$(host);
    const ver = o.ver;
    let pid = o.prog || o.programs[0];
    let src = PROGRAMS[pid].src, prog = null, T = null, i = 0, timer = null, events = [];
    const row1 = V.controls(host); row1.style.borderTop = "0"; row1.style.marginTop = "0"; row1.style.paddingTop = "0";
    const sel = o.programs.length > 1 ? V.select(row1, "程序", o.programs.map(p => [p, PROGRAMS[p].title]), pid, v => { pid = v; src = PROGRAMS[v].src; ta.value = src; load(); }) : null;
    if (!sel) row1.appendChild(V.h("span", { class: "muted", style: "font-size:13.5px" }, "程序：" + PROGRAMS[pid].title));
    row1.appendChild(V.h("span", { class: "grow" }));
    const bEdit = V.button(row1, "✎ 改程序", () => { ed.hidden = !ed.hidden; bEdit.classList.toggle("on", !ed.hidden); });
    const grid = V.h("div", { class: "lab-grid" });
    host.appendChild(grid);
    const stage = V.h("div", { class: "lab-stage" });
    const side = V.h("div", { class: "lab-side" });
    grid.append(stage, side);
    const svg = V.svg(stage, W, H, { label: "数据通路" });
    const listing = V.h("div", { class: "lab-listing" });
    side.appendChild(listing);
    const stats = V.h("div", { class: "lab-stats" });
    side.appendChild(stats);
    const row2 = V.controls(host);
    V.button(row2, "⟲ 复位", () => { stop(); go(0); });
    const bPrev = V.button(row2, "◀ 上一步", () => { stop(); go(i - 1); });
    const bPlay = V.button(row2, "▶ 运行", () => (timer ? stop() : play()), "primary");
    const bNext = V.button(row2, "下一步 ▶", () => { stop(); go(i + 1); });
    const bInstr = V.button(row2, "执行完这条指令 ⏭", () => { stop(); nextInstr(); });
    const bEnd = V.button(row2, "运行到结束 ⏩", () => { stop(); go(T.all()); });
    let speed = 500;
    V.seg(row2, [[900, "慢"], [500, "中"], [140, "快"]], 500, v => { speed = v; if (timer) { stop(); play(); } });
    const count = V.h("span", { class: "step-count" });
    row2.appendChild(count);
    let keys = null;
    if (ver >= 6) {
      keys = V.controls(host);
      keys.appendChild(V.h("span", { style: "font-size:13.5px;color:var(--text-2)" }, "键盘："));
      [1, 2, 3, 4, 5, 6, 7, 8, 9].forEach(k => V.button(keys, String(k), () => press(k)));
      keys.appendChild(V.h("span", { class: "muted", style: "font-size:12.5px" }, "按下的数进入键盘缓冲；程序读地址 48 时取走一个，缓冲空时读到 0"));
    }
    const txt = V.stepText(host);
    const ed = V.h("div", { class: "lab-editor", hidden: "" });
    const ta = V.h("textarea", { spellcheck: "false", rows: "14" });
    ta.value = src;
    const edRow = V.h("div", { class: "viz-controls" });
    const msg = V.h("span", { class: "lab-msg" });
    ed.append(ta, edRow);
    V.button(edRow, "汇编并装入", () => { src = ta.value; load(true); }, "primary");
    V.button(edRow, "恢复原程序", () => { src = PROGRAMS[pid].src; ta.value = src; load(); });
    edRow.appendChild(msg);
    host.appendChild(ed);

    function load(fromEditor) {
      stop();
      const p = assemble(src, ver);
      if (p.err) { msg.textContent = "✗ " + p.err; msg.className = "lab-msg bad"; if (!fromEditor) console.warn(p.err); return; }
      msg.textContent = fromEditor ? "✓ 已汇编并装入，占用 " + p.end + " 个字" : ""; msg.className = "lab-msg ok";
      prog = p; events = []; T = Trace(prog, ver, events); buildListing(); go(0);
      if (o.onLoad) o.onLoad(api);
    }
    function press(k) {
      events.push({ t: i, v: k });
      const keep = i;
      T = Trace(prog, ver, events);
      go(T.ensure(keep));
    }
    let rowsEl = [];
    function buildListing() {
      listing.innerHTML = "";
      rowsEl = [];
      const head = V.h("div", { class: "lr head" }, V.h("span", {}, "地址"), V.h("span", {}, "机器字"), V.h("span", {}, "汇编"));
      listing.appendChild(head);
      prog.items.forEach(it => {
        const comment = (it.raw.match(/;(.*)$/) || [, ""])[1].trim();
        if (it.label) listing.appendChild(V.h("div", { class: "lr k-label" }, V.h("span", {}, ""), V.h("span", {}, ""), V.h("span", {}, it.label + ":")));
        if (it.kind !== "code" && it.kind !== "data") {
          if (comment && !it.label && !it.mn) listing.appendChild(V.h("div", { class: "lr k-cmt" }, V.h("span", {}, ""), V.h("span", {}, ""), V.h("span", {}, comment)));
          return;
        }
        if (it.kind === "data") {   // 每个字一行，便于对照地址与此刻的值
          (it.ops.length ? it.ops : ["0"]).forEach((op, j) => {
            const r = V.h("div", { class: "lr k-data" }, V.h("span", {}, String(it.addr + j)), V.h("span", {}, ""), V.h("span", {}, (j === 0 ? "  .word " : "        ") + op));
            r._addr = it.addr + j; r._it = it;
            if (comment) r.title = comment;
            listing.appendChild(r); rowsEl.push(r);
          });
          return;
        }
        const ins = (it.mn.padEnd(5) + " " + it.ops.join(", ")).trim();
        const r = V.h("div", { class: "lr k-code" }, V.h("span", {}, String(it.addr)), V.h("span", {}, hex4(prog.mem[it.addr])), V.h("span", {}, "  " + ins));
        if (comment) r.title = comment;
        r._it = it;
        listing.appendChild(r);
        rowsEl.push(r);
      });
    }
    function go(k) {
      i = T.ensure(Math.max(0, k));
      const step = T.steps[i];
      draw(svg, step.s, step.act, ver, prog, { newMark: o.newMark !== false });
      txt.innerHTML = step.text;
      // 清单高亮：当前指令 + 本步访问的数据
      rowsEl.forEach(r => {
        const it = r._it;
        const cur = it.kind === "code" && step.act.ph !== "init" && step.s.cur === it.addr;
        const data = it.kind === "data" && step.act.cell === r._addr;
        r.classList.toggle("cur", cur); r.classList.toggle("touch", data);
        if (it.kind === "data") r.children[1].textContent = String(step.s.mem[r._addr]);
      });
      const cur = rowsEl.find(r => r.classList.contains("cur"));
      if (cur && timer) { const lt = listing.scrollTop, top = cur.offsetTop - listing.offsetTop; if (top < lt || top > lt + listing.clientHeight - 30) listing.scrollTop = top - 60; }
      const c = step.s.cnt;
      stats.innerHTML = `<span>指令 <b>${step.s.ni}</b></span><span>步数 <b>${i}</b></span><span>访存 <b>${c.i + c.r + c.w}</b><small>（取指 ${c.i} · 读 ${c.r} · 写 ${c.w}）</small></span>`;
      count.textContent = "第 " + i + " 步";
      const atEnd = T.done && i >= T.steps.length - 1;
      bPrev.disabled = i === 0; bNext.disabled = atEnd; bInstr.disabled = atEnd; bEnd.disabled = atEnd;
      if (atEnd && timer) stop();
      if (o.onStep) o.onStep(step, api);
    }
    function nextInstr() {
      let k = i + 1;
      T.ensure(k);
      while (k < T.steps.length - 1 && (T.ensure(k + 1), T.steps[k + 1]) && T.steps[k + 1].act.ph !== "F") k++;
      go(k);
    }
    function play() {
      if (T.done && i >= T.steps.length - 1) go(0);
      bPlay.textContent = "❚❚ 暂停";
      timer = setInterval(() => go(i + 1), speed);
    }
    function stop() { clearInterval(timer); timer = null; bPlay.textContent = "▶ 运行"; }
    window.addEventListener("cs-theme", () => T && go(i));
    const api = { go, get trace() { return T; }, get prog() { return prog; }, get index() { return i; }, setProgram(id) { if (sel) sel.value = id; pid = id; src = PROGRAMS[id].src; ta.value = src; load(); } };
    load();
    return api;
  }

  /* v0：手动计算器——你就是控制器 */
  function manual(host, o) {
    host = V.$(host);
    const init = new Array(N).fill(0);
    init[8] = 3; init[9] = 4; init[10] = 0; init[11] = 10;
    const fresh = () => ({ s: { pc: 0, cur: null, ir: 0, r: [0, 0, 0, 0], sp: SP0, z: 0, n: 0, mem: init.slice(), out: [], kq: [], halted: false, err: null, ni: 0, cnt: { i: 0, r: 0, w: 0 } }, act: { ph: "init" }, text: "内存里已经放好了两个数：内存[8] = 3，内存[9] = 4。目标：算出 3 + 4，把结果存进内存[10]，再输出。你来决定每一步做什么。" });
    let hist = [fresh()], log = [];
    const fake = { items: [], end: 0 };
    const row = V.controls(host); row.style.borderTop = "0"; row.style.marginTop = "0"; row.style.paddingTop = "0";
    const addr = V.input(row, "地址", "8", () => {}, { type: "number", min: 0, max: 63, style: "width:70px" });
    const OPSV0 = [["LOAD", "读入 A：A ← 内存[地址]", 1], ["ADD", "加：A ← A + 内存[地址]", 3], ["SUB", "减：A ← A − 内存[地址]", 4], ["STORE", "写回：内存[地址] ← A", 2], ["OUT", "输出 A", 5]];
    OPSV0.forEach(([m, label, op]) => V.button(row, label, () => doOp(m, op)));
    const [L, R] = V.grid2(host, null, null, "1fr 250px");
    L.parentNode.className = "lab-grid";
    const svg = V.svg(L, W, H);
    const logBox = V.h("div", { class: "lab-listing" });
    R.appendChild(logBox);
    const row2 = V.controls(host);
    V.button(row2, "↶ 撤销一步", () => { if (hist.length > 1) { hist.pop(); log.pop(); render(); } });
    V.button(row2, "⟲ 全部重来", () => { hist = [fresh()]; log = []; render(); });
    const txt = V.stepText(host);
    function doOp(m, op) {
      const prev = hist[hist.length - 1].s;
      const s = JSON.parse(JSON.stringify(prev));
      const a = V.clamp(Math.round(+addr.value || 0), 0, 63);
      let act, text;
      if (m === "LOAD") { s.r[0] = s.mem[a]; s.cnt.r++; act = { ph: "E", a: { from: "you", to: "mem", v: a }, d: { from: "mem", to: "reg", v: s.mem[a] }, cell: a, reg: 0 }; text = `你把地址 ${a} 送上地址总线，内存[${a}] = ${s.mem[a]} 进入 A。`; }
      else if (m === "ADD" || m === "SUB") { const x = s.r[0], y = s.mem[a]; s.r[0] = wrap16(m === "ADD" ? x + y : x - y); s.cnt.r++; act = { ph: "E", a: { from: "you", to: "mem", v: a }, d: { from: "mem", to: "alu", v: y }, cell: a, alu: { x, y, op: m === "ADD" ? "+" : "−", r: s.r[0] }, reg: 0 }; text = `内存[${a}] = ${y} 送进 ALU，与 A = ${x} 相${m === "ADD" ? "加" : "减"}，结果 ${s.r[0]} 写回 A。`; }
      else if (m === "STORE") { s.mem[a] = s.r[0]; s.cnt.w++; act = { ph: "E", a: { from: "you", to: "mem", v: a }, d: { from: "reg", to: "mem", v: s.r[0] }, cell: a, reg: 0 }; text = `A = ${s.r[0]} 写进内存[${a}]。`; }
      else { s.out.push(s.r[0]); act = { ph: "E", out: true, reg: 0 }; text = `A = ${s.r[0]} 送到输出。`; }
      s.ni++;
      const word = enc(op, 0, 0, m === "OUT" ? 0 : a);
      log.push({ m, a: m === "OUT" ? null : a, word });
      const ok = s.mem[10] === 7 && s.out.includes(7);
      if (ok) text += ` <b class="ok">完成！</b>你一共做了 ${log.length} 个动作。看右边：每个动作都可以写成一个数字——这就是下一版的“程序”。`;
      hist.push({ s, act, text });
      render();
    }
    function render() {
      const h = hist[hist.length - 1];
      draw(svg, h.s, h.act, 0, fake, { newMark: false });
      txt.innerHTML = h.text;
      logBox.innerHTML = "";
      logBox.appendChild(V.h("div", { class: "lr head" }, V.h("span", {}, "#"), V.h("span", {}, "编码"), V.h("span", {}, "你做过的动作")));
      if (!log.length) logBox.appendChild(V.h("div", { class: "lr k-cmt" }, V.h("span", {}, ""), V.h("span", {}, ""), V.h("span", {}, "（还没有动作）")));
      log.forEach((e, k) => logBox.appendChild(V.h("div", { class: "lr k-code" + (k === log.length - 1 ? " cur" : "") }, V.h("span", {}, String(k + 1)), V.h("span", {}, hex4(e.word)), V.h("span", {}, e.m + (e.a != null ? " [" + e.a + "]" : "")))));
      if (o && o.onChange) o.onChange(log, h.s);
    }
    window.addEventListener("cs-theme", render);
    render();
  }

  window.CPU = { N, KBD, SCR, SP0, VERS, ISA, PROGRAMS, def, assemble, decode, disasm, hex4, enc, Trace, run, bench, manual, draw, W, H };
})();
