/* 可视化库：所有章节共用。纯 SVG + 少量 HTML，离线可用，颜色全部走 CSS 类（自动适配深浅色）。
   常用：
     V.diagram(host, {w,h,nodes:[{id,x,y,w,h,label,sub,cls,shape}],edges:[{a,b,label,cls,curve,dash}]})  框图（x,y 为中心点）
     V.stepper(host, {steps:[{text,...}], render(step,i)})                                    分步播放器
     V.drawArray / V.drawBars / V.drawTree / V.drawGraph / V.chart / V.seq / V.codeView              常用画法
*/
(function () {
  "use strict";
  const NS = "http://www.w3.org/2000/svg";
  let uid = 0;
  const V = {};

  /* ---------------- 基础元素 ---------------- */
  function s(tag, attrs, parent) {
    const el = document.createElementNS(NS, tag);
    for (const k in attrs || {}) {
      const v = attrs[k];
      if (v == null || v === false) continue;
      if (k === "cls") el.setAttribute("class", v);
      else if (k === "text") el.textContent = v;
      else el.setAttribute(k, v);
    }
    if (parent) parent.appendChild(el);
    return el;
  }
  function h(tag, attrs, ...kids) {
    const el = document.createElement(tag);
    for (const k in attrs || {}) {
      const v = attrs[k];
      if (v == null || v === false) continue;
      if (k === "class") el.className = v;
      else if (k === "html") el.innerHTML = v;
      else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
      else el.setAttribute(k, v);
    }
    kids.flat().forEach(c => c != null && el.append(c.nodeType ? c : document.createTextNode(c)));
    return el;
  }
  V.s = s; V.h = h;
  V.$ = (q, root) => typeof q === "string" ? (root || document).querySelector(q) : q;
  // 清空子元素；保留 SVG 的 <defs>（箭头标记在里面，删掉后重绘的箭头会没有箭头头部）
  V.clear = el => { [...el.childNodes].forEach(c => { if (c.nodeName !== "defs") el.removeChild(c); }); return el; };
  V.range = (a, b) => b === undefined ? [...Array(a).keys()] : [...Array(b - a).keys()].map(i => i + a);
  V.clamp = (x, a, b) => Math.max(a, Math.min(b, x));

  /* svg 画布：w×h 的 viewBox，最大显示宽度 = w */
  V.svg = function (host, w, hgt, opts = {}) {
    host = V.$(host);
    const svg = s("svg", { viewBox: `0 0 ${w} ${hgt}`, role: "img", "aria-label": opts.label || "" });
    svg.style.maxWidth = (opts.maxWidth || w) + "px";
    svg.style.margin = "0 auto";
    const id = "m" + (++uid);
    const defs = s("defs", {}, svg);
    ["", "hl", "ok", "bad", "acc", "blue", "violet"].forEach(v => {
      const m = s("marker", { id: id + v, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 9, markerHeight: 9, markerUnits: "userSpaceOnUse", orient: "auto-start-reverse" }, defs);
      s("path", { d: "M0,0.5 L10,5 L0,9.5 z", cls: "v-arrowhead " + v }, m);
    });
    svg._mk = v => `url(#${id}${v || ""})`;
    svg._w = w; svg._h = hgt;
    if (host) host.appendChild(svg);
    return svg;
  };
  V.g = (parent, attrs) => s("g", attrs || {}, parent);
  const svgOf = el => el.ownerSVGElement || el;

  /* 文本：支持 \n 多行；默认水平居中、垂直居中 */
  V.text = function (g, x, y, str, cls = "", anchor = "middle", extra = {}) {
    const lines = String(str).split("\n");
    const t = s("text", Object.assign({ x, y, cls: "v-text " + cls, "text-anchor": anchor, "dominant-baseline": "central" }, extra), g);
    if (lines.length === 1) t.textContent = lines[0];
    else lines.forEach((ln, i) => s("tspan", { x, dy: i === 0 ? `${-(lines.length - 1) * 0.6}em` : "1.2em", text: ln }, t));
    return t;
  };
  V.rect = (g, x, y, w, hh, cls = "", rx = 7) => s("rect", { x, y, width: w, height: hh, rx, cls: "v-box " + cls }, g);
  V.line = (g, x1, y1, x2, y2, cls = "") => s("line", { x1, y1, x2, y2, cls: "v-line " + cls }, g);
  V.circle = (g, cx, cy, r, cls = "") => s("circle", { cx, cy, r, cls: "v-node " + cls }, g);
  V.path = (g, d, cls = "") => s("path", { d, cls: "v-line " + cls }, g);

  /* 带标签的方框（x,y 为左上角） */
  V.box = function (g, x, y, w, hh, o = {}) {
    const grp = s("g", { cls: o.gcls || "" }, g);
    V.rect(grp, x, y, w, hh, o.cls || "", o.rx == null ? 8 : o.rx);
    if (o.label != null) {
      const dy = o.sub ? -9 : 0;
      V.text(grp, x + w / 2, y + hh / 2 + dy, o.label, o.labelCls || "b");
    }
    if (o.sub != null) V.text(grp, x + w / 2, y + hh / 2 + (o.label != null ? 11 : 0), o.sub, o.subCls || "sub");
    return grp;
  };

  /* 箭头：cls 决定颜色（hl/ok/bad/acc/blue/violet），可带标签、弯曲、虚线、双向 */
  V.arrow = function (g, x1, y1, x2, y2, o = {}) {
    const svg = svgOf(g);
    const variant = (o.cls || "").split(" ").find(c => ["hl", "ok", "bad", "acc", "blue", "violet"].includes(c)) || "";
    let d, mx, my;
    if (o.curve) {
      const dx = x2 - x1, dy = y2 - y1, len = Math.hypot(dx, dy) || 1;
      const cx = (x1 + x2) / 2 - dy / len * o.curve, cy = (y1 + y2) / 2 + dx / len * o.curve;
      d = `M${x1},${y1} Q${cx},${cy} ${x2},${y2}`;
      mx = (x1 + 2 * cx + x2) / 4; my = (y1 + 2 * cy + y2) / 4;
    } else if (o.elbow) { // 折线：先水平后垂直（"h"）或先垂直后水平（"v"）
      d = o.elbow === "v" ? `M${x1},${y1} V${(y1 + y2) / 2} H${x2} V${y2}` : `M${x1},${y1} H${(x1 + x2) / 2} V${y2} H${x2}`;
      mx = (x1 + x2) / 2; my = (y1 + y2) / 2;
    } else {
      d = `M${x1},${y1} L${x2},${y2}`;
      mx = (x1 + x2) / 2; my = (y1 + y2) / 2;
    }
    const p = s("path", { d, cls: "v-line " + (o.cls || "") + (o.dash ? " dash" : "") }, g);
    if (o.head !== false) p.setAttribute("marker-end", svg._mk(variant));
    if (o.both) p.setAttribute("marker-start", svg._mk(variant));
    if (o.label != null) {
      const lx = mx + (o.lx || 0), ly = my + (o.ly == null ? -10 : o.ly);
      V.text(g, lx, ly, o.label, "sm v-label " + (o.labelCls || ""), o.anchor || "middle");
    }
    return p;
  };

  /* 从形状中心向外裁剪到边界 */
  function clip(n, tx, ty, pad = 3) {
    const dx = tx - n.x, dy = ty - n.y;
    if (!dx && !dy) return [n.x, n.y];
    if (n.shape === "circle") {
      const L = Math.hypot(dx, dy), r = n.r + pad;
      return [n.x + dx / L * r, n.y + dy / L * r];
    }
    const hw = n.w / 2 + pad, hh = n.h / 2 + pad;
    const t = Math.min(dx ? hw / Math.abs(dx) : Infinity, dy ? hh / Math.abs(dy) : Infinity);
    return [n.x + dx * t, n.y + dy * t];
  }
  V.clip = clip;

  /* 框图：节点（x,y 为中心）+ 自动裁剪的连线 */
  V.diagram = function (host, spec) {
    const svg = V.svg(host, spec.w, spec.h, spec);
    const gEdges = s("g", {}, svg), gNodes = s("g", {}, svg);
    const nodes = {};
    (spec.groups || []).forEach(gr => {
      V.rect(gEdges, gr.x, gr.y, gr.w, gr.h, gr.cls || "region", 12);
      if (gr.label) V.text(gEdges, gr.x + 12, gr.y + 14, gr.label, "sm b mute", "start");
    });
    (spec.nodes || []).forEach(n => {
      n = Object.assign({ w: 120, h: 46, r: 22, shape: "box" }, n);
      nodes[n.id] = n;
      const grp = s("g", { cls: n.href || n.onclick ? "v-click" : "" }, gNodes);
      n.el = grp;
      if (n.shape === "circle") {
        n.shapeEl = V.circle(grp, n.x, n.y, n.r, n.cls || "");
        V.text(grp, n.x, n.y, n.label, n.labelCls || "b");
        if (n.sub) V.text(grp, n.x, n.y + n.r + 13, n.sub, "sub");
      } else if (n.shape === "text") {
        V.text(grp, n.x, n.y, n.label, n.labelCls || "");
      } else {
        n.shapeEl = V.rect(grp, n.x - n.w / 2, n.y - n.h / 2, n.w, n.h, n.cls || "", n.shape === "pill" ? n.h / 2 : (n.rx == null ? 9 : n.rx));
        const dy = n.sub ? -9 : 0;
        V.text(grp, n.x, n.y + dy, n.label, n.labelCls || "b");
        if (n.sub) V.text(grp, n.x, n.y + 11, n.sub, n.subCls || "sub");
      }
      if (n.href) grp.addEventListener("click", () => location.href = n.href);
      if (n.onclick) grp.addEventListener("click", () => n.onclick(n));
      if (n.title) s("title", { text: n.title }, grp);
    });
    const edges = (spec.edges || []).map(e => {
      const A = nodes[e.a], B = nodes[e.b];
      let ax = A.x + (e.ax || 0), ay = A.y + (e.ay || 0), bx = B.x + (e.bx || 0), by = B.y + (e.by || 0);
      let tA = [bx, by], tB = [ax, ay];
      if (e.curve) {
        const dx = bx - ax, dy = by - ay, len = Math.hypot(dx, dy) || 1;
        const c = [(ax + bx) / 2 - dy / len * e.curve, (ay + by) / 2 + dx / len * e.curve];
        tA = c; tB = c;
      }
      const p1 = e.ax != null || e.ay != null ? [ax, ay] : clip(A, tA[0], tA[1]);
      const p2 = e.bx != null || e.by != null ? [bx, by] : clip(B, tB[0], tB[1], 4);
      const el = V.arrow(gEdges, p1[0], p1[1], p2[0], p2[1], Object.assign({}, e, { head: e.head !== false && !e.line }));
      return Object.assign(e, { el });
    });
    if (spec.extra) spec.extra(svg, nodes);
    return {
      svg, nodes, edges,
      set(id, cls) { const n = nodes[id]; if (n && n.shapeEl) n.shapeEl.setAttribute("class", (n.shape === "circle" ? "v-node " : "v-box ") + (cls == null ? (n.cls || "") : cls)); },
      edgeCls(i, cls) { const e = edges[i]; e.el.setAttribute("class", "v-line " + (cls || "") + (e.dash ? " dash" : "")); }
    };
  };

  /* 本章地图：nodes [{s:小节号, x, y, t:短标题, w?}]，点击跳到对应小节；edges [{a:s, b:s, label?}] */
  V.chapterMap = function (host, spec) {
    const ch = (window.CS && window.CS.chapterNo) || 0;
    const nodes = spec.nodes.map(n => Object.assign({
      id: n.id || "s" + n.s, w: 150, h: 50, label: n.t, sub: n.s ? "§ " + ch + "." + n.s : n.sub,
      href: n.s ? "#s" + n.s : null, cls: n.cls || (n.s ? "" : "dim")
    }, n));
    const edges = (spec.edges || []).map(e => Object.assign({}, e, { a: typeof e.a === "number" ? "s" + e.a : e.a, b: typeof e.b === "number" ? "s" + e.b : e.b, cls: e.cls || "" }));
    const d = V.diagram(host, { w: spec.w, h: spec.h, nodes, edges, groups: spec.groups, extra: spec.extra });
    if (spec.note) V.$(host).appendChild(h("p", { class: "map-note" }, spec.note));
    return d;
  };

  /* ---------------- 控件 ---------------- */
  V.controls = function (host) { const row = h("div", { class: "viz-controls" }); V.$(host).appendChild(row); return row; };
  V.button = (row, label, fn, cls = "") => { const b = h("button", { class: "btn " + cls, type: "button", onclick: fn }, label); row.appendChild(b); return b; };
  V.seg = function (row, options, value, onchange) {
    const wrap = h("div", { class: "seg", role: "group" });
    const btns = options.map(o => {
      const [val, label] = Array.isArray(o) ? o : [o, o];
      const b = h("button", { type: "button", class: val === value ? "on" : "" }, label);
      b.addEventListener("click", () => { btns.forEach(x => x.classList.remove("on")); b.classList.add("on"); onchange(val); });
      wrap.appendChild(b);
      return b;
    });
    row.appendChild(wrap);
    return wrap;
  };
  V.range = V.range; // (保留上面的数组版本)
  V.slider = function (row, label, min, max, value, step, oninput, fmt) {
    const out = h("b", {}, fmt ? fmt(value) : String(value));
    const inp = h("input", { type: "range", min, max, step: step || 1, value });
    inp.addEventListener("input", () => { out.textContent = fmt ? fmt(+inp.value) : inp.value; oninput(+inp.value); });
    row.appendChild(h("label", {}, label, inp, out));
    return inp;
  };
  V.input = function (row, label, value, onchange, attrs = {}) {
    const inp = h("input", Object.assign({ type: "text", value }, attrs));
    inp.addEventListener("input", () => onchange(inp.value));
    row.appendChild(h("label", {}, label, inp));
    return inp;
  };
  V.select = function (row, label, options, value, onchange) {
    const sel = h("select", {});
    options.forEach(o => { const [v, t] = Array.isArray(o) ? o : [o, o]; const op = h("option", { value: v }, t); if (v === value) op.selected = true; sel.appendChild(op); });
    sel.addEventListener("change", () => onchange(sel.value));
    row.appendChild(h("label", {}, label, sel));
    return sel;
  };
  V.stepText = function (host) { const d = h("div", { class: "step-text", "aria-live": "polite" }); V.$(host).appendChild(d); return d; };

  /* ---------------- 分步播放器 ---------------- */
  V.stepper = function (host, o) {
    host = V.$(host);
    let steps = o.steps || [], i = 0, timer = null;
    const row = V.controls(host);
    const bReset = V.button(row, "⟲ 重来", () => { stop(); go(0); });
    const bPrev = V.button(row, "◀ 上一步", () => { stop(); go(i - 1); });
    const bPlay = V.button(row, "▶ 播放", () => timer ? stop() : play(), "primary");
    const bNext = V.button(row, "下一步 ▶", () => { stop(); go(i + 1); });
    const count = h("span", { class: "step-count" });
    row.appendChild(count);
    if (o.extra) o.extra(row);
    const txt = o.noText ? null : V.stepText(host);
    function go(k) {
      i = V.clamp(k, 0, steps.length - 1);
      const st = steps[i];
      o.render(st, i, steps);
      if (txt) txt.innerHTML = st && st.text != null ? st.text : "";
      count.textContent = (i + 1) + " / " + steps.length;
      bPrev.disabled = i === 0; bNext.disabled = i >= steps.length - 1;
      if (i >= steps.length - 1 && timer) stop();
      if (o.onChange) o.onChange(i);
    }
    function play() {
      if (i >= steps.length - 1) go(0);
      bPlay.textContent = "❚❚ 暂停";
      timer = setInterval(() => go(i + 1), o.auto || 1100);
    }
    function stop() { clearInterval(timer); timer = null; bPlay.textContent = "▶ 播放"; }
    const api = {
      go, play, stop, row, txt,
      get index() { return i; },
      setSteps(ns, k = 0) { stop(); steps = ns; go(k); },
      get steps() { return steps; }
    };
    window.addEventListener("cs-theme", () => go(i));
    setTimeout(() => go(o.start || 0), 0);
    return api;
  };

  /* ---------------- 数组 / 柱状 ---------------- */
  V.drawArray = function (g, arr, o = {}) {
    const x0 = o.x || 0, y0 = o.y || 0, w = o.w || 46, hh = o.h || 40, gap = o.gap || 0;
    const cells = [];
    arr.forEach((v, i) => {
      const x = x0 + i * (w + gap);
      const cls = o.cls ? o.cls(i, v) || "" : "";
      cells.push(V.rect(g, x, y0, w, hh, cls, o.rx == null ? 4 : o.rx));
      const lab = o.label ? o.label(v, i) : v;
      if (lab !== "" && lab != null) V.text(g, x + w / 2, y0 + hh / 2, lab, "mono " + (o.textCls || ""));
      if (o.index !== false) V.text(g, x + w / 2, y0 + hh + 12, o.index ? o.index(i) : i, "xs mute mono");
    });
    (o.pointers || []).forEach(p => {
      if (p.i == null || p.i < -1 || p.i > arr.length) return;
      const x = x0 + p.i * (w + gap) + w / 2 + (p.dx || 0);
      if (p.below) {
        const yb = y0 + hh + (o.index !== false ? 22 : 6);
        V.arrow(g, x, yb + 22, x, yb + 2, { cls: p.cls || "acc" });
        V.text(g, x, yb + 32, p.label, "sm b " + (p.tcls || "acc"));
      } else {
        V.arrow(g, x, y0 - 26, x, y0 - 4, { cls: p.cls || "acc" });
        V.text(g, x, y0 - 36, p.label, "sm b " + (p.tcls || "acc"));
      }
    });
    return cells;
  };
  V.drawBars = function (g, arr, o = {}) {
    const x0 = o.x || 0, y0 = o.y || 0, W = o.w || 600, H = o.h || 200;
    const max = o.max || Math.max(...arr, 1);
    const bw = W / arr.length, pad = Math.min(4, bw * 0.15);
    arr.forEach((v, i) => {
      const bh = Math.max(2, v / max * H);
      s("rect", { x: x0 + i * bw + pad / 2, y: y0 + H - bh, width: bw - pad, height: bh, rx: Math.min(4, (bw - pad) / 3), cls: "v-bar " + (o.cls ? o.cls(i, v) || "" : "") }, g);
      if (o.labels !== false && bw >= 22) V.text(g, x0 + i * bw + bw / 2, y0 + H + 12, v, "xs mono mute");
    });
  };

  /* ---------------- 树 ---------------- */
  // 二叉树 {v,l,r}：横坐标按中序编号，纵坐标按深度
  V.layoutBinary = function (root) {
    let k = 0; const pos = [];
    (function walk(n, d) { if (!n) return; walk(n.l, d + 1); n._x = k++; n._d = d; pos.push(n); walk(n.r, d + 1); })(root, 0);
    return { nodes: pos, width: k, depth: Math.max(0, ...pos.map(n => n._d)) + 1 };
  };
  // 一般树 {v,c:[...]}：叶子依次排开，父节点居中
  V.layoutTree = function (root) {
    let k = 0; const pos = [];
    (function walk(n, d) {
      n._d = d; pos.push(n);
      const kids = n.c || [];
      if (!kids.length) { n._x = k++; return; }
      kids.forEach(c => walk(c, d + 1));
      n._x = (kids[0]._x + kids[kids.length - 1]._x) / 2;
    })(root, 0);
    return { nodes: pos, width: k, depth: Math.max(...pos.map(n => n._d)) + 1 };
  };
  V.drawTree = function (g, root, o = {}) {
    if (!root) return null;
    const L = o.binary === false ? V.layoutTree(root) : V.layoutBinary(root);
    const dx = o.dx || 46, dy = o.dy || 62, r = o.r || 18, x0 = o.x || 0, y0 = o.y || 0;
    const X = n => x0 + n._x * dx + r, Y = n => y0 + n._d * dy + r;
    const kids = n => o.binary === false ? (n.c || []) : [n.l, n.r].filter(Boolean);
    L.nodes.forEach(n => kids(n).forEach(c => {
      const ang = Math.atan2(Y(c) - Y(n), X(c) - X(n));
      V.line(g, X(n) + Math.cos(ang) * r, Y(n) + Math.sin(ang) * r, X(c) - Math.cos(ang) * r, Y(c) - Math.sin(ang) * r, o.edgeCls ? o.edgeCls(n, c) || "" : "");
    }));
    L.nodes.forEach(n => {
      if (o.shape === "box") V.rect(g, X(n) - r * 1.4, Y(n) - r * 0.85, r * 2.8, r * 1.7, o.cls ? o.cls(n) || "" : "", 6);
      else V.circle(g, X(n), Y(n), r, o.cls ? o.cls(n) || "" : "");
      V.text(g, X(n), Y(n), o.label ? o.label(n) : n.v, "b mono " + (o.textCls || ""));
      if (o.sub) { const t = o.sub(n); if (t != null && t !== "") V.text(g, X(n), Y(n) + r + 11, t, "xs mute"); }
    });
    return { L, X, Y, width: L.width * dx, height: L.depth * dy };
  };

  /* ---------------- 图 ---------------- */
  V.drawGraph = function (g, nodes, edges, o = {}) {
    const r = o.r || 20;
    const gE = s("g", {}, g), gN = s("g", {}, g);
    edges.forEach((e, k) => {
      const A = nodes[e.a], B = nodes[e.b];
      const n1 = { x: A.x, y: A.y, r, shape: "circle" }, n2 = { x: B.x, y: B.y, r, shape: "circle" };
      let tx = B.x, ty = B.y, ux = A.x, uy = A.y;
      if (e.curve) {
        const dx = B.x - A.x, dy = B.y - A.y, len = Math.hypot(dx, dy);
        tx = ux = (A.x + B.x) / 2 - dy / len * e.curve; ty = uy = (A.y + B.y) / 2 + dx / len * e.curve;
      }
      const p1 = clip(n1, tx, ty, 1), p2 = clip(n2, ux, uy, o.directed ? 3 : 1);
      const cls = o.edgeCls ? o.edgeCls(e, k) || "" : (e.cls || "");
      V.arrow(gE, p1[0], p1[1], p2[0], p2[1], { cls, head: !!o.directed, curve: e.curve });
      if (e.w != null) {
        const mx = (p1[0] + p2[0]) / 2, my = (p1[1] + p2[1]) / 2;
        const dx = p2[0] - p1[0], dy = p2[1] - p1[1], len = Math.hypot(dx, dy) || 1;
        const off = e.curve ? e.curve / 2 + 8 : 11;
        V.text(gE, mx - dy / len * off * (e.wside || 1), my + dx / len * off * (e.wside || 1), e.w, "sm mono b v-label " + (cls.includes("hl") ? "hl" : cls.includes("ok") ? "ok" : ""));
      }
    });
    Object.keys(nodes).forEach(id => {
      const n = nodes[id];
      V.circle(gN, n.x, n.y, r, o.nodeCls ? o.nodeCls(id) || "" : "");
      V.text(gN, n.x, n.y, n.label != null ? n.label : id, "b " + (o.textCls || ""));
      if (o.nodeSub) { const t = o.nodeSub(id); if (t != null && t !== "") V.text(gN, n.x + (n.sx || 0), n.y + (n.sy != null ? n.sy : -r - 11), t, "sm b acc v-label"); }
    });
  };

  /* ---------------- 折线图（带图例、末端标签、十字准线提示） ---------------- */
  V.chart = function (host, o) {
    host = V.$(host);
    const W = o.w || 640, H = o.h || 300, m = Object.assign({ l: 68, r: 90, t: 16, b: 44 }, o.margin || {});
    const stage = h("div", { class: "viz-stage" });
    if (o.legend !== false) {
      const lg = h("div", { class: "legend", style: "margin:0 0 6px" });
      stage._legend = lg;
      host.appendChild(lg);
    }
    host.appendChild(stage);
    const svg = V.svg(stage, W, H);
    const tip = h("div", { class: "v-tip" });
    stage.appendChild(tip);
    const pw = W - m.l - m.r, ph = H - m.t - m.b;
    let series = [];
    const sc = (ax, len, flip) => {
      const lg = ax.log;
      const a = lg ? Math.log10(ax.min) : ax.min, b = lg ? Math.log10(ax.max) : ax.max;
      return v => { let t = ((lg ? Math.log10(Math.max(v, ax.min)) : v) - a) / (b - a); t = V.clamp(t, -0.02, 1.02); return flip ? m.t + ph - t * ph : m.l + t * pw; };
    };
    let fx = sc(o.x, pw, false), fy = sc(o.y, ph, true);
    const gGrid = s("g", {}, svg), gData = s("g", {}, svg), gHover = s("g", {}, svg);
    const ticks = (ax) => ax.ticks || (ax.log ? V.range(Math.ceil(Math.log10(ax.min)), Math.floor(Math.log10(ax.max)) + 1).map(e => 10 ** e)
      : V.range(6).map(i => ax.min + (ax.max - ax.min) * i / 5));
    const fmtX = o.x.fmt || (v => +v.toPrecision(4)), fmtY = o.y.fmt || (v => +v.toPrecision(4));
    function axes() {
      V.clear(gGrid);
      ticks(o.y).forEach(v => { const y = fy(v); s("line", { x1: m.l, x2: m.l + pw, y1: y, y2: y, cls: "v-grid" }, gGrid); V.text(gGrid, m.l - 8, y, fmtY(v), "xs mute mono", "end"); });
      ticks(o.x).forEach(v => { const x = fx(v); s("line", { x1: x, x2: x, y1: m.t + ph, y2: m.t + ph + 4, cls: "v-axis" }, gGrid); V.text(gGrid, x, m.t + ph + 14, fmtX(v), "xs mute mono"); });
      s("line", { x1: m.l, x2: m.l + pw, y1: m.t + ph, y2: m.t + ph, cls: "v-axis" }, gGrid);
      s("line", { x1: m.l, x2: m.l, y1: m.t, y2: m.t + ph, cls: "v-axis" }, gGrid);
      if (o.x.label) V.text(gGrid, m.l + pw / 2, H - 8, o.x.label, "sm mute");
      if (o.y.label) V.text(gGrid, 12, m.t + ph / 2, o.y.label, "sm mute", "middle", { transform: `rotate(-90 12 ${m.t + ph / 2})` });
    }
    function draw() {
      V.clear(gData);
      // 区域：{x0, x1} 是竖条，{y0, y1} 是横条
      (o.bands || []).forEach(b => s("rect", b.y0 != null
        ? { x: m.l, y: fy(b.y1), width: pw, height: fy(b.y0) - fy(b.y1), cls: "v-box region" }
        : { x: fx(b.x0), y: m.t, width: fx(b.x1) - fx(b.x0), height: ph, cls: "v-box region" }, gData));
      (o.vlines || []).forEach(vl => { const x = fx(vl.x); s("line", { x1: x, x2: x, y1: m.t, y2: m.t + ph, cls: "v-line dash " + (vl.cls || "") }, gData); if (vl.label) V.text(gData, x + 4, m.t + 10, vl.label, "xs mute", "start"); });
      const ends = [];
      series.forEach(se => {
        const pts = se.pts.filter(p => p[1] != null && isFinite(p[1]));
        if (!pts.length) return;
        const d = pts.map((p, i) => (i ? "L" : "M") + fx(p[0]).toFixed(1) + "," + fy(p[1]).toFixed(1)).join(" ");
        // line:false 只画点；width 用行内样式（.v-line 的 CSS 线宽会盖过属性）
        if (se.line !== false) s("path", Object.assign({ d, cls: "v-line v-stroke-" + (se.slot || 1) + (se.dash ? " dash" : ""), "stroke-linejoin": "round" }, se.width ? { style: "stroke-width:" + se.width } : {}), gData);
        (se.marks || []).forEach(p => s("circle", { cx: fx(p[0]), cy: fy(p[1]), r: 4.5, cls: "v-fill-" + (se.slot || 1), stroke: "var(--surface)", "stroke-width": 2 }, gData));
        const last = pts[pts.length - 1];
        ends.push({ y: fy(last[1]), x: fx(last[0]), name: se.name });
      });
      // 末端标签：按 y 排序后错开，避免重叠
      if (o.endLabels !== false) {
        ends.sort((a, b) => a.y - b.y);
        for (let k = 1; k < ends.length; k++) if (ends[k].y - ends[k - 1].y < 14) ends[k].y = ends[k - 1].y + 14;
        ends.forEach(e => V.text(gData, Math.min(e.x, m.l + pw) + 6, e.y, e.name, "xs b", "start"));
      }
      if (stage._legend) {
        V.clear(stage._legend);
        if (series.length > 1) series.forEach(se => stage._legend.appendChild(h("span", {}, h("i", { class: "v-fill-" + (se.slot || 1), style: `background:var(--${["", "blue", "orange", "aqua", "yellow", "magenta", "green", "violet", "red"][se.slot || 1]});border:0` }), se.name)));
      }
    }
    // 悬停：最近 x 的十字准线 + 各系列数值
    const hit = s("rect", { x: m.l, y: m.t, width: pw, height: ph, fill: "transparent" }, svg);
    hit.addEventListener("mousemove", ev => {
      if (!series.length || o.hover === false) return;
      const box = svg.getBoundingClientRect(), k = W / box.width;
      const px = (ev.clientX - box.left) * k;
      const ref = series[0].pts;
      let best = 0;
      ref.forEach((p, i) => { if (Math.abs(fx(p[0]) - px) < Math.abs(fx(ref[best][0]) - px)) best = i; });
      const xv = ref[best][0];
      V.clear(gHover);
      const X = fx(xv);
      s("line", { x1: X, x2: X, y1: m.t, y2: m.t + ph, cls: "v-line thin" }, gHover);
      const rows = [];
      series.forEach(se => {
        let p = se.pts.find(q => q[0] === xv);
        if (!p && se.pts.length === ref.length) p = se.pts[best];
        if (!p && se.pts.length) { // 点数不同的系列：取 x 最近、且离准线不到 8 像素的点
          const q = se.pts.reduce((a, c) => Math.abs(fx(c[0]) - X) < Math.abs(fx(a[0]) - X) ? c : a);
          if (Math.abs(fx(q[0]) - X) < 8) p = q;
        }
        if (!p || p[1] == null || !isFinite(p[1])) return;
        s("circle", { cx: fx(p[0]), cy: fy(p[1]), r: 4.5, cls: "v-fill-" + (se.slot || 1), stroke: "var(--surface)", "stroke-width": 2 }, gHover);
        rows.push(`${se.name}：<b>${(o.y.tipFmt || fmtY)(p[1])}</b>`);
      });
      tip.innerHTML = `${o.x.name || o.x.label || "x"} = ${(o.x.tipFmt || fmtX)(xv)}<br>` + rows.join("<br>");
      tip.style.left = (X / k) + "px"; tip.style.top = (m.t / k + 4) + "px";
      tip.classList.add("show");
    });
    hit.addEventListener("mouseleave", () => { V.clear(gHover); tip.classList.remove("show"); });
    axes();
    const api = { svg, fx, fy, update(ns) { series = ns; draw(); }, gData, rescale(nx, ny) { if (nx) Object.assign(o.x, nx); if (ny) Object.assign(o.y, ny); fx = api.fx = sc(o.x, pw, false); fy = api.fy = sc(o.y, ph, true); axes(); } };
    api.update(o.series || []);
    return api;
  };

  /* 采样函数为点列 */
  V.sample = (f, a, b, n = 120, log = false) => V.range(n + 1).map(i => {
    const x = log ? 10 ** (Math.log10(a) + (Math.log10(b) - Math.log10(a)) * i / n) : a + (b - a) * i / n;
    return [x, f(x)];
  });

  /* ---------------- 时序图（网络协议） ---------------- */
  // lanes: [{x, name}], msgs: [{a, b, t0, t1, label, cls, lost}]（t 为纵坐标）
  V.seq = function (g, o) {
    const top = o.top || 10, bottom = o.bottom || 300;
    o.lanes.forEach(L => {
      V.box(g, L.x - (L.w || 90) / 2, top, L.w || 90, 32, { label: L.name, cls: L.cls || "accent" });
      V.line(g, L.x, top + 32, L.x, bottom, "thin dash");
    });
    (o.msgs || []).forEach(mm => {
      const A = o.lanes[mm.a], B = o.lanes[mm.b];
      const dir = B.x > A.x ? 1 : -1;
      if (mm.lost) {
        const mx = A.x + (B.x - A.x) * 0.55, my = mm.t0 + (mm.t1 - mm.t0) * 0.55;
        V.arrow(g, A.x, mm.t0, mx, my, { cls: "bad", head: false });
        V.text(g, mx, my, "✕", "bad lg");
        if (mm.label) V.text(g, (A.x + mx) / 2, (mm.t0 + my) / 2 - 10, mm.label, "sm v-label bad");
      } else {
        V.arrow(g, A.x + dir * 2, mm.t0, B.x - dir * 2, mm.t1, { cls: mm.cls || "acc", label: mm.label, lx: mm.lx || 0, ly: mm.ly == null ? -10 : mm.ly, labelCls: mm.labelCls || "" });
      }
      if (mm.note) V.text(g, (mm.noteSide === "l" ? Math.min(A.x, B.x) - 10 : Math.max(A.x, B.x) + 10), mm.t1, mm.note, "xs mute", mm.noteSide === "l" ? "end" : "start");
    });
  };

  /* ---------------- 代码追踪视图（HTML） ---------------- */
  V.codeView = function (host, src, lang) {
    const pre = h("pre", { class: "code-view", style: "margin:0;background:var(--code-bg);border:1px solid var(--border);border-radius:9px;padding:10px 0;font:13.5px/1.75 var(--mono);overflow-x:auto;color:var(--code-text)" });
    const lines = src.replace(/^\n/, "").replace(/\s+$/, "").split("\n");
    const els = lines.map((ln, i) => {
      const row = h("div", { style: "padding:0 14px 0 0;display:flex;border-left:3px solid transparent" });
      row.appendChild(h("span", { style: "width:34px;text-align:right;color:var(--text-3);padding-right:12px;flex:none;user-select:none" }, String(i + 1)));
      const code = h("span", { style: "white-space:pre" });
      code.innerHTML = window.CS ? window.CS.highlight(ln, lang) : ln;
      row.appendChild(code);
      pre.appendChild(row);
      return row;
    });
    V.$(host).appendChild(pre);
    return {
      el: pre,
      hl(n, cls = "hl") {
        els.forEach((r, i) => {
          const on = Array.isArray(n) ? n.includes(i + 1) : i + 1 === n;
          r.style.background = on ? (cls === "ok" ? "var(--ok-soft)" : cls === "bad" ? "var(--bad-soft)" : "var(--hl-soft)") : "";
          r.style.borderLeftColor = on ? (cls === "ok" ? "var(--ok)" : cls === "bad" ? "var(--bad)" : "var(--hl)") : "transparent";
        });
      }
    };
  };

  /* ---------------- 小工具 ---------------- */
  V.grid2 = function (host, left, right, ratio = "1fr 1fr") {
    const wrap = h("div", { style: `display:grid;grid-template-columns:${ratio};gap:14px;align-items:start` });
    wrap.className = "viz-grid2";
    V.$(host).appendChild(wrap);
    const a = h("div", {}), b = h("div", {});
    wrap.append(a, b);
    return [a, b];
  };
  V.kv = function (host, rows, o = {}) { // 简单变量表 [[name, value, cls]]
    const t = h("table", { class: "tbl kv", style: "font-family:var(--mono);font-size:13.5px;margin:0" });
    if (o.head) t.appendChild(h("thead", {}, h("tr", {}, o.head.map(x => h("th", {}, x)))));
    const tb = h("tbody", {});
    rows.forEach(r => {
      const tr = h("tr", {});
      r.slice(0, o.cols || 2).forEach((c, j) => { const td = h("td", {}); td.innerHTML = c == null ? "" : String(c); tr.appendChild(td); });
      if (r[o.cols || 2]) tr.style.background = r[o.cols || 2] === "hl" ? "var(--hl-soft)" : r[o.cols || 2] === "ok" ? "var(--ok-soft)" : r[o.cols || 2] === "bad" ? "var(--bad-soft)" : "";
      tb.appendChild(tr);
    });
    t.appendChild(tb);
    V.$(host).appendChild(t);
    return t;
  };
  /* HTML 结果表（SQL 结果、关系实例等）：cols 表头（可含 HTML），rows 二维数组；
     o.rowCls(i,row) → "hl"|"ok"|"bad"|"dim"|"new"；o.cellCls(i,j,v) → 同上；null 显示为 NULL；o.caption 表名 */
  V.table = function (host, cols, rows, o = {}) {
    const t = h("table", { class: "tbl center vtbl" + (o.cls ? " " + o.cls : "") });
    if (o.caption != null) { const c = h("caption", {}); c.innerHTML = o.caption; t.appendChild(c); }
    if (cols) { const tr = h("tr", {}); cols.forEach((x, j) => { const th = h("th", {}); th.innerHTML = x; const cc = o.headCls ? o.headCls(j) : ""; if (cc) th.className = "c-" + cc; tr.appendChild(th); }); t.appendChild(h("thead", {}, tr)); }
    const tb = h("tbody", {});
    rows.forEach((r, i) => {
      const tr = h("tr", {});
      const rc = o.rowCls ? o.rowCls(i, r) : "";
      if (rc) tr.className = "r-" + rc;
      r.forEach((c, j) => {
        const td = h("td", {});
        td.innerHTML = c === null ? '<span class="null">NULL</span>' : c === undefined ? "" : String(c);
        const cc = o.cellCls ? o.cellCls(i, j, c) : "";
        if (cc) td.className = "c-" + cc;
        tr.appendChild(td);
      });
      tb.appendChild(tr);
    });
    if (!rows.length) { const td = h("td", { colspan: cols ? cols.length : 1, class: "empty" }, o.empty || "（空）"); tb.appendChild(h("tr", {}, td)); }
    t.appendChild(tb);
    if (host) V.$(host).appendChild(t);
    return t;
  };
  /* 一排并列的表格容器 */
  V.tableRow = function (host) { const d = h("div", { class: "tbl-row" }); V.$(host).appendChild(d); return d; };
  V.mount = function (sel) { const el = V.$(sel); if (!el) console.warn("viz: 找不到", sel); return el; };
  // 页面加载后再执行，保证 cs.js 已完成排版
  V.ready = fn => (document.readyState === "loading" ? document.addEventListener("DOMContentLoaded", fn) : fn());

  window.V = V;
})();
