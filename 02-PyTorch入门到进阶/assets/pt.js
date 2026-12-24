/* PyTorch 板块的绘图小工具（依赖 viz.js 的 V）：坐标轴、散点、张量网格、热力图。 */
(function () {
  "use strict";
  const PT = {};

  /* 坐标轴：在 g 里画一个 x0,y0 起、w×h 大小的绘图区，返回比例尺 */
  PT.axes = function (g, o) {
    const fx = v => o.x0 + (v - o.xmin) / (o.xmax - o.xmin) * o.w;
    const fy = v => o.y0 + o.h - (v - o.ymin) / (o.ymax - o.ymin) * o.h;
    const fmtx = o.fmtx || (v => +v.toFixed(2)), fmty = o.fmty || (v => +v.toFixed(2));
    (o.yticks || []).forEach(v => {
      V.s("line", { x1: o.x0, x2: o.x0 + o.w, y1: fy(v), y2: fy(v), cls: "v-grid" }, g);
      V.text(g, o.x0 - 6, fy(v), fmty(v), "xs mute mono", "end");
    });
    (o.xticks || []).forEach(v => {
      V.s("line", { x1: fx(v), x2: fx(v), y1: o.y0 + o.h, y2: o.y0 + o.h + 4, cls: "v-axis" }, g);
      V.text(g, fx(v), o.y0 + o.h + 13, fmtx(v), "xs mute mono");
    });
    V.s("line", { x1: o.x0, x2: o.x0 + o.w, y1: o.y0 + o.h, y2: o.y0 + o.h, cls: "v-axis" }, g);
    V.s("line", { x1: o.x0, x2: o.x0, y1: o.y0, y2: o.y0 + o.h, cls: "v-axis" }, g);
    if (o.xlabel) V.text(g, o.x0 + o.w / 2, o.y0 + o.h + 30, o.xlabel, "sm mute");
    if (o.ylabel) V.text(g, o.x0 - 40, o.y0 + o.h / 2, o.ylabel, "sm mute", "middle", { transform: `rotate(-90 ${o.x0 - 40} ${o.y0 + o.h / 2})` });
    return { fx, fy, inX: v => v >= o.xmin && v <= o.xmax, inY: v => v >= o.ymin && v <= o.ymax, o };
  };

  /* 散点：pts=[[x,y],...] */
  PT.dots = function (g, A, pts, cls = "v-fill-1", r = 5) {
    return pts.map(([x, y]) => V.s("circle", { cx: A.fx(x), cy: A.fy(y), r, cls, stroke: "var(--surface)", "stroke-width": 2 }, g));
  };

  /* 在绘图区内画一条直线 y = k x + c（裁剪到 y 范围内） */
  PT.line = function (g, A, k, c, cls = "hl", extra = {}) {
    const o = A.o;
    let xa = o.xmin, xb = o.xmax;
    const clipY = (y) => Math.max(o.ymin, Math.min(o.ymax, y));
    if (k !== 0) {
      const xs = [(o.ymin - c) / k, (o.ymax - c) / k].sort((a, b) => a - b);
      xa = Math.max(xa, xs[0]); xb = Math.min(xb, xs[1]);
    }
    if (xa >= xb) return null;
    return V.s("line", Object.assign({ x1: A.fx(xa), y1: A.fy(clipY(k * xa + c)), x2: A.fx(xb), y2: A.fy(clipY(k * xb + c)), cls: "v-line " + cls, "stroke-width": 2.4 }, extra), g);
  };

  /* 张量网格：arr 是二维数组；o: {cell, gap, fmt, cls(i,j,v), label(i,j,v)} */
  PT.grid = function (g, x, y, arr, o = {}) {
    const c = o.cell || 34, gap = o.gap == null ? 3 : o.gap, rects = [];
    arr.forEach((row, i) => row.forEach((v, j) => {
      const cls = o.cls ? o.cls(i, j, v) || "" : "";
      const r = V.rect(g, x + j * (c + gap), y + i * (c + gap), c, c, cls, 4);
      rects.push(r);
      const lab = o.label ? o.label(i, j, v) : (o.fmt ? o.fmt(v) : v);
      if (lab !== "" && lab != null) V.text(g, x + j * (c + gap) + c / 2, y + i * (c + gap) + c / 2, lab, (o.textCls || "sm mono"));
    }));
    return { w: arr[0].length * (c + gap) - gap, h: arr.length * (c + gap) - gap, rects };
  };

  /* 热力图格子：单一色相，t∈[0,1] 越大越深 */
  PT.heatCell = function (g, x, y, w, h, t, hue = "--blue") {
    return V.s("rect", { x, y, width: w, height: h, style: `fill:color-mix(in srgb, var(${hue}) ${Math.round(8 + 80 * Math.max(0, Math.min(1, t)))}%, var(--surface))` }, g);
  };

  /* 简单的数字格式 */
  PT.f = (v, d = 2) => (Math.abs(v) >= 1e5 || (Math.abs(v) < 1e-3 && v !== 0) ? v.toExponential(1) : (+v.toFixed(d)).toString());

  window.PT = PT;
})();
