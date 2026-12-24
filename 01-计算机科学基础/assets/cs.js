/* 页面框架：顶栏、侧栏、本章目录与滚动高亮、小节编号、代码高亮与复制、上一章/下一章、学习进度。
   页面只需：<body data-page="chapter" data-course="03" data-chapter="2"> + <main class="main" id="main">…</main> */
(function () {
  "use strict";
  const COURSES = window.CS_COURSES || [];
  // 板块配置（01/02/03 各自的 courses.js 里定义 window.CS_SITE；缺省为 01-计算机科学基础）
  const SITE = Object.assign({ title: "计算机科学基础", mark: "CS", key: "cs", unit: "课程",
    ref: { href: "textbooks.html", label: "📚 教材与资源" } }, window.CS_SITE || {});
  const body = document.body;
  const page = body.dataset.page || "chapter";
  const courseId = body.dataset.course;
  const chapterNo = +body.dataset.chapter || 0;
  const course = COURSES.find(c => c.id === courseId);
  const labId = body.dataset.lab;
  const lab = course && labId ? (course.labs || []).find(l => l.id === labId) : null;

  // 由本脚本的路径推出 01-计算机科学基础 根目录（"" 或 "../"）
  const me = document.currentScript || [...document.scripts].find(s => /assets\/cs\.js/.test(s.src));
  const base = (me.getAttribute("src") || "").replace(/assets\/cs\.js.*$/, "");
  const courseHref = c => base + c.dir + "/index.html";
  const chapterHref = (c, n) => base + c.dir + "/chapter-" + String(n).padStart(2, "0") + ".html";
  const labHref = (c, l) => base + c.dir + "/" + l.href;
  const doneKey = (c, n) => SITE.key + "-done-" + c + "-" + n;
  const isDone = (c, n) => { try { return localStorage.getItem(doneKey(c, n)) === "1"; } catch (e) { return false; } };

  const h = (tag, attrs, ...kids) => {
    const el = document.createElement(tag);
    for (const k in attrs || {}) {
      if (k === "class") el.className = attrs[k];
      else if (k === "html") el.innerHTML = attrs[k];
      else if (k.startsWith("on")) el.addEventListener(k.slice(2), attrs[k]);
      else el.setAttribute(k, attrs[k]);
    }
    kids.flat().forEach(k => k != null && el.append(k.nodeType ? k : document.createTextNode(k)));
    return el;
  };

  /* ---------- 主题 ---------- */
  function currentTheme() {
    const t = document.documentElement.dataset.theme;
    if (t) return t;
    return matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }
  function toggleTheme() {
    const next = currentTheme() === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("cs-theme", next); } catch (e) {}
    themeBtn.textContent = next === "dark" ? "☀ 浅色" : "☾ 深色";
    window.dispatchEvent(new Event("cs-theme"));
  }

  /* ---------- 顶栏 ---------- */
  const crumbs = h("nav", { class: "crumbs", "aria-label": "当前位置" });
  const addCrumb = (label, href) => {
    if (crumbs.childNodes.length) crumbs.append(h("span", { class: "sep" }, "/"));
    crumbs.append(href ? h("a", { href }, label) : h("span", {}, label));
  };
  addCrumb("学习地图", base + "../index.html");
  addCrumb(SITE.title, page === "home" ? null : base + "index.html");
  if (course) addCrumb(course.short, page === "course" ? null : courseHref(course));
  if (course && chapterNo) addCrumb("第 " + chapterNo + " 章 · " + course.chapters[chapterNo - 1].t);
  if (lab) addCrumb("试验台 · " + lab.t);
  if (page === "ref") addCrumb(SITE.ref ? SITE.ref.label.replace(/^\S+\s/, "") : "参考资料");

  const themeBtn = h("button", { class: "icon-btn", type: "button", title: "切换深浅色", onclick: toggleTheme },
    currentTheme() === "dark" ? "☀ 浅色" : "☾ 深色");
  const menuBtn = h("button", { class: "icon-btn menu-btn", type: "button", onclick: () => body.classList.toggle("side-open") }, "☰ 目录");
  const progress = h("div", { class: "progress-bar" });
  const topbar = h("header", { class: "topbar" },
    menuBtn,
    h("a", { class: "brand", href: base + "index.html" }, h("span", { class: "brand-mark" }, SITE.mark), SITE.title),
    crumbs, h("span", { class: "spacer" }), themeBtn, progress);

  /* ---------- 侧栏 ---------- */
  const main = document.getElementById("main");
  const sidebar = h("nav", { class: "sidebar", "aria-label": "课程导航" });
  if (course) {
    sidebar.append(h("a", { class: "side-course", href: courseHref(course) }, h("small", {}, SITE.unit + " " + course.id), course.title));
    const list = h("ol", { class: "side-list" });
    course.chapters.forEach((ch, i) => {
      const n = i + 1;
      const li = h("li", { class: (n === chapterNo ? "current " : "") + (isDone(course.id, n) ? "done" : "") },
        h("a", { href: chapterHref(course, n) }, h("span", { class: "no" }, String(n).padStart(2, "0")), h("span", {}, ch.t)));
      if (n === chapterNo) li.append(h("ol", { class: "side-toc", id: "side-toc" }));
      list.append(li);
    });
    sidebar.append(list);
    if (course.labs && course.labs.length) {
      const ll = h("ol", { class: "side-list side-labs" });
      course.labs.forEach(l => {
        const li = h("li", { class: l === lab ? "current" : "" },
          h("a", { href: labHref(course, l) }, h("span", { class: "no lab" }, "试验"), h("span", {}, l.t)));
        if (l === lab) li.append(h("ol", { class: "side-toc", id: "side-toc" }));
        ll.append(li);
      });
      sidebar.append(ll);
    }
  } else {
    sidebar.append(h("span", { class: "side-course" }, h("small", {}, "目录"), "本页内容"));
    sidebar.append(h("ol", { class: "side-toc", id: "side-toc", style: "margin-left:4px" }));
  }
  sidebar.append(h("div", { class: "side-sep" }));
  const other = h("div", { class: "side-other" });
  other.append(h("a", { href: base + "index.html" }, "◂ 全部课程总览"));
  other.append(h("a", { href: "https://tttt0831.github.io/llm-interview-notes/", target: "_blank", rel: "noopener" }, "LLM 笔记 ↗"));
  COURSES.forEach(c => {
    if (c === course) return;
    other.append(h("a", { href: courseHref(c) }, h("span", { class: "dot", style: "background:var(--" + c.color + ")" }), c.title));
  });
  if (SITE.ref) other.append(h("a", { href: base + SITE.ref.href }, SITE.ref.label));
  sidebar.append(other);

  const shell = h("div", { class: "shell" }, sidebar);
  main.parentNode.insertBefore(shell, main);
  shell.append(main);
  body.insertBefore(topbar, body.firstChild);
  if (page === "home" || page === "course") body.classList.add("no-side");
  main.addEventListener("click", () => body.classList.remove("side-open"));

  /* ---------- 小节编号 + 目录 ---------- */
  const toc = document.getElementById("side-toc");
  let k = 0, e = 0;
  main.querySelectorAll("section.sec > h2, section.end > h2").forEach(h2 => {
    const sec = h2.parentElement;
    if (sec.classList.contains("sec")) {
      k++;
      if (!h2.id) h2.id = "s" + k;
      if (chapterNo && !h2.querySelector(".num")) h2.prepend(h("span", { class: "num" }, chapterNo + "." + k));
    } else if (!h2.id) h2.id = "e" + (++e);
    if (toc) {
      const label = h2.textContent.replace(/^\s*\d+\.\d+/, m => m.trim() + " ");
      toc.append(h("li", {}, h("a", { href: "#" + h2.id }, label)));
    }
  });
  if (toc && page !== "chapter" && page !== "lab") {
    main.querySelectorAll("h2[id]").forEach(h2 => {
      if (!h2.closest("section.sec, section.end")) toc.append(h("li", {}, h("a", { href: "#" + h2.id }, h2.textContent)));
    });
  }
  // 滚动高亮
  if (toc) {
    const links = [...toc.querySelectorAll("a")];
    const targets = links.map(a => document.getElementById(a.getAttribute("href").slice(1)));
    let ticking = false;
    const onScroll = () => {
      ticking = false;
      let cur = 0;
      targets.forEach((t, i) => { if (t && t.getBoundingClientRect().top < 120) cur = i; });
      links.forEach((a, i) => a.classList.toggle("active", i === cur));
      const max = document.documentElement.scrollHeight - innerHeight;
      progress.style.width = (max > 0 ? Math.min(100, scrollY / max * 100) : 0) + "%";
    };
    addEventListener("scroll", () => { if (!ticking) { ticking = true; requestAnimationFrame(onScroll); } }, { passive: true });
    onScroll();
  }

  /* ---------- 代码高亮 ---------- */
  const KW = {
    py: "def class return if elif else for while in not and or is None True False import from as with try except finally raise lambda yield pass break continue global nonlocal assert del async await match case self",
    cpp: "int long short char bool float double void auto const constexpr static struct class public private protected virtual override final return if else for while do switch case default break continue new delete template typename using namespace include define ifndef endif pragma true false nullptr this operator unsigned signed size_t enum friend inline try catch throw noexcept explicit mutable std string vector map unordered_map set unique_ptr shared_ptr make_unique make_shared move cout cin endl uint8_t uint32_t int32_t int64_t uint64_t",
    sql: "select from where group by having order limit offset join left right inner outer full cross on as and or not null is in exists insert into values update set delete create table index primary key foreign references unique check default begin commit rollback transaction distinct count sum avg min max union all intersect except case when then else end explain query plan integer text real varchar int desc asc like between with recursive drop alter add column view if",
    sh: "cd ls echo cat grep sudo export python pip git curl ping dig ss traceroute tcpdump nslookup ip netstat for do done if then fi",
    asm: "",
    tasm: "LOAD STORE ADD SUB OUT HALT LDI MOV CMP ADDI JMP JZ JNZ JN LDR STR PUSH POP CALL RET NOP",
    js: "function return if else for while const let var new class this true false null undefined of in typeof"
  };
  KW.c = KW.cpp; KW.python = KW.py; KW["c++"] = KW.cpp; KW.bash = KW.sh;
  const esc = s => s.replace(/[&<>]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
  function highlight(src, lang) {
    lang = (lang || "").toLowerCase();
    if (lang === "text" || lang === "out" || lang === "") return esc(src);
    const kws = new Set((KW[lang] || "").split(" "));
    const ci = lang === "sql";
    const comment = lang === "tasm" ? ";[^\\n]*" : lang === "py" || lang === "python" || lang === "sh" || lang === "bash" || lang === "asm" ? "#[^\\n]*"
      : lang === "sql" ? "--[^\\n]*" : "\\/\\/[^\\n]*|\\/\\*[\\s\\S]*?\\*\\/";
    const re = new RegExp("(" + comment + ")|(\"\"\"[\\s\\S]*?\"\"\"|'''[\\s\\S]*?'''|\"(?:\\\\.|[^\"\\\\\\n])*\"|'(?:\\\\.|[^'\\\\\\n])*')|(\\b0[xb][0-9a-fA-F_]+\\b|\\b\\d[\\d_]*(?:\\.\\d+)?(?:[eE][-+]?\\d+)?\\b)|([A-Za-z_][\\w]*)(\\s*\\()?", "g");
    let out = "", last = 0, m;
    while ((m = re.exec(src))) {
      out += esc(src.slice(last, m.index));
      last = re.lastIndex;
      if (m[1]) out += '<span class="tk-c">' + esc(m[1]) + "</span>";
      else if (m[2]) out += '<span class="tk-s">' + esc(m[2]) + "</span>";
      else if (m[3]) out += '<span class="tk-n">' + esc(m[3]) + "</span>";
      else if (m[4]) {
        const w = m[4], key = ci ? w.toLowerCase() : w;
        if ((lang === "asm" && /^(x\d+|a[0-7]|t[0-6]|s\d+|sp|ra|zero|fp|gp|pc)$/.test(w)) || (lang === "tasm" && /^(R[0-3]|A|SP)$/.test(w))) out += '<span class="tk-t">' + w + "</span>";
        else if (kws.has(key)) out += '<span class="tk-k">' + w + "</span>";
        else if (m[5]) out += '<span class="tk-f">' + w + "</span>";
        else out += w;
        if (m[5]) out += esc(m[5]);
      }
    }
    return out + esc(src.slice(last));
  }
  function hlLines(html, spec) {
    if (!spec) return html;
    const set = new Set();
    spec.split(",").forEach(p => { const [a, b] = p.split("-").map(Number); for (let i = a; i <= (b || a); i++) set.add(i); });
    return html.split("\n").map((l, i) => set.has(i + 1) ? '<span class="ln-hl">' + l + "</span>" : l).join("\n");
  }
  const LANG_NAME = { py: "Python", python: "Python", cpp: "C++", c: "C", sql: "SQL", sh: "Shell", bash: "Shell", asm: "RISC-V 汇编", tasm: "本机汇编", js: "JavaScript", text: "", out: "输出" };
  // 汉字和全角符号在等宽字体里应占两列，但回退的中文字体比两个西文字符略窄，
  // 程序输出的表格会逐行错位。把每个这样的字符放进宽度正好 2ch 的盒子里。
  const WIDE = /[\u1100-\u115F\u2E80-\u303E\u3041-\u33FF\u3400-\u4DBF\u4E00-\u9FFF\uA000-\uA4CF\uAC00-\uD7A3\uF900-\uFAFF\uFE30-\uFE4F\uFF00-\uFF60\uFFE0-\uFFE6]/g;
  const wide = html => html.split(/(<[^>]*>)/).map(p => p[0] === "<" ? p : p.replace(WIDE, c => '<span class="w2">' + c + "</span>")).join("");
  main.querySelectorAll("pre[data-lang]").forEach(pre => {
    const lang = pre.dataset.lang;
    const raw = pre.textContent.replace(/^\n/, "").replace(/\s+$/, "");
    pre.innerHTML = wide(hlLines(highlight(raw, lang), pre.dataset.hl));
    const wrap = h("div", { class: "code" });
    pre.parentNode.insertBefore(wrap, pre);
    const title = pre.dataset.title || LANG_NAME[lang] || lang;
    const copy = h("button", { class: "copy", type: "button" }, "复制");
    copy.addEventListener("click", () => {
      navigator.clipboard && navigator.clipboard.writeText(raw).then(() => { copy.textContent = "已复制"; setTimeout(() => copy.textContent = "复制", 1200); });
    });
    if (lang !== "out") wrap.append(h("div", { class: "code-head" }, h("span", {}, title), copy));
    else if (pre.dataset.title) wrap.append(h("div", { class: "code-head" }, h("span", {}, pre.dataset.title)));
    wrap.append(pre);
  });
  main.querySelectorAll("table").forEach(t => {
    if (t.closest(".viz")) return;
    t.classList.add("tbl");
    if (!t.parentElement.classList.contains("tbl-wrap")) { const w = h("div", { class: "tbl-wrap" }); t.parentNode.insertBefore(w, t); w.append(t); }
  });

  /* ---------- 章末：标记已学 + 上下章 ---------- */
  if (page === "chapter" && course) {
    const all = [];
    COURSES.forEach(c => c.chapters.forEach((ch, i) => all.push({ c, n: i + 1, t: ch.t })));
    const idx = all.findIndex(x => x.c === course && x.n === chapterNo);
    const done = isDone(course.id, chapterNo);
    const btn = h("button", { class: "btn" + (done ? " on" : " primary"), type: "button" }, done ? "✓ 已学完本章（点击取消）" : "学完了，标记本章");
    btn.addEventListener("click", () => {
      const now = !isDone(course.id, chapterNo);
      try { now ? localStorage.setItem(doneKey(course.id, chapterNo), "1") : localStorage.removeItem(doneKey(course.id, chapterNo)); } catch (e) {}
      btn.className = "btn" + (now ? " on" : " primary");
      btn.textContent = now ? "✓ 已学完本章（点击取消）" : "学完了，标记本章";
      const li = sidebar.querySelector(".side-list > li.current");
      li && li.classList.toggle("done", now);
    });
    main.append(h("div", { class: "done-box" }, btn));
    const pager = h("nav", { class: "pager", "aria-label": "上一章 / 下一章" });
    const prev = all[idx - 1], next = all[idx + 1];
    if (prev) pager.append(h("a", { href: chapterHref(prev.c, prev.n) }, h("small", {}, "← 上一章" + (prev.c !== course ? " · " + prev.c.short : "")), prev.t));
    if (next) pager.append(h("a", { class: "next", href: chapterHref(next.c, next.n) }, h("small", {}, (next.c !== course ? next.c.short + " · " : "") + "下一章 →"), next.t));
    main.append(pager);
  }

  /* ---------- 课程目录页：由清单生成章节卡片 ---------- */
  const cardsHost = document.getElementById("chapter-cards");
  if (cardsHost && course) {
    course.chapters.forEach((ch, i) => {
      const n = i + 1;
      cardsHost.append(h("a", { class: "chapter-card2" + (isDone(course.id, n) ? " done" : ""), href: chapterHref(course, n) },
        h("span", { class: "cn" }, String(n).padStart(2, "0")),
        h("h3", {}, ch.t),
        h("p", { class: "q" }, ch.q),
        h("div", { class: "secs" }, ch.secs.map((s, j) => h("span", {}, n + "." + (j + 1) + " " + s)))));
    });
  }
  const labHost = document.getElementById("lab-cards");
  if (labHost && course) {
    (course.labs || []).forEach(l => {
      labHost.append(h("a", { class: "chapter-card2 lab-card", href: labHref(course, l) },
        h("span", { class: "cn" }, "试验台"),
        h("h3", {}, l.t),
        h("p", { class: "q" }, l.q),
        h("div", { class: "secs" }, (l.stages || []).map(s => h("span", {}, s)))));
    });
  }
  const gridHost = document.getElementById("course-grid");
  if (gridHost) {
    COURSES.forEach(c => {
      const doneCount = c.chapters.filter((_, i) => isDone(c.id, i + 1)).length;
      gridHost.append(h("a", { class: "course-card", href: courseHref(c), style: "--cc:var(--" + c.color + ")" },
        h("span", { class: "cno" }, SITE.unit + " " + c.id + " · " + c.layer + (doneCount ? " · 已学 " + doneCount + "/" + c.chapters.length : "")),
        h("h3", {}, c.title), h("p", {}, c.desc),
        h("ol", {}, c.chapters.map(ch => h("li", {}, ch.t))),
        (c.labs || []).map(l => h("p", { class: "lab-line" }, "＋ 试验台：" + l.t))));
    });
  }

  // 仅在 GitHub Pages 上把示例文件和目录交给 GitHub 浏览，保留离线相对链接。
  if (/(^|\.)github\.io$/i.test(location.hostname)) {
    const prefix = "/computer-science/";
    const repo = "https://github.com/Tttt0831/computer-science";
    for (const a of document.querySelectorAll("a[href]")) {
      const url = new URL(a.href, document.baseURI);
      if (url.origin !== location.origin || !url.pathname.startsWith(prefix)) continue;
      let path;
      try {
        path = decodeURIComponent(url.pathname.slice(prefix.length));
      } catch {
        continue;
      }
      // 数学课只在本机提供，线上保留参考说明，避免跳转到未发布的页面。
      if (path.startsWith("数学知识/")) {
        a.replaceWith(document.createTextNode(a.textContent));
        continue;
      }
      const directory = path.endsWith("/");
      if (!path || (!directory && !/\.(py|sh|jsonl?|yml|md|txt)$/i.test(path))) continue;
      const encoded = path.split("/").map(encodeURIComponent).join("/");
      a.href = repo + (directory ? "/tree/main/" : "/blob/main/") + encoded + url.search + url.hash;
    }
  }

  window.CS = { highlight, h, base, site: SITE, courses: COURSES, course, chapterNo, lab, theme: currentTheme };
})();
