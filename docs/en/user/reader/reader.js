"use strict";
const data = JSON.parse(document.querySelector("#book").textContent);
const $ = (s) => document.querySelector(s);
const esc = (value) =>
  String(value).replace(
    /[&<>"']/g,
    (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[ch],
  );
const pref = (key, fallback) => {
  try {
    return localStorage.getItem("af-handbook-" + key) || fallback;
  } catch {
    return fallback;
  }
};
let lang = pref("language", "en") === "zh" ? 0 : 1,
  mouse = 0,
  topic = "input",
  panel = "guide",
  query = "",
  clip = 0;
let recording;
const t = (zh, en) => (lang ? en : zh),
  loc = (pair) => pair[lang],
  current = () => data.topics.find((x) => x[0] === topic) || data.topics[0];
const uri = (key) => "data:image/webp;base64," + data.images[key];
const photo = (key, caption) =>
  '<button type="button" class="photo" data-zoom="' +
  esc(key) +
  '" aria-label="' +
  esc(t("放大：", "Enlarge: ") + caption) +
  '"><img data-image="' +
  esc(key) +
  '" alt="' +
  esc(caption) +
  '"></button>';
const imageCache = new Map();
function imageURL(key) {
  if (!imageCache.has(key)) imageCache.set(key, uri(key));
  return imageCache.get(key);
}
function bindImages(root) {
  root.querySelectorAll("img[data-image]").forEach((im) => {
    im.src = imageURL(im.dataset.image);
    if (!im.closest("button")) {
      const b = document.createElement("button");
      b.className = "photo";
      b.dataset.zoom = im.dataset.image;
      b.setAttribute("aria-label", t("放大界面截图", "Enlarge interface screenshot"));
      im.replaceWith(b);
      b.append(im);
    }
  });
}
function title(key) {
  const v = data.topics.find((x) => x[0] === key);
  return v[2 + lang];
}
function pageLabels() {
  document.documentElement.lang = t("zh-CN", "en");
  document.title = "AutoFlow · " + t("操作手册", "Operating manual");
  $("#bookName").textContent = t("操作手册", "Operating manual");
  $("#closeZoom").textContent = t("关闭", "Close");
  $("#zh").setAttribute("aria-pressed", String(!lang));
  $("#en").setAttribute("aria-pressed", String(!!lang));
  $("#panels").innerHTML = ["guide", "ref"]
    .map(
      (id, i) =>
        '<a href="#' +
        (i ? "ref/" + topic : "guide") +
        '" ' +
        (panel === id ? 'aria-current="page"' : "") +
        ">" +
        [t("临床操作指南", "Clinical guide"), t("功能与算法", "Features & algorithms")][i] +
        "</a>",
    )
    .join("");
}
function rail() {
  let items;
  if (panel === "guide") {
    items =
      '<div class="anchors"><a href="#guide">' +
      t("基本操作与演示", "Mouse controls & demo") +
      "</a>" +
      data.stages
        .map((v, i) => '<a href="#stage/' + (i + 1) + '">' + (i + 1) + ". " + esc(v[lang]) + "</a>")
        .join("") +
      "</div>";
  } else {
    items =
      '<label><input type="search" id="search" placeholder="' +
      t("查按钮、参数或算法", "Find a control or parameter") +
      '" aria-label="' +
      t("搜索手册", "Search the manual") +
      '"></label><div id="hits" aria-live="polite"></div>' +
      data.groups
        .map(
          (g, i) =>
            "<h3>" +
            esc(loc(g)) +
            "</h3>" +
            data.topics
              .filter((v) => v[1] === i)
              .map(
                (v) =>
                  '<a href="#ref/' +
                  v[0] +
                  '" ' +
                  (v[0] === topic ? 'aria-current="page"' : "") +
                  ">" +
                  esc(v[2 + lang]) +
                  "</a>",
              )
              .join(""),
        )
        .join("");
  }
  $("#rail").innerHTML =
    '<button id="smallMenu" aria-expanded="false">' +
    t("目录与搜索", "Contents & search") +
    '</button><div class="menu-body">' +
    items +
    "</div>";
  $("#rail").classList.remove("expanded");
  $("#smallMenu").onclick = () =>
    $("#smallMenu").setAttribute("aria-expanded", String($("#rail").classList.toggle("expanded")));
  if ($("#search")) {
    $("#search").value = query;
    $("#search").oninput = (e) => {
      query = e.target.value;
      search();
    };
    search();
  }
}
function mouseGuide() {
  const item = data.mice[mouse];
  return (
    '<div class="seg">' +
    data.mice
      .map(
        (x, i) =>
          '<button data-mouse="' +
          i +
          '" aria-pressed="' +
          (mouse === i) +
          '">' +
          esc(loc(x.title)) +
          "</button>",
      )
      .join("") +
    '</div><div class="gestures">' +
    item.rows
      .map(
        (r, i) => {
          const example = mouse === 0 && i === 1 ? "scroll" : mouse === 0 && i === 3 ? "window" : null;
          const link = example ? '<button class="watch" data-watch="' + example + '">' +
            (example === "window" ? t("播放 PC-MRA 调窗", "Watch PC-MRA windowing") : t("播放 PC-MRA 翻层", "Watch PC-MRA scrolling")) + '</button>' : "";
          return '<div class="gesture"><b>' + esc(r[lang]) + "</b><p>" + esc(r[2 + lang]) + "</p>" + link + "</div>";
        },
      )
      .join("") +
    "</div>"
  );
}
function movie() {
  return (
    '<div class="theater" id="player"><div class="frame"></div><div class="controls"><button id="prev">' +
    t("上一步", "Previous") +
    '</button><button id="next">' +
    t("下一步", "Next") +
    '</button><select id="clips" aria-label="' +
    t("演示步骤", "Demonstration step") +
    '">' +
    data.events
      .map(
        (e, i) =>
          '<option value="' +
          i +
          '">' +
          (i + 1) +
          " / " +
          data.events.length +
          " · " +
          esc(e[1 + lang]) +
          "</option>",
      )
      .join("") +
    "</select></div></div>"
  );
}
function guide() {
  $("#content").innerHTML =
    '<h1 id="guide">' +
    t("基本操作与病例流程", "Mouse controls and case workflow") +
    '</h1><p class="lead">' +
    t(
      "在同一例多标签主动脉病例上，跟随鼠标操作，从核对输入走到测量与导出。",
      "Follow one multi-label aortic case from input review to measurement and export.",
    ) +
    '</p><div class="basics-row"><section class="movie-section" id="demo"><div class="scene-head"><h2>' +
    t("跟着操作一次", "Follow a case") +
    '</h2><button id="expandMovie">' +
    t("放大演示", "Enlarge demo") +
    '</button></div><div id="movieHome">' +
    movie() +
    '</div><p id="demoNote" class="demo-note"></p><p class="photo-caption">' +
    t(
      "波纹标出实机点击位置。选“中键拖动调窗”或“滚轮逐层检查”可直接观看主动脉 PC-MRA。",
      "Ripples mark clicks in the live application. Use the chapter selector to jump to windowing or scrolling on the aortic PC-MRA.",
    ) +
    '</p></section><section class="basic" id="gestures"><h2>' +
    t("鼠标与键盘", "Mouse and keyboard") +
    '</h2><div id="mouseGuide">' +
    mouseGuide() +
    '</div></section></div><div class="stages">' +
    data.stages
      .map(
        (s, i) =>
          '<section class="stage" id="stage-' +
          (i + 1) +
          '"><h2>' +
          (i + 1) +
          ". " +
          esc(s[lang]) +
          '</h2><div class="path">' +
          esc(s[2]) +
          "</div><p>" +
          esc(s[3 + lang]) +
          "</p>" +
          photo(s[5], t("主动脉", "Aorta") + " · " + s[lang]) +
          '<p><a class="ref" href="#ref/' +
          s[6] +
          '">' +
          t("查看功能、算法与参数", "Inspect features, algorithms and parameters") +
          ' →</a></p></section>',
      )
      .join("") +
    "</div>";
  bindImages($("#content"));
  bindMovie();
}
function updateChapter() {
  const picker = $("#clips");
  if (!picker || !recording) return;
  clip = 0;
  for (let i = 1; i < data.chapters.length; i++) {
    if (recording.currentTime + 0.002 < data.chapters[i].start) break;
    clip = i;
  }
  picker.value = String(clip);
  $("#prev").disabled = clip === 0;
  $("#next").disabled = clip === data.chapters.length - 1;
  $("#demoNote").textContent = data.events[clip][3 + lang];
}
function stop() {
  recording?.pause();
}
function chooseClip(index, play = false) {
  if (!recording || index < 0 || index >= data.chapters.length) return;
  if (!play) recording.pause();
  recording.currentTime = data.chapters[index].start;
  updateChapter();
  if (play) recording.play().catch(() => {});
}
function bindMovie() {
  if (!recording) {
    recording = document.createElement("video");
    recording.controls = true;
    recording.muted = true;
    recording.playsInline = true;
    recording.preload = "auto";
    const bytes = Uint8Array.from(atob(data.recording), ch => ch.charCodeAt(0));
    recording.src = URL.createObjectURL(new Blob([bytes], {type: "video/webm"}));
    // Open on the enlarged PC-MRA slice; earlier chapters show case preparation.
    recording.currentTime = data.chapters.find(chapter => chapter.id === "window").start;
    recording.addEventListener("loadedmetadata", updateChapter);
    recording.addEventListener("timeupdate", updateChapter);
    recording.addEventListener("seeked", updateChapter);
  }
  recording.setAttribute("aria-label", t("AutoFlow 主动脉 PC-MRA 实机录屏", "AutoFlow aortic PC-MRA screen recording"));
  $("#player .frame").append(recording);
  $("#prev").onclick = () => chooseClip(clip - 1, !recording.paused);
  $("#next").onclick = () => chooseClip(clip + 1, !recording.paused);
  $("#clips").onchange = event => chooseClip(Number(event.target.value), true);
  $("#expandMovie").onclick = () => {
    const resume = !recording.paused;
    $("#zoomContent").append($("#player"));
    $("#zoom").showModal();
    if (resume) recording.play().catch(() => {});
  };
  updateChapter();
}
function methodDetails(topicId) {
  return data.methods[topicId].map((section, i) => {
    const links = (section.refs || []).map(id => {
      const [label, url] = data.citations[id];
      return '<a target="_blank" rel="noopener noreferrer" href="' + esc(url) + '">' + esc(label) + '</a>';
    });
    return '<details data-open="method-' + i + '"><summary>' + esc(loc(section.title)) +
      '</summary><div class="refbody"><p>' + esc(loc(section.body)) + '</p>' +
      (section.formula ? '<pre class="equation">' + esc(section.formula) + '</pre>' : '') +
      (links.length ? '<p class="sources">' + links.join(' · ') + '</p>' : '') + '</div></details>';
  }).join('');
}
function reference() {
  const v = current();
  const dependencies = v[4],
    refs = v[5];
  $("#content").innerHTML =
    '<div class="kicker">' +
    esc(loc(data.groups[v[1]])) +
    "</div><h1>" +
    esc(v[2 + lang]) +
    '</h1><div class="deps">' +
    t("关联步骤", "Related steps") +
    " · " +
    (dependencies.length
      ? dependencies.map((k) => '<a href="#ref/' + k + '">' + esc(title(k)) + "</a>").join(" · ")
      : t("采集数据和标定信息", "Acquisition data and calibration")) +
    '</div><section class="method"><h3>' +
    t("原理与结果判读", "Method and interpretation") +
    "</h3><p>" +
    esc(v[6 + lang]) +
    "</p><p>" +
    esc(v[8 + lang]) +
    "</p></section>" + methodDetails(topic) + "<h2>" +
    t("操作与参数", "Controls and parameters") +
    "</h2>" +
    refs
      .map((key, i) => {
        const [label, body] = data.references[key][lang];
        return (
          '<details data-open="ref-' +
          i +
          '"><summary>' +
          esc(label) +
          '</summary><div class="refbody">' +
          body +
          "</div></details>"
        );
      })
      .join("") +
    '<div class="footnav"><a href="#guide">← ' +
    t("回到临床流程", "Back to the clinical workflow") +
    "</a></div>";
  $("#content")
    .querySelectorAll("table")
    .forEach((table) => {
      const wrap = document.createElement("div");
      wrap.className = "table-scroll";
      wrap.tabIndex = 0;
      table.replaceWith(wrap);
      wrap.append(table);
    });
  bindImages($("#content"));
}
let indexCache = {},
  pending = null;
function entries() {
  if (indexCache[lang]) return indexCache[lang];
  const results = [];
  data.topics.forEach((v) => {
    results.push({
      k: v[0],
      no: -1,
      row: -1,
      label: v[2 + lang],
      text: [v[2 + lang], v[6 + lang], v[8 + lang]].join(" "),
    });
  });
  for (const [k, sections] of Object.entries(data.methods)) {
    sections.forEach((section, i) => {
      const authors = (section.refs || []).map(id => data.citations[id][0]);
      const label = loc(section.title);
      results.push({ k, method: i, label, text: [label, loc(section.body), section.formula, ...authors].join(" ") });
    });
  }
  const seen = new Set();
  for (const v of data.topics) {
    v[5].forEach((key, no) => {
      if (seen.has(key)) return;
      seen.add(key);
      const [label, body] = data.references[key][lang];
      results.push({ k: v[0], no, row: -1, label, text: label });
      const content = document.createElement("template");
      content.innerHTML = body;
      content.content.querySelectorAll("tbody tr").forEach((tr, row) => {
        const first = tr.cells[0]?.textContent.trim();
        if (first)
          results.push({ k: v[0], no, row, label: first, section: label, text: tr.textContent });
      });
    });
  }
  indexCache[lang] = results;
  return results;
}
function search() {
  const box = $("#hits");
  if (!box) return;
  box.replaceChildren();
  const q = query.trim().toLowerCase();
  if (!q) return;
  const list = entries()
    .map((e) => ({
      e,
      rank:
        e.label.toLowerCase() === q
          ? 0
          : e.label.toLowerCase().includes(q)
            ? 1
            : e.text.toLowerCase().includes(q)
              ? 2
              : 3,
    }))
    .filter((r) => r.rank < 3)
    .sort((a, b) => a.rank - b.rank)
    .slice(0, 18);
  if (!list.length) {
    box.textContent = t("没有匹配项", "No matches");
    return;
  }
  for (const { e } of list) {
    const b = document.createElement("button");
    b.textContent = e.label + " · " + (e.section || title(e.k));
    b.onclick = () => {
      pending = e;
      const dest = "#ref/" + e.k;
      if (location.hash === dest) route();
      else location.hash = dest;
    };
    box.append(b);
  }
}
function render() {
  pageLabels();
  rail();
  if (panel === "ref") reference();
  else guide();
}
function route() {
  if ($("#zoom").open) $("#zoom").close();
  stop();
  const h = location.hash.slice(1);
  const dest = h.split("/");
  panel = dest[0] === "ref" ? "ref" : "guide";
  if (panel === "ref" && data.topics.some((v) => v[0] === dest[1])) topic = dest[1];
  render();
  let stage = dest[0] === "stage" ? Number(dest[1]) : Number(h.match(/^([1-5])-/)?.[1]);
  if (pending && panel === "ref") {
    let target = $("h1");
    if (pending.method !== undefined) {
      target = $('[data-open="method-' + pending.method + '"]');
      target.open = true;
    } else if (pending.no >= 0) {
      const d = $('[data-open="ref-' + pending.no + '"]');
      if (d) {
        d.open = true;
        target = d.querySelectorAll("tbody tr")[pending.row] || d;
        target.classList.add("match");
      }
    }
    pending = null;
    target.scrollIntoView({ block: "center" });
  } else if (dest[0] === "demo" && data.chapters.some(c => c.id === dest[1])) {
    chooseClip(data.chapters.findIndex(c => c.id === dest[1]));
    $("#player").scrollIntoView({block: "center"});
  } else if (stage >= 1 && stage <= 5) $("#stage-" + stage).scrollIntoView();
  else scrollTo(0, 0);
}
function language(to) {
  if (lang === to) return;
  const wasPlaying = recording && !recording.paused;
  stop();
  const containers = [
    ...document.querySelectorAll("#content [data-open],#content .stage,#demo,#gestures"),
  ];
  const anchor = containers.filter((el) => el.getBoundingClientRect().top <= innerHeight * 0.26).pop();
  const anchorKey = anchor?.dataset.open,
    anchorId = anchor?.id,
    delta = anchor?.getBoundingClientRect().top,
    y = scrollY;
  const open = [...document.querySelectorAll("details[open]")].map((d) => d.dataset.open);
  const old = anchor?.querySelectorAll("tbody tr");
  const row = old ? [...old].findIndex((r) => r.getBoundingClientRect().bottom > 0) : -1;
  const rowTop = row >= 0 ? old[row].getBoundingClientRect().top : null;
  lang = to;
  try {
    localStorage.setItem("af-handbook-language", lang ? "en" : "zh");
  } catch {}
  render();
  for (const id of open) {
    const d = document.querySelector('[data-open="' + id + '"]');
    if (d) d.open = true;
  }
  const dest = anchorKey
    ? document.querySelector('[data-open="' + anchorKey + '"]')
    : anchorId
      ? document.getElementById(anchorId)
      : null;
  if (dest) {
    const cell = row >= 0 ? dest.querySelectorAll("tbody tr")[row] : null;
    scrollBy(0, (cell || dest).getBoundingClientRect().top - (cell ? rowTop : delta));
  } else scrollTo(0, y);
  if (wasPlaying && panel === "guide") {
    recording.play().catch(() => {});
  }
}
$("#zh").onclick = () => language(0);
$("#en").onclick = () => language(1);
$("#content").onclick = (e) => {
  const watch = e.target.closest("[data-watch]");
  if (watch) {
    chooseClip(data.events.findIndex(event => event[0] === watch.dataset.watch), true);
    $("#player").scrollIntoView({block: "center"});
  }
  const m = e.target.closest("[data-mouse]");
  if (m) {
    mouse = Number(m.dataset.mouse);
    chooseClip(data.events.findIndex((v) => v[0] === ["locate", "rotate", "select", "settings"][mouse]));
    $("#mouseGuide").innerHTML = mouseGuide();
    $('#mouseGuide [data-mouse="' + mouse + '"]').focus();
  }
  const b = e.target.closest("[data-zoom]");
  if (b) {
    const im = new Image();
    im.src = imageURL(b.dataset.zoom);
    im.alt = b.getAttribute("aria-label") || "";
    $("#zoomContent").replaceChildren(im);
    $("#zoom").showModal();
  }
};
$("#closeZoom").onclick = () => $("#zoom").close();
$("#zoom").addEventListener("close", () => {
  const pl = $("#zoomContent #player");
  if (pl && $("#movieHome")) {
    const resume = !recording.paused;
    $("#movieHome").append(pl);
    if (resume) recording.play().catch(() => {});
  }
  $("#zoomContent").replaceChildren();
});
window.addEventListener("hashchange", route);
route();
