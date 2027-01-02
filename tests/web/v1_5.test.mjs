import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { setImmediate } from "node:timers/promises";
import vm from "node:vm";

const source = readFileSync(new URL("../../src/immich_moments/web/static/app.js", import.meta.url), "utf8");
const htmlSource = readFileSync(new URL("../../src/immich_moments/web/templates/index.html", import.meta.url), "utf8");
const cssSource = readFileSync(new URL("../../src/immich_moments/web/static/app.css", import.meta.url), "utf8");

function makeElement(tagName = "div", id = "") {
  const attrs = new Map();
  const classes = new Set();
  const listeners = new Map();
  const el = {
    tagName: tagName.toUpperCase(),
    id,
    value: "",
    textContent: "",
    disabled: false,
    hidden: false,
    inert: false,
    open: false,
    src: "",
    href: "",
    currentTime: 0,
    duration: 120,
    paused: true,
    children: [],
    dataset: {},
    isConnected: true,
    textTracks: [{ mode: "disabled" }],
    classList: {
      toggle(cls, force) {
        if (force === undefined) {
          if (classes.has(cls)) { classes.delete(cls); return false; }
          classes.add(cls); return true;
        }
        if (force) classes.add(cls);
        else classes.delete(cls);
        return Boolean(force);
      },
      add(...items) { for (const c of items) classes.add(c); },
      remove(...items) { for (const c of items) classes.delete(c); },
      contains(c) { return classes.has(c); },
    },
    get className() { return Array.from(classes).join(" "); },
    set className(val) {
      classes.clear();
      for (const part of String(val || "").split(/\s+/).filter(Boolean)) classes.add(part);
    },
    setAttribute(name, val) {
      attrs.set(name, String(val));
      if (name === "src") el.src = String(val);
    },
    getAttribute(name) {
      if (name === "src") return el.src || null;
      return attrs.has(name) ? attrs.get(name) : null;
    },
    removeAttribute(name) {
      attrs.delete(name);
      if (name === "src") el.src = "";
    },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    dispatchEvent(event) {
      const ev = { target: el, preventDefault() {}, ...event };
      for (const fn of listeners.get(ev.type) || []) fn(ev);
    },
    append(...items) {
      for (const item of items) {
        if (typeof item === "string") {
          el.children.push({ nodeType: 3, textContent: item });
        } else if (item) {
          item.parentElement = el;
          el.children.push(item);
        }
      }
    },
    replaceChildren(...items) {
      el.children = [];
      el.append(...items);
    },
    querySelector(sel) {
      return el.querySelectorAll(sel)[0] || null;
    },
    querySelectorAll(sel) {
      const out = [];
      const selectors = sel.split(",").map((s) => s.trim());
      function matchSingle(node, s) {
        if (!node || node.nodeType === 3) return false;
        const parts = s.split(/\s+/);
        const last = parts[parts.length - 1];
        if (last.startsWith(".")) return node.classList.contains(last.slice(1));
        if (last.includes("[")) {
          const [tagPart, attrPart] = last.split("[");
          const attrName = attrPart.replace(/\]$/, "");
          if (tagPart && node.tagName !== tagPart.toUpperCase()) return false;
          return node.dataset[attrName.replace(/^data-/, "")] !== undefined || node.getAttribute(attrName) !== null;
        }
        return node.tagName === last.toUpperCase();
      }
      function walk(node) {
        for (const child of node.children || []) {
          if (child.nodeType === 3) continue;
          if (selectors.some((s) => matchSingle(child, s))) out.push(child);
          walk(child);
        }
      }
      walk(el);
      return out;
    },
    closest(sel) {
      let cur = el;
      while (cur) {
        if (sel.startsWith(".") && cur.classList?.contains(sel.slice(1))) return cur;
        if (sel.includes("[data-")) {
          const m = sel.match(/([a-z]+)\[data-([a-z-]+)\]/i);
          if (m && cur.tagName === m[1].toUpperCase() && cur.dataset?.[m[2]] !== undefined) return cur;
        }
        cur = cur.parentElement || null;
      }
      return null;
    },
    matches(sel) {
      return sel.split(",").map((s) => s.trim().toUpperCase()).includes(el.tagName);
    },
    focus() { el._focused = true; },
    select() {},
    showModal() { el.open = true; },
    close() {
      if (!el.open) return;
      el.open = false;
      el.dispatchEvent({ type: "close" });
    },
    pause() { el.paused = true; },
    play() { el.paused = false; return Promise.resolve(); },
    load() { el._loadedCount = (el._loadedCount || 0) + 1; },
    scrollIntoView() {},
    getBoundingClientRect() { return { left: 10, right: 100, top: 10, bottom: 100 }; },
  };
  return el;
}

function createHarness({
  searchUrl = "",
  overviewData = {
    stats: { scenes: 10, assets: 2, segments: 5, people: 2, clip_model: "ViT", visual_weight: 0.65 },
    top_people: [{ name: "Anna", scenes: 6 }],
    top_albums: [{ name: "Family", videos: 2 }],
    top_labels: [{ label: "birthday cake", scenes: 4 }],
    recent_videos: [{
      asset_id: "vid-1",
      file_name: "party.mp4",
      file_created_at: "2026-06-01T00:00:00Z",
      duration: "02:00",
      scenes: 4,
      label: "birthday cake",
      thumb: "/thumbs/party-0.jpg",
      first_scene_id: 1,
      immich_url: "http://immich/photos/vid-1",
    }],
    health: { pending_visual: 1, pending_audio: 1, failed: 1, unavailable: 0, problems: [{ asset_id: "bad-1", file_name: "broken.mp4", status: "failed", error: "corrupt" }] },
  },
  assetDetail = null,
  searchResponses = [],
  darkSystem = false,
} = {}) {
  const nodes = new Map();
  const ids = [
    ["search", "form"], ["q", "input"], ["weight", "input"], ["weight-value", "output"],
    ["people", "select"], ["albums", "select"], ["since", "input"], ["until", "input"],
    ["filters", "div"], ["results", "div"], ["hint", "p"], ["theme", "button"],
    ["index-health", "span"], ["health-pill", "button"], ["health-summary", "p"], ["health-problems", "ul"],
    ["date-presets", "span"], ["blend-presets", "span"], ["group-toggle", "span"], ["sort-control", "span"], ["filters-badge", "span"],
    ["pager", "div"], ["pager-summary", "span"], ["load-more", "button"],
    ["theater", "dialog"], ["theater-title", "h2"], ["theater-meta", "p"], ["theater-close", "button"],
    ["theater-video", "video"], ["theater-track", "track"], ["theater-video-error", "p"],
    ["theater-back5", "button"], ["theater-fwd5", "button"], ["theater-restart", "button"],
    ["theater-copy-link", "button"], ["theater-vtt", "a"], ["theater-immich", "a"],
    ["theater-scenes", "ol"], ["theater-lines", "ol"], ["theater-transcript-empty", "p"],
    ["theater-copy-transcript", "button"], ["theater-status", "p"], ["shortcuts", "div"],
  ];
  for (const [id, tag] of ids) nodes.set(id, makeElement(tag, id));
  nodes.get("weight").value = "0.65";

  const submitBtn = makeElement("button");
  nodes.get("search").append(submitBtn);

  // Populate segmented preset buttons
  for (const [range] of [["30d"], ["1y"], ["all"]]) {
    const b = makeElement("button");
    b.dataset.range = range;
    nodes.get("date-presets").append(b);
  }
  for (const w of ["0.00", "0.65", "1.00"]) {
    const b = makeElement("button");
    b.dataset.weight = w;
    nodes.get("blend-presets").append(b);
  }
  for (const g of ["scenes", "video"]) {
    const b = makeElement("button");
    b.dataset.group = g;
    nodes.get("group-toggle").append(b);
  }
  for (const s of ["newest", "oldest"]) {
    const b = makeElement("button");
    b.dataset.sort = s;
    nodes.get("sort-control").append(b);
  }

  const themeMeta = { content: "light dark" };
  const docListeners = new Map();
  const winListeners = new Map();
  const storage = new Map();
  const clipboard = [];
  const fetchUrls = [];
  const history = [];
  let searchCall = 0;

  const context = vm.createContext({
    document: {
      documentElement: { dataset: {} },
      activeElement: null,
      title: "immich-moments",
      getElementById: (id) => nodes.get(id),
      createElement: (tag) => makeElement(tag),
      createElementNS: (_ns, tag) => makeElement(tag),
      createTextNode: (t) => ({ nodeType: 3, textContent: t }),
      querySelector: (sel) => {
        if (sel === 'meta[name="color-scheme"]') return themeMeta;
        return null;
      },
      addEventListener: (t, fn) => docListeners.set(t, fn),
    },
    window: {
      addEventListener: (t, fn) => {
        if (!winListeners.has(t)) winListeners.set(t, []);
        winListeners.get(t).push(fn);
      },
    },
    location: { search: searchUrl, origin: "http://localhost:8000" },
    history: {
      pushState: (_s, _u, url) => history.push(url),
      replaceState: (_s, _u, url) => history.push(url),
    },
    localStorage: {
      getItem: (k) => (storage.has(k) ? storage.get(k) : null),
      setItem: (k, v) => storage.set(k, String(v)),
      removeItem: (k) => storage.delete(k),
    },
    navigator: {
      clipboard: {
        writeText: async (text) => { clipboard.push(text); },
      },
    },
    matchMedia: () => ({ matches: darkSystem }),
    HTMLDialogElement: { prototype: { closedBy: "any" } },
    CSS: { supports: () => true },
    URLSearchParams,
    AbortController,
    Date,
    setTimeout,
    clearTimeout,
    fetch: async (url) => {
      fetchUrls.push(url);
      if (url === "/api/overview") return { ok: true, json: async () => overviewData };
      if (url === "/api/people") return { ok: true, json: async () => ({ people: [] }) };
      if (url === "/api/albums") return { ok: true, json: async () => ({ albums: [] }) };
      if (url.startsWith("/api/assets/")) {
        return {
          ok: true,
          json: async () => assetDetail || {
            asset_id: "vid-1",
            file_name: "party.mp4",
            file_created_at: "2026-06-01T00:00:00Z",
            duration: "02:00",
            albums: ["Family"],
            video_url: "/api/videos/vid-1",
            subtitles_url: "/api/assets/vid-1/subtitles.vtt",
            immich_url: "http://immich/photos/vid-1",
            scenes: [
              { scene_id: 1, scene_index: 0, start_seconds: 0, end_seconds: 10, timestamp: "00:00", label: "intro", thumb: "/thumbs/p0.jpg", people: ["Anna"] },
              { scene_id: 2, scene_index: 1, start_seconds: 10, end_seconds: 25, timestamp: "00:10", label: "cake", thumb: "/thumbs/p1.jpg", people: [] },
            ],
            transcript_segments: [
              { id: 10, scene_id: 2, start_seconds: 12, end_seconds: 16, timestamp: "00:12", text: "blowing out <script>alert(1)</script> candles" },
            ],
          },
        };
      }
      if (url.startsWith("/api/search?")) {
        const resp = searchResponses[searchCall++] || { query: "", people: [], albums: [], hits: [], count: 0, total: 0, has_more: false };
        return { ok: true, json: async () => resp };
      }
      return { ok: false, statusText: "Not found", json: async () => ({}) };
    },
  });

  vm.runInContext(source, context);
  return {
    nodes,
    themeMeta,
    storage,
    clipboard,
    fetchUrls,
    history,
    winListeners,
    evaluate: (code) => vm.runInContext(code, context),
  };
}

function collectText(node) {
  if (!node) return "";
  if (node.nodeType === 3) return node.textContent;
  if (node.children?.length) return node.children.map(collectText).join("");
  return node.textContent || "";
}

test("template, css, and js contain zero em dashes and zero innerHTML", () => {
  for (const [name, content] of [["index.html", htmlSource], ["app.css", cssSource], ["app.js", source]]) {
    assert.equal(content.includes("\u2014"), false, `${name} must not contain em dash`);
    assert.equal(/\binnerHTML\b/.test(content), false, `${name} must not use innerHTML`);
  }
  assert.match(htmlSource, /<meta name="color-scheme" content="light dark">/);
  assert.match(htmlSource, /<dialog id="theater" closedby="any"/);
  assert.match(htmlSource, /<track id="theater-track" kind="subtitles"/);
  assert.match(cssSource, /forced-colors:\s*active/);
  assert.match(cssSource, /pointer:\s*coarse/);
  assert.match(cssSource, /scroll-padding-top:\s*148px/);
  const radials = cssSource.match(/radial-gradient\([^)]*\)/g) || [];
  assert.ok(radials.every((r) => r.includes("--dot-grid")), `unexpected radial-gradient: ${radials.join(", ")}`);
  assert.equal(cssSource.includes("dashed"), false, "no dashed borders");
});

test("highlightText creates safe mark elements without HTML injection", () => {
  const page = createHarness();
  const target = makeElement("span");
  page.evaluate("globalThis._t = null;");
  const fn = page.evaluate("highlightText");
  fn(target, 'He said <script>alert(1)</script> about "candles" and cake', "candles <script>");
  const marks = target.querySelectorAll("mark");
  assert.deepEqual(marks.map((m) => m.textContent), ["script", "script", "candles"]);
  assert.equal(collectText(target), 'He said <script>alert(1)</script> about "candles" and cake');
});

test("overview populates landing sections and index health indicator", async () => {
  const page = createHarness();
  await setImmediate();
  const healthWrap = page.nodes.get("index-health");
  assert.equal(healthWrap.hidden, false);
  assert.equal(page.nodes.get("health-pill").textContent, "2 pending · 1 failed");
  assert.equal(page.nodes.get("health-pill").dataset.severity, "err");
  assert.equal(page.nodes.get("health-problems").children.length, 1);

  const landing = page.nodes.get("results").querySelector(".landing");
  assert.ok(landing, "landing container should render");
  const recentStrip = page.nodes.get("results").querySelector("#recent-videos");
  assert.ok(recentStrip || page.nodes.get("results").querySelectorAll(".recent-card").length === 1);
});

test("pagination appends hits with offset and updates pager summary", async () => {
  const hit = (i) => ({
    scene_id: i,
    asset_id: `vid-${i}`,
    file_name: `clip-${i}.mp4`,
    scene_index: 0,
    moment_seconds: 5,
    timestamp: "00:05",
    duration: "00:10",
    label: "candles",
    people: [],
    transcript: "happy candles",
    score: 0.9,
    visual_score: 0.8,
    text_score: 0.5,
    thumb: `/thumbs/${i}.jpg`,
    immich_url: `http://immich/photos/vid-${i}`,
    more_in_video: 0,
  });
  const page = createHarness({
    searchResponses: [
      { query: "candles", people: [], albums: [], hits: [hit(1), hit(2)], count: 2, total: 3, has_more: true },
      { query: "candles", people: [], albums: [], hits: [hit(3)], count: 1, total: 3, has_more: false },
    ],
  });
  await setImmediate();
  page.nodes.get("q").value = "candles";
  await page.evaluate("run()");
  assert.equal(page.nodes.get("results").querySelectorAll(".hit").length, 2);
  assert.equal(page.nodes.get("pager").hidden, false);
  assert.equal(page.nodes.get("pager-summary").textContent, "Showing 2 of 3 scenes");

  page.nodes.get("load-more").dispatchEvent({ type: "click" });
  await setImmediate();
  const searchCalls = page.fetchUrls.filter((u) => u.startsWith("/api/search?"));
  assert.match(searchCalls[0], /offset=0/);
  assert.match(searchCalls[1], /offset=2/);
  assert.equal(page.nodes.get("results").querySelectorAll(".hit").length, 3);
  assert.equal(page.nodes.get("pager").hidden, true);
});

test("group_by=video shows +N more in this video and browse sort toggles only when browsing", async () => {
  const sampleResp = {
    query: "",
    people: ["Anna"],
    albums: [],
    hits: [{
      scene_id: 1, asset_id: "vid-1", file_name: "party.mp4", scene_index: 0,
      moment_seconds: 10, timestamp: "00:10", duration: "00:10", label: "cake",
      people: ["Anna"], transcript: "", score: 0, visual_score: 0, text_score: 0,
      thumb: "/thumbs/1.jpg", immich_url: "http://immich/1", more_in_video: 4,
    }],
    count: 1, total: 1, has_more: false,
  };
  const page = createHarness({
    searchResponses: [sampleResp, sampleResp],
  });
  await setImmediate();

  // Empty landing must hide sortControl
  assert.equal(page.nodes.get("sort-control").hidden, true);

  // Browsing with person filter shows sortControl
  page.evaluate('addFilter("person", "Anna")');
  await setImmediate();
  assert.equal(page.nodes.get("sort-control").hidden, false);

  // Switch group toggle to video
  const videoBtn = page.nodes.get("group-toggle").querySelectorAll("button")[1];
  page.nodes.get("group-toggle").dispatchEvent({ type: "click", target: videoBtn });
  await setImmediate();
  const lastSearch = page.fetchUrls.filter((u) => u.startsWith("/api/search?")).at(-1);
  assert.match(lastSearch, /group_by=video/);
  assert.equal(page.history.at(-1).includes("group=video"), true);
  assert.equal(page.nodes.get("results").querySelectorAll(".more-in-video").length, 1);

  // Toggle sort order keeps both aria-pressed and .active class in sync
  const [newestBtn, oldestBtn] = page.nodes.get("sort-control").querySelectorAll("button");
  page.nodes.get("sort-control").dispatchEvent({ type: "click", target: oldestBtn });
  assert.equal(oldestBtn.getAttribute("aria-pressed"), "true");
  assert.equal(oldestBtn.classList.contains("active"), true);
  assert.equal(newestBtn.getAttribute("aria-pressed"), "false");
  assert.equal(newestBtn.classList.contains("active"), false);

  // Typing a query hides sortControl
  page.nodes.get("q").value = "cake";
  page.nodes.get("q").dispatchEvent({ type: "input" });
  assert.equal(page.nodes.get("sort-control").hidden, true);
});

test("video theater loads asset detail, syncs playback, copies link, and cleans up on close", async () => {
  const page = createHarness();
  await setImmediate();
  page.nodes.get("q").value = "candles";

  const invoker = makeElement("button");
  await page.evaluate("openTheater")({
    assetId: "vid-1",
    sceneId: 2,
    startSeconds: 15,
    exactStart: false,
    fileName: "party.mp4",
    immichUrl: "http://immich/photos/vid-1",
    invoker,
  });

  const theater = page.nodes.get("theater");
  const video = page.nodes.get("theater-video");
  const track = page.nodes.get("theater-track");
  assert.equal(theater.open, true);
  assert.equal(video.src, "/api/videos/vid-1");
  assert.equal(track.src, "/api/assets/vid-1/subtitles.vtt");
  assert.equal(page.nodes.get("theater-scenes").children.length, 2);
  assert.equal(page.nodes.get("theater-lines").children.length, 1);
  assert.equal(page.nodes.get("theater-lines").querySelectorAll("mark").length, 1);

  // Simulate loadedmetadata -> seeks to momentSeconds - 3 = 12
  video.dispatchEvent({ type: "loadedmetadata" });
  assert.equal(video.currentTime, 12);

  // timeupdate at 13s activates scene 2 and transcript line 10
  video.currentTime = 13;
  video.dispatchEvent({ type: "timeupdate" });
  const sceneItems = page.nodes.get("theater-scenes").children;
  assert.equal(sceneItems[1].classList.contains("is-active"), true);
  const lineBtns = page.nodes.get("theater-lines").querySelectorAll(".line-btn");
  assert.equal(lineBtns[0].classList.contains("is-active"), true);

  // Copy timestamp link
  page.nodes.get("theater-copy-link").dispatchEvent({ type: "click" });
  await setImmediate();
  assert.equal(page.clipboard[0], "http://localhost:8000/?asset=vid-1&scene=2&t=13");

  // Close & cleanup
  await page.evaluate("closeTheater()");
  assert.equal(theater.open, false);
  assert.equal(video.src, "");
  assert.equal(track.src, "");
  assert.equal(page.nodes.get("theater-scenes").children.length, 0);
  assert.equal(page.nodes.get("theater-lines").children.length, 0);
  assert.equal(invoker._focused, true);
});

test("theme toggle updates meta color-scheme and syncs across tabs via storage event", () => {
  const page = createHarness({ darkSystem: false });
  assert.equal(page.themeMeta.content, "light dark");

  // Toggle from system light -> explicit dark
  page.nodes.get("theme").dispatchEvent({ type: "click" });
  assert.equal(page.themeMeta.content, "dark");
  assert.equal(page.evaluate("document.documentElement.dataset.theme"), "dark");
  assert.equal(page.storage.get("booyaka:theme"), "dark");

  // Toggle back to explicit light
  page.nodes.get("theme").dispatchEvent({ type: "click" });
  assert.equal(page.themeMeta.content, "light");
  assert.equal(page.evaluate("document.documentElement.dataset.theme"), "light");
  assert.equal(page.storage.get("booyaka:theme"), "light");

  // Cross-tab storage event
  for (const fn of page.winListeners.get("storage") || []) {
    fn({ key: "booyaka:theme", newValue: "dark" });
  }
  assert.equal(page.themeMeta.content, "dark");
  assert.equal(page.evaluate("document.documentElement.dataset.theme"), "dark");

  // Same-origin postMessage sync; ignore cross-origin
  for (const fn of page.winListeners.get("message") || []) {
    fn({ origin: "https://evil.example", data: { type: "booyaka:theme", theme: "light" } });
  }
  assert.equal(page.themeMeta.content, "dark");
  for (const fn of page.winListeners.get("message") || []) {
    fn({ origin: "http://localhost:8000", data: { type: "booyaka:theme", theme: "light" } });
  }
  assert.equal(page.themeMeta.content, "light");
  assert.equal(page.storage.get("booyaka:theme"), "light");
});

test("blend and date presets sync aria-pressed and trigger search", async () => {
  const page = createHarness({
    searchResponses: [
      { query: "cake", people: [], albums: [], hits: [], count: 0, total: 0, has_more: false },
      { query: "cake", people: [], albums: [], hits: [], count: 0, total: 0, has_more: false },
    ],
  });
  await setImmediate();

  // Blend presets update weight and filters-badge
  page.nodes.get("q").value = "cake";
  const speechBtn = page.nodes.get("blend-presets").querySelectorAll("button")[0];
  page.nodes.get("blend-presets").dispatchEvent({ type: "click", target: speechBtn });
  await setImmediate();
  assert.equal(page.nodes.get("weight").value, "0.00");
  assert.equal(speechBtn.getAttribute("aria-pressed"), "true");
  assert.equal(page.nodes.get("filters-badge").hidden, false);
  assert.equal(page.nodes.get("filters-badge").textContent, "1");

  const d30Btn = page.nodes.get("date-presets").querySelectorAll("button")[0];
  page.nodes.get("date-presets").dispatchEvent({ type: "click", target: d30Btn });
  await setImmediate();
  assert.notEqual(page.nodes.get("since").value, "");
  assert.equal(d30Btn.getAttribute("aria-pressed"), "true");
  assert.equal(page.nodes.get("date-presets").querySelectorAll("button")[2].getAttribute("aria-pressed"), "false");
  assert.equal(page.nodes.get("filters-badge").textContent, "2");
});

test("deep-link URL opens theater directly and cleans URL on close", async () => {
  const page = createHarness({ searchUrl: "?asset=vid-1&scene=2&t=14" });
  await setImmediate();
  const theater = page.nodes.get("theater");
  assert.equal(theater.open, true);
  const video = page.nodes.get("theater-video");
  video.dispatchEvent({ type: "loadedmetadata" });
  assert.equal(video.currentTime, 14);

  // [ and ] scene jump + Space play/pause inside theater
  for (const fn of page.winListeners.get("keydown") || []) {
    fn({ key: "[", target: theater, preventDefault() {} });
  }
  assert.equal(video.currentTime, 0);

  for (const fn of page.winListeners.get("keydown") || []) {
    fn({ key: "]", target: theater, preventDefault() {} });
  }
  assert.equal(video.currentTime, 10);

  await page.evaluate("closeTheater()");
  assert.equal(theater.open, false);
  assert.equal(page.history.at(-1), "/");
});

test("J and K move focus across distinct result cards rather than staying on card 0", async () => {
  const hit = (i) => ({
    scene_id: i, asset_id: `vid-${i}`, file_name: `clip-${i}.mp4`, scene_index: 0,
    moment_seconds: 5, timestamp: "00:05", duration: "00:10", label: "cake",
    people: [], transcript: "", score: 0.9, visual_score: 0.8, text_score: 0,
    thumb: `/thumbs/${i}.jpg`, immich_url: `http://immich/${i}`, more_in_video: 0,
  });
  const page = createHarness({
    searchResponses: [{ query: "cake", people: [], albums: [], hits: [hit(1), hit(2), hit(3)], count: 3, total: 3, has_more: false }],
  });
  await setImmediate();
  page.nodes.get("q").value = "cake";
  await page.evaluate("run()");

  const cards = page.nodes.get("results").querySelectorAll(".hit");
  const triggers = cards.map((c) => c.querySelector(".thumb-trigger"));
  for (const t of triggers) {
    t.focus = () => {
      t._focused = true;
      page.evaluate("document").activeElement = t;
    };
  }

  const keydown = (key) => {
    for (const fn of page.winListeners.get("keydown") || []) {
      fn({ key, target: page.nodes.get("results"), preventDefault() {} });
    }
  };

  keydown("j");
  assert.equal(page.evaluate("document").activeElement, triggers[0]);
  keydown("j");
  assert.equal(page.evaluate("document").activeElement, triggers[1]);
  keydown("j");
  assert.equal(page.evaluate("document").activeElement, triggers[2]);
  keydown("k");
  assert.equal(page.evaluate("document").activeElement, triggers[1]);
});

test("copyWithFeedback does not show Copied when clipboard API is unavailable", async () => {
  const page = createHarness();
  await setImmediate();
  page.evaluate("navigator").clipboard = undefined;
  const btn = makeElement("button");
  btn.textContent = "Copy timestamp link";
  await page.evaluate("copyWithFeedback")(btn, "http://example.com/?t=1", "Timestamp link copied");
  assert.equal(btn.textContent, "Copy timestamp link");
  assert.equal(page.nodes.get("theater-status").textContent, "Copy failed");
});
