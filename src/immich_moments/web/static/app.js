const form = document.getElementById("search");
const box = document.getElementById("q");
const weight = document.getElementById("weight");
const weightValue = document.getElementById("weight-value");
const people = document.getElementById("people");
const albums = document.getElementById("albums");
const since = document.getElementById("since");
const until = document.getElementById("until");
const filters = document.getElementById("filters");
const results = document.getElementById("results");
const hint = document.getElementById("hint");
const themeButton = document.getElementById("theme");
const button = form?.querySelector?.("button");

const indexHealth = document.getElementById("index-health");
const healthPill = document.getElementById("health-pill");
const healthSummary = document.getElementById("health-summary");
const healthProblems = document.getElementById("health-problems");
const ledgerStatus = document.getElementById("ledger-status");
const ledgerLatest = document.getElementById("ledger-latest");
const datePresets = document.getElementById("date-presets");
const blendPresets = document.getElementById("blend-presets");
const groupToggle = document.getElementById("group-toggle");
const sortControl = document.getElementById("sort-control");
const filtersBadge = document.getElementById("filters-badge");
const pager = document.getElementById("pager");
const pagerSummary = document.getElementById("pager-summary");
const loadMoreBtn = document.getElementById("load-more");

const theater = document.getElementById("theater");
const theaterTitle = document.getElementById("theater-title");
const theaterMeta = document.getElementById("theater-meta");
const theaterCloseBtn = document.getElementById("theater-close");
const theaterVideo = document.getElementById("theater-video");
const theaterTrack = document.getElementById("theater-track");
const theaterVideoError = document.getElementById("theater-video-error");
const theaterBack5 = document.getElementById("theater-back5");
const theaterFwd5 = document.getElementById("theater-fwd5");
const theaterRestart = document.getElementById("theater-restart");
const theaterCopyLink = document.getElementById("theater-copy-link");
const theaterVtt = document.getElementById("theater-vtt");
const theaterImmich = document.getElementById("theater-immich");
const theaterScenesEl = document.getElementById("theater-scenes");
const theaterLinesEl = document.getElementById("theater-lines");
const theaterTranscriptEmpty = document.getElementById("theater-transcript-empty");
const theaterCopyTranscript = document.getElementById("theater-copy-transcript");
const theaterStatus = document.getElementById("theater-status");
const themeMeta = document.querySelector?.('meta[name="color-scheme"]');

// Every chip is {kind, name}, where kind is the query parameter it becomes: person or album.
const active = [];
let like = null;
let reference = null;
let inflight = null;
let typing = null;
let slow = null;

let currentGroup = "scenes";
let currentSort = "newest";
let currentOffset = 0;
let loadedHits = [];
let lastSearchTotal = 0;
let lastHasMore = false;
let overviewData = null;

let theaterAbort = null;
let theaterInvoker = null;
let theaterDeepLinked = false;
let pointerDownOutside = false;
let lastSceneInteraction = 0;
let lastTranscriptScroll = 0;
let theaterState = {
  assetId: null,
  sceneId: null,
  targetStart: 0,
  scenes: [],
  segments: [],
  fileName: "",
  immichUrl: "",
};

// The server renders its configured blend into the slider, so this is the value a URL can leave
// out. Anything else has to travel in the link, or a shared result set is not the one you saw.
const DEFAULT_WEIGHT = weight.value;
const TYPING_PAUSE = 350;
const PAGE_SIZE = 24;
// Below this a spinner state would flash and read as a glitch, so the old results just stay.
const SKELETON_AFTER = 200;
const EXAMPLES = ["blowing out candles", "a train at night", "someone laughing", "a birthday cake"];

weight.addEventListener("input", showWeight);
weight.addEventListener("change", () => {
  if (anything()) run();
});

form.addEventListener("submit", (event) => {
  if (event.isComposing) return;
  event.preventDefault();
  clearTimeout(typing);
  if (box.value.trim()) clearLike();
  if (anything()) run();
});

box.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.isComposing || event.keyCode === 229)) {
    event.preventDefault();
  }
});

// Typing searches on its own after a pause, so the button is a confirmation rather than a toll.
box.addEventListener("input", () => {
  clearTimeout(typing);
  syncSortControl();
  typing = setTimeout(() => {
    if (box.value.trim()) clearLike();
    rerunOrClear(false);
  }, TYPING_PAUSE);
});

for (const [menu, kind] of [[people, "person"], [albums, "album"]]) {
  menu.addEventListener("change", () => {
    addFilter(kind, menu.value);
    menu.value = "";
  });
}

for (const input of [since, until]) {
  input.addEventListener("change", () => {
    syncDatePresets();
    rerunOrClear();
  });
}

blendPresets?.addEventListener("click", (event) => {
  const btn = event.target.closest?.("button[data-weight]");
  if (!btn) return;
  weight.value = btn.dataset.weight;
  showWeight();
  if (anything()) run();
});

datePresets?.addEventListener("click", (event) => {
  const btn = event.target.closest?.("button[data-range]");
  if (!btn) return;
  const range = btn.dataset.range;
  if (range === "30d") {
    since.value = isoDaysAgo(30);
    until.value = "";
  } else if (range === "1y") {
    since.value = isoDaysAgo(365);
    until.value = "";
  } else {
    since.value = "";
    until.value = "";
  }
  syncDatePresets();
  rerunOrClear();
});

groupToggle?.addEventListener("click", (event) => {
  const btn = event.target.closest?.("button[data-group]");
  if (!btn) return;
  const next = btn.dataset.group === "video" ? "video" : "scenes";
  if (next === currentGroup) return;
  currentGroup = next;
  syncGroupToggle();
  if (anything()) run();
});

sortControl?.addEventListener("click", (event) => {
  const btn = event.target.closest?.("button[data-sort]");
  if (!btn || btn.disabled) return;
  const next = btn.dataset.sort === "oldest" ? "oldest" : "newest";
  if (next === currentSort) return;
  currentSort = next;
  syncSortControl();
  if (anything()) run();
});

loadMoreBtn?.addEventListener("click", () => {
  if (!lastHasMore || loadMoreBtn.disabled) return;
  run(false, true);
});

themeButton.addEventListener("click", () => {
  const next = currentTheme() === "dark" ? "light" : "dark";
  applyTheme(next);
  try { localStorage.setItem("booyaka:theme", next); } catch {}
});

window.addEventListener("storage", (event) => {
  if (event.key !== "booyaka:theme") return;
  const val = event.newValue === "light" || event.newValue === "dark"
    ? event.newValue
    : (systemDark() ? "dark" : "light");
  applyTheme(val);
});

window.addEventListener("message", (event) => {
  if (event.origin !== window.location.origin) return;
  if (event.data?.type !== "booyaka:theme") return;
  const t = event.data.theme;
  if (t !== "light" && t !== "dark") return;
  applyTheme(t);
  try { localStorage.setItem("booyaka:theme", t); } catch {}
});

setupTheaterEvents();

window.addEventListener("keydown", (event) => {
  const target = event.target;
  const inField = Boolean(target?.matches?.("input, select, textarea"));
  const theaterOpen = Boolean(theater?.open);

  if ((event.ctrlKey || event.metaKey) && event.key === "Enter" && !theaterOpen) {
    if (button && !button.disabled && anything()) {
      event.preventDefault();
      clearTimeout(typing);
      if (box.value.trim()) clearLike();
      run();
    }
    return;
  }

  if (theaterOpen) {
    handleTheaterKeydown(event);
    return;
  }

  // The box is autofocused, so "?" has to survive an empty one or the shortcut is unreachable.
  const midQuery = inField && target.value !== "";
  if (event.key === "/" && !inField && !event.ctrlKey && !event.metaKey && !event.altKey) {
    event.preventDefault();
    box.focus();
    box.select();
  } else if (event.key === "?" && !midQuery && !event.ctrlKey && !event.metaKey && !event.altKey) {
    event.preventDefault();
    document.getElementById("shortcuts")?.togglePopover?.();
  } else if ((event.key === "j" || event.key === "k") && !inField && !event.ctrlKey && !event.metaKey && !event.altKey) {
    moveCardFocus(event.key === "j" ? 1 : -1);
  } else if (event.key === "Escape") {
    const openPopover = document.querySelector?.("[popover]:popover-open");
    if (openPopover) {
      openPopover.hidePopover?.();
    } else if (box.value) {
      box.value = "";
      clearTimeout(typing);
      rerunOrClear();
    } else if (anything()) {
      active.length = 0;
      since.value = "";
      until.value = "";
      clearLike();
      syncDatePresets();
      rerunOrClear();
    }
  }
});

window.addEventListener("popstate", () => readUrl(false));

loadMenu(people, "/api/people", (data) => data.people.map((p) => ({ name: p.name, count: p.scenes })));
loadMenu(albums, "/api/albums", (data) => data.albums.map((a) => ({ name: a.name, count: a.videos })));
loadOverview();
readUrl(false);

function systemDark() {
  return Boolean(matchMedia?.("(prefers-color-scheme: dark)")?.matches);
}

function currentTheme(sysDark = systemDark()) {
  const metaVal = themeMeta?.content;
  if (metaVal === "light" || metaVal === "dark") return metaVal;
  const attrVal = document.documentElement?.dataset?.theme;
  if (attrVal === "light" || attrVal === "dark") return attrVal;
  return sysDark ? "dark" : "light";
}

function applyTheme(mode) {
  if (themeMeta) themeMeta.content = mode;
  if (document.documentElement?.dataset) {
    if (mode === "light" || mode === "dark") {
      document.documentElement.dataset.theme = mode;
    } else {
      delete document.documentElement.dataset.theme;
    }
  }
}

function isoDaysAgo(days) {
  const d = new Date(Date.now() - days * 86400000);
  const y = d.getFullYear();
  const m = String(d.getMonth() + 1).padStart(2, "0");
  const day = String(d.getDate()).padStart(2, "0");
  return `${y}-${m}-${day}`;
}

function syncPressedGroup(container, matcher) {
  if (!container?.querySelectorAll) return;
  for (const btn of container.querySelectorAll("button")) {
    const activeState = Boolean(matcher(btn));
    btn.setAttribute("aria-pressed", activeState ? "true" : "false");
    btn.classList.toggle("active", activeState);
  }
}

function syncBlendPresets() {
  const num = Number(weight.value);
  syncPressedGroup(blendPresets, (btn) => Math.abs(Number(btn.dataset.weight) - num) < 0.01);
}

function syncDatePresets() {
  const d30 = isoDaysAgo(30);
  const d365 = isoDaysAgo(365);
  const hasRange = Boolean(since.value || until.value);
  syncPressedGroup(datePresets, (btn) => {
    const r = btn.dataset.range;
    if (r === "30d") return !until.value && since.value === d30;
    if (r === "1y") return !until.value && since.value === d365;
    return !hasRange;
  });
  syncFilterBadge();
}

function syncFilterBadge() {
  if (!filtersBadge) return;
  const count =
    active.length +
    (since.value || until.value ? 1 : 0) +
    (weight.value !== DEFAULT_WEIGHT ? 1 : 0) +
    (like ? 1 : 0);
  filtersBadge.hidden = count === 0;
  filtersBadge.textContent = String(count);
}

function syncGroupToggle() {
  syncPressedGroup(groupToggle, (btn) => btn.dataset.group === currentGroup);
}

function syncSortControl() {
  if (!sortControl) return;
  const browsing = anything() && !box.value.trim() && !like;
  sortControl.hidden = !browsing;
  if (sortControl.querySelectorAll) {
    for (const btn of sortControl.querySelectorAll("button")) {
      btn.disabled = !browsing;
      btn.setAttribute("aria-pressed", btn.dataset.sort === currentSort ? "true" : "false");
    }
  }
}

function moveCardFocus(delta) {
  const cards = Array.from(results?.querySelectorAll?.(".hit") || []);
  const triggers = cards
    .map((cardEl) => cardEl.querySelector?.(".thumb-trigger") || cardEl.querySelector?.(".play-moment"))
    .filter(Boolean);
  if (!triggers.length) return;
  const currentCard = document.activeElement?.closest?.(".hit");
  const currentIdx = currentCard ? cards.indexOf(currentCard) : -1;
  const nextIdx = currentIdx < 0
    ? (delta > 0 ? 0 : triggers.length - 1)
    : Math.max(0, Math.min(triggers.length - 1, currentIdx + delta));
  triggers[nextIdx]?.focus?.();
}

function anything() {
  return Boolean(box.value.trim() || active.length || like || since.value || until.value);
}

function readUrl(push) {
  const params = new URLSearchParams(location.search);
  box.value = params.get("q") || "";
  weight.value = params.get("weight") || DEFAULT_WEIGHT;
  like = params.get("like") ? Number(params.get("like")) : null;
  since.value = params.get("since") || "";
  until.value = params.get("until") || "";
  currentGroup = (params.get("group") || params.get("group_by")) === "video" ? "video" : "scenes";
  currentSort = params.get("sort") === "oldest" ? "oldest" : "newest";
  reference = null;
  active.length = 0;
  for (const kind of ["person", "album"]) {
    for (const name of params.getAll(kind)) active.push({ kind, name });
  }
  showWeight();
  syncDatePresets();
  syncGroupToggle();
  syncSortControl();
  drawFilters();

  if (anything()) run(push);
  else showEmpty();

  const deepAsset = params.get("asset");
  if (deepAsset && theater) {
    const deepScene = params.get("scene");
    const deepTime = params.get("t");
    theaterDeepLinked = true;
    openTheater({
      assetId: deepAsset,
      sceneId: deepScene ? Number(deepScene) : null,
      startSeconds: deepTime !== null ? Math.max(0, Number(deepTime) || 0) : 0,
      exactStart: true,
    });
  }
}

function addFilter(kind, name) {
  if (!name || active.some((f) => f.kind === kind && f.name === name)) return;
  active.push({ kind, name });
  syncSortControl();
  drawFilters();
  run();
}

function removeFilter(filter) {
  const at = active.indexOf(filter);
  if (at < 0) return;
  active.splice(at, 1);
  drawFilters();
  rerunOrClear();
}

function showLike(hit) {
  like = hit.scene_id;
  reference = hit;
  box.value = "";
  syncSortControl();
  drawFilters();
  run();
}

function clearLike() {
  like = null;
  reference = null;
  syncSortControl();
  drawFilters();
}

function rerunOrClear(push = true) {
  syncSortControl();
  if (anything()) {
    run(push);
    return;
  }
  showEmpty();
  title("");
  history.pushState({}, "", "/");
}

async function loadMenu(menu, url, entries) {
  try {
    const response = await fetch(url);
    const data = await response.json();
    const options = entries(data);
    for (const entry of options) {
      const option = document.createElement("option");
      option.value = entry.name;
      option.textContent = `${entry.name} (${entry.count})`;
      menu.append(option);
    }
    menu.disabled = options.length === 0;
  } catch {
    menu.disabled = true;
  }
}

async function loadOverview() {
  try {
    const response = await fetch("/api/overview");
    if (response?.ok === false) return;
    const data = await response.json();
    if (!data || typeof data !== "object") return;
    overviewData = data;
    renderHealth(data.health);
    if (ledgerLatest) {
      const latestDate = data.recent_videos?.[0]?.file_created_at?.slice?.(0, 10);
      if (latestDate) {
        ledgerLatest.textContent = `Latest clip ${latestDate}`;
        ledgerLatest.hidden = false;
      } else {
        ledgerLatest.hidden = true;
      }
    }
    if (!anything() && !inflight && results?.querySelector?.(".landing")) {
      showEmpty();
    }
  } catch {
    // Overview is progressive; landing gracefully falls back to EXAMPLES.
  }
}

function renderHealth(health) {
  if (!indexHealth || !healthPill) return;
  const pending = (health?.pending_visual || 0) + (health?.pending_audio || 0);
  const failed = health?.failed || 0;
  if (ledgerStatus) {
    ledgerStatus.classList.remove("metric-ok", "metric-ochre", "metric-warn");
    if (failed > 0) {
      ledgerStatus.textContent = `${failed} failed`;
      ledgerStatus.classList.add("metric-warn");
    } else if (pending > 0) {
      ledgerStatus.textContent = `${pending} pending`;
      ledgerStatus.classList.add("metric-ochre");
    } else {
      ledgerStatus.textContent = "Ready";
      ledgerStatus.classList.add("metric-ok");
    }
  }
  if (pending === 0 && failed === 0) {
    indexHealth.hidden = true;
    return;
  }
  const parts = [];
  if (pending > 0) parts.push(`${pending} pending`);
  if (failed > 0) parts.push(`${failed} failed`);
  healthPill.textContent = parts.join(" · ");
  healthPill.dataset.severity = failed > 0 ? "err" : "warn";
  healthPill.title = "Some videos are pending indexing or failed";
  indexHealth.hidden = false;

  if (healthSummary) {
    const details = [];
    if (health?.pending_visual) details.push(`${health.pending_visual} pending visual`);
    if (health?.pending_audio) details.push(`${health.pending_audio} pending audio`);
    if (health?.failed) details.push(`${health.failed} failed`);
    if (health?.unavailable) details.push(`${health.unavailable} unavailable`);
    healthSummary.textContent = details.join(", ") || "All indexed.";
  }
  if (healthProblems) {
    healthProblems.replaceChildren();
    for (const prob of health?.problems || []) {
      const li = document.createElement("li");
      const name = prob.file_name || prob.asset_id || "unknown";
      li.textContent = prob.error ? `${name} (${prob.status}): ${prob.error}` : `${name} (${prob.status})`;
      healthProblems.append(li);
    }
  }
}

function chip(label, titleText, onClick, className = "chip") {
  const node = document.createElement("button");
  node.type = "button";
  node.className = className;
  node.textContent = label;
  node.title = titleText;
  node.addEventListener("click", onClick);
  return node;
}

function drawFilters() {
  filters.replaceChildren();
  if (like) {
    const what = reference ? reference.label || reference.file_name : `scene ${like}`;
    filters.append(
      chip(`like ${what} ✕`, "Stop ranking against that scene", () => {
        clearLike();
        rerunOrClear();
      }, "chip active"),
    );
  }
  for (const filter of active) {
    filters.append(
      chip(`${filter.name} ✕`, `Stop filtering on ${filter.name}`, () => removeFilter(filter), "chip active"),
    );
  }
  syncFilterBadge();
}

function showWeight() {
  weightValue.textContent = Number(weight.value).toFixed(2);
  syncBlendPresets();
  syncFilterBadge();
}

function baseFilterParams() {
  const params = new URLSearchParams();
  const query = box.value.trim();
  if (query) params.set("q", query);
  if (weight.value !== DEFAULT_WEIGHT) params.set("weight", weight.value);
  if (like) params.set("like", String(like));
  if (since.value) params.set("since", since.value);
  if (until.value) params.set("until", until.value);
  for (const filter of active) params.append(filter.kind, filter.name);
  return params;
}

function searchParams() {
  const params = baseFilterParams();
  if (currentGroup === "video") params.set("group", "video");
  if (!box.value.trim() && !like && currentSort === "oldest") params.set("sort", "oldest");
  return params;
}

function apiParams(offset) {
  const params = baseFilterParams();
  params.set("limit", String(PAGE_SIZE));
  params.set("offset", String(offset));
  params.set("group_by", currentGroup);
  params.set("sort", currentSort);
  return params;
}

function title(what) {
  document.title = what ? `${what} · immich-moments` : "immich-moments";
}

function setStatusText(el, message, { className = "note", dedupe = false } = {}) {
  if (!el) return;
  if (className !== null) el.className = className;
  el.textContent = dedupe && el.textContent === message ? `${message}\u00A0` : message;
}

function setResultsBusy(busy) {
  if (busy) {
    results.setAttribute?.("aria-busy", "true");
    results.setAttribute?.("aria-hidden", "true");
    results.inert = true;
  } else {
    results.removeAttribute?.("aria-busy");
    results.removeAttribute?.("aria-hidden");
    results.inert = false;
  }
}

/** Swap the results in one cross-fade where the browser can do it, plainly where it cannot. */
function paint(update) {
  if (!document.startViewTransition || matchMedia("(prefers-reduced-motion: reduce)").matches) {
    update();
    return;
  }
  document.startViewTransition(update);
}

function cancelSearch() {
  inflight?.abort();
  inflight = null;
  clearTimeout(slow);
  if (button) button.disabled = false;
}

async function run(push = true, append = false) {
  const urlQuery = searchParams();
  const offset = append ? currentOffset : 0;
  const queryParams = apiParams(offset);
  cancelSearch();
  inflight = new AbortController();
  const mine = inflight;

  if (append) {
    if (loadMoreBtn) {
      loadMoreBtn.disabled = true;
      loadMoreBtn.textContent = "Loading…";
    }
  } else {
    if (button) button.disabled = true;
    if (pager) pager.hidden = true;
    hint.textContent = "Searching…";
    hint.className = "note";
    slow = setTimeout(() => mine === inflight && showSkeletons(), SKELETON_AFTER);
  }

  try {
    const url = `/api/search?${queryParams}`;
    const response = await fetch(url, { signal: mine.signal });
    const data = await response.json();
    if (mine !== inflight) return;
    if (!response.ok) throw new Error(data.error || data.detail || response.statusText);
    clearTimeout(slow);

    if (append) {
      appendResults(data);
    } else {
      // View transitions can defer this callback until after another search or a clear.
      paint(() => { if (mine === inflight) render(data); });
      const here = `/?${urlQuery}`;
      if (push) history.pushState({}, "", here);
      else history.replaceState({}, "", here);
    }
  } catch (error) {
    if (mine !== inflight || error.name === "AbortError") return;
    clearTimeout(slow);
    if (!append) {
      setResultsBusy(false);
      results.replaceChildren();
      if (pager) pager.hidden = true;
      hint.textContent = `Search failed: ${error.message}`;
      hint.className = "note error";
    } else {
      setStatusText(hint, `Could not load more: ${error.message}`, { className: "note error", dedupe: true });
    }
  } finally {
    if (mine === inflight) {
      if (button) button.disabled = false;
      if (loadMoreBtn) {
        loadMoreBtn.disabled = false;
        loadMoreBtn.textContent = "Load more";
      }
    }
  }
}

function describe(data) {
  const parts = [];
  if (data.query?.trim()) parts.push(`for “${data.query.trim()}”`);
  if (data.like) parts.push(`like “${data.like.label || `scene ${data.like.scene_index}`}” in ${data.like.file_name}`);
  if (data.people?.length) parts.push(`with ${data.people.join(" and ")}`);
  if (data.albums?.length) parts.push(`in ${data.albums.join(" and ")}`);
  if (data.since) parts.push(`since ${data.since}`);
  if (data.until) parts.push(`until ${data.until}`);
  return parts.join(" ");
}

function updatePager(shownCount, totalCount, hasMore) {
  if (!pager) return;
  if (!shownCount || !hasMore) {
    pager.hidden = true;
    return;
  }
  const unit = currentGroup === "video" ? "videos" : "scenes";
  if (pagerSummary) pagerSummary.textContent = `Showing ${shownCount} of ${totalCount} ${unit}`;
  pager.hidden = false;
}

function render(data) {
  setResultsBusy(false);
  results.replaceChildren();
  const hits = data.hits || [];
  loadedHits = [...hits];
  currentOffset = hits.length;
  lastSearchTotal = data.total ?? data.count ?? hits.length;
  lastHasMore = Boolean(data.has_more);

  hint.classList.toggle("weak", Boolean(data.nothing_close));
  if (data.like) {
    reference = data.like;
    drawFilters();
  }
  syncSortControl();
  const what = describe(data);
  title(data.query?.trim() || what);

  if (!hits.length) {
    setStatusText(hint, `Nothing matched ${what}.`, { className: "note", dedupe: true });
    const panel = state("Nothing matched that", "Try fewer words, a wider range, or index more videos.");
    const loosen = relax();
    if (loosen) panel.append(loosen);
    results.append(panel);
    updatePager(0, 0, false);
    return;
  }

  const unit = currentGroup === "video" ? "video" : "scene";
  const countLabel = lastSearchTotal > hits.length
    ? `${hits.length} of ${lastSearchTotal} ${unit}s`
    : `${hits.length} ${unit}${hits.length === 1 ? "" : "s"}`;
  const summaryText = data.nothing_close
    ? `Nothing looks much like that. Closest ${countLabel} ${what}.`
    : `${countLabel} ${what}`;
  setStatusText(hint, summaryText, {
    className: data.nothing_close ? "note weak" : "note",
    dedupe: true,
  });

  for (const hit of hits) results.append(card(hit));
  updatePager(loadedHits.length, lastSearchTotal, lastHasMore);
}

function appendResults(data) {
  const hits = data.hits || [];
  for (const hit of hits) {
    loadedHits.push(hit);
    results.append(card(hit));
  }
  currentOffset = loadedHits.length;
  lastSearchTotal = data.total ?? currentOffset;
  lastHasMore = Boolean(data.has_more);

  const unit = currentGroup === "video" ? "video" : "scene";
  const what = describe(data);
  setStatusText(hint, `Showing ${loadedHits.length} of ${lastSearchTotal} ${unit}s ${what}`, {
    className: data.nothing_close ? "note weak" : "note",
    dedupe: true,
  });
  updatePager(loadedHits.length, lastSearchTotal, lastHasMore);
}

function showEmpty() {
  cancelSearch();
  clearTimeout(typing);
  setResultsBusy(false);
  syncSortControl();
  if (pager) pager.hidden = true;
  hint.textContent = "Type what you remember, or pick who is in it. Scene vectors and the transcript are searched together.";
  hint.className = "note";

  const landing = document.createElement("div");
  landing.id = "landing";
  landing.className = "landing";

  const indexBox = document.createElement("section");
  indexBox.className = "landing-index";
  indexBox.setAttribute("aria-label", "Quick browse");

  if (overviewData?.top_people?.length) {
    indexBox.append(buildIndexRow("People", overviewData.top_people, (item) =>
      indexLink(item.name, item.scenes, `Only scenes with ${item.name}`, () => addFilter("person", item.name)),
    ));
  }
  if (overviewData?.top_albums?.length) {
    indexBox.append(buildIndexRow("Albums", overviewData.top_albums, (item) =>
      indexLink(item.name, item.videos, `Only videos in ${item.name}`, () => addFilter("album", item.name)),
    ));
  }

  const labels = overviewData?.top_labels?.length
    ? overviewData.top_labels.slice(0, 8).map((item) => item.label)
    : EXAMPLES;
  indexBox.append(buildIndexRow("Scenes", labels, (label) =>
    chip(label, `Search for ${label}`, () => {
      box.value = label;
      clearLike();
      run();
    }, "scene-tag"),
  ));
  landing.append(indexBox);

  if (overviewData?.recent_videos?.length) {
    const recent = document.createElement("section");
    recent.className = "recent-section";
    const h2 = document.createElement("h2");
    h2.textContent = "Recent footage";
    const strip = document.createElement("div");
    strip.id = "recent-videos";
    strip.className = "recent-strip";
    for (const video of overviewData.recent_videos) {
      strip.append(recentVideoCard(video));
    }
    recent.append(h2, strip);
    landing.append(recent);
  }

  results.replaceChildren(landing);
}

function buildIndexRow(headingText, items, makeItem) {
  const row = document.createElement("div");
  row.className = "index-row";
  row.append(text("span", "index-heading", headingText));
  const list = document.createElement("div");
  list.className = "index-items";
  for (const item of items) list.append(makeItem(item));
  row.append(list);
  return row;
}

function indexLink(label, count, titleText, onClick) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "index-link";
  btn.title = titleText;
  btn.append(document.createTextNode ? document.createTextNode(label) : label, text("span", "index-count", String(count)));
  btn.addEventListener("click", onClick);
  return btn;
}

function recentVideoCard(video) {
  const cardBtn = document.createElement("button");
  cardBtn.type = "button";
  cardBtn.className = "recent-card";

  const frame = document.createElement("div");
  frame.className = "recent-thumb";
  if (video.thumb) {
    const img = document.createElement("img");
    img.src = video.thumb;
    img.alt = video.label || video.file_name || "Video thumbnail";
    img.width = 240;
    img.height = 135;
    img.loading = "lazy";
    img.decoding = "async";
    frame.append(img);
  }
  if (video.duration) {
    frame.append(text("span", "stamp", video.duration));
  }
  const playBadge = createPlayBadge();
  frame.append(playBadge);

  const info = document.createElement("div");
  info.className = "recent-info";
  info.append(
    text("span", "recent-title", video.label || video.file_name),
    text("span", "recent-meta", `${video.file_name} · ${video.scenes} scenes`),
  );

  cardBtn.append(frame, info);
  cardBtn.addEventListener("click", () => {
    openTheater({
      assetId: video.asset_id,
      sceneId: video.first_scene_id || null,
      startSeconds: 0,
      exactStart: true,
      fileName: video.file_name,
      immichUrl: video.immich_url,
      invoker: cardBtn,
    });
  });
  return cardBtn;
}

/** One chip per narrowing in play, because dropping one is the usual way out of no results. */
function relax() {
  const ways = [];
  if (like) {
    ways.push(["stop ranking by picture", () => { clearLike(); rerunOrClear(); }]);
  }
  for (const filter of active) {
    ways.push([`without ${filter.name}`, () => removeFilter(filter)]);
  }
  if (since.value || until.value) {
    ways.push(["without the date range", () => {
      since.value = "";
      until.value = "";
      syncDatePresets();
      rerunOrClear();
    }]);
  }
  if (!ways.length) return null;
  const row = document.createElement("div");
  row.className = "chips";
  for (const [label, act] of ways) row.append(chip(label, "Search again without it", act));
  return row;
}

function state(heading, detail) {
  const node = document.createElement("div");
  node.className = "empty";
  const headingEl = document.createElement("h2");
  headingEl.textContent = heading;
  node.append(headingEl, text("p", "detail", detail));
  return node;
}

function showSkeletons() {
  setResultsBusy(true);
  if (pager) pager.hidden = true;
  const cards = Array.from({ length: 8 }, () => {
    const node = document.createElement("div");
    node.className = "skeleton";
    node.setAttribute("aria-hidden", "true");
    const frame = document.createElement("div");
    frame.className = "frame";
    const body = document.createElement("div");
    body.className = "body";
    body.append(text("div", "line", ""), text("div", "line short", ""));
    node.append(frame, body);
    return node;
  });
  results.replaceChildren(...cards);
}

function escapeRegExp(value) {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function tokenizeQuery(query) {
  if (!query) return [];
  const raw = query.match(/[\p{L}\p{N}]+/gu) || [];
  const seen = new Set();
  const tokens = [];
  for (const token of raw) {
    if (token.length < 2) continue;
    const lower = token.toLowerCase();
    if (seen.has(lower)) continue;
    seen.add(lower);
    tokens.push(token);
    if (tokens.length >= 12) break;
  }
  return tokens;
}

function highlightText(targetEl, content, query) {
  targetEl.replaceChildren();
  const textValue = content || "";
  const tokens = tokenizeQuery(query);
  if (!tokens.length) {
    targetEl.textContent = textValue;
    return;
  }
  const pattern = new RegExp(`(${tokens.map(escapeRegExp).join("|")})`, "giu");
  const parts = textValue.split(pattern);
  for (let i = 0; i < parts.length; i++) {
    const part = parts[i];
    if (!part) continue;
    if (i % 2 === 1) {
      const mark = document.createElement("mark");
      mark.className = "match";
      mark.textContent = part;
      targetEl.append(mark);
    } else {
      targetEl.append(document.createTextNode ? document.createTextNode(part) : part);
    }
  }
}

function card(hit) {
  const node = document.createElement("article");
  node.className = "hit";

  const frame = document.createElement("div");
  frame.className = "frame";
  const thumbTrigger = document.createElement("button");
  thumbTrigger.type = "button";
  thumbTrigger.className = "thumb-trigger";
  thumbTrigger.setAttribute("aria-label", `Play ${hit.file_name} at ${hit.timestamp}`);
  thumbTrigger.addEventListener("click", () => openTheaterFromHit(hit, thumbTrigger));

  if (hit.thumb) {
    const image = document.createElement("img");
    image.src = hit.thumb;
    image.alt = hit.label || `scene ${hit.scene_index}`;
    image.width = 320;
    image.height = 180;
    image.loading = "lazy";
    image.decoding = "async";
    image.addEventListener("load", () => image.classList.add("ready"), { once: true });
    if (image.complete) image.classList.add("ready");
    thumbTrigger.append(image);
  }
  const stamp = text("span", "stamp", hit.timestamp);
  stamp.title = `A ${hit.duration} scene starting at ${hit.timestamp}`;
  const playBadge = createPlayBadge();
  thumbTrigger.append(stamp, playBadge);
  frame.append(thumbTrigger);
  node.append(frame);

  const body = document.createElement("div");
  body.className = "body";

  const head = document.createElement("div");
  head.className = "hit-head";
  head.append(text("div", "label", hit.label || `Scene ${hit.scene_index}`), why(hit));
  body.append(head);

  const sub = document.createElement("div");
  sub.className = "hit-sub";
  sub.append(text("span", "file", hit.file_name));
  if (hit.people?.length) {
    const peopleRow = document.createElement("span");
    peopleRow.className = "inline-people";
    for (const person of hit.people) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "inline-person";
      btn.textContent = person;
      btn.title = `Only scenes with ${person}`;
      btn.addEventListener("click", () => addFilter("person", person));
      peopleRow.append("· ", btn);
    }
    sub.append(peopleRow);
  }
  body.append(sub);

  if (hit.transcript) {
    const said = document.createElement("blockquote");
    said.className = "said";
    const quoted = document.createElement("span");
    highlightText(quoted, hit.transcript, box.value);
    said.append("“", quoted, "”");
    body.append(said);
  }

  const links = document.createElement("div");
  links.className = "links";
  const play = document.createElement("button");
  play.type = "button";
  play.className = "more play-moment";
  play.textContent = "Watch";
  play.setAttribute("aria-label", `Watch ${hit.file_name} at ${hit.timestamp}`);
  play.addEventListener("click", () => openTheaterFromHit(hit, play));

  const more = document.createElement("button");
  more.type = "button";
  more.className = "more";
  more.textContent = "Similar";
  more.title = "Scenes that look like this one";
  more.addEventListener("click", () => showLike(hit));
  links.append(play, text("span", "sep", "·"), more);

  if (currentGroup === "video" && (hit.more_in_video || 0) > 0) {
    const moreInVideo = document.createElement("button");
    moreInVideo.type = "button";
    moreInVideo.className = "more more-in-video";
    moreInVideo.textContent = `+${hit.more_in_video} in video`;
    moreInVideo.addEventListener("click", () => openTheaterFromHit(hit, moreInVideo));
    links.append(text("span", "sep", "/"), moreInVideo);
  }

  const link = document.createElement("a");
  link.href = hit.immich_url;
  link.target = "_blank";
  link.rel = "noopener";
  link.textContent = "Immich ↗";
  links.append(link);
  body.append(links);

  node.append(body);
  return node;
}

/** Which channel found this scene, and the score. Browsing ranks nothing, so it shows the date. */
function why(hit) {
  const row = document.createElement("div");
  row.className = "why";
  const marks = document.createElement("div");
  marks.className = "signals";
  if (hit.visual_score) {
    marks.append(signalDot("vision", `Vision match (CLIP ${hit.visual_score.toFixed(3)})`));
  }
  if (hit.text_score) {
    marks.append(signalDot("speech", "Speech match (transcript)"));
  }
  row.append(marks);
  row.append(text("span", "score", hit.score ? hit.score.toFixed(3) : (hit.file_created_at || "").slice(0, 10)));
  return row;
}

function signalDot(className, titleText) {
  const node = document.createElement("span");
  node.className = `signal ${className}`;
  node.title = titleText;
  node.setAttribute("aria-label", titleText);
  return node;
}

function createPlayBadge() {
  const badge = document.createElement("span");
  badge.className = "play-badge";
  badge.setAttribute("aria-hidden", "true");
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("width", "12");
  svg.setAttribute("height", "12");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("fill", "currentColor");
  const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
  path.setAttribute("d", "M8 5.5v13l10-6.5z");
  svg.append(path);
  badge.append(svg);
  return badge;
}

function text(tagName, className, value) {
  const node = document.createElement(tagName);
  node.className = className;
  node.textContent = value;
  return node;
}

/* ---- video theater & moment inspector ---- */

function openTheaterFromHit(hit, invoker) {
  openTheater({
    assetId: hit.asset_id,
    sceneId: hit.scene_id,
    startSeconds: hit.moment_seconds ?? hit.start_seconds ?? 0,
    exactStart: false,
    fileName: hit.file_name,
    immichUrl: hit.immich_url,
    invoker,
  });
}

function setupTheaterEvents() {
  if (!theater) return;

  theaterCloseBtn?.addEventListener("click", () => closeTheater());
  theater.addEventListener("close", cleanupTheater);

  const supportsClosedBy = typeof HTMLDialogElement !== "undefined" && "closedBy" in HTMLDialogElement.prototype;
  if (!supportsClosedBy) {
    theater.addEventListener("pointerdown", (event) => {
      if (event.target !== theater) {
        pointerDownOutside = false;
        return;
      }
      pointerDownOutside = isOutsideRect(event, theater.getBoundingClientRect());
    });
    theater.addEventListener("pointerup", (event) => {
      if (!pointerDownOutside) return;
      pointerDownOutside = false;
      if (event.target === theater && isOutsideRect(event, theater.getBoundingClientRect())) {
        closeTheater();
      }
    });
  }

  theaterBack5?.addEventListener("click", () => seekTheaterBy(-5));
  theaterFwd5?.addEventListener("click", () => seekTheaterBy(5));
  theaterRestart?.addEventListener("click", () => {
    seekTheaterTo(theaterState.targetStart, true);
  });
  theaterCopyLink?.addEventListener("click", () => {
    const t = Math.floor(theaterVideo?.currentTime || 0);
    const activeScene = findActiveItem(theaterState.scenes, theaterVideo?.currentTime || 0);
    const sid = activeScene?.scene_id ?? theaterState.sceneId;
    const base = location.origin || "";
    const linkParams = new URLSearchParams();
    linkParams.set("asset", theaterState.assetId || "");
    if (sid) linkParams.set("scene", String(sid));
    linkParams.set("t", String(t));
    copyWithFeedback(theaterCopyLink, `${base}/?${linkParams}`, "Timestamp link copied");
  });
  theaterCopyTranscript?.addEventListener("click", () => {
    const lines = theaterState.segments.map((s) => `${s.timestamp} ${s.text}`);
    copyWithFeedback(theaterCopyTranscript, lines.join("\n"), "Transcript copied");
  });

  theaterScenesEl?.addEventListener("pointerenter", () => { lastSceneInteraction = Date.now(); });
  theaterScenesEl?.addEventListener("scroll", () => { lastSceneInteraction = Date.now(); }, { passive: true });
  theaterLinesEl?.addEventListener("scroll", () => { lastTranscriptScroll = Date.now(); }, { passive: true });

  theaterVideo?.addEventListener("loadedmetadata", () => {
    if (theaterVideo.textTracks?.[0]) {
      theaterVideo.textTracks[0].mode = "showing";
    }
    seekTheaterTo(theaterState.targetStart, true);
  });
  theaterVideo?.addEventListener("timeupdate", syncTheaterPlayback);
  theaterVideo?.addEventListener("error", () => {
    if (!theaterVideo.getAttribute("src")) return;
    if (theaterVideoError) {
      theaterVideoError.textContent = "Can't play this video here. Try opening it in Immich.";
      theaterVideoError.hidden = false;
    }
  });
}

function isOutsideRect(event, rect) {
  return (
    event.clientX < rect.left ||
    event.clientX > rect.right ||
    event.clientY < rect.top ||
    event.clientY > rect.bottom
  );
}

function handleTheaterKeydown(event) {
  if (event.ctrlKey || event.metaKey || event.altKey) return;
  const target = event.target;
  const inText = Boolean(target?.matches?.("input, select, textarea"));
  if (inText) return;

  if (event.key === "[" || event.key === "]") {
    event.preventDefault();
    jumpRelativeScene(event.key === "[" ? -1 : 1);
    return;
  }

  const interactive = Boolean(target?.matches?.("button, a, video, input, select, textarea"));
  if (interactive) return;

  if (event.key === " " || event.code === "Space") {
    event.preventDefault();
    if (theaterVideo?.paused) theaterVideo.play?.().catch(() => {});
    else theaterVideo?.pause?.();
  } else if (event.key === "ArrowLeft") {
    event.preventDefault();
    seekTheaterBy(-5);
  } else if (event.key === "ArrowRight") {
    event.preventDefault();
    seekTheaterBy(5);
  }
}

async function openTheater({
  assetId,
  sceneId = null,
  startSeconds = 0,
  exactStart = false,
  fileName = "",
  immichUrl = "",
  invoker = null,
}) {
  if (!theater || !assetId) return;
  theaterAbort?.abort();
  theaterAbort = new AbortController();
  const mine = theaterAbort;

  theaterInvoker = invoker || document.activeElement;
  const targetStart = exactStart ? Math.max(0, startSeconds) : Math.max(0, startSeconds - 3);
  theaterState = {
    assetId,
    sceneId,
    targetStart,
    scenes: [],
    segments: [],
    fileName: fileName || assetId,
    immichUrl,
  };

  if (theaterTitle) theaterTitle.textContent = fileName || "Loading video…";
  if (theaterMeta) theaterMeta.textContent = "";
  if (theaterVideoError) theaterVideoError.hidden = true;
  if (theaterTranscriptEmpty) theaterTranscriptEmpty.hidden = true;
  if (theaterCopyTranscript) theaterCopyTranscript.disabled = true;
  theaterScenesEl?.replaceChildren();
  theaterLinesEl?.replaceChildren();

  const fallbackVideoUrl = `/api/videos/${encodeURIComponent(assetId)}`;
  const fallbackVttUrl = `/api/assets/${encodeURIComponent(assetId)}/subtitles.vtt`;
  if (theaterVtt) {
    theaterVtt.href = fallbackVttUrl;
    theaterVtt.setAttribute("download", `${fileName || assetId}.vtt`);
  }
  if (theaterImmich) {
    theaterImmich.href = immichUrl || "#";
    theaterImmich.hidden = !immichUrl;
  }

  if (!theater.open) {
    theater.showModal?.();
  }

  try {
    const response = await fetch(`/api/assets/${encodeURIComponent(assetId)}`, { signal: mine.signal });
    const detail = await response.json();
    if (mine !== theaterAbort) return;
    if (!response.ok) throw new Error(detail.detail || detail.error || response.statusText);

    theaterState.scenes = detail.scenes || [];
    theaterState.segments = detail.transcript_segments || [];
    theaterState.fileName = detail.file_name || fileName || assetId;
    theaterState.immichUrl = detail.immich_url || immichUrl || "";

    if (theaterTitle) theaterTitle.textContent = theaterState.fileName;
    if (theaterMeta) {
      const metaParts = [];
      if (detail.file_created_at) metaParts.push(detail.file_created_at.slice(0, 10));
      if (detail.duration) metaParts.push(detail.duration);
      if (detail.albums?.length) metaParts.push(detail.albums.join(", "));
      theaterMeta.textContent = metaParts.join(" · ");
    }
    if (theaterVtt) {
      theaterVtt.href = detail.subtitles_url || fallbackVttUrl;
      theaterVtt.setAttribute("download", `${theaterState.fileName}.vtt`);
    }
    if (theaterImmich) {
      theaterImmich.href = theaterState.immichUrl || "#";
      theaterImmich.hidden = !theaterState.immichUrl;
    }

    renderTheaterScenes(theaterState.scenes, theaterState.fileName);
    renderTheaterTranscript(theaterState.segments);

    if (theaterTrack) {
      theaterTrack.src = detail.subtitles_url || fallbackVttUrl;
    }
    if (theaterVideo) {
      theaterVideo.src = detail.video_url || fallbackVideoUrl;
      theaterVideo.load?.();
      if (theaterVideo.textTracks?.[0]) {
        theaterVideo.textTracks[0].mode = "showing";
      }
    }
    syncTheaterPlayback();
  } catch (error) {
    if (mine !== theaterAbort || error.name === "AbortError") return;
    if (theaterVideoError) {
      theaterVideoError.textContent = `Could not load video details: ${error.message}`;
      theaterVideoError.hidden = false;
    }
  }
}

function renderTheaterScenes(scenes, fileName) {
  if (!theaterScenesEl) return;
  theaterScenesEl.replaceChildren();
  for (const scene of scenes) {
    const li = document.createElement("li");
    li.className = "scene-item";
    li.dataset.sceneId = String(scene.scene_id);

    const jumpBtn = document.createElement("button");
    jumpBtn.type = "button";
    jumpBtn.className = "scene-jump";
    jumpBtn.addEventListener("click", () => seekTheaterTo(scene.start_seconds, true));

    const thumbWrap = document.createElement("div");
    thumbWrap.className = "scene-thumb-wrap";
    if (scene.thumb) {
      const img = document.createElement("img");
      img.src = scene.thumb;
      img.alt = scene.label || `Scene ${scene.scene_index}`;
      img.width = 160;
      img.height = 90;
      img.loading = "lazy";
      img.decoding = "async";
      thumbWrap.append(img);
    }
    thumbWrap.append(text("span", "scene-time", scene.timestamp));

    jumpBtn.append(thumbWrap);
    jumpBtn.append(text("span", "scene-label", scene.label || `Scene ${scene.scene_index}`));

    const likeBtn = document.createElement("button");
    likeBtn.type = "button";
    likeBtn.className = "scene-like";
    likeBtn.textContent = "Similar";
    likeBtn.title = "Scenes that look like this one";
    likeBtn.setAttribute("aria-label", `More like scene ${scene.scene_index}`);
    likeBtn.addEventListener("click", () => {
      closeTheater();
      showLike({
        scene_id: scene.scene_id,
        label: scene.label,
        file_name: fileName,
        scene_index: scene.scene_index,
      });
    });

    li.append(jumpBtn, likeBtn);
    theaterScenesEl.append(li);
  }
}

function renderTheaterTranscript(segments) {
  if (!theaterLinesEl) return;
  theaterLinesEl.replaceChildren();
  const empty = segments.length === 0;
  if (theaterTranscriptEmpty) theaterTranscriptEmpty.hidden = !empty;
  if (theaterCopyTranscript) theaterCopyTranscript.disabled = empty;
  if (empty) return;

  for (const seg of segments) {
    const li = document.createElement("li");
    li.dataset.segId = String(seg.id);
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "line-btn";
    btn.addEventListener("click", () => seekTheaterTo(seg.start_seconds, true));

    const timeSpan = text("span", "line-time", seg.timestamp);
    const textSpan = document.createElement("span");
    textSpan.className = "line-text";
    highlightText(textSpan, seg.text, box.value);

    btn.append(timeSpan, textSpan);
    li.append(btn);
    theaterLinesEl.append(li);
  }
}

function findActiveItem(items, t, fallbackToLast = false) {
  let match = null;
  let lastStarted = null;
  for (const item of items) {
    if (t >= item.start_seconds) lastStarted = item;
    if (t >= item.start_seconds && t < item.end_seconds) {
      match = item;
    }
  }
  return match || (fallbackToLast ? lastStarted : null);
}

function syncTheaterPlayback() {
  if (!theaterVideo) return;
  const t = theaterVideo.currentTime || 0;

  const activeScene = findActiveItem(theaterState.scenes, t, true);
  if (theaterScenesEl?.children) {
    const now = Date.now();
    for (const li of theaterScenesEl.children) {
      const isMatch = activeScene && Number(li.dataset?.sceneId) === activeScene.scene_id;
      li.classList.toggle("is-active", Boolean(isMatch));
      const jump = li.querySelector?.(".scene-jump");
      if (jump) {
        if (isMatch) jump.setAttribute("aria-current", "true");
        else jump.removeAttribute("aria-current");
      }
      if (isMatch && now - lastSceneInteraction > 3000) {
        li.scrollIntoView?.({ block: "nearest", inline: "center" });
      }
    }
  }

  const activeSeg = findActiveItem(theaterState.segments, t);
  if (theaterLinesEl?.children) {
    const now = Date.now();
    for (const li of theaterLinesEl.children) {
      const isMatch = activeSeg && Number(li.dataset?.segId) === activeSeg.id;
      const btn = li.querySelector?.(".line-btn");
      if (btn) {
        btn.classList.toggle("is-active", Boolean(isMatch));
        if (isMatch) btn.setAttribute("aria-current", "true");
        else btn.removeAttribute("aria-current");
      }
      if (isMatch && now - lastTranscriptScroll > 3000) {
        li.scrollIntoView?.({ block: "nearest" });
      }
    }
  }
}

function jumpRelativeScene(delta) {
  const scenes = theaterState.scenes;
  if (!scenes.length) return;
  const t = theaterVideo?.currentTime || 0;
  let idx = scenes.findIndex((s) => t >= s.start_seconds && t < s.end_seconds);
  if (idx < 0) idx = 0;
  const next = Math.max(0, Math.min(scenes.length - 1, idx + delta));
  seekTheaterTo(scenes[next].start_seconds, true);
}

function seekTheaterBy(delta) {
  if (!theaterVideo) return;
  seekTheaterTo((theaterVideo.currentTime || 0) + delta, false);
}

function seekTheaterTo(seconds, shouldPlay) {
  if (!theaterVideo) return;
  const duration = theaterVideo.duration;
  const clamped = Number.isFinite(duration)
    ? Math.max(0, Math.min(seconds, Math.max(0, duration - 0.1)))
    : Math.max(0, seconds);
  theaterVideo.currentTime = clamped;
  if (shouldPlay) theaterVideo.play?.().catch(() => {});
  syncTheaterPlayback();
}

async function copyWithFeedback(btn, value, statusMsg) {
  if (!btn) return;
  const original = btn.textContent;
  try {
    if (!navigator?.clipboard?.writeText) {
      throw new Error("Clipboard unavailable");
    }
    await navigator.clipboard.writeText(value);
    btn.textContent = "Copied";
    setStatusText(theaterStatus, statusMsg, { className: "sr-only", dedupe: true });
    setTimeout(() => {
      if (btn.textContent === "Copied") btn.textContent = original;
    }, 1800);
  } catch {
    setStatusText(theaterStatus, "Copy failed", { className: "sr-only", dedupe: true });
  }
}

async function closeTheater() {
  if (!theater?.open) return;
  const supportsAllowDiscrete = typeof CSS !== "undefined" && CSS.supports?.("transition-behavior", "allow-discrete");
  const reducedMotion = Boolean(matchMedia?.("(prefers-reduced-motion: reduce)")?.matches);
  if (!supportsAllowDiscrete && !reducedMotion && theater.getAnimations) {
    theater.dataset.closing = "true";
    await Promise.allSettled(theater.getAnimations().map((a) => a.finished));
    delete theater.dataset.closing;
  }
  if (theater.open) theater.close?.();
}

function cleanupTheater() {
  theaterAbort?.abort();
  theaterAbort = null;
  if (theaterVideo) {
    theaterVideo.pause?.();
    theaterVideo.removeAttribute?.("src");
    theaterVideo.load?.();
  }
  if (theaterTrack) {
    theaterTrack.removeAttribute?.("src");
  }
  if (theaterVideoError) theaterVideoError.hidden = true;
  if (theaterTranscriptEmpty) theaterTranscriptEmpty.hidden = true;
  theaterScenesEl?.replaceChildren();
  theaterLinesEl?.replaceChildren();
  theaterState = {
    assetId: null,
    sceneId: null,
    targetStart: 0,
    scenes: [],
    segments: [],
    fileName: "",
    immichUrl: "",
  };
  if (theaterDeepLinked) {
    theaterDeepLinked = false;
    const clean = searchParams();
    history.replaceState({}, "", clean.toString() ? `/?${clean}` : "/");
  }
  if (theaterInvoker?.isConnected) {
    theaterInvoker.focus?.({ preventScroll: true });
  } else {
    results?.focus?.({ preventScroll: true });
  }
  theaterInvoker = null;
}
