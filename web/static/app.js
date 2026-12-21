// CODA ผู้ช่วยให้รหัส ICD-10 · หน้าเว็บ (ไม่ต้อง build ใช้ได้ทันที)
// หน้าจอ: ให้รหัส (#/code) · ค้นหาพจนานุกรม (#/dictionary) · Batch (#/batch) · คิวตรวจ (#/queue)

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const fmt = (n) => Number(n || 0).toLocaleString("th-TH");
const p2 = (x) => Number(x || 0).toFixed(2);
const view = $("#view");
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function api(path, opts = {}) {
  const o = { ...opts, headers: { ...(opts.headers || {}) } };
  if (o.json !== undefined) { o.body = JSON.stringify(o.json); o.method = o.method || "POST"; o.headers["content-type"] = "application/json"; delete o.json; }
  const r = await fetch(path, o);
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.error || `เกิดข้อผิดพลาด (${r.status})`);
  return data;
}

function toast(msg, { action, onAction, err = false, timeout = 6000 } = {}) {
  const el = document.createElement("div");
  el.className = "toast" + (err ? " err" : "");
  el.setAttribute("role", err ? "alert" : "status");
  el.innerHTML = `<span>${msg}</span>${action ? `<button type="button">${esc(action)}</button>` : ""}`;
  $("#toasts").append(el);
  const close = () => el.remove();
  if (action) el.querySelector("button").onclick = () => { close(); onAction?.(); };
  setTimeout(close, timeout);
  return close;
}
const fail = (e) => toast(esc(e.message || e), { err: true });

const ICON = {
  check: `<svg aria-hidden="true" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12l5 5L20 7"/></svg>`,
  warn: `<svg aria-hidden="true" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l10 18H2z"/><path d="M12 10v5M12 18h.01"/></svg>`,
  back: `<svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M19 12H5M11 6l-6 6 6 6"/></svg>`,
  search: `<svg aria-hidden="true" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/></svg>`,
  up: `<svg aria-hidden="true" width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 15V3M7 8l5-5 5 5M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4"/></svg>`,
  dl: `<svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3v12M7 10l5 5 5-5M4 19h16"/></svg>`,
};
const SRC = { user: "ยืนยันโดยผู้ใช้", ref: "ชุดอ้างอิง", weak: "ป้ายอัตโนมัติ" };
const STATUS_CLASS = { review: "st-review", auto: "st-auto", confirmed: "st-confirmed", asked: "st-asked", empty: "st-empty" };

// ====================================================================== สถานะระบบ
const S = { status: null };
async function pollStatus() {
  try {
    const s = await api("/api/status");
    const was = S.status?.ready;
    S.status = s;
    const dot = $("#model-dot");
    dot.className = "model-dot" + (s.ready ? " ok" : s.error ? " err" : "");
    dot.querySelector("span").textContent = s.ready ? `โมเดลพร้อม · ${s.engine || "D1"}${s.spell ? "" : " · กำลังโหลดตัวช่วยพิมพ์"}` : s.error ? "โหลดโมเดลไม่สำเร็จ" : s.stage;
    setBadge(s.review_total);
    if (s.ready && !was) { currentRoute = ""; route(); }
    else if (!s.ready) loadingView();
  } catch { $("#model-dot span").textContent = "ติดต่อเซิร์ฟเวอร์ไม่ได้"; }
  setTimeout(pollStatus, !S.status?.ready ? 1500 : S.status.spell && S.status.similar ? 15000 : 3000);
}
function setBadge(n) {
  const b = $("#nav-badge");
  b.textContent = fmt(n);
  b.classList.toggle("zero", !n);
  b.setAttribute("aria-label", `รอตรวจ ${n} ข้อความ`);
}

function loadingView() {
  const s = S.status;
  view.innerHTML = s?.error
    ? `<div class="loading"><div style="color:var(--red)">${ICON.warn}</div><h1>โหลดโมเดลไม่สำเร็จ</h1>
       <p class="muted" style="max-width:640px">${esc(s.error)}</p>
       <p class="small muted">ตรวจว่ามีไฟล์โมเดลจาก notebook 04–08 ในโฟลเดอร์ models/ บน Google Drive แล้วเปิดเซิร์ฟเวอร์ใหม่</p></div>`
    : `<div class="loading" role="status"><div class="spinner"></div><h1>กำลังเตรียมระบบ</h1>
       <p class="muted">${esc(s?.stage || "กำลังเชื่อมต่อเซิร์ฟเวอร์")} · ครั้งแรกใช้เวลาราว 20–60 วินาที</p></div>`;
}

// ====================================================================== router
let cleanup = null;
let currentRoute = "";
function parseHash() {
  const h = location.hash.replace(/^#\/?/, "") || "code";
  const [path, qs] = h.split("?");
  return { parts: path.split("/"), params: new URLSearchParams(qs || "") };
}
async function route() {
  const { parts, params } = parseHash();
  const name = parts[0];
  $$(".nav a").forEach((a) => (a.dataset.nav === name ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current")));
  if (!S.status?.ready) { loadingView(); return; }
  currentRoute = location.hash;
  cleanup?.(); cleanup = null;
  const titles = { code: "ให้รหัส", dictionary: "ค้นหาพจนานุกรม", batch: "Batch", queue: "คิวตรวจ" };
  document.title = `${titles[name] || "CODA"} · CODA`;
  if (name === "dictionary") cleanup = await DictView(params);
  else if (name === "batch") cleanup = await BatchView(parts[1], params);
  else if (name === "queue") cleanup = await QueueView(params);
  else cleanup = await CodeView(params);
}
window.addEventListener("hashchange", () => route());

// คีย์ลัดรวม: แต่ละหน้าใส่ handler ของตัวเองใน keyHandler
let keyHandler = null;
document.addEventListener("keydown", (e) => {
  if ($("#help").open) return;
  const t = e.target;
  const typing = !!t.matches?.("textarea, select, input:not([type=radio]):not([type=checkbox]), [contenteditable]");
  if (e.key === "?" && !typing) { e.preventDefault(); $("#help").showModal(); return; }
  keyHandler?.(e, typing);
});

// ====================================================================== หน้า: ให้รหัส
const EXAMPLES = ["ผู้ตายเสียชีวิตจากติดเชื้อในกระแสเลือดจากปอดอักเสบ", "ไตวายเรื้อรังจากเบาหวาน", "หัวใจหยุดเต้น",
  "มะเร็งตับระยะสุดท้าย", "ขี่ รจย ล้ม ศรีษะกระแทกพื้น เลือดออกในสมอง", "ความดันโลหิตสูงนำไปสู่เลือดออกในสมอง"];
const C = {
  text: "", result: null, analyzedText: null, sel: 0, assist: null, assistFor: null, ignore: new Set(), confirmed: null,
  row: null, worklist: null, pick: null, segText: null, mode: "normal", reviewOpt: "ask", question: "", code4Choice: {},
  explain: {}, children: {}, ac: { idx: 0, open: false, dismissed: null }, busy: false, recent: [],
  settings: JSON.parse(localStorage.getItem("coda.settings") || '{"ac":true,"spell":true}'),
};
const saveSettings = () => localStorage.setItem("coda.settings", JSON.stringify(C.settings));

async function CodeView(params) {
  const rowId = params.get("row");
  const pick = sessionStorage.getItem("coda.pick");
  if (pick) {
    sessionStorage.removeItem("coda.pick");
    const pk = JSON.parse(pick);
    if (C.result && pk.forText === C.analyzedText) { C.pick = pk; C.mode = "normal"; C.confirmed = null; }
  }
  view.innerHTML = `
    <header class="page-head" id="c-head"></header>
    <section class="card" aria-labelledby="in-h">
      <label id="in-h" for="cod-text" style="font-weight:600">ข้อความสาเหตุการตาย (ตามที่แพทย์เขียน)</label>
      <div class="editor" id="editor">
        <div class="backdrop" id="backdrop" aria-hidden="true"></div>
        <textarea id="cod-text" rows="2" spellcheck="false" autocomplete="off" placeholder="พิมพ์หรือวางข้อความ เช่น ไตวายเรื้อรังจากเบาหวาน แล้วกด Enter"
          aria-describedby="in-status"></textarea>
      </div>
      <div id="c-assist"></div>
      <div class="input-foot">
        <div class="small muted" id="in-status" aria-live="polite"></div>
        <button type="button" class="btn outline" id="btn-analyze">วิเคราะห์ <span class="kbd">Enter</span></button>
      </div>
    </section>
    <div id="c-body"></div>
    <footer class="foot-keys" aria-label="คีย์ลัด">
      <span><b>Enter</b> วิเคราะห์ / ยืนยัน</span><span><b>1–5</b> เลือกอันดับ</span><span><b>↑ ↓</b> เลื่อนตัวเลือก</span>
      <span><b>R</b> ส่งให้ผู้ตรวจ</span><span><b>/</b> ค้นพจนานุกรม</span><span><b>N</b> ข้อความใหม่</span>
      <span><b>Ctrl+Z</b> เลิกทำ</span><span><b>?</b> ดูคีย์ลัดทั้งหมด</span>
    </footer>`;
  const ta = $("#cod-text");
  if (rowId) await loadRow(Number(rowId));
  ta.value = C.text;
  autosize();
  renderHead();
  renderBody();
  updateAssist();
  if (C.text && C.text !== C.assistFor) fetchAssist();
  if (rowId && C.analyzedText !== C.text) analyze({ focus: true });
  ta.addEventListener("input", onInput);
  ta.addEventListener("click", () => renderPopovers());
  ta.addEventListener("keyup", (e) => { if (["ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) renderPopovers(); });
  ta.addEventListener("scroll", () => ($("#backdrop").scrollTop = ta.scrollTop));
  $("#btn-analyze").onclick = () => analyze({ focus: true });
  view.onclick = onCodeClick;
  view.onchange = onCodeChange;
  view.onmousedown = (e) => { if (e.target.closest(".pop")) e.preventDefault(); };
  keyHandler = codeKeys;
  if (C.pick && C.result) $("#btn-confirm")?.focus();
  else if (!C.result) ta.focus();
  const onResize = () => renderPopovers();
  window.addEventListener("resize", onResize);
  return () => { keyHandler = null; view.onclick = view.onchange = view.onmousedown = null; window.removeEventListener("resize", onResize); clearTimeout(assistTimer); };
}

async function loadRow(id) {
  try {
    const r = await api(`/api/queue/rows/${id}`);
    const jobs = await api("/api/jobs");
    const job = jobs.find((j) => j.id === r.job_id);
    const list = await api(`/api/queue/rows?job=${encodeURIComponent(r.job_id)}&status=review&size=200`);
    C.row = { ...r, filename: job?.filename || r.job_id };
    C.worklist = list.rows.map((x) => x.id);
    if (r.status === "review" && !C.worklist.includes(r.id)) C.worklist.push(r.id);
    if (C.text !== r.text) { resetResult(); C.text = r.text; }
  } catch (e) { fail(e); C.row = null; C.worklist = null; }
}

function resetResult() {
  Object.assign(C, { result: null, analyzedText: null, sel: 0, confirmed: null, segText: null, mode: "normal", question: "", code4Choice: {}, explain: {}, pick: null });
}

function renderHead() {
  const el = $("#c-head");
  if (!el) return;
  let sub = `ให้รหัสแล้ววันนี้ ${fmt(S.status?.decisions_today)} ข้อความ`;
  let right = `<button type="button" class="btn" data-act="new">ข้อความใหม่ <span class="kbd">N</span></button>`;
  if (C.row) {
    const i = C.worklist ? C.worklist.indexOf(C.row.id) : -1;
    sub = `แถว ${esc(C.row.ext_id || C.row.row_no)} · ${esc(C.row.filename)}${i >= 0 ? ` · ข้อความที่ ${i + 1} จาก ${C.worklist.length} ที่รอตรวจ` : ""}`;
    right = `<a class="btn" href="#/queue?job=${encodeURIComponent(C.row.job_id)}">กลับไปคิวตรวจ</a>
      <button type="button" class="btn" data-act="prev" ${i <= 0 ? "disabled" : ""}>← ข้อความก่อนหน้า</button>
      <button type="button" class="btn" data-act="next" ${i < 0 || i >= C.worklist.length - 1 ? "disabled" : ""}>ข้ามไปข้อความถัดไป →</button>
      <button type="button" class="btn ghost" data-act="leave">ออกจากคิว</button>`;
  }
  el.innerHTML = `<div><div class="sub">${sub}</div><h1>ให้รหัสสาเหตุการตาย</h1></div><div class="btns">${right}</div>`;
}

// ---------- พิมพ์ + ตัวช่วย ----------
let assistTimer = null;
function onInput() {
  const ta = $("#cod-text");
  C.text = ta.value;
  autosize();
  C.ac.open = false;
  renderMarks(true);
  renderPopovers();
  updateStale();
  clearTimeout(assistTimer);
  assistTimer = setTimeout(fetchAssist, 260);
}
function autosize() {
  const ta = $("#cod-text");
  if (!ta) return;
  ta.style.height = "auto";
  ta.style.height = Math.max(76, ta.scrollHeight) + "px";
}
async function fetchAssist() {
  const text = C.text;
  if (!text.trim()) { C.assist = null; C.assistFor = text; updateAssist(); return; }
  try {
    const a = await api("/api/assist", { json: { text } });
    if (text !== C.text) return;          // พิมพ์ต่อไปแล้ว ทิ้งผลเก่า
    C.assist = a; C.assistFor = text; C.ac.idx = 0;
    C.ac.open = C.settings.ac && a.complete.length > 0 && C.ac.dismissed !== text && text !== C.analyzedText;
    updateAssist();
  } catch { /* ตัวช่วยพิมพ์ล้มเหลวได้ ไม่ต้องรบกวนผู้ใช้ */ }
}
function spellList() {
  const a = C.assist;
  if (!a || C.assistFor !== C.text || !C.settings.spell) return [];
  return a.spelling.filter((s) => !C.ignore.has(s.word) && C.text.slice(s.start, s.end) === s.word);
}
function renderMarks(textChanged = false) {
  const bd = $("#backdrop");
  if (!bd) return;
  const text = C.text;
  const marks = [];
  if (!textChanged && C.assist && C.assistFor === text) {
    spellList().forEach((s, i) => marks.push({ ...s, cls: "sp", id: `sp${i}` }));
    C.assist.abbrev.forEach((a) => marks.push({ start: a.start, end: a.end, cls: "ab" }));
  }
  marks.sort((a, b) => a.start - b.start);
  let html = "", pos = 0;
  for (const m of marks) {
    if (m.start < pos) continue;
    html += esc(text.slice(pos, m.start)) + `<mark class="${m.cls}"${m.id ? ` id="${m.id}"` : ""}>${esc(text.slice(m.start, m.end))}</mark>`;
    pos = m.end;
  }
  html += esc(text.slice(pos)) + `<span class="caret" id="caret-end">&#8203;</span>`;
  bd.innerHTML = html;
  bd.scrollTop = $("#cod-text").scrollTop;
}
function updateAssist() {
  renderMarks();
  renderPopovers();
  const a = C.assist && C.assistFor === C.text ? C.assist : null;
  const st = $("#in-status");
  if (!st) return;
  const n = C.text.length;
  const sp = spellList();
  const parts = [];
  if (!C.text.trim()) parts.push("พิมพ์ข้อความแล้วกด Enter เพื่อวิเคราะห์");
  else {
    parts.push(sp.length ? `คำที่อาจสะกดผิด ${sp.length} คำ` : a ? "ไม่พบคำสะกดผิด" : "กำลังตรวจคำ…");
    parts.push(`ยาว ${n}/60 ตัวอักษร`);
  }
  st.innerHTML = parts.join(" · ") + (n > 60 ? ` · <span class="over">ข้อความเกิน 60 ตัวอักษรอาจถูกตัดในระบบทะเบียน</span>` : "");
  const box = $("#c-assist");
  if (!a) { box.innerHTML = ""; return; }
  const chips = [];
  a.abbrev.forEach((x) => chips.push(`<span class="chip">ตัวย่อ ${esc(x.abbr)} = ${esc(x.expansion)}</span>`));
  if (sp.length) chips.push(`<span class="chip warn">คำสะกดผิด ${sp.length} คำ</span>`);
  a.hints.forEach((h) => chips.push(`<span class="chip ${h.key === "mechanism" ? "warn" : "green"}">${esc(h.label)}</span>`));
  const showNorm = a.normalized && a.normalized.replace(/\s/g, "") !== C.text.replace(/\s/g, "");
  box.innerHTML = (chips.length ? `<div class="chips"><span class="xs muted">ระบบพบระหว่างพิมพ์:</span>${chips.join("")}</div>` : "") +
    (showNorm ? `<div class="normbox"><div class="xs">ข้อความที่ระบบจะใช้วิเคราะห์ (หลังแก้คำและขยายตัวย่อ)</div><div>${esc(a.normalized)}</div></div>` : "");
}
function caretAtEnd() {
  const ta = $("#cod-text");
  return ta && document.activeElement === ta && ta.selectionStart === ta.value.length && ta.selectionEnd === ta.value.length;
}
function renderPopovers() {
  const ed = $("#editor");
  if (!ed) return;
  $$(".pop", ed).forEach((p) => p.remove());
  const er = ed.getBoundingClientRect();
  const sp = spellList();
  let spellRect = null;
  if (sp.length) {
    const s = sp[0];
    const m = $("#sp0");
    if (m) {
      const r = m.getBoundingClientRect();
      const box = document.createElement("div");
      box.className = "pop spellbox";
      box.setAttribute("role", "dialog");
      box.setAttribute("aria-label", "คำที่อาจสะกดผิด");
      box.innerHTML = `<div class="lbl">⚠ อาจสะกดผิด${sp.length > 1 ? ` (1/${sp.length})` : ""}</div>
        <div class="fix"><span>${esc(s.word)} → <b>${esc(s.suggest)}</b></span>
        <button type="button" class="btn primary sm" data-act="fix">แก้</button><button type="button" class="btn sm" data-act="ignore">ไม่ใช่</button></div>`;
      box.style.left = Math.max(0, r.left - er.left) + "px";
      box.style.top = r.bottom - er.top + 10 + "px";
      ed.append(box);
      spellRect = box.getBoundingClientRect();
    }
  }
  const a = C.assist;
  if (C.ac.open && a && C.assistFor === C.text && a.complete.length && caretAtEnd()) {
    const c = $("#caret-end");
    const r = c ? c.getBoundingClientRect() : er;
    const box = document.createElement("div");
    box.className = "pop ac";
    box.id = "ac";
    box.setAttribute("role", "listbox");
    box.setAttribute("aria-label", "คำที่ระบบเสนอให้เติม");
    box.innerHTML = `<div class="ac-h">คำที่ใช้บ่อยหลัง “${esc(a.complete_after || "")}”</div>` +
      a.complete.map((x, i) => `<button type="button" role="option" aria-selected="${i === C.ac.idx}" data-act="ac" data-i="${i}">
        <span>${esc(x.word)}</span>${i === C.ac.idx ? '<span class="kbd">Tab</span>' : ""}</button>`).join("") +
      `<div class="ac-f">↑↓ เลือก · Tab ใส่คำ · Esc ปิด</div>`;
    let left = Math.max(0, r.left - er.left);
    if (spellRect) left = Math.max(left, spellRect.right - er.left + 8);
    box.style.left = Math.min(left, Math.max(0, er.width - 240)) + "px";
    box.style.top = r.bottom - er.top + 10 + "px";
    ed.append(box);
  }
}
function acceptAC(i = C.ac.idx) {
  const x = C.assist?.complete?.[i];
  if (!x) return;
  const ta = $("#cod-text");
  ta.value = C.text + x.insert;
  ta.setSelectionRange(ta.value.length, ta.value.length);
  onInput();
}
function fixSpelling(ignore = false) {
  const s = spellList()[0];
  if (!s) return;
  if (ignore) { C.ignore.add(s.word); updateAssist(); $("#cod-text").focus(); return; }
  const ta = $("#cod-text");
  const caret = ta.selectionStart;
  ta.value = C.text.slice(0, s.start) + s.suggest + C.text.slice(s.end);
  const shift = s.suggest.length - s.word.length;
  ta.focus();
  ta.setSelectionRange(caret > s.start ? caret + shift : caret, caret > s.start ? caret + shift : caret);
  onInput();
}

// ---------- วิเคราะห์ ----------
async function analyze({ focus = false, segText = null } = {}) {
  const text = C.text.trim();
  if (!text) { toast("พิมพ์ข้อความก่อน"); $("#cod-text")?.focus(); return; }
  if (C.busy) return;
  C.busy = true;
  C.ac.open = false; renderPopovers();
  const body = $("#c-body");
  if (body && !C.result) body.innerHTML = `<div class="row"><div class="col-main"><div class="card skeleton" style="height:180px"></div><div class="card skeleton" style="height:320px"></div></div><div class="col-side"><div class="card skeleton" style="height:420px"></div></div></div>`;
  $("#btn-analyze") && ($("#btn-analyze").disabled = true);
  const reqText = C.text;
  try {
    const r = await api("/api/code", { json: { text: segText || text } });
    resetResult();
    C.result = r; C.analyzedText = reqText; C.segText = segText;
    C.explain[r.candidates[0]?.code3] = r.explain;
    C.mode = r.ill_defined && !C.pick ? "review" : "normal";
    C.reviewOpt = "ask";
    C.question = defaultQuestion(r);
    renderBody();
    if (focus && !isStale()) focusResult();
  } catch (e) { fail(e); renderBody(); }
  finally { C.busy = false; $("#btn-analyze") && ($("#btn-analyze").disabled = false); }
}
function focusResult() {
  const el = C.mode === "review" ? $(".opt.on input") : $('.cand[aria-checked="true"]') || $("#btn-confirm");
  el?.focus();
}
function isStale() { return C.result && C.text !== C.analyzedText; }
function updateStale() {
  const body = $("#c-results");
  if (!body) return;
  const st = isStale();
  body.classList.toggle("dim", st);
  const b = $("#stale");
  if (b) b.hidden = !st;
}

function defaultQuestion(r) {
  const top = r.reasons[0]?.key;
  const why = { mechanism: "บอกกลไกการตาย แต่ไม่ระบุโรคหรือการบาดเจ็บที่เป็นต้นเหตุ", unknown: "ระบุว่าไม่ทราบสาเหตุ",
    senility: "ระบุเพียงชราภาพ", listed: "มีหลายภาวะแต่ไม่ระบุว่าภาวะใดเป็นต้นเหตุ" }[top] || "ยังระบุสาเหตุการตายพื้นฐานได้ไม่ชัด";
  return `เรียนแพทย์ผู้รับรองการตาย\nหนังสือรับรองการตายระบุสาเหตุว่า "${r.text.trim()}" ซึ่ง${why} รบกวนระบุโรคหรือเหตุการณ์ที่เป็นต้นเหตุ เช่น โรคประจำตัว การบาดเจ็บ หรืออุบัติเหตุ เพื่อให้รหัสสาเหตุการตายพื้นฐานได้ถูกต้อง`;
}

function curCand() { return C.result?.candidates?.[C.sel]; }
function curCode() {
  if (C.pick) return { code3: C.pick.code3, code4: C.pick.code4, th: C.pick.th, source: C.pick.source || "dictionary" };
  const c = curCand();
  if (!c) return null;
  const ch = C.code4Choice[c.code3];
  if (ch && ch.code !== c.code4) return { code3: c.code3, code4: ch.code, th: ch.th, source: "manual" };
  return { code3: c.code3, code4: c.code4, th: c.code4_th, source: C.sel === 0 ? "model" : "manual" };
}

function renderBody() {
  const body = $("#c-body");
  if (!body) return;
  const r = C.result;
  if (!r) { body.innerHTML = typingAside(); return; }
  if (r.status === "empty") {
    body.innerHTML = `<div class="card"><h2>ไม่มีข้อความให้วิเคราะห์</h2><p class="muted">หลังตัดคำที่ไม่ใช่สาเหตุ (เช่น “ผู้ตายเสียชีวิต”) ไม่เหลือข้อความ ลองพิมพ์โรคหรือเหตุการณ์ที่ทำให้เสียชีวิต</p></div>`;
    return;
  }
  body.innerHTML = `<div id="stale" class="stale" ${isStale() ? "" : "hidden"}>${ICON.warn}<span>ข้อความเปลี่ยนแล้ว · กด <b>Enter</b> ในช่องข้อความเพื่อวิเคราะห์ใหม่</span></div>
    <div id="c-results" class="${isStale() ? "dim" : ""}" style="display:flex;flex-direction:column;gap:20px;margin-top:${isStale() ? "12px" : "0"}">
    ${C.mode === "review" ? reviewHTML(r) : resultHTML(r)}</div>`;
  if (C.mode === "normal") loadChildren(curCand()?.code3);
}

function typingAside() {
  const recent = C.recent.length ? `<div class="sep"><h3>ยืนยันล่าสุด</h3><ul class="similar">${C.recent.slice(0, 5).map((d) =>
    `<li><span>${esc(d.text)}</span><b>${esc(d.code4 || d.code3)}</b></li>`).join("")}</ul></div>` : "";
  if (!C.recent.length) api("/api/decisions").then((d) => { if (d.items.length && !C.result && $("#c-body")) { C.recent = d.items; $("#c-body").innerHTML = typingAside(); } }).catch(() => {});
  return `<div class="row"><div class="col-main"><div class="card"><h2>เริ่มให้รหัส</h2>
      <p class="muted">พิมพ์หรือวางข้อความสาเหตุการตายตามที่แพทย์เขียนในหนังสือรับรองการตาย แล้วกด <b>Enter</b>
      ระบบจะแยกลำดับเหตุการณ์ เลือกสาเหตุการตายพื้นฐานตามกฎ WHO และเสนอรหัส 5 อันดับพร้อมเหตุผล</p>
      <h3 style="margin-top:6px">ลองข้อความตัวอย่าง</h3><div class="examples">${EXAMPLES.map((x) => `<button type="button" data-act="example" data-text="${esc(x)}">${esc(x)}</button>`).join("")}</div>
      ${recent}</div></div>
    <aside class="col-side"><div class="card"><h2>ตัวช่วยระหว่างพิมพ์</h2>
      <div class="feat"><span class="ic" style="background:var(--warn-bg);color:var(--warn)">ก</span><div><b>ตรวจคำสะกด</b><span>เทียบกับศัพท์แพทย์และคำที่พบบ่อยในข้อมูลจริง ไม่แก้เอง ผู้ใช้เป็นคนกดแก้</span></div></div>
      <div class="feat"><span class="ic" style="background:var(--tint);color:var(--primary-d)">ab</span><div><b>ขยายตัวย่อ</b><span>แสดงคำเต็มให้เห็นก่อนวิเคราะห์ เช่น รจย, CA, DM, CKD</span></div></div>
      <div class="feat"><span class="ic" style="background:var(--green-bg);color:var(--green)">→</span><div><b>เติมคำถัดไป</b><span>เสนอคำที่มักตามมาจากข้อความสาเหตุการตายหลายแสนฉบับ</span></div></div>
      <div class="sep" style="display:flex;flex-direction:column;gap:4px">
        <label class="switch">แสดงคำแนะนำการเติมคำ <input type="checkbox" data-set="ac" ${C.settings.ac ? "checked" : ""}></label>
        <label class="switch">ขีดเส้นใต้คำสะกดผิด <input type="checkbox" data-set="spell" ${C.settings.spell ? "checked" : ""}></label>
      </div>
      <p class="note">ตัวช่วยชุดนี้ใช้ได้ทั้งผู้ให้รหัสและแพทย์ที่กำลังเขียนสาเหตุการตาย ช่วยให้ข้อความที่เข้าระบบสะกดถูกและระบุสาเหตุได้ตั้งแต่ต้นทาง</p>
      ${S.status?.spell ? "" : `<p class="xs muted">กำลังโหลดตัวตรวจคำและเติมคำ…</p>`}
    </div></aside></div>`;
}

function chainHTML(r) {
  const ch = r.chain;
  const roleTh = { immediate: "สาเหตุโดยตรง", intermediate: "สาเหตุระหว่างกลาง", underlying: "สาเหตุการตายพื้นฐาน", single: "สาเหตุการตายพื้นฐาน", listed: "ภาวะที่ระบุ" };
  const parts = [];
  ch.levels.forEach((lv, i) => {
    if (i > 0) parts.push(`<div class="arrow">${ICON.back}เกิดจาก</div>`);
    lv.texts.forEach((t, j) => {
      if (j > 0) parts.push(`<div class="arrow">และ</div>`);
      const u = lv.role === "underlying" || lv.role === "single";
      parts.push(`<button type="button" class="seg${u ? " u" : ""}" data-act="seg" data-text="${esc(t)}" title="วิเคราะห์เฉพาะภาวะนี้ (ใช้เป็นสาเหตุพื้นฐาน)">
        <span class="r">${roleTh[lv.role] || ""}</span><span class="t">${esc(t)}</span></button>`);
    });
  });
  const seg = C.segText ? `<div class="stale" style="background:var(--tint);color:var(--primary-d)">วิเคราะห์จากช่วงที่เลือก: “${esc(C.segText)}” ·
     <a href="#" data-act="unseg">กลับไปใช้ทั้งข้อความ</a></div>` : "";
  return `<section class="card" aria-labelledby="chain-h"><h2 id="chain-h">ลำดับเหตุการณ์ที่ระบบอ่านได้</h2>${seg}
    <div class="chain">${parts.join("")}</div>
    <p class="small muted">${esc(ch.note)} · <span>คลิกภาวะใดก็ได้เพื่อเลือกสาเหตุพื้นฐานเอง</span></p></section>`;
}

function candRows(r, interactive = true, n = 5) {
  return r.candidates.slice(0, n).map((c, i) => {
    const on = interactive && i === C.sel && !C.pick;
    const w = Math.max(3, Math.round(c.prob * 100));
    return `<${interactive ? "button type=\"button\" role=\"radio\"" : "div"} class="cand" ${interactive ? `aria-checked="${on}" tabindex="${on || (C.pick && i === 0) ? 0 : -1}" data-act="pick" data-i="${i}"` : ""}>
      <span class="k">${i + 1}</span><span class="c">${esc(c.code3)}</span>
      <span class="n"><b>${esc(c.th)}</b><i>${esc(c.en)}</i></span>
      <span class="p"><span class="bar"><span style="width:${w}%"></span></span><span class="v">${p2(c.prob)}</span></span>
    </${interactive ? "button" : "div"}>`;
  }).join("");
}

function resultHTML(r) {
  const c = curCand();
  const code = curCode();
  const ch = r.chapter;
  const conf = r.confidence;
  const kids = C.children[c?.code3];
  const sel = !C.pick && kids && kids.children.length > 1
    ? `<label class="code4sel"><span>เลือกรหัส 4 หลักอื่นใน ${esc(c.code3)}</span>
        <select data-act="code4">${kids.children.map((k) => `<option value="${esc(k.code)}" ${k.code === code.code4 ? "selected" : ""}>${esc(k.code)} ${esc(k.th)}</option>`).join("")}</select></label>` : "";
  const d0 = r.dictionary[0];
  const dictNote = !C.pick && d0 && d0.code3 !== c?.code3
    ? `<div class="dictnote"><span class="muted">การค้นพจนานุกรมเสนอ</span><b class="mono">${esc(d0.code_dot)}</b><span>${esc(d0.name)}</span>
       <button type="button" class="btn sm" data-act="usedict">ใช้รหัสนี้</button></div>` : "";
  const pickBox = C.pick ? `<div class="dictnote" style="border-style:solid;border-color:var(--primary)"><span class="muted">${C.pick.source === "manual" ? "รหัสที่เลือกเอง" : "รหัสที่เลือกจากพจนานุกรม"}</span>
       <b class="mono">${esc(C.pick.code4)}</b><span>${esc(C.pick.th)}</span><button type="button" class="btn sm" data-act="unpick">กลับไปใช้รหัสที่ระบบแนะนำ</button></div>` : "";
  const reasons = r.reasons.length ? `<ul class="reasons">${r.reasons.map((x) => `<li><b>${esc(x.label)}</b> — ${esc(x.detail)}</li>`).join("")}</ul>` : "";
  const illNote = r.ill_defined ? `<div class="stale">${ICON.warn}<span>ข้อความนี้ถูกจัดว่าระบุไม่ชัด ตรวจให้แน่ใจก่อนยืนยัน ·
      <a href="#" data-act="toreview">กลับไปตัวเลือกสำหรับข้อความไม่ชัด</a></span></div>` : "";
  const confirmed = C.confirmed ? `<div class="toastbar" role="status"><span style="display:flex;gap:8px;align-items:center">${ICON.check}
      บันทึก ${esc(C.confirmed.code)} แล้ว · พิมพ์ข้อความถัดไปได้เลย</span>
      <button type="button" class="btn" data-act="undo">เลิกทำ <span class="kbd" style="color:#fff">Ctrl+Z</span></button></div>` : "";
  return `<div class="row"><div class="col-main">
    ${chainHTML(r)}
    <section class="card" aria-labelledby="res-h" style="gap:14px">
      <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:flex-start;gap:12px">
        <div><h2 id="res-h">รหัสที่แนะนำ</h2>
          <div class="small muted">หมวด <b style="color:var(--text)">${esc(ch.code)} · ${esc(ch.th)} (${esc(ch.range)})</b></div></div>
        <div class="pill ${conf.level}">${conf.level === "high" ? ICON.check : ""}${esc(conf.label)}</div>
      </div>
      ${illNote}${reasons}
      <div role="radiogroup" aria-label="รหัส 3 หลัก 5 อันดับแรก" class="cands${C.pick ? " dim" : ""}">${candRows(r)}</div>
      ${dictNote}${pickBox}
      <div class="confirmbox"><div class="grow">
          <div class="xs muted">หมวด ${esc(ch.code)} · ${esc(ch.th)} › ${esc(code.code3)} ${esc(C.pick ? "" : c.th)}</div>
          <div>${C.pick ? "รหัสที่เลือก" : code.source === "manual" && C.sel === 0 ? "รหัส 4 หลักที่เลือก" : "รหัส 4 หลักที่แนะนำ"} <span class="c4">${esc(code.code4)}</span> ${esc(code.th)}</div>${sel}</div>
        <button type="button" class="btn primary big" id="btn-confirm" data-act="confirm" ${C.confirmed ? "disabled" : ""}>ยืนยัน ${esc(code.code4)} <span class="kbd">Enter</span></button>
      </div>
      <div class="btns">
        <button type="button" class="btn" data-act="dict">ค้นรหัสอื่นในพจนานุกรม <span class="kbd">/</span></button>
        <button type="button" class="btn" data-act="review">ส่งให้ผู้ตรวจ <span class="kbd">R</span></button>
      </div>
      ${confirmed}
    </section></div>
    <aside class="col-side">${whyHTML(r)}</aside></div>`;
}

function whyHTML(r) {
  const code3 = C.pick ? C.pick.code3 : curCand()?.code3;
  const ex = C.explain[code3];
  if (!ex) {
    loadExplain(code3);
    return `<section class="card" aria-labelledby="why-h"><h2 id="why-h">ทำไมระบบแนะนำ ${esc(code3)}</h2><div class="skeleton" style="height:160px"></div>${similarHTML(r)}</section>`;
  }
  let bars = "";
  if (!ex.available) bars = `<p class="small muted">${esc(ex.message)}</p>`;
  else {
    const all = [...ex.positive, ...ex.negative];
    const max = Math.max(...all.map((x) => Math.abs(x.value)), 0.01);
    bars = `<div class="why">${all.map((x) => `<div><div class="top"><span>${x.kind === "char" ? `ส่วนของคำ “${esc(x.feature)}”` : esc(x.feature)}</span>
        <span class="mono">${x.value > 0 ? "+" : "−"}${Math.abs(x.value).toFixed(2)}</span></div>
        <div class="bar${x.value < 0 ? " neg" : ""}"><span style="width:${Math.max(4, Math.round(Math.abs(x.value) / max * 100))}%"></span></div>
        ${x.value < 0 && x.pulls_to ? `<div class="xs muted">คำนี้ดึงไปทาง ${esc(x.pulls_to)} มากกว่า</div>` : ""}</div>`).join("")}</div>`;
  }
  return `<section class="card" aria-labelledby="why-h" style="gap:14px"><h2 id="why-h">${C.pick ? `คำในข้อความกับรหัส ${esc(code3)}` : `ทำไมระบบแนะนำ ${esc(code3)}`}</h2>
    <p class="small muted">คำในข้อความที่ดันรหัสนี้ขึ้นมากที่สุด (แถบยาว = มีผลมาก · สีส้ม = ฉุดลง)</p>${bars}
    ${similarHTML(r)}</section>`;
}
function similarHTML(r) {
  const s = r.similar || [];
  return `<div class="sep"><h3>ข้อความที่คล้ายกันในคลังข้อมูล</h3>${s.length ? `<ul class="similar">${s.map((x) =>
    `<li><span>${esc(x.text)}<br><span class="src">${SRC[x.source] || ""} · คล้าย ${Math.round(x.score * 100)}%</span></span><b>${esc(x.code)}</b></li>`).join("")}</ul>`
    : `<p class="small muted">${S.status?.similar ? "ไม่พบข้อความที่คล้ายพอ" : "กำลังเตรียมดัชนีข้อความ…"}</p>`}</div>`;
}
async function loadExplain(code3) {
  if (!code3 || C.explain[code3] !== undefined) return;
  C.explain[code3] = null;
  try {
    const ex = await api("/api/explain", { json: { text: C.segText || C.analyzedText, code3 } });
    C.explain[code3] = ex;
    const shown = C.pick ? C.pick.code3 : curCand()?.code3;
    if (C.result && shown === code3) { const a = $(".col-side", $("#c-results")); if (a) a.innerHTML = whyHTML(C.result); }
  } catch { delete C.explain[code3]; }
}
async function loadChildren(code3) {
  if (!code3 || C.children[code3] !== undefined) return;
  C.children[code3] = null;
  try {
    C.children[code3] = await api(`/api/dict/code/${encodeURIComponent(code3)}`);
    if (curCand()?.code3 === code3 && C.mode === "normal") rerenderResults();
  } catch { delete C.children[code3]; }
}
function rerenderResults(keepFocus = true) {
  const f = document.activeElement;
  const fi = f?.dataset?.i;
  const fid = f?.id;
  renderBody();
  if (!keepFocus) return;
  if (fi !== undefined && f?.classList.contains("cand")) $(`.cand[data-i="${fi}"]`)?.focus();
  else if (fid) document.getElementById(fid)?.focus();
}

function reviewHTML(r) {
  const top = r.reasons[0];
  const opt = (v, title, sub) => `<label class="opt${C.reviewOpt === v ? " on" : ""}"><input type="radio" name="rv" value="${v}" ${C.reviewOpt === v ? "checked" : ""} data-act="rvopt">
     <div><b>${title}</b><span>${sub}</span></div></label>`;
  return `<div class="warnbox" role="alert"><div style="color:var(--warn)">${ICON.warn}</div><div>
      <h2>ต้องให้คนตรวจ: ${esc(top ? top.label : "ข้อความระบุไม่ชัดเจน")}</h2>
      <p style="margin-top:4px">${esc(top?.detail || "")}</p>
      <ul>${r.reasons.slice(1).map((x) => `<li>${esc(x.label)}</li>`).join("")}
        <li>ความมั่นใจของหมวด ${p2(r.chapter.prob)} · ความน่าจะเป็นที่ข้อความระบุไม่ชัด ${p2(r.ill_prob)}</li></ul></div></div>
    <div class="row"><div class="col-main"><section class="card" style="gap:14px">
      <div style="display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap"><div><h2>รหัสที่ระบบเดา (ใช้อ้างอิงเท่านั้น)</h2>
        <div class="small muted">หมวด ${esc(r.chapter.code)} · ${esc(r.chapter.th)}</div></div>
        <div class="pill medium">ความมั่นใจ ${p2(r.chapter.prob)}</div></div>
      <div class="cands">${candRows(r, false, 3)}</div>
      <h2 style="margin-top:4px">เลือกสิ่งที่จะทำกับข้อความนี้</h2>
      <div class="options" role="radiogroup" aria-label="สิ่งที่จะทำ">
        ${opt("ask", "ขอข้อมูลเพิ่มจากแพทย์ผู้รับรองการตาย", "ระบบร่างคำถามให้ แล้วพักข้อความไว้ในคิวตรวจ")}
        ${opt("r99", "ให้รหัสสาเหตุไม่ชัดเจน (R99)", "ใช้เมื่อขอข้อมูลเพิ่มไม่ได้แล้ว")}
        ${opt("manual", "เลือกรหัสเอง", "เปิดรายการรหัสที่ระบบเสนอและพจนานุกรม")}
      </div>
      <div class="btns"><button type="button" class="btn primary" data-act="rvgo" id="btn-rv">ดำเนินการ</button>
        <span class="xs muted">ข้อความนี้กด Enter ยืนยันรหัสทันทีไม่ได้ ต้องเลือกสิ่งที่จะทำก่อน</span></div>
    </section></div>
    <aside class="col-side"><section class="card"><h2>ร่างคำถามถึงแพทย์</h2><span class="xs muted">แก้ไขได้ก่อนส่ง</span>
      <textarea class="plain" id="question" rows="7">${esc(C.question)}</textarea>
      <div class="btns"><button type="button" class="btn sm" data-act="copyq">คัดลอกข้อความ</button></div>
      <p class="note">คำที่มักทำให้ข้อความเข้าคิวตรวจ: หัวใจหยุดเต้น, ระบบหายใจล้มเหลว, ระบบไหลเวียนล้มเหลว, ชราภาพ, ไม่ทราบสาเหตุ</p>
    </section></aside></div>`;
}

// ---------- การกระทำ ----------
async function confirm() {
  if (!C.result || isStale() || C.confirmed || C.mode !== "normal") return;
  const code = curCode();
  if (!code) return;
  try {
    const d = await api("/api/decisions", { json: { text: C.analyzedText, code3: code.code3, code4: code.code4, source: code.source, row_id: C.row?.id } });
    S.status.decisions_today = d.decisions_today; setBadge(d.review_total);
    C.recent.unshift({ text: C.analyzedText, code3: code.code3, code4: code.code4 });
    if (C.row) {
      const done = C.row.id;
      const next = nextRowId(done);
      toast(`บันทึก ${esc(code.code4)} แล้ว${next ? " · ไปข้อความถัดไป" : ""}`, { action: "เลิกทำ", onAction: () => undo({ id: d.id, rowId: done }) });
      C.worklist = C.worklist?.filter((x) => x !== done);
      if (next) location.hash = `#/code?row=${next}`;
      else { C.row = null; C.worklist = null; resetResult(); C.text = ""; location.hash = "#/code"; route(); toast("ตรวจครบทุกข้อความในคิวนี้แล้ว"); }
      return;
    }
    C.confirmed = { id: d.id, code: code.code4 };
    rerenderResults(false);
    renderHead();
    const ta = $("#cod-text");
    ta.focus(); ta.select();
  } catch (e) { fail(e); }
}
function nextRowId(cur) {
  const w = C.worklist || [];
  const i = w.indexOf(cur);
  return w[i + 1] ?? (i > 0 ? w[i - 1] : null) ?? null;
}
async function undo(info = C.confirmed) {
  if (!info) return;
  try {
    const d = await api(`/api/decisions/${info.id}/undo`, { method: "POST" });
    S.status.decisions_today = d.decisions_today; setBadge(d.review_total);
    toast("เลิกทำแล้ว");
    if (info.rowId) { location.hash = `#/code?row=${info.rowId}`; return; }
    if (C.confirmed?.id === info.id) { C.confirmed = null; rerenderResults(false); renderHead(); $("#btn-confirm")?.focus(); }
  } catch (e) { fail(e); }
}
async function sendReview(action = "review") {
  if (!C.text.trim()) return;
  if (C.row) {
    if (action === "ask") {
      await api("/api/queue/action", { json: { row_ids: [C.row.id], action: "ask", question: C.question } }).catch(fail);
      toast("ส่งคำถามถึงแพทย์แล้ว · พักข้อความไว้ในคิว");
    } else toast("ข้อความนี้อยู่ในคิวตรวจแล้ว · ข้ามไปข้อความถัดไป");
    const next = nextRowId(C.row.id);
    if (action === "ask") C.worklist = C.worklist.filter((x) => x !== C.row.id);
    if (next) location.hash = `#/code?row=${next}`;
    return;
  }
  try {
    const d = await api("/api/queue", { json: { text: C.text, action, question: action === "ask" ? C.question : null } });
    setBadge(d.review_total);
    toast(action === "ask" ? "บันทึกคำถามถึงแพทย์และพักข้อความไว้ในคิวแล้ว" : "ส่งเข้าคิวตรวจแล้ว", { action: "ไปที่คิว", onAction: () => (location.hash = "#/queue?job=manual") });
    newText();
  } catch (e) { fail(e); }
}
function newText() {
  resetResult();
  C.text = ""; C.pick = null; C.assist = null;
  if (C.row) { C.row = null; C.worklist = null; location.hash = "#/code"; return; }
  const ta = $("#cod-text");
  ta.value = ""; autosize(); renderMarks(); updateAssist(); renderBody(); renderHead(); ta.focus();
}
function goDict() {
  const q = C.result?.underlying || C.text;
  location.hash = `#/dictionary?from=code&q=${encodeURIComponent(q || "")}`;
}
function locked() {
  if (!C.confirmed) return false;
  toast("ยืนยันรหัสแล้ว ถ้าต้องการเปลี่ยนให้กดเลิกทำก่อน", { action: "เลิกทำ", onAction: () => undo() });
  return true;
}
function pickCand(i) {
  if (!C.result || C.mode !== "normal" || locked()) return;
  C.sel = Math.max(0, Math.min(i, C.result.candidates.length - 1));
  C.pick = null;
  C.confirmed = null;
  rerenderResults(false);
  $(`.cand[data-i="${C.sel}"]`)?.focus();
  loadChildren(curCand()?.code3);
}

function onCodeClick(e) {
  const el = e.target.closest("[data-act]");
  if (!el) return;
  const a = el.dataset.act;
  if (a === "pick") pickCand(Number(el.dataset.i));
  else if (a === "confirm") confirm();
  else if (a === "undo") undo();
  else if (a === "review") sendReview("review");
  else if (a === "dict") goDict();
  else if (a === "new") newText();
  else if (a === "fix") fixSpelling(false);
  else if (a === "ignore") fixSpelling(true);
  else if (a === "ac") { acceptAC(Number(el.dataset.i)); $("#cod-text").focus(); }
  else if (a === "example") { const ta = $("#cod-text"); ta.value = el.dataset.text; onInput(); ta.focus(); analyze({ focus: true }); }
  else if (a === "seg") { e.preventDefault(); analyze({ segText: el.dataset.text, focus: true }); }
  else if (a === "unseg") { e.preventDefault(); analyze({ focus: true }); }
  else if ((a === "usedict" || a === "unpick") && locked()) return;
  else if (a === "usedict") { const d = C.result.dictionary[0]; C.pick = { code3: d.code3, code4: d.code_dot, th: d.name, forText: C.analyzedText }; C.confirmed = null; rerenderResults(false); $("#btn-confirm")?.focus(); }
  else if (a === "unpick") { C.pick = null; rerenderResults(false); }
  else if (a === "toreview") { e.preventDefault(); C.mode = "review"; renderBody(); }
  else if (a === "rvgo") reviewGo();
  else if (a === "copyq") { navigator.clipboard?.writeText($("#question").value).then(() => toast("คัดลอกคำถามแล้ว")); }
  else if (a === "prev" || a === "next") {
    const w = C.worklist || []; const i = w.indexOf(C.row.id);
    const id = w[a === "next" ? i + 1 : i - 1];
    if (id) location.hash = `#/code?row=${id}`;
  } else if (a === "leave") { C.row = null; C.worklist = null; resetResult(); C.text = ""; location.hash = "#/code"; }
}
function onCodeChange(e) {
  const t = e.target;
  if (t.dataset.set) { C.settings[t.dataset.set] = t.checked; saveSettings(); if (!C.settings.ac) C.ac.open = false; updateAssist(); }
  else if (t.dataset.act === "code4" && locked()) { rerenderResults(false); }
  else if (t.dataset.act === "code4") {
    const c = curCand(); const kid = C.children[c.code3]?.children.find((k) => k.code === t.value);
    C.code4Choice[c.code3] = { code: t.value, th: kid?.th || "" };
    rerenderResults(false); $("#btn-confirm")?.focus();
  } else if (t.dataset.act === "rvopt") { C.reviewOpt = t.value; C.question = $("#question")?.value ?? C.question; renderBody(); $(`.opt.on input`)?.focus(); }
  else if (t.id === "question") C.question = t.value;
}
async function reviewGo() {
  C.question = $("#question")?.value ?? C.question;
  if (C.reviewOpt === "ask") return sendReview("ask");
  if (C.reviewOpt === "manual") { C.mode = "normal"; renderBody(); focusResult(); return; }
  if (C.reviewOpt === "r99") {
    C.pick = { code3: "R99", code4: "R99", th: "สาเหตุการตายอื่นที่ไม่ชัดเจนและไม่ระบุรายละเอียด", forText: C.analyzedText, source: "manual" };
    C.mode = "normal"; renderBody(); $("#btn-confirm")?.focus();
    toast("ตรวจรหัส R99 แล้วกด Enter เพื่อยืนยัน");
  }
}

function codeKeys(e, typing) {
  const ta = $("#cod-text");
  const inMain = e.target === ta;
  const mod = e.ctrlKey || e.metaKey;
  if (mod && e.key === "Enter") { e.preventDefault(); analyze({ focus: true }); return; }
  if (inMain) {
    if (mod && (e.key === "z" || e.key === "Z") && C.confirmed && C.text === C.analyzedText) { e.preventDefault(); undo(); return; }
    const acOpen = !!$("#ac");
    if (acOpen && (e.key === "ArrowDown" || e.key === "ArrowUp")) {
      e.preventDefault();
      const n = C.assist.complete.length;
      C.ac.idx = (C.ac.idx + (e.key === "ArrowDown" ? 1 : n - 1)) % n; renderPopovers(); return;
    }
    if (acOpen && e.key === "Tab" && !e.shiftKey) { e.preventDefault(); acceptAC(); return; }
    if (e.key === "Escape") {
      if (acOpen) { C.ac.open = false; C.ac.dismissed = C.text; renderPopovers(); }
      else if (C.result && !isStale()) focusResult();
      return;
    }
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      if (C.result && !isStale() && !C.confirmed) focusResult();
      else analyze({ focus: true });
    }
    return;
  }
  if (typing) return;
  if (mod && (e.key === "z" || e.key === "Z")) { if (C.confirmed) { e.preventDefault(); undo(); } return; }
  if (mod || e.altKey) return;
  if (e.key === "Escape") { ta?.focus(); return; }
  if (e.key === "/") { e.preventDefault(); goDict(); return; }
  if (e.key === "n" || e.key === "N") { e.preventDefault(); newText(); return; }
  if (!C.result || isStale()) return;
  if (e.key === "r" || e.key === "R") { e.preventDefault(); sendReview("review"); return; }
  if (C.mode === "review") {
    if (e.key === "Enter" && e.target.closest(".opt, #btn-rv")) { e.preventDefault(); reviewGo(); }
    return;
  }
  if (/^[1-5]$/.test(e.key)) { e.preventDefault(); pickCand(Number(e.key) - 1); return; }
  if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    if (!e.target.closest(".cands")) return;
    e.preventDefault(); pickCand(C.sel + (e.key === "ArrowDown" ? 1 : -1)); return;
  }
  if (e.key === "Enter" && (e.target.closest(".cands") || e.target.id === "btn-confirm" || e.target === document.body || e.target === view)) {
    e.preventDefault(); confirm();
  }
}

// ====================================================================== หน้า: พจนานุกรม
const D = { q: "", chapter: "", syn: true, results: [], total: 0, sel: 0, detail: null, chapters: null, seq: 0, row: null };
async function DictView(params) {
  const from = params.get("from") === "code" || !!C.result;
  D.row = params.get("row") ? await api(`/api/queue/rows/${params.get("row")}`).catch(() => null) : null;
  if (params.has("q")) D.q = params.get("q");
  if (!D.chapters) D.chapters = await api("/api/dict/chapters").catch(() => []);
  view.innerHTML = `
    <header class="page-head"><div>
      ${D.row ? `<a href="#/queue?job=${encodeURIComponent(D.row.job_id)}" class="small" style="display:inline-flex;gap:4px;align-items:center">${ICON.back}กลับไปคิวตรวจ · แถว ${esc(D.row.ext_id)} “${esc(D.row.text.slice(0, 40))}”</a>`
        : from && C.text ? `<a href="#/code" class="small" style="display:inline-flex;gap:4px;align-items:center">${ICON.back}กลับไปข้อความ “${esc(C.text.slice(0, 40))}${C.text.length > 40 ? "…" : ""}”</a>` : ""}
      <h1>ค้นหาพจนานุกรม ICD-10-TM</h1></div>
      <div class="small muted">14,742 รหัส ระดับ 3–4 หลัก · ชื่อไทยและอังกฤษ</div></header>
    <section class="card"><div class="search">
      <div class="q"><label for="dq">ค้นด้วยชื่อโรคภาษาไทย อังกฤษ หรือรหัส</label>
        <div class="searchbox">${ICON.search}<input id="dq" type="search" autocomplete="off" value="${esc(D.q)}" placeholder="เช่น ปอดบวม, pneumonia, J18"></div></div>
      <div class="f"><label for="dch">หมวด</label><select id="dch" class="plain"><option value="">ทุกหมวด</option>
        ${D.chapters.map((c) => `<option value="${c.code}" ${D.chapter === c.code ? "selected" : ""}>${c.code} · ${esc(c.th)}</option>`).join("")}</select></div>
      <label class="check"><input type="checkbox" id="dsyn" ${D.syn ? "checked" : ""}> รวมคำพ้องและชื่อเรียกอื่น</label>
    </div></section>
    <div class="row"><div class="col-side" style="flex:2 1 340px"><div class="small muted" id="dcount"></div><div class="reslist" id="dlist" role="listbox" aria-label="ผลการค้นหา"></div></div>
      <div class="col-main sticky" style="flex:3 1 480px" id="ddetail"></div></div>`;
  const q = $("#dq");
  let t = null;
  q.addEventListener("input", () => { D.q = q.value; clearTimeout(t); t = setTimeout(dictSearch, 250); });
  $("#dch").onchange = (e) => { D.chapter = e.target.value; dictSearch(); };
  $("#dsyn").onchange = (e) => { D.syn = e.target.checked; dictSearch(); };
  view.onclick = onDictClick;
  keyHandler = (e, typing) => {
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      if (typing && e.target !== q) return;
      e.preventDefault();
      dictSelect(D.sel + (e.key === "ArrowDown" ? 1 : -1), true);
    } else if (e.key === "Escape") { if (D.row) location.hash = `#/queue?job=${encodeURIComponent(D.row.job_id)}`; else if (C.text || from) location.hash = "#/code"; }
    else if (e.key === "/" && !typing) { e.preventDefault(); q.focus(); q.select(); }
  };
  q.focus(); q.select();
  if (D.q) await dictSearch();
  else $("#ddetail").innerHTML = `<div class="card empty-state">พิมพ์ชื่อโรคหรือรหัสเพื่อค้นหา</div>`;
  return () => { keyHandler = null; view.onclick = null; };
}
async function dictSearch() {
  const seq = ++D.seq;
  if (!D.q.trim()) { $("#dlist").innerHTML = ""; $("#dcount").textContent = ""; return; }
  try {
    const r = await api(`/api/dict/search?q=${encodeURIComponent(D.q)}&chapter=${D.chapter}&syn=${D.syn ? 1 : 0}`);
    if (seq !== D.seq) return;
    D.results = r.results; D.total = r.total; D.sel = 0;
    $("#dcount").textContent = r.total ? `พบ ${fmt(r.total)} รหัส · เรียงตามความใกล้เคียง` : "ไม่พบรหัสที่ตรงกัน ลองคำอื่นหรือปิดตัวกรองหมวด";
    renderDictList();
    if (D.results.length) dictSelect(0, false); else $("#ddetail").innerHTML = "";
  } catch (e) { fail(e); }
}
function hl(text, q) {
  const s = esc(text);
  const k = esc(q.trim());
  if (!k || k.length < 2) return s;
  const i = s.toLowerCase().indexOf(k.toLowerCase());
  return i < 0 ? s : s.slice(0, i) + `<mark class="hl">${s.slice(i, i + k.length)}</mark>` + s.slice(i + k.length);
}
function renderDictList() {
  $("#dlist").innerHTML = D.results.map((r, i) => `<button type="button" class="rescard" role="option" aria-selected="${i === D.sel}" data-act="dsel" data-i="${i}">
      <div class="crumb">หมวด ${esc(r.chapter.code)} · ${esc(r.chapter.th)}${r.match_code && r.match_code !== r.code3 ? ` · ตรงกับ ${esc(r.match_code)}` : ""}</div>
      <div><span class="code">${esc(r.code3)}</span>${hl(r.th, D.q)}</div>
      ${r.match_name && r.match_name !== r.th ? `<div class="xs muted">${hl(r.match_name, D.q)}</div>` : ""}</button>`).join("");
}
async function dictSelect(i, focus) {
  if (!D.results.length) return;
  D.sel = Math.max(0, Math.min(i, D.results.length - 1));
  $$("#dlist .rescard").forEach((b, j) => b.setAttribute("aria-selected", j === D.sel));
  const card = $(`#dlist .rescard[data-i="${D.sel}"]`);
  if (focus) card?.scrollIntoView({ block: "nearest" });
  const code3 = D.results[D.sel].code3;
  try {
    const d = await api(`/api/dict/code/${encodeURIComponent(code3)}`);
    if (D.results[D.sel]?.code3 !== code3) return;
    D.detail = d;
    renderDictDetail();
  } catch (e) { fail(e); }
}
function renderDictDetail() {
  const d = D.detail;
  const canUse = !!(D.row || (C.result && C.text));
  const label = D.row ? "ใช้กับแถวนี้" : canUse ? "ใช้กับข้อความนี้" : "คัดลอกรหัส";
  const match = D.results[D.sel]?.match_code;
  const rows = (d.children.length ? d.children : [{ code: d.code3, th: d.th, en: d.en, ill_defined: d.ill_defined }]).map((k) => `
    <tr${k.code === match ? ' class="sel"' : ""}><td class="mono" style="font-weight:600;color:var(--primary-d)">${esc(k.code)}</td>
      <td>${hl(k.th, D.q)}<div class="xs muted">${esc(k.en)}</div>${k.ill_defined ? `<div class="xs" style="color:var(--warn)">ไม่ควรใช้เป็นสาเหตุการตายพื้นฐาน</div>` : ""}</td>
      <td style="text-align:right"><button type="button" class="btn sm${k.code === match ? " primary" : ""}" data-act="duse" data-code="${esc(k.code)}" data-th="${esc(k.th)}">${label}</button></td></tr>`).join("");
  $("#ddetail").innerHTML = `<section class="card">
    <div class="xs muted">หมวด ${esc(d.chapter.code)} · ${esc(d.chapter.th)} (${esc(d.chapter.range)}) › ${esc(d.code3)}</div>
    <div class="detail-title"><span class="code">${esc(d.code3)}</span><span class="th">${esc(d.th)}</span><span class="small muted">${esc(d.en)}</span></div>
    ${d.ill_defined ? `<div class="stale">${ICON.warn}<span>รหัสกลุ่มนี้เป็นสาเหตุที่ไม่ชัดเจน ไม่ควรใช้เป็นสาเหตุการตายพื้นฐานถ้ามีข้อมูลอื่น</span></div>` : ""}
    <div class="tablewrap" style="border:1px solid var(--line);border-radius:10px;overflow:hidden"><table class="t">
      <thead><tr><th>รหัส ${d.children.length ? "4 หลัก" : ""}</th><th>ชื่อโรค</th><th style="text-align:right">การใช้</th></tr></thead><tbody>${rows}</tbody></table></div>
    ${canUse ? `<p class="xs muted">${D.row ? `แถว ${esc(D.row.ext_id)}` : "ข้อความที่กำลังให้รหัส"}: “${esc(D.row ? D.row.text : C.text)}”</p>` : ""}</section>`;
}
function onDictClick(e) {
  const el = e.target.closest("[data-act]");
  if (!el) return;
  if (el.dataset.act === "dsel") dictSelect(Number(el.dataset.i));
  else if (el.dataset.act === "duse") {
    const code4 = el.dataset.code;
    if (D.row) {
      const row = D.row;
      api("/api/queue/action", { json: { row_ids: [row.id], action: "confirm", code: code4, source: "dictionary" } })
        .then((d) => { setBadge(d.review_total); toast(`ยืนยัน ${esc(code4)} ให้แถว ${esc(row.ext_id)} แล้ว`); location.hash = `#/queue?job=${encodeURIComponent(row.job_id)}`; })
        .catch(fail);
    } else if (C.result && C.text) {
      sessionStorage.setItem("coda.pick", JSON.stringify({ code3: code4.slice(0, 3), code4, th: el.dataset.th, forText: C.analyzedText }));
      location.hash = C.row ? `#/code?row=${C.row.id}` : "#/code";
    } else navigator.clipboard?.writeText(code4).then(() => toast(`คัดลอก ${esc(code4)} แล้ว`));
  }
}

// ====================================================================== หน้า: Batch
const B = { up: null, timer: null };
async function BatchView(jid) {
  if (jid) return batchJob(jid);
  if (B.up && !B.up.started) return batchColumns();
  return batchUpload();
}
function steps(n) {
  const S4 = [["อัปโหลดไฟล์"], ["เลือกคอลัมน์ข้อความ"], ["ประมวลผล"], ["ตรวจและส่งออก"]];
  return `<div class="steps" aria-label="ขั้นตอน">${S4.map(([t], i) => {
    const k = i + 1, cls = k < n ? "done" : k === n ? "now" : "";
    return `<div class="step ${cls}" ${k === n ? 'aria-current="step"' : ""}><span class="dot">${k < n ? "✓" : k}</span><div><span class="xs">ขั้นที่ ${k}${k < n ? " · เสร็จแล้ว" : k === n ? " · กำลังทำ" : ""}</span><b>${t}</b></div></div>`;
  }).join("")}</div>`;
}
async function batchUpload() {
  const jobs = await api("/api/jobs").catch(() => []);
  const past = jobs.filter((j) => j.kind === "batch");
  view.innerHTML = `<header class="page-head"><div><h1>ให้รหัสทีละไฟล์ (Batch)</h1><div class="sub">รองรับไฟล์ Excel (.xlsx) และ CSV สูงสุด 50,000 แถวต่อไฟล์</div></div>
      <button type="button" class="btn" data-act="sample">${ICON.dl}ดาวน์โหลดไฟล์ตัวอย่าง</button></header>
    ${steps(1)}
    <label class="drop" id="drop" for="file"><span style="color:var(--primary)">${ICON.up}</span><b style="font-size:17px">ลากไฟล์มาวางที่นี่ หรือคลิกเพื่อเลือกไฟล์</b>
      <span class="small muted">.xlsx หรือ .csv · ต้องมีคอลัมน์ข้อความสาเหตุการตาย 1 คอลัมน์ · ข้อมูลอยู่ในเครื่องนี้เท่านั้น</span>
      <input type="file" id="file" accept=".xlsx,.xls,.csv" class="sr"></label>
    <section class="card tablecard"><div style="padding:16px 20px 0"><h2>งานก่อนหน้า</h2></div>
      ${past.length ? `<div class="tablewrap"><table class="t"><thead><tr><th>ไฟล์</th><th>เมื่อ</th><th>สถานะ</th><th>ข้อความ</th><th>รอตรวจ</th><th></th></tr></thead><tbody>
      ${past.map((j) => `<tr data-act="job" data-id="${esc(j.id)}"><td>${esc(j.filename)}</td><td class="small">${new Date(j.created_at * 1000).toLocaleString("th-TH")}</td>
        <td class="small">${{ running: "กำลังประมวลผล", done: "เสร็จแล้ว", stopped: "หยุดแล้ว", error: "ผิดพลาด" }[j.status] || esc(j.status)}</td>
        <td class="mono">${fmt(j.counts.total)}</td><td class="mono">${fmt(j.counts.review || 0)}</td>
        <td style="text-align:right"><a class="btn sm" href="#/queue?job=${encodeURIComponent(j.id)}">เปิดคิวตรวจ</a></td></tr>`).join("")}</tbody></table></div>`
      : `<p class="empty-state">ยังไม่มีงาน</p>`}</section>`;
  const drop = $("#drop"), file = $("#file");
  file.onchange = () => file.files[0] && doUpload(file.files[0]);
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => e.dataTransfer.files[0] && doUpload(e.dataTransfer.files[0]));
  view.onclick = (e) => {
    const el = e.target.closest("[data-act]");
    if (!el) return;
    if (el.dataset.act === "sample") downloadSample();
    if (el.dataset.act === "job" && !e.target.closest("a")) location.hash = `#/batch/${el.dataset.id}`;
  };
  return () => { view.onclick = null; };
}
function downloadSample() {
  const rows = [["ID", "DIAG"], ["0001", "รถจักรยานยนต์เฉี่ยวชนกัน"], ["0002", "มะเร็งปอดระยะสุดท้าย"], ["0003", "หัวใจล้มเหลว เบาหวาน การทำงานของไตเสื่อม"],
    ["0004", "ปอดช้ำเลือด"], ["0005", "ติดเชื้อในกระแสเลือดจากปอดอักเสบ"], ["0006", "หัวใจหยุดเต้น"]];
  const csv = "\uFEFF" + rows.map((r) => r.map((x) => `"${x}"`).join(",")).join("\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  a.download = "ตัวอย่าง_สาเหตุการตาย.csv"; a.click();
}
async function doUpload(f) {
  $("#drop").innerHTML = `<div class="spinner"></div><b>กำลังอ่านไฟล์ ${esc(f.name)}</b>`;
  try {
    const r = await fetch("/api/batch/upload", { method: "POST", body: f, headers: { "x-filename": encodeURIComponent(f.name) } });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error);
    B.up = { ...d, size: f.size };
    batchColumns();
  } catch (e) { fail(e); batchUpload(); }
}
function batchColumns() {
  const u = B.up;
  const opts = (sel, none) => (none ? `<option value="">(ไม่มี — ใช้ลำดับแถว)</option>` : "") + u.columns.map((c) => `<option ${c === sel ? "selected" : ""}>${esc(c)}</option>`).join("");
  const tau = S.status?.thresholds?.tau_chapter;
  view.innerHTML = `<header class="page-head"><div><h1>ให้รหัสทีละไฟล์ (Batch)</h1><div class="sub">ตรวจว่าเลือกคอลัมน์ถูกก่อนเริ่ม</div></div></header>
    ${steps(2)}
    <div class="row"><div class="col-main"><section class="card">
      <h2>เลือกคอลัมน์</h2>
      <div style="display:flex;flex-wrap:wrap;gap:16px">
        <label style="display:flex;flex-direction:column;gap:6px;font-weight:600;font-size:14px">คอลัมน์ข้อความสาเหตุการตาย<select class="plain" id="tcol">${opts(u.text_col)}</select></label>
        <label style="display:flex;flex-direction:column;gap:6px;font-weight:600;font-size:14px">คอลัมน์รหัสอ้างอิง (ไม่บังคับ)<select class="plain" id="icol">${opts(u.id_col, true)}</select></label>
      </div>
      <h3 style="margin-top:8px">ตัวอย่าง 5 แถวแรก</h3><div id="prev"></div>
      <div class="btns"><button type="button" class="btn primary big" id="start">เริ่มประมวลผล ${fmt(u.n_rows)} แถว</button>
        <button type="button" class="btn" id="other">เลือกไฟล์อื่น</button></div>
    </section></div>
    <aside class="col-side"><section class="card"><h2>ไฟล์และการตั้งค่า</h2>
      <div class="filecard"><span class="ico">${u.filename.toLowerCase().endsWith(".csv") ? "CSV" : "XLSX"}</span><div><b>${esc(u.filename)}</b><div class="xs muted">${fmt(u.n_rows)} แถว · ${u.columns.length} คอลัมน์ · ${(u.size / 1024).toFixed(0)} KB</div></div></div>
      <dl class="kv"><dt>เกณฑ์ให้รหัสอัตโนมัติ</dt><dd>ความมั่นใจหมวด ≥ ${tau ? p2(tau) : "-"}</dd><dt>ระดับรหัส</dt><dd>3 หลัก + 4 หลัก</dd>
        <dt>ข้อความไม่ชัด</dt><dd>ส่งเข้าคิวตรวจเสมอ</dd></dl>
      <p class="note">เกณฑ์เลือกจากชุดพัฒนาให้ความแม่นยำของหมวดที่ให้อัตโนมัติ ≥ 95% แถวที่ต่ำกว่าเกณฑ์ไปอยู่ในคิวตรวจ ผลทุกแถวแก้ได้ภายหลัง</p>
    </section></aside></div>`;
  const prev = () => {
    const t = $("#tcol").value, i = $("#icol").value;
    $("#prev").innerHTML = `<div class="tablewrap" style="border:1px solid var(--line);border-radius:10px;overflow:hidden"><table class="t"><thead><tr><th>${esc(i || "ลำดับ")}</th><th>${esc(t)}</th></tr></thead><tbody>
      ${u.preview.map((r, k) => `<tr><td class="mono">${esc(i ? r[i] : k + 1)}</td><td>${esc(r[t])}</td></tr>`).join("")}</tbody></table></div>`;
  };
  prev();
  $("#tcol").onchange = prev; $("#icol").onchange = prev;
  $("#other").onclick = () => { B.up = null; batchUpload(); };
  $("#start").onclick = async () => {
    try {
      await api(`/api/batch/${u.job_id}/start`, { json: { text_col: $("#tcol").value, id_col: $("#icol").value } });
      B.up.started = true;
      location.hash = `#/batch/${u.job_id}`;
    } catch (e) { fail(e); }
  };
  $("#start").focus();
  return () => {};
}
async function batchJob(jid) {
  let stopped = false;
  const tick = async () => {
    if (stopped) return;
    let j;
    try { j = await api(`/api/batch/${encodeURIComponent(jid)}`); } catch (e) { fail(e); location.hash = "#/batch"; return; }
    renderJob(j);
    if (j.status === "running") B.timer = setTimeout(tick, 1000);
    else pollStatusOnce();
  };
  view.innerHTML = `<div class="loading"><div class="spinner"></div></div>`;
  view.onclick = async (e) => {
    const el = e.target.closest("[data-act]");
    if (el?.dataset.act === "cancel") { await api(`/api/batch/${jid}/cancel`, { method: "POST" }).catch(fail); toast("กำลังหยุดการประมวลผล"); }
    if (el?.dataset.act === "newfile") { B.up = null; location.hash = "#/batch"; }
  };
  await tick();
  return () => { stopped = true; clearTimeout(B.timer); view.onclick = null; };
}
async function pollStatusOnce() { try { const s = await api("/api/status"); S.status = { ...S.status, ...s }; setBadge(s.review_total); } catch { /**/ } }
function renderJob(j) {
  const c = j.counts, done = j.status === "done", running = j.status === "running";
  const pct = j.n_total ? Math.round((j.n_done / j.n_total) * 100) : 0;
  const eta = j.eta_seconds != null ? (j.eta_seconds > 90 ? `เหลือประมาณ ${Math.round(j.eta_seconds / 60)} นาที` : `เหลือประมาณ ${j.eta_seconds} วินาที`) : "";
  const stTxt = { running: "กำลังให้รหัส…", done: "ประมวลผลเสร็จแล้ว", stopped: "หยุดแล้ว", error: "เกิดข้อผิดพลาด", uploaded: "ยังไม่เริ่ม" }[j.status];
  view.innerHTML = `<header class="page-head"><div><h1>ให้รหัสทีละไฟล์ (Batch)</h1><div class="sub">${esc(j.filename)}</div></div>
      <div class="btns">${done ? `<a class="btn" href="/api/batch/${encodeURIComponent(j.id)}/export">${ICON.dl}ส่งออก Excel</a>` : ""}<button type="button" class="btn" data-act="newfile">ไฟล์ใหม่</button></div></header>
    ${steps(done ? 4 : 3)}
    <div class="row"><div class="col-main"><section class="card" style="gap:14px">
      <div style="display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap"><h2>${stTxt}</h2><span class="small muted">${running ? eta : ""}</span></div>
      <div class="progress" role="progressbar" aria-valuenow="${pct}" aria-valuemin="0" aria-valuemax="100"><span style="width:${pct}%"></span></div>
      <div class="mono">${fmt(j.n_done)} จาก ${fmt(j.n_total)} ข้อความ (${pct}%)</div>
      <div class="stats">
        <div class="stat"><div class="l">✓ ให้รหัสอัตโนมัติได้</div><div class="v">${fmt(c.auto || 0)}</div></div>
        <div class="stat amber"><div class="l">! ต้องให้คนตรวจ</div><div class="v">${fmt(c.needed_review || 0)}</div></div>
        <div class="stat"><div class="l">ข้อความว่าง / อ่านไม่ได้</div><div class="v">${fmt(c.empty || 0)}</div></div></div>
      ${j.error ? `<div class="stale">${ICON.warn}<span>${esc(j.error)}</span></div>` : ""}
      <p class="small muted">${running ? "ปิดหน้านี้ได้ ระบบทำงานต่อเบื้องหลัง ข้อความที่ต้องตรวจจะเข้าคิวตรวจทันทีที่ประมวลผลเสร็จทีละชุด" : ""}</p>
      <div class="btns"><a class="btn outline" href="#/queue?job=${encodeURIComponent(j.id)}">${done ? "ไปที่คิวตรวจ" : "เริ่มตรวจข้อความที่พร้อมแล้ว"}</a>
        ${running ? `<button type="button" class="btn danger" data-act="cancel">ยกเลิกการประมวลผล</button>` : ""}</div>
    </section></div>
    <aside class="col-side"><section class="card"><h2>ไฟล์และการตั้งค่า</h2>
      <div class="filecard"><span class="ico">${j.filename.toLowerCase().endsWith(".csv") ? "CSV" : "XLSX"}</span><div><b>${esc(j.filename)}</b><div class="xs muted">${fmt(j.n_total)} แถว</div></div></div>
      <dl class="kv"><dt>คอลัมน์ข้อความ</dt><dd>${esc(j.text_col)}</dd><dt>คอลัมน์รหัสอ้างอิง</dt><dd>${esc(j.id_col || "ลำดับแถว")}</dd>
      <dt>เกณฑ์ให้รหัสอัตโนมัติ</dt><dd>ความมั่นใจ ≥ ${j.tau_chapter ? p2(j.tau_chapter) : "-"}</dd><dt>ระดับรหัส</dt><dd>3 หลัก + 4 หลัก</dd></dl>
      <p class="note">เกณฑ์มาจากผลการทดลอง (models/selective.json) ผลทุกแถวแก้ได้ในคิวตรวจ และส่งออกเป็น Excel ได้ทุกเมื่อ</p></section></aside></div>
    <section class="card tablecard"><div style="padding:16px 20px 0"><h2>ตัวอย่าง 5 แถวแรกที่ประมวลผลแล้ว</h2></div>
      ${j.preview.length ? `<div class="tablewrap"><table class="t"><thead><tr><th>ID</th><th>ข้อความ</th><th>หมวด</th><th>รหัสแนะนำ</th><th>สถานะ</th></tr></thead><tbody>
      ${j.preview.map((r) => `<tr onclick="location.hash='#/code?row=${r.id}'"><td class="mono">${esc(r.ext_id)}</td><td>${esc(r.text)}</td><td>${esc(r.chapter)}</td>
        <td class="mono" style="font-weight:600">${esc(r.code4)}</td><td class="status-chip ${STATUS_CLASS[r.status]}">${r.status === "auto" ? "✓ " : r.status === "review" ? "! " : ""}${esc(r.status_label)}${r.reasons[0] ? ` · ${esc(r.reasons[0].label)}` : ""}</td></tr>`).join("")}
      </tbody></table></div>` : `<p class="empty-state">ยังไม่มีแถวที่ประมวลผลเสร็จ</p>`}</section>`;
}

// ====================================================================== หน้า: คิวตรวจ
const Q = { job: "", status: "review", reason: "", chapter: "", q: "", page: 1, data: null, selected: new Set(), cur: null, detail: null, opt: 0, asking: false, jobs: [] };
const REASONS = { mechanism: "ระบุแค่กลไกการตาย", unknown: "ไม่ทราบสาเหตุ", senility: "ชราภาพ", illdef: "ข้อความระบุไม่ชัดเจน", low_conf: "ความมั่นใจต่ำกว่าเกณฑ์",
  disagree: "สองวิธีให้ผลไม่ตรงกัน", listed: "หลายภาวะ ไม่มีคำเชื่อม", x59: "บาดเจ็บแต่ไม่ระบุสาเหตุภายนอก", with: "ลำดับเหตุการณ์ไม่ชัด", hedged: "แพทย์ระบุแบบสันนิษฐาน" };
async function QueueView(params) {
  Q.jobs = await api("/api/jobs").catch(() => []);
  const want = params.get("job");
  if (want) Q.job = want;
  if (!Q.job || !Q.jobs.find((j) => j.id === Q.job)) {
    const withReview = Q.jobs.find((j) => j.n_review > 0);
    Q.job = (withReview || Q.jobs.find((j) => j.kind === "batch") || Q.jobs[0])?.id || "manual";
  }
  if (params.get("status")) Q.status = params.get("status");
  Q.selected.clear();
  view.onclick = onQueueClick;
  view.onchange = onQueueChange;
  view.oninput = (e) => { if (e.target.id === "qsearch") { clearTimeout(Q.t); Q.t = setTimeout(() => { Q.q = e.target.value; Q.page = 1; loadQueue(); }, 300); } };
  keyHandler = queueKeys;
  await loadQueue(true);
  return () => { view.onclick = null; view.onchange = null; view.oninput = null; keyHandler = null; };
}
async function loadQueue(selectFirst = false) {
  const p = new URLSearchParams({ job: Q.job, status: Q.status, reason: Q.reason, chapter: Q.chapter, q: Q.q, page: Q.page, size: 20 });
  try {
    Q.data = await api(`/api/queue/rows?${p}`);
    setBadge(Q.data.review_total);
    if (selectFirst || !Q.data.rows.find((r) => r.id === Q.cur)) Q.cur = Q.data.rows[0]?.id ?? null;
    renderQueue();
    if (Q.cur) loadDetail(Q.cur); else $("#qdetail") && ($("#qdetail").innerHTML = `<section class="card empty-state">${Q.status === "review" ? "ไม่มีข้อความรอตรวจในงานนี้ 🎉" : "ไม่มีข้อความในตัวกรองนี้"}</section>`);
  } catch (e) { fail(e); }
}
function renderQueue() {
  const d = Q.data, c = d.counts || {}, job = Q.jobs.find((j) => j.id === Q.job);
  const focusId = document.activeElement?.id;
  const chip = (v, label, n) => `<button type="button" class="fchip" aria-pressed="${Q.status === v}" data-act="qst" data-v="${v}">${label}${n != null ? ` ${fmt(n)}` : ""}</button>`;
  const from = (Q.page - 1) * d.size;
  view.innerHTML = `<header class="page-head"><div><div class="sub">${esc(job?.filename || "")}${job?.status === "running" ? " · กำลังประมวลผล" : job?.kind === "batch" ? " · ประมวลผลเสร็จแล้ว" : ""}</div><h1>คิวตรวจ</h1></div>
      <div class="btns"><label class="small muted" style="display:flex;gap:8px;align-items:center">งาน
        <select class="plain" id="qjob">${Q.jobs.map((j) => `<option value="${esc(j.id)}" ${j.id === Q.job ? "selected" : ""}>${esc(j.filename)}${j.n_review ? ` (รอตรวจ ${fmt(j.n_review)})` : ""}</option>`).join("")}</select></label>
        <a class="btn primary" href="/api/batch/${encodeURIComponent(Q.job)}/export">${ICON.dl}ส่งออก Excel</a></div></header>
    <div class="stats">
      <div class="stat"><div class="l">ข้อความทั้งหมด</div><div class="v">${fmt(c.total)}</div></div>
      <div class="stat"><div class="l">ให้รหัสอัตโนมัติ</div><div class="v">${fmt(c.auto)}</div></div>
      <div class="stat amber"><div class="l">รอตรวจ</div><div class="v">${fmt(c.review)}<small>จาก ${fmt(c.needed_review)}</small></div></div>
      <div class="stat"><div class="l">รอข้อมูลแพทย์</div><div class="v">${fmt(c.asked)}</div></div>
      <div class="stat"><div class="l">อ่านไม่ได้</div><div class="v">${fmt(c.empty)}</div></div></div>
    <div class="filters" role="toolbar" aria-label="ตัวกรอง">
      ${chip("review", "รอตรวจ", c.review)}${chip("asked", "รอข้อมูลแพทย์", c.asked)}${chip("done", "ตรวจแล้ว", c.confirmed)}${chip("auto", "อัตโนมัติ", c.auto)}${chip("empty", "อ่านไม่ได้", c.empty)}${chip("all", "ทั้งหมด", c.total)}
      <label class="small muted" style="display:flex;gap:6px;align-items:center;margin-left:8px">เหตุผล <select class="plain" id="qreason"><option value="">ทุกเหตุผล</option>
        ${Object.entries(REASONS).map(([k, v]) => `<option value="${k}" ${Q.reason === k ? "selected" : ""}>${v}</option>`).join("")}</select></label>
      <label class="small muted" style="display:flex;gap:6px;align-items:center">หมวด <select class="plain" id="qch"><option value="">ทุกหมวด</option>
        ${d.chapters.map((x) => `<option ${Q.chapter === x ? "selected" : ""}>${x}</option>`).join("")}</select></label>
      <input type="search" id="qsearch" class="plain" style="width:200px;min-height:36px;padding:4px 10px" placeholder="ค้นข้อความ / ID / รหัส" value="${esc(Q.q)}">
    </div>
    ${Q.selected.size ? `<div class="bulk" role="toolbar" aria-label="จัดการหลายแถว"><b>เลือก ${Q.selected.size} แถว</b>
      <button type="button" class="btn solid" data-act="bconfirm">ยืนยันรหัสที่แนะนำ</button><button type="button" class="btn" data-act="bask">ขอข้อมูลเพิ่มจากแพทย์</button>
      <button type="button" class="btn" data-act="bclear">ยกเลิกการเลือก</button></div>` : ""}
    <div class="row"><div class="col-main"><section class="card tablecard"><div class="tablewrap"><table class="t" aria-label="แถวในคิว">
      <thead><tr><th style="width:36px"><input type="checkbox" aria-label="เลือกทั้งหน้า" data-act="qall" ${d.rows.length && d.rows.every((r) => Q.selected.has(r.id)) ? "checked" : ""}></th>
        <th>ID</th><th>ข้อความ</th><th>รหัสแนะนำ</th><th>${Q.status === "review" || Q.status === "asked" ? "เหตุผลที่ต้องตรวจ" : "สถานะ"}</th></tr></thead>
      <tbody>${d.rows.map((r) => `<tr class="${r.id === Q.cur ? "sel" : ""}" data-act="qrow" data-id="${r.id}">
        <td><input type="checkbox" aria-label="เลือกแถว ${esc(r.ext_id)}" data-act="qchk" data-id="${r.id}" ${Q.selected.has(r.id) ? "checked" : ""}></td>
        <td class="mono">${esc(r.ext_id)}</td><td${r.id === Q.cur ? ' style="font-weight:600"' : ""}>${esc(r.text)}</td>
        <td class="mono" style="white-space:nowrap"><b>${esc(r.final_code || r.code4)}</b> <span class="muted">${r.final_code ? "" : p2(r.code3_prob)}</span></td>
        <td class="small">${Q.status === "review" || Q.status === "asked" ? esc(r.reasons.map((x) => x.label).join(" · ") || "—") : `<span class="${STATUS_CLASS[r.status]}">${esc(r.status_label)}</span>`}</td></tr>`).join("")
        || `<tr><td colspan="5" class="empty-state">ไม่มีแถวในตัวกรองนี้</td></tr>`}</tbody></table></div>
      <div class="pager"><span>แสดง ${d.total ? `${fmt(from + 1)}–${fmt(from + d.rows.length)}` : "0"} จาก ${fmt(d.total)}</span>
        <span class="btns"><button type="button" class="btn sm" data-act="qprev" ${Q.page <= 1 ? "disabled" : ""}>ก่อนหน้า</button>
        <button type="button" class="btn sm" data-act="qnext" ${from + d.rows.length >= d.total ? "disabled" : ""}>ถัดไป</button></span></div>
    </section></div>
    <aside class="col-side sticky" id="qdetail" aria-live="polite"></aside></div>
    <footer class="foot-keys"><span><b>↑ ↓</b> เลื่อนแถว</span><span><b>X</b> เลือกแถว</span><span><b>1–5</b> เลือกรหัส</span><span><b>Enter</b> ยืนยันแล้วไปแถวถัดไป</span><span><b>A</b> ขอข้อมูลแพทย์</span><span><b>/</b> ค้นพจนานุกรม</span></footer>`;
  if (focusId) document.getElementById(focusId)?.focus();
}
async function loadDetail(id) {
  Q.cur = id; Q.asking = false;
  $$("tr[data-id]").forEach((tr) => tr.classList.toggle("sel", Number(tr.dataset.id) === id));
  const box = $("#qdetail");
  if (box) box.innerHTML = `<section class="card"><div class="skeleton" style="height:240px"></div></section>`;
  try {
    const r = await api(`/api/queue/rows/${id}`);
    if (Q.cur !== id) return;
    Q.detail = r;
    Q.opt = 0;
    renderDetail();
  } catch (e) { fail(e); }
}
function detailOptions(r) {
  const a = r.analysis, out = [], seen = new Set();
  a.candidates.slice(0, 3).forEach((c, i) => {
    if (seen.has(c.code4)) return; seen.add(c.code4);
    out.push({ code: c.code4, th: c.code4_th, label: i === 0 ? `โมเดลแนะนำ · ${p2(c.prob)}` : `อันดับ ${i + 1} · ${p2(c.prob)}`, source: i === 0 ? "model" : "manual" });
  });
  const d = a.dictionary[0];
  if (d && !seen.has(d.code_dot)) out.splice(1, 0, { code: d.code_dot, th: d.name, label: `ค้นจากพจนานุกรม · ${p2(d.score)}`, source: "dictionary" });
  return out;
}
function renderDetail() {
  const r = Q.detail, box = $("#qdetail");
  if (!r || !box) return;
  const done = r.status === "confirmed" || r.status === "auto";
  const opts = detailOptions(r);
  const why = r.reasons.length ? r.reasons.map((x) => `<li><b>${esc(x.label)}</b>${x.detail ? ` — ${esc(x.detail)}` : ""}</li>`).join("") : "";
  box.innerHTML = `<section class="card" style="gap:14px">
    <div class="xs muted">แถว ${esc(r.ext_id)} · ${esc(r.status_label)}</div>
    <h2 style="font-size:18px">${esc(r.text)}</h2>
    <div class="small muted">สาเหตุพื้นฐานที่ระบบอ่านได้: <b style="color:var(--text)">${esc(r.analysis.underlying || "-")}</b> · หมวด ${esc(r.analysis.chapter.code)} ${esc(r.analysis.chapter.th)}</div>
    ${why ? `<ul class="reasons">${why}</ul>` : ""}
    ${done ? `<div class="dictnote" style="border-style:solid"><span class="muted">รหัสสุดท้าย</span><b class="mono">${esc(r.final_code || r.code4)}</b>
        <span>${r.status === "auto" ? "ให้อัตโนมัติ" : "ยืนยันแล้ว"}</span><button type="button" class="btn sm" data-act="reopen">เปิดให้ตรวจใหม่</button></div>` : ""}
    ${r.status === "asked" && r.question ? `<div class="note"><b>คำถามที่ส่งแพทย์:</b><br>${esc(r.question).replace(/\n/g, "<br>")}</div>` : ""}
    <div class="options" role="radiogroup" aria-label="รหัสที่จะใช้">${opts.map((o, i) => `<label class="opt${i === Q.opt ? " on" : ""}">
      <input type="radio" name="qopt" value="${i}" ${i === Q.opt ? "checked" : ""} data-act="qopt"><div><span>${esc(o.label)}</span>
      <b><span class="mono">${esc(o.code)}</span> ${esc(o.th)}</b></div></label>`).join("")}</div>
    <div class="btns"><button type="button" class="btn primary" data-act="qconfirm" id="qconfirm">ยืนยัน ${esc(opts[Q.opt]?.code || "")} แล้วไปแถวถัดไป</button>
      <button type="button" class="btn" data-act="qdict">ค้นรหัสอื่น</button></div>
    <div class="btns"><button type="button" class="btn sm" data-act="qaskopen">ขอข้อมูลเพิ่มจากแพทย์ <span class="kbd">A</span></button>
      <a class="btn sm" href="#/code?row=${r.id}">เปิดในหน้าให้รหัส (ดูเหตุผลเต็ม)</a></div>
    ${Q.asking ? `<div style="display:flex;flex-direction:column;gap:8px"><label class="small" for="qq" style="font-weight:600">คำถามถึงแพทย์</label>
      <textarea class="plain" id="qq" rows="6">${esc(r.question || defaultQuestion(r.analysis))}</textarea>
      <div class="btns"><button type="button" class="btn outline" data-act="qasksend">บันทึกคำถามและพักแถวนี้</button></div></div>` : ""}
  </section>`;
}
async function queueAct(ids, action, extra = {}) {
  const d = await api("/api/queue/action", { json: { row_ids: ids, action, ...extra } });
  setBadge(d.review_total);
  return d;
}
async function confirmCur() {
  const r = Q.detail;
  if (!r) return;
  const o = detailOptions(r)[Q.opt];
  try {
    const d = await queueAct([r.id], "confirm", { code: o.code, source: o.source });
    toast(`ยืนยัน ${esc(o.code)} แล้ว`, { action: "เลิกทำ", onAction: async () => { await api(`/api/decisions/${d.decision_id}/undo`, { method: "POST" }).catch(fail); loadQueue(); } });
    advance(r.id);
  } catch (e) { fail(e); }
}
async function advance(doneId) {
  const rows = Q.data.rows;
  const i = rows.findIndex((x) => x.id === doneId);
  const next = rows[i + 1]?.id ?? rows[i - 1]?.id ?? null;
  Q.cur = next;
  await loadQueue();
}
function onQueueClick(e) {
  const el = e.target.closest("[data-act]");
  if (!el) return;
  const a = el.dataset.act;
  if (a === "qrow" && !e.target.closest("input")) loadDetail(Number(el.dataset.id));
  else if (a === "qst") { Q.status = el.dataset.v; Q.page = 1; Q.selected.clear(); loadQueue(true); }
  else if (a === "qprev") { Q.page--; loadQueue(true); }
  else if (a === "qnext") { Q.page++; loadQueue(true); }
  else if (a === "qconfirm") confirmCur();
  else if (a === "qdict" && Q.detail) location.hash = `#/dictionary?row=${Q.detail.id}&q=${encodeURIComponent(Q.detail.analysis.underlying || Q.detail.text)}`;
  else if (a === "qaskopen") { Q.asking = !Q.asking; renderDetail(); $("#qq")?.focus(); }
  else if (a === "qasksend") { const id = Q.detail.id; queueAct([id], "ask", { question: $("#qq").value }).then(() => { toast("บันทึกคำถามแล้ว · แถวนี้อยู่ในตัวกรอง “รอข้อมูลแพทย์”"); advance(id); }).catch(fail); }
  else if (a === "reopen") queueAct([Q.detail.id], "reopen").then(() => { toast("เปิดให้ตรวจใหม่แล้ว"); loadQueue(); }).catch(fail);
  else if (a === "bclear") { Q.selected.clear(); renderQueue(); renderDetail(); }
  else if (a === "bconfirm") { const ids = [...Q.selected]; queueAct(ids, "confirm").then(() => { toast(`ยืนยันรหัสที่แนะนำ ${ids.length} แถวแล้ว`); Q.selected.clear(); loadQueue(true); }).catch(fail); }
  else if (a === "bask") { const ids = [...Q.selected]; queueAct(ids, "ask", { question: "ขอข้อมูลสาเหตุการตายเพิ่มเติมจากแพทย์ผู้รับรองการตาย" }).then(() => { toast(`พัก ${ids.length} แถวไว้รอข้อมูลแพทย์`); Q.selected.clear(); loadQueue(true); }).catch(fail); }
}
function onQueueChange(e) {
  const t = e.target, a = t.dataset.act;
  if (t.id === "qjob") { Q.job = t.value; Q.page = 1; Q.selected.clear(); history.replaceState(null, "", `#/queue?job=${encodeURIComponent(Q.job)}`); currentRoute = location.hash; loadQueue(true); }
  else if (t.id === "qreason") { Q.reason = t.value; Q.page = 1; loadQueue(true); }
  else if (t.id === "qch") { Q.chapter = t.value; Q.page = 1; loadQueue(true); }
  else if (a === "qchk") { const id = Number(t.dataset.id); t.checked ? Q.selected.add(id) : Q.selected.delete(id); renderQueue(); renderDetail(); }
  else if (a === "qall") { Q.data.rows.forEach((r) => (t.checked ? Q.selected.add(r.id) : Q.selected.delete(r.id))); renderQueue(); renderDetail(); }
  else if (a === "qopt") { Q.opt = Number(t.value); renderDetail(); $(`input[name=qopt][value="${Q.opt}"]`)?.focus(); }
}
function queueKeys(e, typing) {
  if (typing && !e.target.matches("input[type=radio], input[type=checkbox]")) return;
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const rows = Q.data?.rows || [];
  const i = rows.findIndex((r) => r.id === Q.cur);
  if (e.key === "ArrowDown" || e.key === "j") { e.preventDefault(); if (rows[i + 1]) loadDetail(rows[i + 1].id); }
  else if (e.key === "ArrowUp" || e.key === "k") { e.preventDefault(); if (rows[i - 1]) loadDetail(rows[i - 1].id); }
  else if (e.key === "x" || e.key === "X") { if (Q.cur) { Q.selected.has(Q.cur) ? Q.selected.delete(Q.cur) : Q.selected.add(Q.cur); renderQueue(); renderDetail(); } }
  else if (/^[1-5]$/.test(e.key) && Q.detail) { const n = detailOptions(Q.detail).length; Q.opt = Math.min(Number(e.key) - 1, n - 1); renderDetail(); }
  else if (e.key === "Enter" && Q.detail && !e.target.closest("a, button:not(#qconfirm)")) { e.preventDefault(); confirmCur(); }
  else if ((e.key === "a" || e.key === "A") && Q.detail) { e.preventDefault(); Q.asking = true; renderDetail(); $("#qq")?.focus(); }
  else if (e.key === "/" && Q.detail) { e.preventDefault(); location.hash = `#/dictionary?row=${Q.detail.id}&q=${encodeURIComponent(Q.detail.analysis.underlying || Q.detail.text)}`; }
}

// ====================================================================== เริ่ม
pollStatus();
