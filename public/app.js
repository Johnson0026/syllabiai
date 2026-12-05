const $ = (s, el = document) => el.querySelector(s);
const thread = $("#thread"), form = $("#composer"), q = $("#q"), send = $("#send");
let mode = "ask";

const MODE_INFO = {
  ask:  { hint: "Ask mode: a short answer with citations", button: "Ask", placeholder: "Ask about any topic in the syllabus..." },
  quiz: { hint: "Quiz mode: name a module or topic, get cited MCQs", button: "Quiz me", placeholder: "e.g. Module IV OWASP risks, or chunking" },
  exam: { hint: "Exam mode: a structured answer the way examiners mark it", button: "Write answer", placeholder: "e.g. Explain the ReAct loop (5 marks)" },
};
const EXAMPLES = {
  ask: ["What chunk size and overlap does the course recommend?", "What is the difference between direct and indirect prompt injection?",
        "How does LoRA make fine-tuning cheaper?", "What are the three primitives an MCP server exposes?"],
  quiz: ["Module II: RAG evaluation with Ragas", "Module IV: OWASP Top 10 for LLMs", "Module III: ReAct and tool calling"],
  exam: ["Explain Retrieval-Augmented Generation with its two stages", "Compare RAG and fine-tuning", "What is excessive agency in LLM apps?"],
};

const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const md = s => esc(s).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/`([^`]+)`/g, "<code>$1</code>");
const paras = s => String(s || "").split(/\n{1,}/).filter(Boolean).map(p => `<p>${md(p)}</p>`).join("");

function setMode(m) {
  mode = m;
  document.querySelectorAll(".mode").forEach(b => {
    const on = b.dataset.mode === m; b.classList.toggle("active", on); b.setAttribute("aria-selected", on);
  });
  $("#hint").textContent = MODE_INFO[m].hint; send.textContent = MODE_INFO[m].button; q.placeholder = MODE_INFO[m].placeholder;
  renderChips();
}
function renderChips() {
  $("#chips").innerHTML = EXAMPLES[mode].map(e => `<button class="chip" type="button">${esc(e)}</button>`).join("");
}
document.querySelectorAll(".mode").forEach(b => b.onclick = () => setMode(b.dataset.mode));
document.addEventListener("click", e => {
  const chip = e.target.closest(".chip");
  if (chip) { q.value = chip.textContent; updateCount(); form.requestSubmit(); }
});

function updateCount() { $("#count").textContent = `${q.value.length}/400`; q.style.height = "auto"; q.style.height = q.scrollHeight + "px"; }
q.addEventListener("input", updateCount);
q.addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); form.requestSubmit(); } });

fetch("/api/syllabus").then(r => r.json()).then(s => {
  $("#modules").innerHTML = Object.entries(s.modules).map(([k, v]) => {
    const rows = s.sessions.filter(x => x.module === k);
    return `<div class="mod"><b>${esc(k)}</b><span>${esc(v.title)}</span><small>Sessions ${esc(rows[0].session.split("–")[0])}–${esc(rows.at(-1).session.split("–").pop())}</small></div>`;
  }).join("");
}).catch(() => {});

function sourceLink(c) {
  if (c.url.startsWith("guide://")) return `<span>Course study guide PDF (${esc(c.url.replace("guide://", "").replaceAll("/", ", "))})</span>`;
  return `<a href="${esc(c.url)}" target="_blank" rel="noopener">${esc(c.url)}</a>`;
}
function citeBlock(c, n, open = false) {
  return `<details class="cite" id="c-${n}"${open ? " open" : ""}><summary><span class="n">[${n}]</span><span class="src">${esc(c.source_title)}</span></summary>
    <div class="body"><blockquote>“${esc(c.quote)}”</blockquote>${sourceLink(c)}
    <div class="ok">✓ quote verified against retrieved chunk ${esc(c.chunk_id)}</div></div></details>`;
}
function badges(r) {
  const b = [];
  if (r.in_course_material === false) b.push(`<span class="badge notcovered">Not in course material</span>`);
  if (r.module) b.push(`<span class="badge module">${esc(r.module)}</span>`);
  if (r.session) b.push(`<span class="badge">Session ${esc(r.session)}</span>`);
  if (r.confidence) b.push(`<span class="badge conf-${esc(r.confidence)}">${esc(r.confidence)} confidence</span>`);
  return `<div class="badges">${b.join("")}</div>`;
}
function trace(t) {
  return `<div class="trace"><h4>How the agent got here</h4>${t.searches.map(s => `<code>search: ${esc(s)}</code>`).join("")}
    <div>${t.chunks_seen} chunks read · ${esc(t.model)} · ${t.seconds}s</div></div>`;
}

function renderAsk(r, t) {
  const sups = r.citations.map((_, i) => `<sup><a href="#c-${i + 1}" data-open="c-${i + 1}">[${i + 1}]</a></sup>`).join("");
  return `<div class="card">${badges(r)}<div class="answer">${paras(r.answer)}${sups ? `<p>${sups}</p>` : ""}</div>
    ${r.citations.length ? `<div class="cites"><h4>Sources (click to expand)</h4>${r.citations.map((c, i) => citeBlock(c, i + 1)).join("")}</div>` : ""}
    ${r.follow_up_questions?.length ? `<div class="follow"><h4>Next, ask</h4>${r.follow_up_questions.map(f => `<button class="chip" type="button">${esc(f)}</button>`).join("")}</div>` : ""}
    ${trace(t)}</div>`;
}
function renderExam(r, t) {
  if (!r.in_course_material) return renderAsk({ ...r, answer: r.definition, follow_up_questions: [] }, t);
  return `<div class="card exam">${badges(r)}
    <h3>Definition</h3>${paras(r.definition)}
    <h3>Key points</h3><ol>${r.key_points.map(k => `<li>${md(k)}</li>`).join("")}</ol>
    ${r.example ? `<h3>Example</h3>${paras(r.example)}` : ""}
    <h3>Conclusion</h3>${paras(r.conclusion)}
    <div class="cites"><h4>Sources</h4>${r.citations.map((c, i) => citeBlock(c, i + 1)).join("")}</div>${trace(t)}</div>`;
}
function renderQuiz(r, t) {
  const qs = r.questions.map((m, i) => `<div class="mcq" data-correct="${m.correct_option}"><h3>${i + 1}. ${md(m.question)}</h3>
      ${m.options.map((o, j) => `<button class="opt" type="button" data-i="${j}">${"ABCD"[j]}. ${md(o)}</button>`).join("")}
      <div class="explain"><p>${md(m.explanation)}</p>${citeBlock(m.citation, `q${i + 1}`)}</div></div>`).join("");
  return `<div class="card">${badges({ module: r.module })}<p><b>Quiz: ${esc(r.topic)}</b> · tap an option to check it</p>${qs}${trace(t)}</div>`;
}
thread.addEventListener("click", e => {
  const opt = e.target.closest(".opt");
  if (opt) {
    const box = opt.closest(".mcq"); if (box.classList.contains("done")) return;
    const right = +box.dataset.correct;
    box.querySelectorAll(".opt").forEach((b, j) => { if (j === right) b.classList.add("right"); });
    if (+opt.dataset.i !== right) opt.classList.add("wrong");
    box.classList.add("done");
  }
  const sup = e.target.closest("[data-open]");
  if (sup) { const d = document.getElementById(sup.dataset.open); if (d) d.open = true; }
});

form.addEventListener("submit", async e => {
  e.preventDefault();
  const question = q.value.trim();
  if (question.length < 3 || send.disabled) return;
  $("#welcome")?.remove();
  thread.insertAdjacentHTML("beforeend", `<div class="msg user"><div class="bubble"><span class="tag">${esc(MODE_INFO[mode].button)}</span>${esc(question)}</div></div>`);
  const loading = $("#loading-tpl").content.firstElementChild.cloneNode(true);
  thread.appendChild(loading); loading.scrollIntoView({ behavior: "smooth", block: "end" });
  q.value = ""; updateCount(); send.disabled = true;
  try {
    const res = await fetch("/api/ask", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ mode, question }) });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Please ask a question between 3 and 400 characters.");
    const html = data.mode === "quiz" ? renderQuiz(data.result, data.trace) : data.mode === "exam" ? renderExam(data.result, data.trace) : renderAsk(data.result, data.trace);
    loading.outerHTML = `<article class="msg bot">${html}</article>`;
  } catch (err) {
    loading.outerHTML = `<article class="msg bot"><div class="card error"><p>${esc(err.message || "Something went wrong.")}</p></div></article>`;
  } finally {
    send.disabled = false; q.focus();
  }
});
setMode("ask");
