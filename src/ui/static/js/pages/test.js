// Client requirement 4: the 7-day test, its results and the five deliverables.
import { api, capital, day, fill, get, h, percent, plural, run, shared, toast, today, weekday, when } from "../core.js";
import { thumb } from "../parts.js";

const GROUPS = { light: "Light and weather", angle: "Camera angle", movement: "Vehicle movement" };
const of = (s) => `${s.right.toLocaleString("en-IN")} of ${s.of.toLocaleString("en-IN")}`;

export default async function test() {
  const page = h("div", { class: "page" });
  let data, runs, files, chosen = null;

  async function load() {
    [data, runs, files] = await Promise.all([get("/test"), get("/crud-test"), get("/reports")]);
    if (shared.alive()) draw();
  }

  function draw() {
    const head = h("header", {}, h("div", {}, h("h1", {}, "7-day test"), data.start && h("p", {}, data.day === 0 ? `Starts on ${day(data.start)}.` : data.day > 7 ? "The test is finished." : `Day ${data.day} of 7, started on ${day(data.start)}.`)), data.start && changeStart());
    if (!data.start) return fill(page, [head, setup()]);
    const s = chosen === null ? data.total : data.days[chosen].stats;
    fill(page, [head, week(), waiting(), h("section", { class: "panel" }, h("h2", {}, "Reports for the client"), deliverables()),
      h("div", { class: "two" }, numberPanel(s.number), comparePanel(s.compare), vehiclePanel(s.vehicle), systemPanel(s)), crudPanel()]);
  }

  // ---- dates

  function dateForm(label) {
    const input = h("input", { type: "date", value: data.start || today(), required: true, style: { width: "auto" } });
    const save = h("button", { class: "btn main", type: "submit" }, label);
    return h("form", { class: "row", onsubmit: (e) => { e.preventDefault(); run(save, async () => { await api("PUT", "/test/dates", { start: input.value }); await shared.refresh(); await load(); }); } }, h("label", { class: "row" }, "First day", input), save);
  }
  const setup = () => h("section", { class: "panel empty" }, h("h2", {}, "When does the test start?"), h("p", {}, "Results are grouped by day, from this day for seven days."), dateForm("Start the test"));
  function changeStart() {
    const box = h("div", {}, h("button", { class: "btn sm", type: "button", onclick: () => fill(box, dateForm("Save")) }, "Change the first day"));
    return box;
  }

  function week() {
    return h("div", { class: "stack tight" }, h("div", { class: "week" }, data.days.map((d, i) => {
      const n = d.stats?.number, isToday = d.date === today();
      return h("button", { class: "day" + (isToday ? " today" : ""), type: "button", disabled: !d.stats, "aria-pressed": String(chosen === i), onclick: () => { chosen = chosen === i ? null : i; draw(); } },
        h("span", { class: "small" }, `Day ${i + 1}, ${weekday(d.date)} ${day(d.date)}`), h("b", {}, n?.exact.of ? percent(n.exact.rate, 0) : "–"),
        h("span", { class: "small muted" }, !d.stats ? "Not yet" : n.exact.of ? `${of(n.exact)} numbers right` : plural(n.photos, "photo")));
    })), h("p", { class: "small muted" }, chosen === null ? "Showing all days together. Choose a day to see it alone." : h("span", {}, `Showing day ${chosen + 1}. `, h("a", { href: "#/test", onclick: (e) => { e.preventDefault(); chosen = null; draw(); } }, "Show all days"))));
  }

  function waiting() {
    const { unchecked_photos: p, unchecked_matches: m } = shared.summary;
    if (!p && !m) return null;
    return h("section", { class: "panel row between", style: { background: "var(--cream)" } }, h("p", {}, "Accuracy counts only what a person has checked."), h("div", { class: "row" },
      p > 0 && h("a", { class: "btn", href: "#/photos?checked=false" }, `Check ${plural(p, "photo")}`), m > 0 && h("a", { class: "btn", href: "#/compare?checked=false" }, `Check ${plural(m, "comparison")}`)));
  }

  // ---- the client's five deliverables

  function deliverables() {
    const t = data.total, last = runs[0];
    const rows = [["recognition", "Image recognition accuracy", t.vehicle.found.of ? `Vehicle found in ${of(t.vehicle.found)} photos` : "No photos checked yet"],
      ["comparison", "Image comparison results", t.compare.checked ? `${of(t.compare.overall)} pairs decided correctly, ${t.compare.review_same + t.compare.review_different} left to the operator` : "No comparisons checked yet"],
      ["number", "Vehicle number recognition accuracy", t.number.exact.of ? `${of(t.number.exact)} numbers read correctly, ${percent(t.number.exact.rate)}` : "No numbers checked yet"],
      ["crud", "CRUD functionality testing", last ? `${last.passed} of ${last.passed + last.failed} checks passed, ${when(last.at)}` : "Not run yet"],
      ["final", "Final 7-day testing and evaluation", data.day > 7 ? "Ready to make" : "Can be made at any time, with the results so far"]];
    const pick = h("select", { style: { width: "auto" }, "aria-label": "Day" }, data.days.filter((d) => d.stats).map((d, i) => h("option", { value: d.date }, `Day ${i + 1}, ${day(d.date)}`)));
    pick.value = data.days.find((d, i) => i === chosen)?.date || data.days.filter((d) => d.stats).at(-1)?.date || "";
    const make = (kind, extra) => { const b = h("button", { class: "btn sm", type: "button", onclick: () => run(b, async () => {
      b.textContent = "Making it";
      try { await api("POST", "/reports", { kind, ...extra?.() }); files = await get("/reports"); toast("Report ready"); } finally { draw(); }
    }) }, "Make report"); return b; };
    const mine = h("span", { class: "row" }), showMine = () => fill(mine, links(`daily-report_${pick.value}`));
    pick.onchange = showMine;
    const links = (prefix) => { const mine = files.filter((x) => x.name.startsWith(prefix)); const newest = mine[0]?.name.replace(/\.\w+$/, ""); return mine.filter((x) => x.name.startsWith(newest)).map((x) => h("a", { href: `/api/reports/${x.name}`, title: `Made ${when(x.at)}` }, x.name.endsWith("pdf") ? "PDF" : "Word")); };
    showMine();
    return [...rows.map(([k, title, text], i) => h("div", { class: "deliver" }, h("b", {}, i + 1), h("div", {}, h("h3", {}, title), h("p", { class: "muted" }, text)), h("div", { class: "row" }, links(k), make(k)))),
      data.days.some((d) => d.stats) && h("div", { class: "deliver" }, h("span", {}), h("div", {}, h("h3", {}, "Daily testing and performance"), h("p", { class: "muted" }, "One report for each day of the test")), h("div", { class: "row" }, pick, mine, make("daily", () => ({ day: pick.value }))))];
  }

  // ---- results

  const fact = (value, label, note) => h("div", { class: "fact" }, h("b", {}, value), h("span", {}, label), note && h("div", { class: "small muted" }, note));
  const range = (s) => (s.range ? `likely ${percent(s.range[0], 0)} to ${percent(s.range[1], 0)}` : "");
  const none = (text) => h("p", { class: "muted" }, text);

  function bars(list) {
    if (!list.length) return h("p", { class: "small muted" }, "Tag photos with the light, angle and movement to see results for each.");
    const groups = [...new Set(list.map((x) => x.group))];
    return h("div", { class: "bars" }, groups.map((g) => [h("div", { class: "group" }, GROUPS[g]), list.filter((x) => x.group === g).map((x) => [h("span", {}, capital(x.name)), h("div", { class: "track" }, h("i", { style: { width: `${100 * x.rate}%` } })), h("span", { class: "num" }, `${percent(x.rate, 0)} `, h("span", { class: "muted small" }, of(x)))])]));
  }
  const wrong = (list) => list.length > 0 && h("details", {}, h("summary", {}, `See what went wrong (${list.length})`), h("div", { class: "cards", style: { marginTop: ".75rem" } }, list.slice(0, 24).map((e) => h("a", { class: "card", style: { textDecoration: "none" }, href: `/api/images/${e.image_id}/file`, target: "_blank" }, thumb(e.image_id), h("span", { class: "small" }, "Actual: ", h("b", {}, capital(e.actual))), h("span", { class: "small" }, "System: ", h("b", {}, capital(e.read) || "nothing read"))))));

  function numberPanel(n) {
    return h("section", { class: "panel stack" }, h("h2", {}, "Number recognition"), n.exact.of ? [h("div", { class: "facts" }, fact(percent(n.exact.rate), "numbers read exactly right", `${of(n.exact)}, ${range(n.exact)}`), fact(percent(n.characters), "characters right"),
      fact(n.trusted.of - n.trusted.right, "wrong numbers it was sure of", `of ${n.trusted.of} it was sure of`)), bars(n.by), wrong(n.errors)] : none(n.photos ? `${plural(n.photos, "photo")} read, none checked yet.` : "No photos yet."));
  }

  function comparePanel(c) {
    const cell = (n, kind) => h("div", { class: `c ${n ? kind : ""}` }, n);
    return h("section", { class: "panel stack" }, h("h2", {}, "Image comparison"), c.checked ? [h("div", { class: "grid4" }, h("div", {}), ["Same", "Different", "Check needed"].map((t) => h("div", { class: "h", style: { textAlign: "center" } }, t)),
      h("div", { class: "h" }, "Really the same"), cell(c.tp, "ok"), cell(c.fn, "no"), cell(c.review_same, "ask"), h("div", { class: "h" }, "Really different"), cell(c.fp, "no"), cell(c.tn, "ok"), cell(c.review_different, "ask")),
      h("p", { class: "small muted" }, "Across: what the system decided. Down: what was true."), h("div", { class: "facts" }, fact(percent(c.accuracy.rate), "right, when it decided", of(c.accuracy)), fact(percent(c.far.rate), "wrongly accepted", of(c.far) + " different vehicles"), fact(percent(c.frr.rate), "wrongly rejected", of(c.frr) + " same vehicles")), bars(c.by)]
      : none(c.total ? `${plural(c.total, "comparison")} made, none checked yet.` : "No comparisons yet."));
  }

  function vehiclePanel(v) {
    return h("section", { class: "panel stack" }, h("h2", {}, "Image recognition"), v.checked ? [h("div", { class: "facts" }, fact(percent(v.found.rate), "vehicles found", `${of(v.found)}, ${range(v.found)}`), fact(percent(v.kind.rate), "vehicle types right", of(v.kind))),
      h("div", { class: "bars" }, v.by_kind.map((x) => [h("span", {}, capital(x.name)), h("div", { class: "track" }, h("i", { style: { width: `${100 * x.rate}%` } })), h("span", { class: "num" }, `${percent(x.rate, 0)} `, h("span", { class: "muted small" }, of(x)))])), wrong(v.errors)] : none("No vehicle types checked yet."));
  }

  function systemPanel(s) {
    const sec = (ms) => (ms === null ? "–" : (ms / 1000).toFixed(2) + " s"), u = s.uptime, sp = s.speed;
    return h("section", { class: "panel stack" }, h("h2", {}, "Speed and reliability"), h("div", { class: "facts" }, fact(sec(sp.look.p50), "to read a photo", sp.look.n ? `95% within ${sec(sp.look.p95)}` : ""), fact(sec(sp.pair.p50), "to compare two photos", sp.pair.n ? `95% within ${sec(sp.pair.p95)}` : ""),
      fact(percent(u.rate), "time running", u.minutes ? `${plural(u.minutes, "minute")}` : ""), fact(sp.failed, "failed requests", `of ${sp.requests.toLocaleString("en-IN")}`), fact(s.work.opened, "weighings started", `${s.work.completed} completed`), fact(s.work.photos, "photos taken")));
  }

  function crudPanel() {
    const last = runs[0];
    const go = h("button", { class: "btn main", type: "button", onclick: () => run(go, async () => {
      go.textContent = "Testing";
      try { const r = await api("POST", "/crud-test"); toast(r.failed ? `${plural(r.failed, "check")} failed` : `All ${r.passed} checks passed`, r.failed > 0); runs = await get("/crud-test"); } finally { draw(); }
    }) }, "Run the CRUD test");
    return h("section", { class: "panel stack" }, h("div", { class: "row between" }, h("div", {}, h("h2", {}, "CRUD test"), h("p", { class: "muted" }, "Creates, reads, updates and deletes test records, checks every answer, then removes them.")), go),
      last && h("div", { class: "scroll" }, h("table", { class: "checks" }, h("thead", {}, h("tr", {}, h("th", {}, ""), h("th", {}, "Area"), h("th", {}, "Check"), h("th", {}, "Detail"), h("th", { class: "right" }, "Time"))), h("tbody", {}, last.checks.map((c) => h("tr", {}, h("td", {}, h("span", { class: `tag ${c.passed ? "good" : "bad"}` }, c.passed ? "Pass" : "Fail")), h("td", {}, c.area), h("td", {}, c.name), h("td", { class: "small muted" }, c.detail), h("td", { class: "right num small" }, `${c.ms} ms`)))))));
  }

  await load();
  return page;
}
