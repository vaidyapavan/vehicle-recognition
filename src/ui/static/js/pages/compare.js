// Client requirement 1: do two photos show the same vehicle?
import { api, fill, get, h, run, shared, toast, when } from "../core.js";
import { conditionPicker, pager, photo, problems, readPlate, sameButtons, segments, taker, thumb, verdict, verdictTag } from "../parts.js";

export default async function compare(query) {
  const slots = [null, null], names = ["First weight photo", "Second weight photo"];
  const panels = names.map(() => h("section", { class: "panel stack" })), result = h("div", { class: "stack" }), recent = h("section", { class: "panel" });
  let filter = query.checked === "false" ? false : "";

  function drawSlot(i) {
    const im = slots[i];
    fill(panels[i], [h("div", { class: "row between" }, h("h2", {}, names[i]), im && h("button", { class: "btn sm", type: "button", onclick: () => { slots[i] = null; drawSlot(i); fill(result, []); } }, "Change")),
      im ? [photo(im, { maxHeight: 340 }), h("div", {}, readPlate(im, "lg")), problems(im), conditionPicker(im, (x) => { im.conditions = x.conditions; })]
         : taker(async (image) => { slots[i] = image; drawSlot(i); await judge(); }, { small: true })]);
  }

  async function judge() {
    if (!slots[0] || !slots[1]) return;
    const match = await api("POST", "/compare", { first_image_id: slots[0].id, second_image_id: slots[1].id });
    fill(result, [verdict(match), h("section", { class: "panel row between" }, h("h3", {}, "Is it really the same vehicle?"), actual(match, drawRecent),
      h("button", { class: "btn", type: "button", onclick: () => { slots.fill(null); [0, 1].forEach(drawSlot); fill(result, []); } }, "Compare another pair"))]);
    window.scrollTo({ top: 0, behavior: "smooth" });
    drawRecent();
  }

  const actual = (match, after) => sameButtons(match.truth_same, (v) => run(null, async () => {
    await api("POST", "/ground-truth/match", { match_id: match.id, same: v });
    match.truth_same = v;
    toast("Saved");
    shared.refresh();
    after?.();
  }));

  function outcome(x) {
    if (x.truth_same === null) return h("span", { class: "tag" }, "Not checked");
    if (x.decision === "REVIEW") return h("span", { class: "tag warn" }, `Left to the operator: ${x.truth_same ? "same" : "different"}`);
    return (x.decision === "SAME") === x.truth_same ? h("span", { class: "tag good" }, "Right") : h("span", { class: "tag bad" }, "Wrong");
  }

  async function drawRecent(page = 1) {
    const data = await get("/matches", { page, checked: filter });
    if (!shared.alive()) return;
    fill(recent, [h("div", { class: "row between" }, h("h2", {}, "Comparisons"), segments([["", "All"], [false, "Not checked yet"], [true, "Checked"]], filter, (v) => { filter = v; drawRecent(); }, { label: "Show" })),
      data.items.length ? h("div", { class: "scroll" }, h("table", {}, h("thead", {}, h("tr", {}, ["Photos", "Numbers read", "System's decision", "Really the same?", "Result"].map((t) => h("th", {}, t)))),
        h("tbody", {}, data.items.map((x) => h("tr", {}, h("td", {}, h("div", { class: "row", style: { flexWrap: "nowrap", gap: ".4rem" } }, thumb(x.first_image_id, true), thumb(x.second_image_id, true))),
          h("td", {}, h("div", { class: "stack tight", style: { justifyItems: "start" } }, readPlate(x.first_image), readPlate(x.second_image))),
          h("td", { title: x.reason }, verdictTag(x.decision), h("div", { class: "small muted" }, x.transaction_id ? `Transaction ${x.transaction_id}, ` : "", when(x.created_at))),
          h("td", {}, small(actual(x, () => drawRecent(page)))), h("td", {}, outcome(x))))))) : h("div", { class: "empty" }, h("p", {}, filter === false ? "Every comparison has been checked." : "No photos have been compared yet.")), pager(data, (p) => run(null, () => drawRecent(p)))]);
  }
  const small = (el) => { el.querySelectorAll(".btn").forEach((b, i) => { b.classList.add("sm"); b.textContent = i ? "No" : "Yes"; }); el.style.flexWrap = "nowrap"; return el; };

  [0, 1].forEach(drawSlot);
  await drawRecent();
  return h("div", { class: "page" }, h("header", {}, h("div", {}, h("h1", {}, "Image comparison"), h("p", {}, "Give two photos, and the system decides whether they show the same vehicle."))), result, h("div", { class: "two" }, panels), recent);
}
