// Every stored photo, and a quick way to check what each one really shows.
import { api, capital, confirm, dialog, fill, get, h, run, shared, toast, when } from "../core.js";
import { checkedTag, checkForm, latest, pager, photo, problems, readingFacts, readPlate, searchBox, segments, thumb } from "../parts.js";

export default async function photos(query) {
  const box = h("section", { class: "panel" }), only = latest();
  const f = { q: "", day: query.day || "", checked: query.checked ?? "", page: 1 };
  let data;

  async function load() {
    data = await only(get("/images", f));
    if (!shared.alive()) return;
    fill(box, [data.items.length ? h("div", { class: "cards" }, data.items.map((im, i) => h("button", { class: "card", type: "button", onclick: () => run(null, () => open(i)) },
      thumb(im.id), im.recognition ? readPlate(im) : h("span", { class: "muted" }, "Not read"), h("div", { class: "row between" }, checkedTag(im), h("span", { class: "small muted" }, when(im.created_at))))))
      : h("div", { class: "empty" }, h("p", {}, f.checked === "false" ? "Every photo has been checked." : f.q || f.day || f.checked ? "No photos match." : "No photos yet."), f.checked !== "false" && h("a", { class: "btn", href: "#/number" }, "Read a photo")),
      pager(data, (p) => { f.page = p; run(null, load); })]);
  }
  const reload = () => { f.page = 1; run(null, load); };

  /** One photo, with arrows to go through the list. */
  async function open(i) {
    const im = await get(`/images/${data.items[i].id}`);
    document.querySelector("dialog[open]")?.close();
    const d = dialog(`Photo ${im.id}`, true);
    const used = im.transaction_id && h("a", { href: `#/transactions?open=${im.transaction_id}` }, `Transaction ${im.transaction_id}`);
    const again = h("button", { class: "btn", type: "button", onclick: () => run(again, async () => { await api("POST", `/images/${im.id}/recognize`); open(i); }) }, "Read it again");
    const del = h("button", { class: "btn danger", type: "button", onclick: async () => {
      if (!(await confirm("Delete this photo?", "The photo and its results are removed for good.", "Delete photo"))) return;
      run(del, async () => { await api("DELETE", `/images/${im.id}`); d.close(); toast("Photo deleted"); load(); shared.refresh(); });
    } }, "Delete");
    fill(d.body, h("div", { class: "split" }, h("div", { class: "stack" }, photo(im, { maxHeight: 520 }),
      h("dl", { class: "kv small" }, h("dt", {}, "Taken"), h("dd", {}, `${when(im.created_at)}, by ${im.operator}`), h("dt", {}, "From"), h("dd", {}, capital(im.source)),
        h("dt", {}, "Size"), h("dd", {}, `${im.width} by ${im.height}, ${Math.round(im.bytes / 1024)} KB`), used && [h("dt", {}, "Used in"), h("dd", {}, used)])),
      h("div", { class: "stack" }, h("div", {}, readPlate(im, "lg")), problems(im), readingFacts(im), checkForm(im, (saved) => {
        Object.assign(data.items[i], saved);
        const next = data.items.findIndex((x, k) => k > i && !x.truth);
        if (next >= 0) open(next); else { d.close(); load(); }
      }))));
    fill(d.foot, [h("div", { class: "left" }, !im.transaction_id && del, again),
      h("button", { class: "btn", type: "button", disabled: i === 0, onclick: () => run(null, () => open(i - 1)) }, "Previous"),
      h("button", { class: "btn", type: "button", disabled: i === data.items.length - 1, onclick: () => run(null, () => open(i + 1)) }, "Next")]);
  }

  const shown = segments([["", "All"], ["false", "Not checked yet"], ["true", "Checked"]], f.checked, (v) => { f.checked = v; reload(); }, { label: "Show" });
  const date = h("input", { type: "date", value: f.day, "aria-label": "Day", style: { width: "auto" }, onchange: () => { f.day = date.value; reload(); } });
  await load();
  return h("div", { class: "page" }, h("header", {}, h("div", {}, h("h1", {}, "Photos"), h("p", {}, "Open a photo to check what the system read."))),
    h("div", { class: "row" }, shown, date, searchBox("Find a number", (v) => { f.q = v; reload(); })), box);
}
