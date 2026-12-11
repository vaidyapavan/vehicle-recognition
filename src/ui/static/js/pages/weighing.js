// The operator's main screen. Choose a photo and the system works out which weighing it belongs to, or enter everything by hand.
import { api, fill, get, h, kg, run, shared, toast, when } from "../core.js";
import { pairView, photo, plate, problems, readPlate, sameButtons, segments, taker, thumb, verdict, verdictTag } from "../parts.js";

export default async function weighing() {
  const left = h("div", { class: "stack" }), right = h("div", { class: "stack" }), list = h("section", { class: "panel" });
  const s = { image: null, mode: "first", visit: null, match: null, same: null, candidates: [], weight: "", number: "", material: "" };
  let reset = () => {}, waiting = [];

  const clear = () => Object.assign(s, { image: null, mode: "first", visit: null, match: null, same: null, candidates: [], weight: "", number: "", material: "" });

  async function onphoto(image, again) {
    // Keep what was already chosen or typed by hand.
    const { weight, number, material } = s, visit = s.mode === "second" && s.visit;
    clear();
    reset = again;
    Object.assign(s, { image, weight, material, number: number || image.recognition?.number || "" });
    s.candidates = await get(`/images/${image.id}/candidates`).catch(() => []);
    if (visit) return pick(visit);
    const sure = s.candidates.find((c) => c.transaction.id === image.open_transaction) || s.candidates.find((c) => c.transaction.number === s.number) || s.candidates.find((c) => c.decision === "SAME");
    if (sure) await pick(sure.transaction); else draw();
  }

  /** This photo is the second weight of `visit`. */
  async function pick(visit) {
    s.mode = "second";
    s.match = s.same = null;
    s.visit = await get(`/transactions/${visit.id}`);
    if (s.image && s.visit.images.some((i) => i.stage === "FIRST")) s.match = await api("POST", `/transactions/${visit.id}/compare`, { image_id: s.image.id });
    draw();
  }

  // ---- left: the photo, or both photos

  function drawLeft() {
    if (!s.image) {
      const before = s.mode === "second" && firstPhoto();
      return fill(left, h("section", { class: "panel stack" }, before && [h("h2", {}, "First weight photo"), photo(before, { maxHeight: 240 })],
        h("h2", {}, s.mode === "second" ? "Second weight photo" : "Vehicle photo"),
        taker(onphoto, { small: !!before, text: before ? "Or drop it here. The system compares it with the first." : "Or drop a photo here. The system reads the number for you." })));
    }
    const retake = h("button", { class: "btn sm", type: "button", onclick: () => { clear(); draw(); } }, "Start again");
    const first = firstPhoto();
    fill(left, h("section", { class: "panel stack" }, h("div", { class: "row between" }, h("h2", {}, s.match ? "Is it the same vehicle?" : "Photo"), retake),
      s.match && [verdict(s.match), pairView(first, s.image)],
      !s.match && photo(s.image), problems(s.image),
      s.match && needsCheck() && h("div", { class: "stack tight" }, h("h3", {}, "Look at both photos and decide"), sameButtons(s.same, (v) => { s.same = v; drawRight(); }))));
  }
  const firstPhoto = () => s.visit?.images.find((i) => i.stage === "FIRST");
  const needsCheck = () => s.match && (s.match.decision !== "SAME" || s.match.warning);

  // ---- right: what to fill in

  function drawRight() {
    const modes = segments([["first", "First weight"], ["second", "Second weight"]], s.mode, (m) => run(null, async () => {
      if (m === "second" && !s.visit) { s.mode = m; if (s.candidates.length === 1) return pick(s.candidates[0].transaction); return draw(); }
      s.mode = m;
      if (m === "first") { s.visit = s.match = s.same = null; }
      draw();
    }), { label: "Which weight" });
    fill(right, h("section", { class: "panel stack" }, h("div", { class: "row between" }, h("h2", {}, "Which weight?"), modes), s.mode === "first" ? firstForm() : s.visit ? secondForm() : choose()));
  }

  function weightField(onchange) {
    const input = h("input", { class: "weight", inputmode: "decimal", autocomplete: "off", required: true, value: s.weight, placeholder: "0", oninput: () => { s.weight = input.value; onchange?.(); } });
    return input;
  }
  const clean = (v) => String(v).replace(/[, ]/g, "");

  function firstForm() {
    const r = s.image?.recognition;
    const number = h("input", { class: "number", value: s.number, maxlength: 16, required: true, autocomplete: "off", spellcheck: "false", placeholder: "MH12AB1234", oninput: () => { s.number = number.value; } });
    const checked = h("input", { type: "checkbox" });
    const material = h("input", { value: s.material, maxlength: 80, placeholder: "Sugarcane", oninput: () => { s.material = material.value; } });
    const weight = weightField();
    const save = h("button", { class: "btn main big", type: "submit" }, "Save first weight");
    const maybe = s.candidates.filter((c) => c.decision === "REVIEW").slice(0, 3);
    return h("form", { class: "stack", onsubmit: (e) => { e.preventDefault(); run(save, async () => {
      const t = await api("POST", "/transactions", { number: number.value, material: material.value, first: { image_id: s.image?.id, weight: clean(weight.value) } });
      await truth(number.value, checked.checked);
      done(`First weight saved for ${t.number}`);
    }); } },
      s.image && h("div", { class: "row" }, readPlate(s.image, "lg"), r?.number && h("span", { class: `tag ${r.trusted ? "good" : "warn"}` }, r.trusted ? "Read clearly" : "Not sure, check it"), s.image.vehicle && h("span", { class: "tag" }, `Registered${s.image.vehicle.owner ? " to " + s.image.vehicle.owner : ""}`)),
      !s.image && h("p", { class: "muted" }, "Add a photo to read the number, or type it here. Without a photo, the vehicle cannot be compared when it comes back."),
      h("label", { class: "field" }, "Vehicle number", number),
      s.image && h("label", { class: "tick" }, checked, "I checked this number on the vehicle"),
      h("label", { class: "field" }, "First weight", h("span", { class: "unit" }, weight)),
      h("label", { class: "field" }, "Material", material), save,
      maybe.length > 0 && h("div", { class: "stack tight" }, h("h3", {}, "Or is it one of these coming back?"), maybe.map(candidate)));
  }

  /** What the operator typed is the actual number, if they changed it or said they checked it. */
  async function truth(number, checked) {
    const n = number.toUpperCase().replace(/[^A-Z0-9]/g, "");
    if (s.image && (checked || n !== (s.image.recognition?.number || ""))) await api("POST", "/ground-truth/image", { image_id: s.image.id, number: n });
  }

  function secondForm() {
    const t = s.visit, first = firstPhoto();
    const net = h("b", {}), sec = h("b", {});
    const weight = weightField(() => show());
    const show = () => {
      const w = parseFloat(clean(weight.value));
      sec.textContent = kg(w) || "–";
      net.textContent = Number.isNaN(w) ? "–" : kg(Math.round(Math.abs(t.first_weight - w) * 10) / 10);
    };
    show();
    const unseen = first && !s.image, undecided = needsCheck() && s.same !== true, blocked = unseen || undecided;
    const save = h("button", { class: "btn main big", type: "submit", disabled: blocked }, "Save second weight");
    const refuse = h("button", { class: "btn danger big", type: "button", onclick: () => run(refuse, async () => {
      await api("POST", "/ground-truth/match", { match_id: s.match.id, same: false });
      done("Marked as a different vehicle. Nothing was saved to the weighing.");
    }) }, "Stop this weighing");
    return h("form", { class: "stack", onsubmit: (e) => { e.preventDefault(); run(save, async () => {
      const got = await api("POST", `/transactions/${t.id}/second-weight`, { image_id: s.image?.id, weight: clean(weight.value), same: s.same });
      done(`Saved. Net weight ${kg(got.net_weight)} kg for ${got.number}`);
    }); } },
      h("div", { class: "row between" }, plate(t.number, { size: "lg" }), h("span", { class: "muted small" }, `Transaction ${t.id}`)),
      !first && h("p", { class: "error" }, "This weighing has no first-weight photo, so the vehicles cannot be compared."),
      h("div", { class: "lcd" }, h("div", {}, h("span", {}, "First"), h("b", {}, kg(t.first_weight))), h("div", {}, h("span", {}, "Second"), sec), h("div", { class: "net" }, h("span", {}, "Net, kg"), net)),
      h("label", { class: "field" }, "Second weight", h("span", { class: "unit" }, weight)),
      unseen && h("p", { class: "muted" }, "Add the second weight photo first, so that the vehicles can be compared."),
      undecided && s.same !== false && h("p", { class: "error" }, "Decide whether it is the same vehicle before saving."),
      s.same === false ? refuse : save,
      h("div", {}, h("button", { class: "btn plain", type: "button", onclick: () => { s.visit = s.match = s.same = null; draw(); } }, "It is another weighing")));
  }

  const candidate = (c) => h("button", { class: "card", type: "button", onclick: () => run(null, () => pick(c.transaction)) },
    h("div", { class: "row" }, c.first_image_id && thumb(c.first_image_id, true), h("div", { class: "stack tight grow" }, h("div", { class: "row" }, plate(c.transaction.number), c.decision && verdictTag(c.decision)), h("span", { class: "small muted" }, `${kg(c.transaction.first_weight)} kg, ${when(c.transaction.first_at)}`))));

  function choose() {
    const list = s.candidates.length ? s.candidates : waiting.map((t) => ({ transaction: t, first_image_id: t.images?.find((i) => i.stage === "FIRST")?.id }));
    if (!list.length) return h("div", { class: "empty" }, h("p", {}, "No vehicle is waiting for its second weight."));
    return h("div", { class: "stack tight" }, h("p", { class: "muted" }, s.candidates.length ? "Choose the weighing this vehicle belongs to. The likeliest is first." : "Choose the vehicle that has come back, or add its photo and the system finds it."), list.map(candidate));
  }

  // ---- below: vehicles waiting

  async function drawList() {
    const data = await get("/transactions", { status: "OPEN" });
    const full = await Promise.all(data.items.slice(0, 12).map((t) => get(`/transactions/${t.id}`)));
    waiting = [...full, ...data.items.slice(12)];
    fill(list, [h("div", { class: "row between" }, h("h2", {}, "Waiting for the second weight"), data.pages > 1 && h("a", { href: "#/transactions" }, "All transactions")), full.length ? h("div", { class: "cards" }, full.map((t) => {
      const first = t.images.find((i) => i.stage === "FIRST");
      return h("button", { class: "card", type: "button", onclick: () => run(null, async () => { await pick(t); window.scrollTo({ top: 0, behavior: "smooth" }); }) }, first ? thumb(first.id) : h("div", { class: "thumb" }), plate(t.number), h("span", { class: "small muted" }, `${kg(t.first_weight)} kg, ${when(t.first_at)}`));
    })) : h("div", { class: "empty" }, h("p", {}, "No vehicle is waiting. Weighed vehicles appear here until they come back."))]);
  }

  function done(message) {
    toast(message);
    clear();
    reset();
    draw();
    shared.refresh();
    drawList().catch(() => {});
  }
  function draw() { drawLeft(); drawRight(); }
  draw();
  await drawList();
  return h("div", { class: "page" }, h("header", {}, h("h1", {}, "Weighing")), h("div", { class: "split" }, left, right), list);
}
