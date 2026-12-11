// Client requirement 3: read the number from a photo, and check it against the actual number.
import { fill, get, h, plural, shared, toast, when } from "../core.js";
import { checkedTag, checkForm, photo, problems, readingFacts, readPlate, taker, thumb } from "../parts.js";

export default async function number() {
  const left = h("section", { class: "panel" }), right = h("section", { class: "panel" }), recent = h("section", { class: "panel" });

  function drawStart() {
    fill(left, [h("h2", {}, "Photo"), taker(onphoto, { multiple: true, text: "Or drop photos here. You can choose many at once." })]);
    fill(right, h("div", { class: "empty" }, h("p", {}, "The number appears here.")));
  }

  async function onphoto(image, again, many = 1) {
    if (many > 1) {
      toast(`${plural(many, "photo")} read. Check each one in the list below.`);
      again();
      drawStart();
    } else drawResult(image);
    shared.refresh();
    drawRecent();
  }

  function drawResult(image) {
    fill(left, [h("div", { class: "row between" }, h("h2", {}, "Photo"), h("button", { class: "btn sm", type: "button", onclick: drawStart }, "Read another photo")), photo(image)]);
    fill(right, h("div", { class: "stack" }, h("h2", {}, "Number read"), h("div", {}, readPlate(image, "xl")), problems(image), readingFacts(image),
      h("hr", { style: { width: "100%", border: 0, borderTop: "1px solid var(--line)" } }), h("h2", {}, "Check it"), checkForm(image, (saved) => { Object.assign(image, saved); drawRecent(); drawStart(); })));
  }

  async function drawRecent() {
    const data = await get("/images");
    if (!shared.alive()) return;
    fill(recent, [h("div", { class: "row between" }, h("h2", {}, "Latest photos"), h("a", { href: "#/photos?checked=false" }, "All photos not checked yet")),
      data.items.length ? h("div", { class: "cards" }, data.items.slice(0, 12).map((im) => h("button", { class: "card", type: "button", onclick: async () => { drawResult(await get(`/images/${im.id}`)); window.scrollTo({ top: 0 }); } },
        thumb(im.id), readPlate(im), h("div", { class: "row between" }, checkedTag(im), h("span", { class: "small muted" }, when(im.created_at)))))) : h("div", { class: "empty" }, h("p", {}, "No photos yet."))]);
  }

  drawStart();
  await drawRecent();
  return h("div", { class: "page" }, h("header", {}, h("div", {}, h("h1", {}, "Number recognition"), h("p", {}, "Reads the registration number from a photo. Confirm the actual number to measure accuracy."))), h("div", { class: "split" }, left, right), recent);
}
