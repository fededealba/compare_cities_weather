"use strict";

/* City picker: an autocomplete over Open-Meteo's geocoder.
 *
 * Called straight from the browser rather than through /api, so lookups come
 * from the visitor's own IP instead of Vercel's shared, rate-limited ones.
 * A comparison only runs on places the user has actually chosen; ambiguous text
 * is never silently turned into a guess.
 */

const PLACE_SEARCH_URL = "https://geocoding-api.open-meteo.com/v1/search";
const COUNTRY_ALIASES = { usa: "united states", uk: "united kingdom", uae: "united arab emirates" };

const foldText = (s) =>
  String(s || "").normalize("NFKD").replace(/\p{M}/gu, "").toLowerCase().trim();

/** Search for "Merida" or "Merida, Mexico"; text after the comma narrows it. */
async function searchPlaces(query, signal) {
  const [name, ...rest] = query.split(",");
  let hint = foldText(rest.join(" "));
  hint = COUNTRY_ALIASES[hint] || hint;
  if (name.trim().length < 2) return [];

  const params = new URLSearchParams({
    name: name.trim(), count: hint ? "50" : "10", language: "en", format: "json",
  });
  const res = await fetch(`${PLACE_SEARCH_URL}?${params}`, { signal });
  if (!res.ok) throw new Error(`Place search failed (${res.status}).`);
  let results = (await res.json()).results || [];

  // Prefer towns and cities over airports, parks, and so on.
  const towns = results.filter((r) => String(r.feature_code).startsWith("PPL"));
  if (towns.length) results = towns;
  if (hint) {
    const matching = results.filter((r) =>
      foldText(r.country_code) === hint ||
      [r.country, r.admin1].some((f) => foldText(f).includes(hint)));
    if (matching.length) results = matching;
  }

  const seen = new Set();
  const places = [];
  for (const r of results) {
    const region = [r.admin1, r.country]
      .filter((part, i, all) => part && all.indexOf(part) === i).join(", ");
    const key = `${r.name}|${region}`;
    if (seen.has(key)) continue; // same name and region: indistinguishable, keep the first
    seen.add(key);
    places.push({ name: r.name, region, lat: r.latitude, lon: r.longitude });
  }
  return places.slice(0, 7);
}

class PlacePicker {
  constructor(input, note, initial) {
    this.input = input;
    this.note = note;
    this.place = null;
    this.options = [];
    this.active = -1;
    this.timer = null;
    this.request = null;

    const wrap = document.createElement("div");
    wrap.className = "combo";
    input.replaceWith(wrap);
    this.list = document.createElement("ul");
    this.list.id = `${input.id}-options`;
    this.list.className = "combo-list";
    this.list.setAttribute("role", "listbox");
    this.list.hidden = true;
    wrap.append(input, this.list);

    input.setAttribute("role", "combobox");
    input.setAttribute("aria-autocomplete", "list");
    input.setAttribute("aria-controls", this.list.id);
    input.setAttribute("aria-expanded", "false");
    input.setAttribute("aria-describedby", note.id);

    input.addEventListener("input", () => this.onInput());
    input.addEventListener("keydown", (e) => this.onKeydown(e));
    input.addEventListener("focus", () => { if (this.place) input.select(); });
    input.addEventListener("blur", () => this.close());
    // Keep focus in the input while clicking or scrolling the list.
    this.list.addEventListener("mousedown", (e) => e.preventDefault());

    if (initial) this.choose(initial);
  }

  setNote(text, cls = "") {
    this.note.textContent = text;
    this.note.className = `resolved ${cls}`.trim();
  }

  cancel() {
    clearTimeout(this.timer);
    if (this.request) this.request.abort();
    this.request = null;
  }

  onInput() {
    this.place = null;
    this.cancel();
    this.close();
    const query = this.input.value.trim();
    this.setNote(query ? "Choose a place from the list" : "");
    if (query.length >= 2) this.timer = setTimeout(() => this.search(), 200);
  }

  /** Look up the current text and open the list. False if superseded. */
  async search() {
    this.cancel();
    const request = new AbortController();
    this.request = request;
    const query = this.input.value.trim();
    let options;
    try {
      options = await searchPlaces(query, request.signal);
    } catch (err) {
      if (request.signal.aborted) return false;
      this.setNote("Place search is unavailable right now", "error");
      throw err;
    }
    if (request.signal.aborted) return false;
    this.options = options;
    if (options.length) this.setNote("Choose a place from the list");
    else this.setNote(`No place found for “${query}”`, "error");
    if (document.activeElement === this.input) this.open();
    return true;
  }

  open() {
    this.list.replaceChildren(...this.options.map((place, i) => {
      const li = document.createElement("li");
      li.id = `${this.list.id}-${i}`;
      li.setAttribute("role", "option");
      const name = document.createElement("strong");
      name.textContent = place.name;
      const region = document.createElement("span");
      region.textContent = place.region;
      li.append(name, region);
      li.addEventListener("click", () => this.choose(place));
      return li;
    }));
    this.list.hidden = !this.options.length;
    this.input.setAttribute("aria-expanded", String(!this.list.hidden));
    this.highlight(this.options.length ? 0 : -1);
  }

  close() {
    this.list.hidden = true;
    this.input.setAttribute("aria-expanded", "false");
    this.input.removeAttribute("aria-activedescendant");
  }

  highlight(index) {
    this.active = index;
    [...this.list.children].forEach((li, i) =>
      li.setAttribute("aria-selected", String(i === index)));
    const li = this.list.children[index];
    if (!li) return;
    this.input.setAttribute("aria-activedescendant", li.id);
    li.scrollIntoView({ block: "nearest" });
  }

  onKeydown(event) {
    if (this.list.hidden) {
      if (event.key === "ArrowDown" && !this.place && this.options.length) {
        event.preventDefault();
        this.open();
      }
      return;
    }
    const n = this.options.length;
    if (event.key === "ArrowDown") this.highlight((this.active + 1) % n);
    else if (event.key === "ArrowUp") this.highlight((this.active - 1 + n) % n);
    else if (event.key === "Enter") this.choose(this.options[this.active]);
    else if (event.key === "Escape") this.close();
    else if (event.key === "Tab") { this.choose(this.options[this.active]); return; }
    else return;
    event.preventDefault();
  }

  choose(place) {
    this.cancel();
    this.place = place;
    this.options = [];
    this.input.value = place.name;
    this.setNote(`✓ ${place.region}`, "ok");
    this.close();
  }

  /** The chosen place, or null after prompting the user to choose one.
   *  If the search service is down, falls back to the bare name. */
  async resolve() {
    if (this.place) return this.place;
    const name = this.input.value.trim();
    this.input.focus();
    try {
      if (!(await this.search())) return null;
    } catch (_) {
      return { name, region: "" };
    }
    if (this.options.length === 1) this.choose(this.options[0]);
    return this.place;
  }
}
