// The tour's camera and caption at each moment, from the page's own code, run in Node without a browser or WebGL.
//
//     node tools/tour_path.mjs '{"src": DIR, "data": build/data.js, "template": template_c.html, "step": 0.5, "later": false}'
//
// It cuts the terrain sampler out of template.html, the lines that fill it out of template_b.html, and the waypoints, the
// path and setCaption out of template_c.html, and runs that text as it stands, so there is no second copy of the path or
// of the captions' timing to drift from the page's. A mark it cuts at that is missing, or there twice, is an error.
import fs from "node:fs";
import path from "node:path";

const ask = JSON.parse(process.argv[2]);
const read = (file) => fs.readFileSync(file, "utf8").replaceAll("\r\n", "\n");
const page = Object.fromEntries(["template.html", "template_b.html"].map((n) => [n, read(path.join(ask.src, n))]));
page["template_c.html"] = read(ask.template ?? path.join(ask.src, "template_c.html"));

function at(name, mark) {
  const text = page[name], first = text.indexOf(mark);
  if (first < 0 || text.indexOf(mark, first + 1) >= 0) throw new Error(`${name} has not exactly one ${JSON.stringify(mark)}`);
  return first;
}
function cut(name, from, to) {                      // from one mark up to the first `to` after it, both kept
  const first = at(name, from), last = page[name].indexOf(to, first);
  if (last < 0) throw new Error(`${name} has no ${JSON.stringify(to)} after ${JSON.stringify(from)}`);
  return page[name].slice(first, last + to.length);
}
const line = (name, mark) => cut(name, mark, "\n");

const code = `
${read(ask.data)}
const $ = (id) => elements[id] ??= element();
const Q = new URLSearchParams(location.search);
const M = DATA.meta, X = M.extras;
${cut("template.html", "// ---------------------------------------------------------------- decoding the packed layers", "</script>").replace("</script>", "")}
const dec = {};
for (const n of Object.keys(DATA.tex)) if (!n.startsWith("cas") && DATA.tex[n].enc !== "jpg") dec[n] = await decode(n);
${line("template_b.html", "  H.loc = {")}
${line("template_b.html", '  for (const r of ["M", "A", "B"]) H[r] =')}
${line("template_b.html", "  const poi = ")}
const RAD = Math.PI / 180;
${cut("template_c.html", "  const gtop = ", "\n  function pathAt(t) { return tour.at(t); }\n")}
${cut("template_c.html", "  let capName = null;", "\n  }\n")}
${line("template_c.html", "  const FOV = ")}
return { pathAt, setCaption, poi, stops: tour.stops, starts: tour.starts, total: TOTAL, fov: FOV, cap: $("cap") };
`;
const element = () => ({ style: { opacity: 0 }, parts: {}, querySelector(s) { return this.parts[s] ??= { textContent: "" }; } });
const AsyncFunction = (async () => {}).constructor;
const tour = await new AsyncFunction("location", "elements", "element", code)({ search: ask.later ? "?later=1" : "" }, {}, element);

const samples = [];
for (let i = 0; i * ask.step < tour.total; i++) {
  const { pos, fwd, cap } = tour.pathAt(i * ask.step);
  tour.setCaption(cap);
  // the caption the tour asks for, and the one the page then shows: none where it has no text for that name
  samples.push([...pos, ...fwd, cap, +tour.cap.style.opacity === 1 ? tour.cap.querySelector(".n").textContent : null]);
}
const notes = {};
for (const w of tour.stops) if (w[6] && tour.poi(w[6])) notes[w[6]] = tour.poi(w[6]).note;
process.stdout.write(JSON.stringify({ total: tour.total, fov: tour.fov, stops: tour.stops, starts: tour.starts, notes, samples }));
