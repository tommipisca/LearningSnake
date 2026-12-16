// Check the built site: every root-relative link and asset must live under
// the base path and point to a file that exists in dist/.
//
//     npm run build && npm run check-links

import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative } from "node:path";

const BASE = "/LearningSnake/";
const dist = new URL("../dist/", import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, "$1");

function* htmlFiles(dir) {
  for (const name of readdirSync(dir)) {
    const path = join(dir, name);
    if (statSync(path).isDirectory()) yield* htmlFiles(path);
    else if (name.endsWith(".html")) yield path;
  }
}

function resolves(url) {
  const path = decodeURIComponent(url.split(/[?#]/)[0].slice(BASE.length));
  const target = join(dist, path);
  if (path === "" || path.endsWith("/")) return existsSync(join(target, "index.html"));
  return existsSync(target);
}

const problems = [];
let checked = 0;
for (const file of htmlFiles(dist)) {
  const html = readFileSync(file, "utf8");
  for (const [, url] of html.matchAll(/(?:href|src)="(\/[^"]*)"/g)) {
    if (url.startsWith("//")) continue; // protocol-relative: another site
    checked += 1;
    if (!url.startsWith(BASE)) problems.push(`${relative(dist, file)}: ${url} is outside ${BASE}`);
    else if (!resolves(url)) problems.push(`${relative(dist, file)}: ${url} points to nothing`);
  }
}

if (problems.length > 0) {
  console.error(problems.join("\n"));
  console.error(`\n${problems.length} broken of ${checked} links.`);
  process.exit(1);
}
console.log(`All ${checked} links resolve.`);
