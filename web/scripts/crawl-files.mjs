// robots.txt and sitemap.xml for the hosted demo. The sitemap lists the canonical link of every exported page, so it
// can't drift from the pages; the 404 page has none. A build with no site URL has no canonical links and gets neither
// file.
//
//   node scripts/crawl-files.mjs [outDir]   (run by `npm run build`)
import { readFileSync, readdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const out = process.argv[2] ?? "out";
const urls = new Set();
for (const name of readdirSync(out, { recursive: true })) {
  if (!name.endsWith(".html")) continue;
  const html = readFileSync(join(out, name), "utf8");
  if (/<meta name="robots" content="[^"]*noindex/.test(html)) continue;
  const url = html.match(/<link rel="canonical" href="([^"]+)"/)?.[1];
  if (url) urls.add(url);
}
const origins = new Set([...urls].map((url) => new URL(url).origin));
if (origins.size > 1) throw new Error(`canonical links on more than one site: ${[...origins].join(", ")}`);
if (urls.size === 0) {
  console.log("crawl-files: no canonical links (no site URL set), no robots.txt or sitemap.xml written");
} else {
  // The links come from HTML attributes, so & is already escaped as XML needs.
  const list = [...urls].sort().map((url) => `  <url><loc>${url}</loc></url>\n`).join("");
  writeFileSync(
    join(out, "sitemap.xml"),
    `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${list}</urlset>\n`,
  );
  writeFileSync(join(out, "robots.txt"), `User-agent: *\nAllow: /\n\nSitemap: ${[...origins][0]}/sitemap.xml\n`);
  console.log(`crawl-files: robots.txt, and sitemap.xml with ${urls.size} page(s)`);
}
