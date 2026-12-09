// sitemap.xml at the same URL as before (robots.txt and search consoles point here).
// Each URL gets a <lastmod>: the date of the last git commit that touched the page's own content.
// Shared layout and components are left out on purpose, so a header tweak doesn't mark every page as changed.
import { execFileSync } from 'node:child_process';
import { dirname } from 'node:path';
import type { APIContext } from 'astro';
import { getCollection } from 'astro:content';
import { getApps, getPosts, getSchoolProjects } from '../lib/collections';

const git = (...args: string[]) => execFileSync('git', args, { encoding: 'utf8' }).trim();

// In a shallow clone every file would look last changed in the newest commit: leave lastmod out then.
let hasHistory = false;
try {
  hasHistory = git('rev-parse', '--is-shallow-repository') === 'false';
} catch {
  // Not a git checkout: no dates.
}

function lastmod(sources: string[]): string | undefined {
  if (!hasHistory || sources.length === 0) return undefined;
  return git('log', '-1', '--format=%cs', '--', ...sources) || undefined;
}

export async function GET(context: APIContext) {
  const entryDir = (e: { filePath?: string }) => (e.filePath ? [dirname(e.filePath)] : []);
  const pages: [string, string[]][] = [
    ['/', ['src/pages/index.astro', 'src/data/site.ts', 'src/assets/avatar.jpg']],
    ['/portfolio/', ['src/pages/portfolio', 'src/content/project']],
    ['/aerial/', ['src/pages/aerial', 'src/content/aerial']],
    ['/music/', ['src/pages/music', 'src/data/music.ts']],
    ['/post/', ['src/pages/post/index.astro', 'src/content/post']],
    ['/school-projects/', ['src/pages/school-projects', 'src/content/project']],
    ['/courses/', ['src/pages/courses', 'src/content/courses/_index.md']],
    ['/certificates/', ['src/pages/certificates', 'src/data/site.ts']],
    ...(await getApps()).map((e): [string, string[]] => [`/project/${e.id}/`, entryDir(e)]),
    ...(await getSchoolProjects()).map((e): [string, string[]] => [`/project/${e.id}/`, entryDir(e)]),
    ...(await getPosts()).map((e): [string, string[]] => [`/post/${e.id}/`, entryDir(e)]),
    ...(await getCollection('courses'))
      .filter((e) => e.id !== 'overview')
      .map((e): [string, string[]] => [`/courses/${e.id}/`, e.filePath ? [e.filePath] : []]),
  ];
  const urls = pages
    .map(([path, sources]) => {
      const loc = new URL(path, context.site).href;
      const mod = lastmod(sources);
      return mod ? `  <url><loc>${loc}</loc><lastmod>${mod}</lastmod></url>` : `  <url><loc>${loc}</loc></url>`;
    })
    .join('\n');
  const xml = `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${urls}\n</urlset>\n`;
  return new Response(xml, { headers: { 'Content-Type': 'application/xml' } });
}
