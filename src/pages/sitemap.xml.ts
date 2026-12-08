// sitemap.xml at the same URL as before (robots.txt and search consoles point here).
import type { APIContext } from 'astro';
import { getCollection } from 'astro:content';
import { getApps, getPosts, getSchoolProjects } from '../lib/collections';

export async function GET(context: APIContext) {
  const paths = [
    '/', '/portfolio/', '/aerial/', '/music/', '/post/', '/school-projects/', '/courses/', '/certificates/',
    ...(await getApps()).map((e) => `/project/${e.id}/`),
    ...(await getSchoolProjects()).map((e) => `/project/${e.id}/`),
    ...(await getPosts()).map((e) => `/post/${e.id}/`),
    ...(await getCollection('courses')).filter((e) => e.id !== 'overview').map((e) => `/courses/${e.id}/`),
  ];
  const urls = paths.map((p) => `  <url><loc>${new URL(p, context.site).href}</loc></url>`).join('\n');
  const xml = `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${urls}\n</urlset>\n`;
  return new Response(xml, { headers: { 'Content-Type': 'application/xml' } });
}
