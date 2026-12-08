// Whole-site feed (same URL as the old Hugo feed): apps and posts, newest first.
import rss from '@astrojs/rss';
import type { APIContext } from 'astro';
import { getApps, getPosts } from '../lib/collections';
import { site } from '../data/site';

export async function GET(context: APIContext) {
  const apps = (await getApps()).map((e) => ({ title: e.data.title, description: e.data.summary, pubDate: e.data.date, link: `/project/${e.id}/` }));
  const posts = (await getPosts()).map((e) => ({ title: e.data.title, description: e.data.summary, pubDate: e.data.date, link: `/post/${e.id}/` }));
  return rss({
    title: site.name,
    description: site.description,
    site: context.site!,
    items: [...apps, ...posts].sort((a, b) => b.pubDate.getTime() - a.pubDate.getTime()),
    trailingSlash: true,
  });
}
