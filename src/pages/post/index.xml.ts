import rss from '@astrojs/rss';
import type { APIContext } from 'astro';
import { getPosts } from '../../lib/collections';
import { site } from '../../data/site';

export async function GET(context: APIContext) {
  const posts = await getPosts();
  return rss({
    title: `${site.name}: posts`,
    description: 'Notebooks and write-ups on machine learning, data analysis and visualization.',
    site: context.site!,
    items: posts.map((e) => ({ title: e.data.title, description: e.data.summary, pubDate: e.data.date, link: `/post/${e.id}/` })),
    trailingSlash: true,
  });
}
