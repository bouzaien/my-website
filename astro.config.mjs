// Site build: static pages with directory-style URLs (/post/<slug>/), matching the old Hugo site.
import { defineConfig } from 'astro/config';
import mdx from '@astrojs/mdx';
import { unified } from '@astrojs/markdown-remark';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

export default defineConfig({
  site: 'https://www.bouzaien.com',
  trailingSlash: 'always',
  build: { format: 'directory', inlineStylesheets: 'never' },
  markdown: {
    // Classic remark pipeline: KaTeX for the maths in posts. Smart quotes stay on, but dash
    // conversion is off so "--" and "---" never become en or em dashes.
    processor: unified({ remarkPlugins: [remarkMath], rehypePlugins: [rehypeKatex], smartypants: { dashes: false } }),
  },
  integrations: [mdx()],
  // Keep every script in its own file so the Content-Security-Policy can stay at script-src 'self'.
  vite: { build: { assetsInlineLimit: 0 } },
});
