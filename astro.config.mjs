// Site build: static pages with directory-style URLs (/post/<slug>/), matching the old Hugo site.
import { defineConfig } from 'astro/config';
import mdx from '@astrojs/mdx';
import { unified } from '@astrojs/markdown-remark';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

// Notebook posts use "#" for their sections, which gave pages several h1s next to the page title.
// When a document has an h1, move every heading down one level (h1 to h2, ..., h5 to h6).
function rehypeDemoteHeadings() {
  const walk = (node, fn) => { fn(node); node.children?.forEach((c) => walk(c, fn)); };
  return (tree) => {
    let hasH1 = false;
    walk(tree, (n) => { if (n.type === 'element' && n.tagName === 'h1') hasH1 = true; });
    if (!hasH1) return;
    walk(tree, (n) => {
      const m = n.type === 'element' && /^h([1-5])$/.exec(n.tagName);
      if (m) n.tagName = `h${Number(m[1]) + 1}`;
    });
  };
}

export default defineConfig({
  site: 'https://www.bouzaien.com',
  trailingSlash: 'always',
  build: { format: 'directory', inlineStylesheets: 'never' },
  markdown: {
    // Classic remark pipeline: KaTeX for the maths in posts. Smart quotes stay on, but dash
    // conversion is off so "--" and "---" never become en or em dashes.
    shikiConfig: { theme: 'github-dark-default' },
    processor: unified({ remarkPlugins: [remarkMath], rehypePlugins: [rehypeKatex, rehypeDemoteHeadings], smartypants: { dashes: false } }),
  },
  integrations: [mdx()],
  // Keep every script in its own file so the Content-Security-Policy can stay at script-src 'self'.
  vite: { build: { assetsInlineLimit: 0 } },
});
