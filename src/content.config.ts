// Content collections. Front matter keeps the field names of the old Hugo site, so the
// Markdown files moved over unchanged; fields the new site doesn't use are simply ignored.
import { defineCollection } from 'astro:content';
import { glob } from 'astro/loaders';
import { z } from 'astro/zod';

const link = z.object({ name: z.string(), url: z.string() });
const galleryItem = z.object({ image: z.string(), caption: z.string().default('') });
const optionalUrl = z.string().optional().transform((v) => (v ? v : undefined));

// Apps (tagged "Apps") and school projects share one collection, as they did in Hugo.
const project = defineCollection({
  loader: glob({
    pattern: '*/index.{md,mdx}',
    base: './src/content/project',
    generateId: ({ entry }) => entry.split('/')[0],
  }),
  schema: z.object({
    title: z.string(),
    summary: z.string().default(''),
    tags: z.array(z.string()).default([]),
    date: z.coerce.date(),
    weight: z.number().optional(),
    authors: z.array(z.string()).default([]),
    links: z.array(link).default([]),
    url_pdf: optionalUrl,
    url_code: optionalUrl,
    url_video: optionalUrl,
    image: z.object({ caption: z.string().optional() }).optional(),
    gallery_item: z.array(galleryItem).default([]),
  }),
});

const post = defineCollection({
  loader: glob({
    pattern: '*/index.md',
    base: './src/content/post',
    generateId: ({ entry }) => entry.split('/')[0],
  }),
  schema: z.object({
    title: z.string(),
    summary: z.string().default(''),
    date: z.coerce.date(),
    authors: z.array(z.string()).default([]),
    links: z.array(link).default([]),
    image: z.object({ caption: z.string().optional() }).optional(),
    draft: z.boolean().default(false),
  }),
});

// Course notes: courses/_index.md is the overview, <school>/_index.md a school page, <school>/<term>.md a term.
const courses = defineCollection({
  loader: glob({
    pattern: '**/*.md',
    base: './src/content/courses',
    generateId: ({ entry }) => entry.replace(/(^|\/)_index\.md$/, '').replace(/\.md$/, '') || 'overview',
  }),
  schema: z.object({
    title: z.string(),
    linktitle: z.string().optional(),
    weight: z.number().default(0),
  }),
});

const aerial = defineCollection({
  loader: glob({ pattern: 'index.mdx', base: './src/content/aerial', generateId: () => 'aerial' }),
  schema: z.object({
    title: z.string(),
    summary: z.string(),
    reels: z.array(z.object({ file: z.string(), caption: z.string() })).default([]),
    gallery_item: z.array(galleryItem).default([]),
  }),
});

export const collections = { project, post, courses, aerial };
