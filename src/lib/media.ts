// Finds the media that sit next to each page's Markdown file (featured image, screenshot gallery,
// demo video, aerial reels), the way Hugo page bundles did. Vite resolves and fingerprints them at build time.
import type { ImageMetadata } from 'astro';

const featured = import.meta.glob<ImageMetadata>(
  ['/src/content/project/*/featured.*', '/src/content/post/*/featured.*'],
  { eager: true, import: 'default' },
);
const gallery = import.meta.glob<ImageMetadata>(
  ['/src/content/project/*/gallery/*.{png,jpg,jpeg}', '/src/content/aerial/gallery/*.{png,jpg,jpeg}'],
  { eager: true, import: 'default' },
);
const demos = import.meta.glob<string>('/src/content/project/*/demo.webm', { eager: true, query: '?url', import: 'default' });
const demoPosters = import.meta.glob<ImageMetadata>('/src/content/project/*/demo-poster.*', { eager: true, import: 'default' });
const reels = import.meta.glob<string>('/src/content/aerial/reel-*.mp4', { eager: true, query: '?url', import: 'default' });
const reelPosters = import.meta.glob<ImageMetadata>('/src/content/aerial/reel-*.jpg', { eager: true, import: 'default' });

const first = <T>(map: Record<string, T>, prefix: string) =>
  Object.entries(map).find(([path]) => path.startsWith(prefix))?.[1];

export const featuredImage = (collection: 'project' | 'post', id: string) =>
  first(featured, `/src/content/${collection}/${id}/featured.`);

/** Screenshots of a page, in file-name order. `dir` is "project/<id>" or "aerial". */
export function galleryImages(dir: string) {
  const prefix = `/src/content/${dir}/gallery/`;
  return Object.entries(gallery)
    .filter(([path]) => path.startsWith(prefix))
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([path, img]) => ({ file: path.slice(prefix.length), img }));
}

export const demoVideo = (id: string) => ({
  src: first(demos, `/src/content/project/${id}/demo.webm`),
  poster: first(demoPosters, `/src/content/project/${id}/demo-poster.`),
});

export const reel = (file: string) => ({
  src: first(reels, `/src/content/aerial/${file}`),
  poster: first(reelPosters, `/src/content/aerial/${file.replace(/\.mp4$/, '.jpg')}`),
});
