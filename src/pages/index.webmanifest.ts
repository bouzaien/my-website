// Web app manifest at the same URL as before (/index.webmanifest), with the site icon at 192 and 512 px.
import { getImage } from 'astro:assets';
import icon from '../assets/icon.png';
import { site } from '../data/site';

export async function GET() {
  const sizes = [192, 512];
  const icons = await Promise.all(sizes.map((s) => getImage({ src: icon, width: s, height: s, format: 'png' })));
  const body = {
    name: site.name,
    short_name: site.name,
    lang: 'en',
    theme_color: '#0d0d0f',
    background_color: '#0d0d0f',
    display: 'standalone',
    start_url: '/',
    icons: icons.map((img, i) => ({ src: img.src, sizes: `${sizes[i]}x${sizes[i]}`, type: 'image/png' })),
  };
  return new Response(JSON.stringify(body, null, 2), { headers: { 'Content-Type': 'application/manifest+json' } });
}
