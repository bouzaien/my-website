# bouzaien.com

Personal website of Mokhles Bouzaien: apps, experience, posts, course notes and aerial photography.
Built with [Astro](https://astro.build/) and hosted on Netlify.

## Run it locally

Needs Node 22.23 or newer.

```sh
npm install
npm run dev        # http://localhost:4321, reloads on save
npm run build      # static site in dist/
npm run preview    # serve dist/
npm run check      # type-check pages and components
```

## Where things live

| What | Where |
|---|---|
| Bio, experience, education, certificates, contact links | `src/data/site.ts` |
| Apps and school projects (one folder each, with `featured.png`, `gallery/`, `demo.webm`) | `src/content/project/` |
| Posts | `src/content/post/` |
| Course notes | `src/content/courses/` (sidebar order in `src/data/site.ts`) |
| Aerial page, reels and photos | `src/content/aerial/` |
| Pages and layout | `src/pages/`, `src/layouts/`, `src/components/` |
| Styles (dark by default) | `src/styles/global.css` |
| PDFs, CV, redirects, robots.txt | `public/` |

### Adding an app

1. Create `src/content/project/<slug>/index.mdx` with `title` ("Name: short description"), `summary`, `tags` (include `Apps`), `date` and `weight` (its position on the Apps page).
2. Add `featured.png`, and optionally `gallery/*.png` with captions in `gallery_item`, and `demo.webm` with `demo-poster.png`.
3. In the body, place `<Demo id="<slug>" caption="..." />` and `<Screens collection="project" id="<slug>" />` where they should appear.

The home page shows the three apps with the lowest `weight`.
