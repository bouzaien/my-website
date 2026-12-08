// Site behaviour: theme toggle, phone menu, "More" dropdown, screenshot lightbox,
// and reduced-motion handling for the looping demo videos.
const root = document.documentElement;

// Theme: dark by default; the choice is remembered (read early by public/theme-init.js).
document.querySelector('.theme-toggle')?.addEventListener('click', () => {
  const next = root.dataset.theme === 'light' ? 'dark' : 'light';
  root.dataset.theme = next;
  try { localStorage.setItem('theme', next); } catch { /* private mode: keep it for this page only */ }
});

// Phone menu.
const menuBtn = document.querySelector<HTMLButtonElement>('.menu-toggle');
const nav = document.getElementById('site-nav');
menuBtn?.addEventListener('click', () => {
  const open = menuBtn.getAttribute('aria-expanded') !== 'true';
  menuBtn.setAttribute('aria-expanded', String(open));
  nav?.classList.toggle('open', open);
});
nav?.addEventListener('click', (e) => {
  // Same-page anchors (/#contact) don't reload, so close the menu by hand.
  if ((e.target as HTMLElement).closest('a') && menuBtn) {
    menuBtn.setAttribute('aria-expanded', 'false');
    nav.classList.remove('open');
  }
});

// "More" dropdown.
const moreBtn = document.querySelector<HTMLButtonElement>('.more-btn');
const moreMenu = document.getElementById('more-menu');
const setMore = (open: boolean) => {
  moreBtn?.setAttribute('aria-expanded', String(open));
  if (moreMenu) moreMenu.hidden = !open;
};
moreBtn?.addEventListener('click', () => setMore(moreBtn.getAttribute('aria-expanded') !== 'true'));
document.addEventListener('click', (e) => {
  if (moreBtn && !(e.target as HTMLElement).closest('.more')) setMore(false);
});
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && moreBtn?.getAttribute('aria-expanded') === 'true') {
    setMore(false);
    moreBtn.focus();
  }
});

// Lightbox for screenshot and photo grids: links with data-lightbox="<group>".
const box = document.getElementById('lightbox') as HTMLDialogElement | null;
if (box) {
  const img = box.querySelector('img')!;
  const cap = box.querySelector('figcaption')!;
  let group: HTMLAnchorElement[] = [];
  let index = 0;
  const show = (i: number) => {
    index = (i + group.length) % group.length;
    const a = group[index];
    img.src = a.href;
    img.alt = a.dataset.caption || '';
    cap.textContent = a.dataset.caption || '';
    box.classList.toggle('single', group.length < 2);
  };
  document.addEventListener('click', (e) => {
    const a = (e.target as HTMLElement).closest<HTMLAnchorElement>('a[data-lightbox]');
    if (!a || e.metaKey || e.ctrlKey || e.shiftKey) return;
    e.preventDefault();
    group = [...document.querySelectorAll<HTMLAnchorElement>(`a[data-lightbox="${a.dataset.lightbox}"]`)];
    show(group.indexOf(a));
    box.showModal();
  });
  box.querySelector('.lb-prev')?.addEventListener('click', () => show(index - 1));
  box.querySelector('.lb-next')?.addEventListener('click', () => show(index + 1));
  box.querySelector('.lb-close')?.addEventListener('click', () => box.close());
  box.addEventListener('click', (e) => { if (e.target === box) box.close(); });
  box.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowLeft') show(index - 1);
    if (e.key === 'ArrowRight') show(index + 1);
  });
  box.addEventListener('close', () => { img.removeAttribute('src'); });
}

// Reduced motion: pause the looping demo videos and give them controls.
if (matchMedia('(prefers-reduced-motion: reduce)').matches) {
  document.querySelectorAll<HTMLVideoElement>('.demo video').forEach((v) => {
    v.removeAttribute('autoplay');
    v.pause();
    v.controls = true;
  });
}

// Music page: click-to-play. The SoundCloud player only loads after a click, one track at a time.
let playing: HTMLElement | null = null;
document.querySelectorAll<HTMLElement>('.player').forEach((box) => {
  box.querySelector('.play')?.addEventListener('click', () => {
    if (playing && playing !== box) {
      playing.querySelector('iframe')?.remove();
      playing.classList.remove('is-playing');
    }
    const params = new URLSearchParams({
      url: box.dataset.sc ?? '', auto_play: 'true', visual: 'true',
      show_comments: 'false', show_reposts: 'false', hide_related: 'true', show_teaser: 'false',
    });
    const frame = document.createElement('iframe');
    frame.src = `https://w.soundcloud.com/player/?${params}`;
    frame.title = `SoundCloud player: ${box.dataset.title ?? ''}`;
    frame.allow = 'autoplay; encrypted-media';
    box.append(frame);
    box.classList.add('is-playing');
    playing = box;
  });
});
