// Music page content (/music/). Covers live in src/assets/music/, every entry links out to SoundCloud.
import type { ImageMetadata } from 'astro';
import danceOrDie from '../assets/music/dance-or-die.jpg';
import trancerium from '../assets/music/lowice-trancerium-muka-remix.jpg';
import iNeedYou from '../assets/music/djmarz-i-need-you-muka-remix.jpg';
import meetHer from '../assets/music/meet-her.jpg';
import noType from '../assets/music/no-type-techno-remix.jpg';
import selfReleases from '../assets/music/mukaxxx.jpg';
import contrastivePeps from '../assets/music/contrastive-peps.jpg';

export interface Track { title: string; detail: string; url: string; cover: ImageMetadata }

const sc = (path: string) => `https://soundcloud.com/muka_bzn/${path}`;

export const music = {
  artist: 'Müka',
  intro: 'Away from code, I produce and DJ techno and trance as Müka, with Ableton Live.',
  featured: {
    title: 'Dance or Die', detail: 'Original track · 2026', url: sc('dance-or-die'), cover: danceOrDie,
  } satisfies Track,
  remixes: [
    { title: 'Lowice - Trancerium', detail: 'Müka Remix · label premiere · 2025', url: sc('lowice-trancerium-muka-remix'), cover: trancerium },
    { title: 'DJMarz - I Need You', detail: 'Müka Remix · 2024', url: sc('djmarz-i-need-you-muka-remix'), cover: iNeedYou },
    { title: 'Da Hool - Meet Her at the Love Parade', detail: 'Müka Remix · 2023', url: sc('meet-her'), cover: meetHer },
    { title: 'Rae Sremmurd - No Type', detail: 'Müka Remix · 2023', url: sc('no-type-techno-remix'), cover: noType },
  ] satisfies Track[],
  releases: [
    { title: 'Self Releases [MUKA###]', detail: 'Ongoing series of self-released tracks', url: sc('sets/mukaxxx'), cover: selfReleases },
    { title: 'Contrastive Peps EP', detail: 'Two-track EP · 2023', url: sc('sets/contrastive-peps'), cover: contrastivePeps },
  ] satisfies Track[],
};
