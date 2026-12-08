// Music page content (/music/), picked from the SoundCloud "Tracks" playlist.
// Covers live in src/assets/music/, every entry links out to SoundCloud.
import type { ImageMetadata } from 'astro';
import danceOrDie from '../assets/music/dance-or-die.jpg';
import cottonCandy from '../assets/music/cotton-candy.jpg';
import squelchingBody from '../assets/music/squelching-body.jpg';
import noWayToHide from '../assets/music/no-way-to-hide.jpg';
import trancerium from '../assets/music/trancerium.jpg';
import earlyBird from '../assets/music/early-bird.jpg';
import daydream from '../assets/music/daydream.jpg';
import iNeedYou from '../assets/music/i-need-you.jpg';
import meetHer from '../assets/music/meet-her.jpg';
import noType from '../assets/music/no-type.jpg';

export interface Track { title: string; detail: string; url: string; cover: ImageMetadata }

const sc = (path: string) => `https://soundcloud.com/${path}`;

export const music = {
  artist: 'Müka',
  intro: 'Away from code, I produce and DJ electronic music as Müka, with Ableton Live.',
  featured: {
    title: 'Dance or Die', detail: 'Original track · 2026', url: sc('muka_bzn/dance-or-die'), cover: danceOrDie,
  } satisfies Track,
  sections: [
    {
      title: 'On labels',
      tracks: [
        { title: 'Squelching Body', detail: 'Rave+ · premiere on Obscuur · 2024', url: sc('obscuurrecords/premiere-muka-squelching-body'), cover: squelchingBody },
        { title: 'Cotton Candy', detail: 'Original Mix · DSR Digital · 2023', url: sc('dsrdigital/mu-ka-cotton-candy-original'), cover: cottonCandy },
        { title: 'No Way To Hide', detail: 'Premiere · Underground Independent Records · 2023', url: sc('theunderground23/muka-no-way-to-hide-contrastive-peps-ep'), cover: noWayToHide },
        { title: 'Lowice - Trancerium', detail: 'Müka Remix · premiere · 2025', url: sc('muka_bzn/lowice-trancerium-muka-remix'), cover: trancerium },
      ],
    },
    {
      title: 'Originals',
      tracks: [
        { title: 'Early Bird', detail: 'Original Mix · Bass Controllism Records · 2024', url: sc('muka_bzn/early-bird'), cover: earlyBird },
        { title: 'Daydream', detail: 'Trance · 2024', url: sc('muka_bzn/daydream'), cover: daydream },
      ],
    },
    {
      title: 'Remixes',
      tracks: [
        { title: 'DJMarz - I Need You', detail: 'Müka Remix · 2024', url: sc('muka_bzn/djmarz-i-need-you-muka-remix'), cover: iNeedYou },
        { title: 'Da Hool - Meet Her at the Love Parade', detail: 'Müka Remix · 2023', url: sc('muka_bzn/meet-her'), cover: meetHer },
        { title: 'Rae Sremmurd - No Type', detail: 'Müka Remix · 2023', url: sc('muka_bzn/no-type-techno-remix'), cover: noType },
      ],
    },
  ] satisfies { title: string; tracks: Track[] }[],
};
