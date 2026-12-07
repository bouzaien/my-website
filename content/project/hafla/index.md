---
title: "Hafla: Real-time Shared Party Queue"
summary: Guests scan a QR code, add songs from any music app and take turns in one shared queue that updates live on every phone. Next.js + Supabase (Postgres, Realtime, Row Level Security), with no sign-up for guests.
tags:
  - Apps
  - Full-stack
  - Next.js
  - Supabase
  - Real-time
date: "2026-12-04T00:00:00Z"
weight: 2
authors:
  - admin

external_link: ""

image:
  caption: Hafla on a phone
  focal_point: Smart

links:
- icon: external-link-alt
  icon_pack: fas
  name: Live app
  url: https://hafla-time.vercel.app/

gallery_item:
- album: gallery
  image: 01-host.png
  caption: "Party screen on a laptop or TV: now playing, queue and QR code to join"
- album: gallery
  image: 02-host-guests.png
  caption: "Host view: guests, leaderboard and party stats"
- album: gallery
  image: 03-guest-queue.png
  caption: "Guest phone: vote, skip, react and add songs"
- album: gallery
  image: 04-guest-search.png
  caption: "Search as you type, or paste a link from any music app"
- album: gallery
  image: 05-tv.png
  caption: "TV mode, paired with a code and driven by the remote"
- album: gallery
  image: 06-home.png
  caption: "Join with a code, no account needed"
---

Hafla (Arabic for "party") is a party jukebox. The host opens the party screen on a laptop or TV, and guests join from their phones by scanning a QR code: no account, no app to install. Everyone adds songs by searching or pasting a link from any music app. The queue takes turns fairly (one song per guest, in join order), plays on its own, and upvotes feed a leaderboard.

## What it does

- **Join with no account:** each browser gets an anonymous session tied to the party and a nickname.
- **Live everywhere:** the queue, votes and the current song update instantly on every device through Supabase Realtime.
- **Fair ordering:** a turn-based queue. The SQL functions that move it forward run atomically, so two "song ended" events at the same time can't skip a song.
- **Host controls:** PIN-protected actions, handing hosting to another device, and parties that end on their own after their end time.
- **Any link becomes a song:** resolves Spotify, Apple Music, Deezer, SoundCloud and YouTube links to a playable version.

## How it's built

| Layer | Technology |
|---|---|
| App | Next.js (App Router), TypeScript |
| Data and real-time | Supabase: Postgres, Row Level Security, Realtime channels, anonymous auth |
| Server logic | API routes for every write, with session checks, limits and validation |
| Quality | Vitest unit tests and end-to-end tests against a separate test database, a health-check endpoint, structured logs |
| Hosting | Vercel |

*Live at [hafla-time.vercel.app](https://hafla-time.vercel.app/). Anyone can join a party, and starting one is invite-only while friends test it. The source code is private and can be shown on request.*

## Demo

{{< demo caption="A guest's phone: upvoting, the queue updating live as other guests add and vote, then adding a song by search." >}}

## Screenshots

*Screenshots use sample data.*

{{< screens >}}
