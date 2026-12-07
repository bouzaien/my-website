---
title: "Beat Pit: Feedback & Marketplace Platform for Music Producers"
summary: Full-stack platform where electronic music producers get structured feedback on their tracks and sell their work to verified DJs and labels. Spring Boot + PostgreSQL backend with JWT/OAuth2 auth, PayPal payments and scheduled jobs; React + TypeScript frontend.
tags:
  - Apps
  - Full-stack
  - Java
  - Spring Boot
  - PostgreSQL
  - React
date: "2026-08-12T00:00:00Z"
weight: 1
authors:
  - admin

external_link: ""

image:
  caption: Beat Pit landing page
  focal_point: Smart

gallery_item:
- album: gallery
  image: 01-feedback-feed.png
  caption: "The pit: tracks waiting for feedback, ranked by visibility"
- album: gallery
  image: 02-track.png
  caption: "A track with its versions, waveform, score and timestamped comments"
- album: gallery
  image: 03-track-reviews.png
  caption: "Structured reviews on five criteria, with the producer's replies"
- album: gallery
  image: 04-marketplace.png
  caption: "Releases: free downloads, fixed prices and auctions"
- album: gallery
  image: 05-artists.png
  caption: "Artist directory"
- album: gallery
  image: 06-profile.png
  caption: "Public profile with activity stats"
- album: gallery
  image: 07-analytics.png
  caption: "Analytics: listens, followers and average scores"
- album: gallery
  image: 08-dashboard.png
  caption: "Account: verification, invitations and donations"
---

Beat Pit is an invite-only beta platform for electronic music producers. They upload tracks, get structured feedback from other producers, and can sell their best work directly to verified DJs and labels.

## What it does

- **Accounts and roles:** email sign-up with verification, password reset, Google and SoundCloud sign-in, and identity verification for DJs and labels. Admin pages handle moderation.
- **Track workflow:** upload, versioned re-uploads, waveform playback, feedback requests and reviews, plus collaborator invitations.
- **Payments:** PayPal checkout for purchases and donations.
- **Credit economy:** members earn and spend credits. A weekly job refills them and settles balances, and an hourly job closes expired auctions.

## How it's built

| Layer | Technology |
|---|---|
| Backend | Java 21, Spring Boot 3, Spring Security, JWT, OAuth2 (Google, SoundCloud) |
| Data | PostgreSQL 16, Spring Data JPA / Hibernate (around 20 entities, 23 repositories) |
| API | 15 REST controllers, OpenAPI/Swagger docs, rate limiting with Bucket4j |
| Payments | PayPal REST API |
| Frontend | React 18, TypeScript, Vite, Tailwind CSS, WaveSurfer.js |
| Ops | Docker / docker-compose |

*The source code is private and can be shown on request.*

## Demo

{{< demo caption="The feedback feed, a track with its reviews, the marketplace and the artists directory." >}}

## Screenshots

*Screenshots use sample data.*

{{< screens >}}
