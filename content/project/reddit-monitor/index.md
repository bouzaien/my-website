---
title: "Reddit Monitor: Keyword and Brand Alerts for Reddit"
summary: Watches chosen subreddits for a product, brand or topic, sends a push alert when it comes up, and charts mentions over time. Runs on free tiers with no server to maintain.
tags:
  - Apps
  - Automation
  - JavaScript
  - GitHub Actions
date: "2026-12-07T00:00:00Z"
weight: 8
authors:
  - admin

external_link: ""

image:
  caption: Mentions of a product over 30 days (demo data)
  focal_point: Smart

gallery_item:
- album: gallery
  image: 01-overview.png
  caption: "A watch: mentions over the last 30 days and the newest ones, keyword highlighted"
- album: gallery
  image: 02-day.png
  caption: "Tapping a day shows what was said that day"
- album: gallery
  image: 03-competitor.png
  caption: "A second watch on a competitor, filtered to posts"
- album: gallery
  image: 04-new-watch.png
  caption: "Adding a watch: subreddits, keywords and terms to leave out"
- album: gallery
  image: 05-dark.png
  caption: "Dark mode follows the system"
---
Reddit Monitor tells you when people talk about your product, brand or topic on Reddit. Each watch has a name, a few subreddits and the keywords to look for; new posts and comments are checked every 20 minutes.

## What it does

- **Push alerts:** one alert per watch when there's something new, for example "Quillfern: 3 new mentions in r/notetaking, r/productivity".
- **Mentions over time:** a chart of the last 30 days, then each mention grouped by day with the keyword highlighted and a link to the thread.
- **Precise matching:** whole words in any case, phrases, and terms that leave a mention out (such as "hiring" or "giveaway").
- **Filters:** by day, subreddit, keyword, posts or comments, with "New" marks since your last visit.
- **About topics, not people:** it keeps the text around the keyword, the subreddit, the time and the score, never the author.

## How it runs

A scheduled GitHub Action fetches each subreddit's new posts and comments from [Arctic Shift](https://github.com/ArthurHeitmann/arctic_shift), an independent Reddit archive, and matches them against every watch. Matches are stored in the repository, alerts go out through [ntfy](https://ntfy.sh), and the viewer is a static page on Netlify behind a login. Watches are added and removed from the viewer through two small serverless functions.

## Demo

{{< demo caption="Mentions of a product, one day's mentions, a competitor watch and adding a new watch, on demo data." >}}

## Screenshots

{{< screens >}}
