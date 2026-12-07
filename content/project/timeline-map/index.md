---
title: "Timeline Map: Google Timeline Export Viewer"
summary: Turns a Google Maps Timeline export into an interactive map of places, trips and countries, with filters by year and transport mode, heatmap and statistics. Runs 100% in the browser; nothing leaves the device.
tags:
  - Apps
  - JavaScript
  - Maps
  - Data Visualization
date: "2026-09-03T00:00:00Z"
weight: 6
authors:
  - admin

external_link: ""

image:
  caption: Timeline Map (demo data)
  focal_point: Smart

links:
- icon: play
  icon_pack: fas
  name: Live demo
  url: https://timeline-map.netlify.app/?demo

gallery_item:
- album: gallery
  image: 01-countries.png
  caption: "Every recorded point, coloured by year, with countries visited"
- album: gallery
  image: 02-trips.png
  caption: "Trips detected automatically"
- album: gallery
  image: 03-chapters.png
  caption: "Life chapters, detected from where you live"
- album: gallery
  image: 04-stats.png
  caption: "Statistics: distance by transport mode, days per country"
- album: gallery
  image: 05-flights.png
  caption: "Flights shown as arcs"
- album: gallery
  image: 06-density.png
  caption: "Density heatmap"
---
Google Maps Timeline exports are large JSON files. Timeline Map turns one into an interactive map of everywhere you've been, without uploading anything: the file is parsed in a Web Worker, in the browser.

## What it does

- **Map of every recorded point**, coloured by year, with filters by year and transport mode.
- **Countries, trips and life chapters** detected automatically.
- **Flights, ski days and a density heatmap.**
- **Statistics:** distance by transport mode, days per country, longest trip.
- **Private by design:** 100% local; the last file is cached in the browser so the map reopens instantly.

*Try it with sample data: the **Live demo** button opens the app with a generated sample timeline.*

## Demo

{{< demo caption="Trips, chapters, flights around the world and the density map." >}}

## Screenshots

{{< screens >}}
