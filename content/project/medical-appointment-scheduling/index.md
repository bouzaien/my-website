---
title: Medical Practice Appointment Scheduling
summary: Desktop application for a medical practice that manages patients, doctors, visits and prescriptions. Java (JavaFX) with a layered DAO architecture on PostgreSQL, with automated UI tests.
tags:
  - Apps
  - Java
  - SQL
  - Scheduling
date: "2019-11-21T00:00:00Z"
weight: 7
authors:
  - admin

external_link: ""

image:
  caption: Appointment scheduling
  focal_point: Smart

url_code: "https://github.com/bouzaien/medical-appointment-scheduling"

gallery_item:
- album: gallery
  image: 01-patients.png
  caption: "Patients: searchable list and the selected patient's card"
- album: gallery
  image: 02-patient-dialog.png
  caption: "Editing a patient"
- album: gallery
  image: 03-doctors.png
  caption: "Doctors of the practice"
- album: gallery
  image: 04-visits.png
  caption: "Visits, filtered by a search"
- album: gallery
  image: 06-prescriptions.png
  caption: "Prescriptions, each linked to a visit"
- album: gallery
  image: 07-prescription-dialog.png
  caption: "Editing a prescription"
- album: gallery
  image: 08-delete-confirmation.png
  caption: "Every deletion asks for confirmation"
- album: gallery
  image: 09-dark-mode.png
  caption: "Dark mode"
---
A persistent desktop application for running a medical practice. It handles:

- **Patients**, with family attachments and a referent doctor
- **Doctors** of the practice
- **Visits** (consultations) between doctors and patients, with their price
- **Prescriptions** written during a visit: medication, dosage, duration and instructions

Each record has a searchable list, a detail card and an add/edit form, with a sidebar to switch between them and a light and a dark theme that follows the system setting. Keyboard shortcuts cover the frequent actions: Ctrl+1 to 4 to switch screens, Ctrl+N for a new record, Ctrl+F to search, Enter to edit and Delete to delete.

## How it's built

- Java with a JavaFX user interface (AtlantaFX theme, Feather icons), organised as presentation / control / abstraction components
- Data access layer (DAO) on a PostgreSQL database, with an install script for the schema and sample data
- Maven build
- Automated UI tests (TestFX, headless) against an embedded PostgreSQL loaded with the sample data

## Demo

{{< demo caption="Searching and editing a patient, adding a visit, prescriptions and dark mode." >}}

## Screenshots

*Screenshots use the sample data.*

{{< screens >}}
