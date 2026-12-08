import { getCollection } from 'astro:content';
import { isApp } from './text';

/** Apps, in the order set by each page's `weight` (Hafla first). */
export async function getApps() {
  const all = await getCollection('project', (e) => isApp(e.data.tags));
  return all.sort((a, b) => (a.data.weight ?? 99) - (b.data.weight ?? 99));
}
/** School projects (everything in the project collection that isn't an app), newest first. */
export async function getSchoolProjects() {
  const all = await getCollection('project', (e) => !isApp(e.data.tags));
  return all.sort((a, b) => b.data.date.getTime() - a.data.date.getTime());
}
export async function getPosts() {
  const all = await getCollection('post', (e) => !e.data.draft);
  return all.sort((a, b) => b.data.date.getTime() - a.data.date.getTime());
}
