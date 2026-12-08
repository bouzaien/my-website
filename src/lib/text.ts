// "Hafla: Real-time Shared Party Queue" -> name "Hafla", kicker "Real-time Shared Party Queue".
export function splitTitle(title: string) {
  const i = title.indexOf(': ');
  return i > 0 ? { name: title.slice(0, i), kicker: title.slice(i + 2) } : { name: title, kicker: '' };
}
export const isApp = (tags: string[]) => tags.includes('Apps');
