// Which steps of each course the reader has marked done, kept in the browser.
// Storage can be missing (private mode), full, or hold old data: none of that
// may break a page, so every failure falls back to an in-memory copy.

export interface Store {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
}

// Writes that could not be stored: they win over storage for this visit.
const memory = new Map<string, string>();

function keyFor(course: string): string {
  return `learningsnake:progress:${course}`;
}

function read(store: Store | null, key: string): string | null {
  if (memory.has(key) || store === null) return memory.get(key) ?? null;
  try {
    return store.getItem(key);
  } catch {
    return null;
  }
}

export function loadDone(store: Store | null, course: string): Set<string> {
  const raw = read(store, keyFor(course));
  try {
    const value: unknown = JSON.parse(raw ?? "[]");
    if (Array.isArray(value)) {
      return new Set(value.filter((id): id is string => typeof id === "string"));
    }
  } catch {
    // Not JSON: start over.
  }
  return new Set();
}

export function setDone(store: Store | null, course: string, step: string, done: boolean): Set<string> {
  const steps = loadDone(store, course);
  if (done) steps.add(step);
  else steps.delete(step);
  const key = keyFor(course);
  const value = JSON.stringify([...steps]);
  try {
    if (store === null) throw new Error("no storage");
    store.setItem(key, value);
    memory.delete(key);
  } catch {
    // Missing, full or blocked: the in-memory copy keeps this visit working.
    memory.set(key, value);
  }
  return steps;
}

/** The browser's localStorage, or null where reading it throws. */
export function safeStorage(): Store | null {
  try {
    return globalThis.localStorage ?? null;
  } catch {
    return null;
  }
}
