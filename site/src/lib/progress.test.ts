import { describe, expect, it } from "vitest";
import { loadDone, setDone, type Store } from "./progress";

function memoryStore(): Store & { data: Map<string, string> } {
  const data = new Map<string, string>();
  return { data, getItem: (k) => data.get(k) ?? null, setItem: (k, v) => void data.set(k, v) };
}

describe("progress", () => {
  it("starts empty", () => {
    expect(loadDone(memoryStore(), "the-game").size).toBe(0);
  });

  it("remembers a step marked done", () => {
    const store = memoryStore();
    setDone(store, "the-game", "01-setup", true);
    expect([...loadDone(store, "the-game")]).toEqual(["01-setup"]);
    expect(store.data.get("learningsnake:progress:the-game")).toBe('["01-setup"]');
  });

  it("forgets a step marked not done", () => {
    const store = memoryStore();
    setDone(store, "the-game", "01-setup", true);
    setDone(store, "the-game", "01-setup", false);
    expect(loadDone(store, "the-game").size).toBe(0);
  });

  it("keeps courses apart", () => {
    const store = memoryStore();
    setDone(store, "the-game", "01-setup", true);
    expect(loadDone(store, "pytorch-basics").size).toBe(0);
  });

  it.each(["not json", "{}", "42", '["ok", 3]', "null"])("treats stored %s as no progress", (raw) => {
    const store = memoryStore();
    store.data.set("learningsnake:progress:the-game", raw);
    const done = loadDone(store, "the-game");
    expect([...done].every((id) => typeof id === "string")).toBe(true);
    expect(done.has("3" as string)).toBe(false);
  });

  it("still returns the new progress when saving fails", () => {
    const store: Store = {
      getItem: () => null,
      setItem: () => {
        throw new Error("quota exceeded");
      },
    };
    expect([...setDone(store, "full-storage", "01-setup", true)]).toEqual(["01-setup"]);
    expect([...setDone(store, "full-storage", "02-grid", true)]).toEqual(["01-setup", "02-grid"]);
  });

  it("works without any storage", () => {
    expect(loadDone(null, "no-storage").size).toBe(0);
    expect([...setDone(null, "no-storage", "01-setup", true)]).toEqual(["01-setup"]);
    expect([...setDone(null, "no-storage", "02-grid", true)]).toEqual(["01-setup", "02-grid"]);
  });
});
