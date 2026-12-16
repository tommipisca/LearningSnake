import { getCollection, type CollectionEntry } from "astro:content";

export type Step = CollectionEntry<"steps">;

/** The steps of one course, in file-name order. */
export async function stepsOf(course: string): Promise<Step[]> {
  const all = await getCollection("steps", (entry) => entry.id.startsWith(`${course}/`));
  return all.sort((a, b) => a.id.localeCompare(b.id));
}

/** The step's id without its course: "the-game/01-setup" -> "01-setup". */
export function stepId(step: Step): string {
  return step.id.split("/").slice(1).join("/");
}
