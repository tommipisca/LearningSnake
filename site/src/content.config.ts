import { defineCollection } from "astro:content";
import { glob } from "astro/loaders";
import { z } from "astro/zod";

// One Markdown file per step: src/content/steps/<course>/<NN>-<name>.md
const steps = defineCollection({
  loader: glob({ pattern: "**/*.md", base: "./src/content/steps" }),
  schema: z.object({
    title: z.string(),
    /** The file this step writes or changes, if any. */
    file: z.string().optional(),
    /** The command that tries the step out. */
    run: z.string().optional(),
    /** What the reader should see when it works. */
    expect: z.string().optional(),
    /** A screenshot under public/img/, and its description. */
    image: z.string().optional(),
    imageAlt: z.string().optional(),
  }),
});

export const collections = { steps };
