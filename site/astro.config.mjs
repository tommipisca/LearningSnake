import { defineConfig } from "astro/config";
import { snakeTheme } from "./src/lib/shiki-theme.mjs";

// The site lives at tommipisca.github.io/LearningSnake: every internal link
// goes through the base, see src/lib/paths.ts.
export default defineConfig({
  site: "https://tommipisca.github.io",
  base: "/LearningSnake",
  trailingSlash: "always",
  markdown: { shikiConfig: { theme: snakeTheme } },
});
