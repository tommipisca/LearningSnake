// Code colours from the game's palette: bone for plain code, amber for
// keywords (the accent), soft blue for strings and numbers.
export const snakeTheme = {
  name: "learningsnake",
  type: "dark",
  colors: { "editor.background": "#141526", "editor.foreground": "#E8E6F0" },
  tokenColors: [
    { scope: ["comment", "punctuation.definition.comment"], settings: { foreground: "#8A8CAA", fontStyle: "italic" } },
    { scope: ["keyword", "storage", "keyword.operator.logical", "keyword.control"], settings: { foreground: "#FCA50A" } },
    { scope: ["string", "constant.character"], settings: { foreground: "#9EC3EE" } },
    { scope: ["constant.numeric", "constant.language"], settings: { foreground: "#9EC3EE" } },
    { scope: ["entity.name.function", "support.function", "meta.function-call.generic"], settings: { foreground: "#F0E9D6", fontStyle: "bold" } },
    { scope: ["entity.name.type", "entity.name.class", "support.class", "support.type"], settings: { foreground: "#F2C46D" } },
    { scope: ["variable.parameter", "variable.language.self"], settings: { foreground: "#D9C9A3" } },
    { scope: ["punctuation", "keyword.operator", "meta.brace"], settings: { foreground: "#B5B2C8" } },
  ],
};
