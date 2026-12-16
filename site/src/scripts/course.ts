// A course page in the browser: Done buttons, the growing rail, copy buttons.
import { loadDone, safeStorage, setDone } from "../lib/progress";

const page = document.querySelector<HTMLElement>(".course")!;
const course = page.dataset.course!;
const store = safeStorage();

function show(done: Set<string>): void {
  const items = [...page.querySelectorAll<HTMLElement>(".rail li")];
  let foodPlaced = false;
  for (const item of items) {
    const isDone = done.has(item.dataset.step!);
    item.classList.toggle("done", isDone);
    item.classList.toggle("next", !isDone && !foodPlaced);
    if (!isDone) foodPlaced = true;
  }
  for (const button of page.querySelectorAll<HTMLButtonElement>("[data-done]")) {
    const isDone = done.has(button.dataset.done!);
    button.setAttribute("aria-pressed", String(isDone));
    const number = button.textContent!.match(/\d+/)?.[0];
    button.textContent = isDone ? `Step ${number} done` : `Mark step ${number} as done`;
  }
  const count = items.filter((item) => done.has(item.dataset.step!)).length;
  page.querySelector("[data-done-count]")!.textContent = String(count);
}

page.addEventListener("click", (event) => {
  const button = (event.target as HTMLElement).closest<HTMLButtonElement>("[data-done]");
  if (!button) return;
  const isDone = button.getAttribute("aria-pressed") === "true";
  show(setDone(store, course, button.dataset.done!, !isDone));
});

show(loadDone(store, course));

// Copy buttons on every code block. The bubble is the live region, so the
// same "Copied" message reaches sighted and screen reader users.
const timers = new WeakMap<HTMLElement, number>();

function report(button: HTMLButtonElement, tip: HTMLElement, ok: boolean): void {
  clearTimeout(timers.get(button));
  button.toggleAttribute("data-copied", ok);
  tip.textContent = "";
  requestAnimationFrame(() => (tip.textContent = ok ? "Copied" : "Copy failed"));
  timers.set(
    button,
    window.setTimeout(() => {
      button.removeAttribute("data-copied");
      tip.textContent = "";
    }, 2000),
  );
}

for (const pre of page.querySelectorAll<HTMLPreElement>(".steps pre")) {
  const wrap = document.createElement("div");
  wrap.className = "copyable";
  pre.replaceWith(wrap);
  wrap.append(pre);
  const holder = document.createElement("span");
  holder.className = "copy";
  const button = document.createElement("button");
  button.type = "button";
  button.className = "copy-button";
  button.textContent = "Copy";
  button.setAttribute("aria-label", pre.classList.contains("command") ? "Copy command" : "Copy code");
  const tip = document.createElement("span");
  tip.className = "tip";
  tip.setAttribute("role", "status");
  holder.append(button, tip);
  wrap.prepend(holder);
  button.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(pre.innerText.trim());
      report(button, tip, true);
    } catch {
      report(button, tip, false);
    }
  });
}
