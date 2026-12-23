// Send the photo and the typed text to the assistant, and show the answers.
const MODEL_BYTES = 16_100_000;
const NAMES = {
  necklace_bracelet: "Necklace or bracelet",
  chair_stool: "Chair or stool",
  table_desk: "Table or desk",
  cabinet_dresser: "Cabinet or dresser",
  pillow_cushion: "Pillow or cushion",
  planter_vase: "Planter or vase",
  door_cabinet_handle: "Door or cabinet handle",
};

const [loading, preview, status, category, candidates, title, words, saved] = [
  "loading", "preview", "status", "category", "candidates", "title", "words", "saved",
].map((id) => document.getElementById(id));
const percent = (share) => (share < 0.01 ? "< 1 %" : `${Math.round(100 * share)} %`);
const readable = (name) => NAMES[name] ?? (name[0].toUpperCase() + name.slice(1)).replaceAll("_", " ");

let assistant;
let splitTyped;
let photoNumber = 0;
let keyPresses = 0;
let length = 0;

function button(content, onClick) {
  const element = document.createElement("button");
  element.type = "button";
  element.append(...content);
  element.addEventListener("click", onClick);
  return element;
}

function choose(name) {
  category.value = name;
  for (const element of candidates.children) {
    element.setAttribute("aria-pressed", element.dataset.name === name);
  }
  suggestWords();
}

async function usePhoto(file) {
  const number = ++photoNumber;
  URL.revokeObjectURL(preview.src);
  preview.src = URL.createObjectURL(file);
  preview.hidden = false;
  candidates.replaceChildren();
  choose("");
  let answer;
  const start = performance.now();
  try {
    answer = await assistant.categories(file);
  } catch {
    preview.hidden = true;
    status.textContent = "This file is not a readable image. Use a JPEG, PNG or WebP photo.";
    return;
  }
  if (number !== photoNumber) return; // the visitor chose another photo in the meantime
  const time = `The answer took ${Math.round(performance.now() - start)} ms on your device.`;
  status.textContent = answer.category
    ? `Filled in automatically. ${time}`
    : `The assistant is not sure, so you choose the category. ${time}`;
  candidates.replaceChildren(
    ...answer.candidates.map(({ category: name, confidence }) => {
      const bar = document.createElement("meter");
      bar.value = confidence;
      const element = button([readable(name), bar, percent(confidence)], () => choose(name));
      element.dataset.name = name;
      return element;
    }),
  );
  choose(answer.category ?? "");
  candidates.scrollIntoView({ block: "nearest", behavior: "smooth" }); // necessary on a phone
}

async function suggestWords() {
  const text = title.value;
  const suggestions = await assistant.nextWords(text, category.value || "unknown");
  if (text !== title.value) return; // the visitor typed more in the meantime
  words.replaceChildren(...suggestions.map((word) => button([word], () => accept(word))));
}

function accept(word) {
  let [before] = splitTyped(title.value);
  if (/^[,.;:!?%)\]"]/.test(word)) before = before.trimEnd(); // no space before a comma
  title.value = `${before}${word} `;
  countKeys(1);
  title.focus();
}

function countKeys(pressed) {
  keyPresses = title.value ? keyPresses + pressed : 0;
  length = title.value.length;
  const share = 1 - keyPresses / length;
  saved.textContent = share > 0 ? `${keyPresses} key presses for ${length} letters: ${percent(share)} saved.` : "";
  suggestWords();
}

function setTheme(theme) {
  document.documentElement.style.colorScheme = theme;
  themeButton.textContent = theme === "dark" ? "Light theme" : "Dark theme";
}

const themeButton = document.getElementById("theme");
let theme = matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
setTheme(theme);
themeButton.addEventListener("click", () => setTheme((theme = theme === "dark" ? "light" : "dark")));

const file = document.getElementById("file");
file.addEventListener("change", () => file.files[0] && usePhoto(file.files[0]));
for (const image of document.querySelectorAll("#examples img")) {
  image.parentElement.addEventListener("click", async () => usePhoto(await (await fetch(image.src)).blob()));
}
addEventListener("dragover", (event) => event.preventDefault());
addEventListener("drop", (event) => {
  event.preventDefault(); // without this line, the browser opens the photo and leaves the page
  if (assistant && event.dataTransfer.files[0]) usePhoto(event.dataTransfer.files[0]);
});
category.addEventListener("change", () => choose(category.value));
// Pasted text counts as if the visitor typed it. A deleted letter is also one key press.
title.addEventListener("input", () => countKeys(Math.max(1, title.value.length - length)));
title.addEventListener("keydown", (event) => {
  if (event.key !== "Enter" || !words.firstChild) return;
  event.preventDefault();
  words.firstChild.click();
});

try {
  let loaded = 0;
  const module = await import("./assistant.js"); // here, so that a blocked address gives a message
  splitTyped = module.splitTyped;
  assistant = await module.Assistant.load("models", (bytes) => {
    loaded += bytes;
    loading.textContent = `Loading the models: ${percent(Math.min(1, loaded / MODEL_BYTES))}`;
  });
  const options = [["", "Choose a category"], ...assistant.photo_categories.map((c) => [c, readable(c)])];
  category.replaceChildren(...options.map(([value, text]) => new Option(text, value)));
  document.getElementById("listing").disabled = false;
  suggestWords();
} catch (error) {
  loading.textContent = "The models did not load. Check the internet connection, and load the page again.";
  throw error;
}
