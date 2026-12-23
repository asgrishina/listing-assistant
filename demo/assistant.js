// The two questions of assistant.py, answered in the browser. tests/test_demo.py compares both.
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.bundle.min.mjs";

const MAX_WORDS = 64;
const SHOWN = 3;
const MAX_SIDE = 1024; // a phone photo with all its pixels needs too much memory
// The word rules of text_data.py. Like Python, they count characters such as "½" as letters.
const LETTER = "[\\p{L}\\p{Nl}\\p{No}]";
const WORD = new RegExp(`${LETTER}+(?:['’]${LETTER}+)*|\\p{Nd}+|[^\\p{L}\\p{N}_\\s]|_`, "gu");

ort.env.wasm.numThreads = 1; // more threads need server settings that GitHub Pages does not have

const lower = (word) => word.toLowerCase().replaceAll("’", "'");

/** Split the text into the complete words and the letters of the word that the seller types now. */
export function splitTyped(text) {
  const last = [...text.matchAll(WORD)].at(-1)?.[0] ?? "";
  const typing = text.endsWith(last) && /^[\p{L}\p{N}]/u.test(last);
  const end = text.length - (typing ? last.length : 0);
  return [text.slice(0, end), text.slice(end)];
}

async function readPixels(file) {
  // Like read_image(): correct the rotation of phone photos, and put transparent photos on white.
  const bitmap = await createImageBitmap(file, { colorSpaceConversion: "none" });
  const scale = Math.min(1, MAX_SIDE / Math.max(bitmap.width, bitmap.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(bitmap.width * scale));
  canvas.height = Math.max(1, Math.round(bitmap.height * scale));
  const context = canvas.getContext("2d", { willReadFrequently: true });
  context.fillStyle = "white";
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.imageSmoothingQuality = "high";
  context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  return context.getImageData(0, 0, canvas.width, canvas.height);
}

async function download(url, onBytes) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Cannot download ${url}`);
  const reader = response.body.getReader();
  const parts = [];
  for (let part = await reader.read(); !part.done; part = await reader.read()) {
    parts.push(part.value);
    onBytes(part.value.length);
  }
  return new Uint8Array(await new Blob(parts).arrayBuffer());
}

export class Assistant {
  static async load(folder, onBytes = () => {}) {
    const [data, photo, title] = await Promise.all([
      fetch(`${folder}/words.json`).then((response) => response.json()),
      download(`${folder}/photo.onnx`, onBytes),
      download(`${folder}/title.onnx`, onBytes),
    ]);
    const assistant = new Assistant();
    Object.assign(assistant, data);
    assistant.index = new Map(data.words.map((word, i) => [word, i]));
    assistant.photoModel = await ort.InferenceSession.create(photo);
    assistant.titleModel = await ort.InferenceSession.create(title);
    return assistant;
  }

  /** Return the category, if the model is sure, and the best three with their confidence. */
  async categories(file) {
    const { data, width, height } = await readPixels(file);
    const photo = new ort.Tensor("uint8", new Uint8Array(data.buffer), [height, width, 4]);
    const { confidence } = await this.photoModel.run({ photo });
    const candidates = this.photo_categories
      .map((category, i) => ({ category, confidence: confidence.data[i] }))
      .sort((a, b) => b.confidence - a.confidence)
      .slice(0, SHOWN);
    const sure = candidates[0].confidence >= this.limit;
    return { category: sure ? candidates[0].category : null, candidates };
  }

  /** Complete the last word of the text, or suggest a new word after a space. */
  async nextWords(text, category) {
    const [before, typed] = splitTyped(text);
    const words = [...before.matchAll(WORD)].map(([word]) => this.index.get(lower(word)) ?? 0);
    if (words.length >= MAX_WORDS - 1) return [];
    const { scores } = await this.titleModel.run({
      words: new ort.Tensor("int32", Int32Array.from(words), [1, words.length]),
      category: new ort.Tensor("int32", [this.title_categories.indexOf(category)], [1]),
    });
    const start = lower(typed);
    return [...this.words.keys()]
      .filter((i) => i > 1 && this.words[i].startsWith(start)) // 0 and 1 are not real words
      .sort((a, b) => scores.data[b] - scores.data[a])
      .slice(0, SHOWN)
      .map((i) => this.display[i]);
  }
}
