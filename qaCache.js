// =============================================================================
// Semantic Q&A cache
// -----------------------------------------------------------------------------
// - Embeds each question with a local Ollama embedding model
// - Stores {question, embedding, answer, timestamp} in qa_cache.json
// - On lookup: cosine similarity scan; returns the best hit if score >= threshold
// - Only used for docs-mode answers (web answers go stale)
// =============================================================================

import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const CACHE_FILE = path.join(__dirname, "qa_cache.json");
const OLLAMA_URL = process.env.OLLAMA_URL || "http://localhost:11434";
const EMBED_MODEL = process.env.EMBED_MODEL || "nomic-embed-text";
const THRESHOLD = Number(process.env.QA_CACHE_THRESHOLD || 0.92);
const MAX_ENTRIES = Number(process.env.QA_CACHE_MAX || 500);

let cache = [];

function load() {
  if (!fs.existsSync(CACHE_FILE)) return;
  try {
    const raw = fs.readFileSync(CACHE_FILE, "utf8");
    const parsed = JSON.parse(raw);
    if (Array.isArray(parsed.entries)) {
      cache = parsed.entries;
      console.log(`[qa-cache] Loaded ${cache.length} entries`);
    }
  } catch (err) {
    console.error("[qa-cache] Load failed:", err.message);
    cache = [];
  }
}

function save() {
  try {
    fs.writeFileSync(
      CACHE_FILE,
      JSON.stringify({ version: 1, entries: cache }, null, 2),
      "utf8",
    );
  } catch (err) {
    console.error("[qa-cache] Save failed:", err.message);
  }
}

async function embed(text) {
  const res = await fetch(`${OLLAMA_URL}/api/embeddings`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model: EMBED_MODEL, prompt: text }),
  });
  if (!res.ok) {
    throw new Error(`Ollama embeddings ${res.status}: ${await res.text()}`);
  }
  const json = await res.json();
  if (!Array.isArray(json.embedding)) {
    throw new Error("Ollama embeddings: missing 'embedding' in response");
  }
  return json.embedding;
}

function cosine(a, b) {
  if (a.length !== b.length) return 0;
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom === 0 ? 0 : dot / denom;
}

export async function findSimilar(question, language) {
  if (cache.length === 0) return null;
  let queryVec;
  try {
    queryVec = await embed(question);
  } catch (err) {
    console.error("[qa-cache] embed failed:", err.message);
    return null;
  }
  let best = null;
  for (const entry of cache) {
    if (entry.language && entry.language !== language) continue;
    const score = cosine(queryVec, entry.embedding);
    if (!best || score > best.score) best = { entry, score };
  }
  if (best && best.score >= THRESHOLD) {
    return {
      answer: best.entry.answer,
      score: best.score,
      matchedQuestion: best.entry.question,
    };
  }
  return null;
}

export async function saveEntry(question, answer, language) {
  try {
    const embedding = await embed(question);
    cache.push({
      question,
      answer,
      language,
      embedding,
      timestamp: new Date().toISOString(),
    });
    if (cache.length > MAX_ENTRIES) {
      cache = cache.slice(cache.length - MAX_ENTRIES);
    }
    save();
  } catch (err) {
    console.error("[qa-cache] save entry failed:", err.message);
  }
}

export function clearCache() {
  cache = [];
  try {
    if (fs.existsSync(CACHE_FILE)) fs.unlinkSync(CACHE_FILE);
  } catch (err) {
    console.error("[qa-cache] clear failed:", err.message);
  }
}

export function stats() {
  return {
    entries: cache.length,
    threshold: THRESHOLD,
    model: EMBED_MODEL,
    maxEntries: MAX_ENTRIES,
  };
}

load();
