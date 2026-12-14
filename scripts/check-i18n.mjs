import { readFileSync } from "node:fs";
import { resolve } from "node:path";

const i18nPath = resolve(process.cwd(), "src/i18n.ts");
const src = readFileSync(i18nPath, "utf8");

function extractBlock(lang) {
  const marker = `  ${lang}: {`;
  const start = src.indexOf(marker);
  if (start === -1) throw new Error(`Missing ${lang} block in src/i18n.ts`);
  let depth = 0;
  let blockStart = -1;
  for (let i = start; i < src.length; i++) {
    if (src[i] === "{") {
      if (depth === 0) blockStart = i;
      depth++;
    } else if (src[i] === "}") {
      depth--;
      if (depth === 0) {
        return src.slice(blockStart + 1, i);
      }
    }
  }
  throw new Error(`Unclosed ${lang} block in src/i18n.ts`);
}

function parseEntries(block) {
  const entries = new Map();
  const re = /^\s*([a-zA-Z0-9_]+):\s*"((?:[^"\\]|\\.)*)"\s*,?\s*$/gm;
  let m;
  while ((m = re.exec(block)) !== null) {
    entries.set(m[1], m[2]);
  }
  return entries;
}

const en = parseEntries(extractBlock("en"));
const kn = parseEntries(extractBlock("kn"));

const errors = [];
for (const [key, val] of en.entries()) {
  if (!val.trim()) errors.push(`en.${key} is empty`);
  if (!kn.has(key)) {
    errors.push(`kn.${key} is missing`);
    continue;
  }
  const knVal = kn.get(key);
  if (!knVal.trim()) {
    errors.push(`kn.${key} is empty`);
    continue;
  }
  if (!/[\u0C80-\u0CFF]/.test(knVal)) {
    errors.push(`kn.${key} must contain Kannada script (found: "${knVal}")`);
  }
}

for (const key of kn.keys()) {
  if (!en.has(key)) errors.push(`en.${key} is missing`);
}

if (errors.length > 0) {
  console.error("i18n verification FAILED:\n" + errors.map((e) => "  - " + e).join("\n"));
  process.exit(1);
}

console.log(`i18n verification PASSED: ${en.size} keys verified in both English and Kannada.`);
