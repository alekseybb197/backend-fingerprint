// Пересборка TABLE из backend_fingerprint/family.py по открытым токенизаторам.
// Запуск из временного каталога в tmp/, где установлены пакеты:
//   npm i js-yaml @lenml/tokenizer-qwen3 @lenml/tokenizer-llama3_1 ...
//   node tokenizer_table.mjs <путь к suites/default.yaml>
import fs from "fs";
import yaml from "js-yaml";

const probes = yaml.load(fs.readFileSync(process.argv[2], "utf8")).tokenizer.probes;
const skip = new Set(["special_tokens", "korean_arabic_hindi"]);
const ids = probes.filter((p) => !skip.has(p.id)).sort((a, b) => (a.id < b.id ? -1 : 1));
console.log("PROBES", ids.map((p) => p.id).join(", "));
for (const dir of fs.readdirSync("node_modules/@lenml").filter((d) => d.startsWith("tokenizer-"))) {
  const t = (await import(`@lenml/${dir}`)).fromPreTrained();
  const count = (s) => t.encode(s, { add_special_tokens: false }).length;
  // chat template большинства моделей обрезает пробелы по краям сообщения
  console.log(dir, ids.map((p) => count(p.text.trim()) - count("a")).join(", "));
}
