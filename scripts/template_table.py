"""Строки таблицы backend_fingerprint/template.py: число токенов структурных проб по файлам Jinja.

Нужны jinja2 и tokenizers (в рабочие зависимости не входят):
  python scripts/template_table.py --template chat_template.jinja --tokenizer tokenizer.json \
      --bos '<|begin_of_text|>' --kwargs '{"enable_thinking": false}'

Шаблоны таблицы взяты из ggml-org/llama.cpp (models/templates), токенизаторы — из пакетов npm @lenml/tokenizer-*.
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

import jinja2
import jinja2.ext
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend_fingerprint.probes import load_suite  # noqa: E402


class Generation(jinja2.ext.Extension):
    """Блок {% generation %} из transformers: на текст запроса не влияет."""
    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return parser.parse_statements(["name:endgeneration"], drop_needle=True)


class Rejected(Exception):
    pass


def _raise(message):
    raise Rejected(message)


def _tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def row(template: str, tokenizer: str, *, bos: str = "", eos: str = "", kwargs: dict | None = None) -> dict:
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=[Generation, "jinja2.ext.loopcontrols"])
    env.filters["tojson"] = _tojson
    env.globals.update(raise_exception=_raise, strftime_now=lambda f: datetime.datetime(2026, 1, 15).strftime(f))
    tpl, tok = env.from_string(Path(template).read_text(encoding="utf-8")), Tokenizer.from_file(tokenizer)

    def count(messages, tools=None):
        extra = {**(kwargs or {}), **({"tools": tools} if tools else {})}
        try:
            text = tpl.render(messages=messages, add_generation_prompt=True, bos_token=bos, eos_token=eos, **extra)
        except Rejected:
            return None
        return len(tok.encode(text, add_special_tokens=False).ids)

    suite = load_suite("default")
    base = count(suite.messages(suite.tokenizer.baseline))
    space = next(p.text for p in suite.tokenizer.probes if p.id == "whitespace")
    out = {"base": base, "whitespace": count(suite.messages(space)) - base}
    for p in suite.template.probes:
        n = count(p.messages, p.tools)
        out[p.id] = "error" if n is None else n - base
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--template", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--bos", default="")
    ap.add_argument("--eos", default="")
    ap.add_argument("--kwargs", type=json.loads, default={})
    a = ap.parse_args()
    print(json.dumps(row(a.template, a.tokenizer, bos=a.bos, eos=a.eos, kwargs=a.kwargs), ensure_ascii=False))
