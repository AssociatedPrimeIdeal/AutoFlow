"""Build the bilingual AutoFlow handbook for both MkDocs and direct file:// reading."""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import markdown
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[2]
USER = ROOT / "docs/en/user"
READER = USER / "reader"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def text_of(tag):
    return tag.get_text(" ", strip=True)


def read_references(translations, required):
    markup = markdown.markdown((USER / "index.md").read_text(encoding="utf-8"),
                               extensions=["tables", "md_in_html", "fenced_code", "attr_list"])
    source = BeautifulSoup(markup, "html.parser")
    items = {text_of(d.summary): d for d in source.select("details") if not d.select_one("details")}
    result = {}
    for name in sorted(required):
        variants = []
        for lang in ("zh", "en"):
            details = BeautifulSoup(str(items[name]), "html.parser").details
            for image in details.select("img"):
                key = Path(image["src"]).stem
                image.attrs = {"data-image": key}
                parent = image.parent
                if parent.name == "a":
                    parent.unwrap()
            for el in details.select("p, summary, th, td, li"):
                if el.find(["img", "table", "pre"]):
                    continue
                original = text_of(el)
                translated = translations[lang].get(original, original)
                if translated != original:
                    el.clear()
                    el.append(translated)
            title = text_of(details.summary)
            details.summary.decompose()
            variants.append([title, details.decode_contents()])
        result[name] = variants
    return result


def build(output):
    catalog = load_json(READER / "topics.json")
    required = {name for topic in catalog["topics"] for name in topic[5]}
    data = {
        **catalog, **load_json(READER / "clinical.json"), **load_json(READER / "methods.json"),
        "references": read_references(load_json(READER / "translations.json"), required),
        "chapters": load_json(READER / "motion/chapters.json"),
        "recording": base64.b64encode((READER / "motion/walkthrough.webm").read_bytes()).decode("ascii"),
        "images": {},
    }
    if [chapter["id"] for chapter in data["chapters"]] != [event[0] for event in data["events"]]:
        raise ValueError("The bilingual chapter descriptions must match the recorded timeline.")
    image_ids = {stage[5] for stage in data["stages"]}
    for variants in data["references"].values():
        for _, body in variants:
            fragment = BeautifulSoup(body, "html.parser")
            image_ids.update(tag["data-image"] for tag in fragment.select("img[data-image]"))
    for key in sorted(image_ids):
        path = USER / "handbook-images" / f"{key}.webp"
        data["images"][path.stem] = base64.b64encode(path.read_bytes()).decode("ascii")
    html = (READER / "layout.html").read_text(encoding="utf-8")
    logo = (ROOT / "autoflow/ui/assets/autoflow-logo.png").read_bytes()
    for token, value in (("%%LOGO%%", base64.b64encode(logo).decode("ascii")),
                         ("%%STYLE%%", (READER / "reader.css").read_text(encoding="utf-8")),
                         ("%%DATA%%", json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")),
                         ("%%SCRIPT%%", (READER / "reader.js").read_text(encoding="utf-8"))):
        html = html.replace(token, value)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")


def on_post_build(config, **kwargs):
    build(Path(config.site_dir) / "index.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    build(parser.parse_args().output)

