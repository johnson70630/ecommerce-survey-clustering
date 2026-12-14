"""Catch broken local paths when moving guides, data or offline reports."""

import re
import unittest
from html.parser import HTMLParser
from urllib.parse import unquote, urlsplit

from experiments.paths import EXAMPLES, ROOT


class PageLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        self.links.extend(value for key, value in attrs if key in {"href", "src"} and value)


class LocalLinkTests(unittest.TestCase):
    def check_links(self, page, targets):
        for target in targets:
            url = urlsplit(target)
            if url.scheme or url.netloc:
                continue
            with self.subTest(page=page.relative_to(ROOT), link=target):
                path = (page.parent / unquote(url.path)).resolve() if url.path else page
                self.assertTrue(path.is_relative_to(ROOT) and path.exists(), path)
                if url.fragment and path.suffix == ".md":
                    headings = re.findall(r"^#+ (.+)$", path.read_text(encoding="utf-8"), re.MULTILINE)
                    anchors = {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings}
                    self.assertIn(unquote(url.fragment), anchors)

    def test_guides(self):
        guides = [ROOT / "README.md"]
        for directory in ("docs", "data", "examples", "experiments"):
            guides.extend((ROOT / directory).rglob("*.md"))
        for page in guides:
            self.check_links(page, re.findall(r"\]\(([^)]+)\)", page.read_text(encoding="utf-8")))

    def test_walkthroughs(self):
        for page in EXAMPLES.rglob("*.html"):
            parser = PageLinks()
            parser.feed(page.read_text(encoding="utf-8"))
            self.check_links(page, parser.links)
