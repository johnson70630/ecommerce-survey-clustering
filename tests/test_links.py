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
            if url.scheme or url.netloc or not url.path:
                continue
            with self.subTest(page=page.relative_to(ROOT), link=target):
                path = (page.parent / unquote(url.path)).resolve()
                self.assertTrue(path.is_relative_to(ROOT) and path.exists(), path)

    def test_guides(self):
        for page in [ROOT / "README.md", *(ROOT / "docs").rglob("*.md")]:
            self.check_links(page, re.findall(r"\]\(([^)]+)\)", page.read_text(encoding="utf-8")))

    def test_walkthroughs(self):
        for page in EXAMPLES.rglob("*.html"):
            parser = PageLinks()
            parser.feed(page.read_text(encoding="utf-8"))
            self.check_links(page, parser.links)
