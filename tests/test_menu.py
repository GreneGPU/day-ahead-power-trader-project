import re
from pathlib import Path

PUBLIC = Path(__file__).resolve().parents[1] / "public"


def test_menu_marks_the_open_page_without_linking_to_it():
    # A tap on the open page's own menu item used to reload it or scroll the visitor away.
    checked = 0
    for page in PUBLIC.glob("*.html"):
        nav = re.search(r'<nav class="site-nav".*?</nav>', page.read_text(encoding="utf-8"), re.S)
        if not nav:
            continue
        assert nav[0].count('<a aria-current="page">') == 1, page.name
        own = ["#", "/#"] if page.name == "index.html" else ["#", f"/{page.name}"]
        links = re.findall(r'href="([^"]*)"', nav[0])
        assert not [link for link in links if link.startswith(tuple(own))], page.name
        checked += 1
    assert checked >= 7
