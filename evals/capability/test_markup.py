"""The score must follow element relationships and declarations, not keywords."""
import unittest

from evals.capability.bank import load_tasks
from evals.capability.checkers import check_answer


class MarkupTests(unittest.TestCase):
    tasks = {t["id"]: t for t in load_tasks()}

    def check(self, key: str, source: str, expected: bool) -> None:
        with self.subTest(key=key, source=source):
            self.assertEqual(check_answer(self.tasks["code-" + key], source)[0], expected)

    def test_valid_html_does_not_need_redundant_aria(self) -> None:
        self.check("html-01", '<nav><a href="/">Home</a><a href="/papers">Research</a></nav>', True)
        self.check("html-02", '<label for="m">Email address</label><input id="m" type="email">', True)
        self.check("html-02", '<label>Email address<input type=email></label>', True)
        self.check("html-02", '<span id="n">Email address</span><input type=email aria-labelledby=n>', True)
        self.check("html-03", "<button>Save <strong>draft</strong></button>", True)
        self.check("html-04", "<main><section><h2>Mission status</h2></section></main>", True)
        self.check("html-05", "<ul><li>Orbit</li><li>Radio</li><li>Power</li></ul>", True)

    def test_unrelated_invisible_and_mislabelled_elements_do_not_pass(self) -> None:
        nav = '<nav aria-label="Primary navigation">'
        self.check("html-01", nav + "<a>Home</a><a>Research</a></nav>", False)
        self.check("html-01", nav + '</nav><a href="/">Home</a><a href="/r">Research</a>', False)
        self.check("html-02", '<label aria-label="Email address">Email address</label><input type=email>', False)
        self.check("html-02", '<label for=x>Email address</label><input id=y type=email>', False)
        self.check("html-03", '<button aria-label="Save draft">Delete</button><p>Save draft</p>', False)
        self.check("html-03", '<div aria-label="Save draft"><button aria-label="Delete">Save draft</button></div>', False)
        self.check("html-04", "<main></main><h1>Mission status</h1>", False)
        for attrs in ("hidden", "aria-hidden=true", 'style="display: none"'):
            self.check("html-04", f"<main {attrs}><h1>Mission status</h1></main>", False)
        self.check("html-04", "<main><h1><script>Mission status</script></h1></main>", False)
        self.check("html-05", "<ul><li>Orbit Power Radio</li></ul>", False)

    def test_css_declarations_belong_to_the_right_rule(self) -> None:
        self.check("css-01", ".card{border:11px solid; border-radius:112px}", False)
        self.check("css-01", ".card{border:1px solid transparent; border-radius:12px}", False)
        self.check("css-01", ".card{border:1px solid red; border-radius:12px}.card{border:none}", False)
        self.check("css-02", ".sr-only{position:absolute;width:1px;clip:rect(0,0,0,0);display:none}", False)
        self.check("css-02", ".sr-only{position:absolute;width:1px;height:1px;clip-path:inset(50%)}", True)
        self.check("css-03", "@media (max-width:600px){.other{color:red}}.columns{grid-template-columns:1fr}", False)
        self.check("css-03", "@media (max-width:1600px){.columns{grid-template-columns:1fr}}", False)
        self.check("css-03", "@media (width < 600px){.columns{display:grid;grid-template-columns:1fr}}", True)
        self.check("css-04", "mybutton:focus-visible{outline:12px solid}", False)
        self.check("css-05", ".toolbar{display:flex;gap:8px;flex-direction:column}", False)
        self.check("css-05", ".toolbar{display:flex;gap:18px}", False)
        self.check("css-05", ".toolbar{display:flex;gap:8px}/* .toolbar{display:none} */", True)
