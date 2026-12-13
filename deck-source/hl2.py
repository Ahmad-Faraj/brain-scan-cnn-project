import html
from pygments.lexers import PythonLexer
from pygments.token import Keyword, Name, String, Number, Comment, Operator, Punctuation, Text

LEX = PythonLexer()


def classify(toks):
    out, depth = [], 0
    for i, (t, v) in enumerate(toks):
        if t in Punctuation:
            depth += v.count("(") + v.count("[") + v.count("{") - v.count(")") - v.count("]") - v.count("}")
        nxt = next((w for _, w in toks[i + 1:] if w.strip()), "")
        cls = None
        if t in Comment: cls = "c"
        elif t in String: cls = "s"
        elif t in Number: cls = "n"
        elif t in Keyword or t in Operator.Word or t in Name.Builtin.Pseudo: cls = "k"
        elif t in Name.Function or t in Name.Class: cls = "f"
        elif t in Name.Builtin: cls = "b"
        elif t in Name and nxt == "(": cls = "call"
        elif t in Name and nxt == "=" and depth > 0: cls = "p"
        out.append((cls, v))
    return out


def merge(parts):
    res = []
    for cls, v in parts:
        if res and res[-1][0] == cls:
            res[-1] = (cls, res[-1][1] + v)
        elif res and cls is None and not v.strip() and res[-1][0] in ("s", "c"):
            res.append((None, v))
        else:
            res.append((cls, v))
    return res


DROP = ["p", "call", "n", "b"]


def hl(code, cap=85):
    code = code.strip("\n")
    toks = list(LEX.get_tokens(code))
    parts = merge(classify(toks))
    drop = []
    while True:
        marks = sum(1 for c, _ in parts if c and c not in drop)
        if marks <= cap or len(drop) == len(DROP):
            break
        drop.append(DROP[len(drop)])
    assert marks <= cap, marks
    out = []
    for c, v in parts:
        e = html.escape(v, quote=False)
        out.append(f'<span class="{c}">{e}</span>' if c and c not in drop else e)
    return "".join(out).rstrip("\n"), drop
