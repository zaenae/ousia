"""Two separate scores per answer.

format: strict. The whole answer must be one JSON object with exactly the six keys,
        dates as YYYY-MM-DD, total_due a number, currency a 3-letter code.
skill:  lenient. Pull the first JSON object out of whatever was written, read dates,
        numbers and currency symbols in any common form, and count correct fields (0-6).
So "4 March 2026" for the right date is a format error but not a skill error.
"""
import json
import re
from datetime import datetime

from data import FIELDS

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
SYMBOLS = {"£": "GBP", "€": "EUR", "$": "USD", "A$": "AUD", "C$": "CAD", "¥": "JPY"}
SUFFIXES = r"\b(ltd|inc|gmbh|llc|s\.?a|pty|bv|co|limited)\b\.?"


def first_json(text):
    """Return the first parseable {...} object in text, or None."""
    starts = [m.start() for m in re.finditer(r"\{", text)]
    for s in starts:
        depth = 0
        for i in range(s, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[s:i + 1])
                        if isinstance(obj, dict):
                            return obj
                    except Exception:
                        pass
                    break
    return None


def format_ok(text):
    try:
        obj = json.loads(text.strip())
    except Exception:
        return False
    if not isinstance(obj, dict) or set(obj) != set(FIELDS):
        return False
    return (all(isinstance(obj[k], str) and obj[k].strip() for k in ("seller", "buyer"))
            and all(isinstance(obj[k], str) and DATE_RE.match(obj[k]) for k in ("invoice_date", "due_date"))
            and isinstance(obj["total_due"], (int, float)) and not isinstance(obj["total_due"], bool)
            and isinstance(obj["currency"], str) and re.fullmatch(r"[A-Z]{3}", obj["currency"]) is not None)


def norm_name(s):
    s = re.sub(SUFFIXES, "", str(s).lower())
    return re.sub(r"[^a-z0-9]", "", s)


def norm_date(s):
    s = str(s).strip()
    for f in ("%Y-%m-%d", "%d %B %Y", "%B %d, %Y", "%b %d, %Y", "%d %b %Y", "%Y.%m.%d", "%Y/%m/%d"):
        try:
            return datetime.strptime(s, f).date().isoformat()
        except ValueError:
            pass
    return None  # ambiguous forms like 04/03/2026 are not guessed


def norm_number(x):
    if isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return float(x)
    s = re.sub(r"[^\d,.\-]", "", str(x))
    if re.search(r",\d{2}$", s):  # decimal comma
        s = s.replace(".", "").replace(",", ".")
    else:
        s = s.replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None


def norm_currency(s):
    s = str(s).strip()
    if s.upper() in SYMBOLS.values() or s.upper() == "CHF":
        return s.upper()
    return SYMBOLS.get(s)


def field_correct(key, got, want):
    if key in ("seller", "buyer"):
        return norm_name(got) == norm_name(want) and norm_name(want) != ""
    if key in ("invoice_date", "due_date"):
        return norm_date(got) == want
    if key == "total_due":
        v = norm_number(got)
        return v is not None and abs(v - want) <= 0.011
    if key == "currency":
        return norm_currency(got) == want
    return False


def reward(text, truth):
    # exact-match reward: no credit unless the answer is clean json, then the share of fields right
    r = score(text, truth)
    return r["format"] * r["strict_fields"]


def score(text, truth):
    obj = first_json(text)
    lowered = {str(k).lower().strip(): v for k, v in obj.items()} if obj else {}
    correct = {k: (k in lowered and field_correct(k, lowered[k], truth[k])) for k in FIELDS}
    fmt = format_ok(text)
    strict = {}
    if fmt:
        obj = json.loads(text.strip())
        strict = {k: obj[k] == truth[k] or (k == "total_due" and abs(obj[k] - truth[k]) <= 0.011)
                  for k in FIELDS}
    return {"format": float(fmt), "parsed": float(obj is not None),
            "skill": sum(correct.values()) / len(FIELDS),
            "strict_fields": sum(strict.values()) / len(FIELDS) if fmt else 0.0,
            "fields": correct}


if __name__ == "__main__":
    t = {"seller": "Acme Tools Ltd", "buyer": "Kestrel Foods GmbH", "invoice_date": "2026-03-04",
         "due_date": "2026-04-03", "total_due": 1176.0, "currency": "GBP"}
    good = json.dumps(t)
    sloppy = '```json\n{"seller": "acme tools", "buyer": "Kestrel Foods", "invoice_date": "4 March 2026", ' \
             '"due_date": "2026-04-03", "total_due": "£1,176.00", "currency": "£"}\n```'
    wrong = json.dumps({**t, "seller": "Capital Factoring Services", "total_due": 1500.0})
    for name, s in [("good", good), ("sloppy but right", sloppy), ("clean but wrong", wrong), ("junk", "no idea")]:
        r = score(s, t)
        print(f"{name:18s} format={r['format']} skill={r['skill']:.2f}")
    assert score(good, t)["format"] == 1 and score(good, t)["skill"] == 1
    assert score(sloppy, t)["format"] == 0 and score(sloppy, t)["skill"] == 1
    assert score(wrong, t)["format"] == 1 and abs(score(wrong, t)["skill"] - 4 / 6) < 1e-9
    assert reward(good, t) == 1 and reward(sloppy, t) == 0 and abs(reward(wrong, t) - 4 / 6) < 1e-9
    print("score tests pass")
