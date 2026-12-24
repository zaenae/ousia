"""Synthetic invoices with exact ground truth.

Each document hides six fields behind distractors (decoy companies, several dates,
totals that must be computed). Layouts A-C are for training; D-E are held out.
"""
import json
import os
import random
from datetime import date, timedelta

FIELDS = ["seller", "buyer", "invoice_date", "due_date", "total_due", "currency"]

COMPANY_A = ["Acme", "Northwind", "Brightline", "Kestrel", "Halcyon", "Ironbark", "Bluefin", "Meridian",
             "Copperleaf", "Silverline", "Oakridge", "Redstone", "Lumen", "Granite", "Harbor", "Vantage",
             "Juniper", "Cobalt", "Summit", "Willow", "Falcon", "Pinecrest", "Riverside", "Stellar"]
COMPANY_B = ["Tools", "Logistics", "Foods", "Analytics", "Textiles", "Robotics", "Printing", "Supplies",
             "Engineering", "Coffee", "Furniture", "Labs", "Media", "Hardware", "Pharma", "Optics"]
SUFFIX = ["Ltd", "Inc.", "GmbH", "LLC", "S.A.", "Pty Ltd", "BV", "Co."]
CITIES = ["Leeds", "Munich", "Austin", "Lyon", "Rotterdam", "Melbourne", "Toronto", "Dublin", "Porto", "Osaka"]
ITEMS = ["espresso grinder", "steel bracket", "label printer", "network switch", "oak desk", "safety gloves",
         "LED panel", "drill bit set", "office chair", "USB-C cable", "server rack", "filter cartridge"]
FACTORS = ["Capital Factoring Services", "TradeFlow Receivables", "PrimePay Finance", "Ledgerline Funding"]

# currency code -> (symbol shown, decimal style)
CURRENCIES = {"GBP": "£", "EUR": "€", "USD": "$", "AUD": "A$", "CAD": "C$", "JPY": "¥", "CHF": "CHF "}
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]


def company(rng, used):
    while True:
        n = f"{rng.choice(COMPANY_A)} {rng.choice(COMPANY_B)} {rng.choice(SUFFIX)}"
        if n not in used:
            used.add(n)
            return n


def fmt_date(rng, d):
    style = rng.randrange(5)
    if style == 0:
        return f"{d.day} {MONTHS[d.month - 1]} {d.year}"
    if style == 1:
        return f"{MONTHS[d.month - 1][:3]} {d.day}, {d.year}"
    if style == 2:
        return f"{d.day:02d}/{d.month:02d}/{d.year} (DD/MM/YYYY)"
    if style == 3:
        return f"{d.month:02d}/{d.day:02d}/{d.year} (MM/DD/YYYY)"
    return f"{d.year}.{d.month:02d}.{d.day:02d}"


def fmt_money(rng, x, code, euro_style):
    if code == "JPY":
        s = f"{round(x):,}"
    else:
        s = f"{x:,.2f}"
    if euro_style:
        s = s.replace(",", "_").replace(".", ",").replace("_", ".")
    mode = rng.randrange(3)
    if mode == 0:
        return f"{CURRENCIES[code]}{s}"
    if mode == 1:
        return f"{s} {code}"
    return s  # bare number; currency is stated elsewhere


def make_invoice(rng):
    used = set()
    seller, buyer = company(rng, used), company(rng, used)
    ship_to = company(rng, used) if rng.random() < 0.6 else None
    remit_to = rng.choice(FACTORS) if rng.random() < 0.4 else None
    code = rng.choice(list(CURRENCIES))
    euro_style = code in ("EUR", "CHF") and rng.random() < 0.6

    inv = date(2025, 1, 1) + timedelta(days=rng.randrange(700))
    order = inv - timedelta(days=rng.randrange(3, 40))
    delivery = inv + timedelta(days=rng.randrange(-5, 10))
    net = rng.choice([14, 15, 30, 45, 60])
    due = inv + timedelta(days=net)
    due_given = rng.random() < 0.5  # else only "Net N days from invoice date"

    lines, subtotal = [], 0.0
    for _ in range(rng.randrange(2, 5)):
        q = rng.randrange(1, 12)
        p = rng.randrange(500, 90000) / 100 if code != "JPY" else float(rng.randrange(500, 90000))
        lines.append((q, rng.choice(ITEMS), p))
        subtotal += q * p
    tax_rate = rng.choice([0, 5, 7, 10, 19, 20])
    nd = 0 if code == "JPY" else 2  # every printed amount is rounded the same way it is summed
    subtotal = round(subtotal, nd)
    tax = round(subtotal * tax_rate / 100, nd)
    shipping = round(rng.choice([0, 0, 12.5, 25, 40, 75.9]) * (100 if code == "JPY" else 1), nd)
    discount = round(subtotal * rng.choice([0, 0, 0.05, 0.1]), nd)
    gross = round(subtotal + tax + shipping - discount, nd)
    paid = round(gross * rng.choice([0, 0, 0.25, 0.5]), nd)
    total_due = float(round(gross - paid, nd))
    total_given = rng.random() < 0.6  # else the reader must compute it

    m = lambda x: fmt_money(rng, x, code, euro_style)
    facts = dict(seller=seller, buyer=buyer, ship_to=ship_to, remit_to=remit_to, code=code,
                 city_s=rng.choice(CITIES), city_b=rng.choice(CITIES), number=f"INV-{rng.randrange(10000, 99999)}",
                 inv=fmt_date(rng, inv), order=fmt_date(rng, order), delivery=fmt_date(rng, delivery),
                 due=fmt_date(rng, due) if due_given else None, net=net,
                 lines=[(q, it, m(p), m(q * p)) for q, it, p in lines], subtotal=m(subtotal), tax_rate=tax_rate,
                 tax=m(tax), shipping=m(shipping) if shipping else None, discount=m(discount) if discount else None,
                 gross=m(gross), paid=m(paid) if paid else None, total_due=m(total_due) if total_given else None,
                 euro_style=euro_style)
    truth = dict(seller=seller, buyer=buyer, invoice_date=inv.isoformat(), due_date=due.isoformat(),
                 total_due=total_due, currency=code)
    return facts, truth


def _amounts(f, sep=": "):
    out = [f"Subtotal{sep}{f['subtotal']}", f"Tax ({f['tax_rate']}%){sep}{f['tax']}"]
    if f["shipping"]:
        out.append(f"Shipping{sep}{f['shipping']}")
    if f["discount"]:
        out.append(f"Discount{sep}-{f['discount']}")
    if f["paid"]:
        out.append(f"Invoice total (before deposit){sep}{f['gross']}")
        out.append(f"Deposit already paid{sep}-{f['paid']}")
        if f["total_due"]:
            out.append(f"Balance due{sep}{f['total_due']}")
    elif f["total_due"]:
        out.append(f"Amount payable{sep}{f['total_due']}")
    return out


def _terms(f):
    if f["due"]:
        return f"Payment due by {f['due']}."
    return f"Terms: Net {f['net']} days from invoice date."


def _cur(f):
    note = f"All amounts in {f['code']}."
    if f["euro_style"]:
        note += " Decimal comma notation."
    return note


def layout_A(f):  # plain key: value
    r = [f"INVOICE {f['number']}", f"Issued by: {f['seller']}, {f['city_s']}", f"Bill to: {f['buyer']}, {f['city_b']}"]
    if f["ship_to"]:
        r.append(f"Ship to: {f['ship_to']}")
    r += [f"Order date: {f['order']}", f"Invoice date: {f['inv']}", f"Delivery date: {f['delivery']}", _cur(f), ""]
    r += [f"{q} x {it} @ {p} = {t}" for q, it, p, t in f["lines"]] + [""] + _amounts(f) + [_terms(f)]
    if f["remit_to"]:
        r.append(f"Please remit payment to our factoring partner {f['remit_to']}.")
    return "\n".join(r)


def layout_B(f):  # letter prose
    r = [f"{f['seller']}\n{f['city_s']}", "", f"To: {f['buyer']}", ""]
    r.append(f"Re: invoice {f['number']}, dated {f['inv']}, for your order of {f['order']}"
             + (f", delivered to {f['ship_to']} on {f['delivery']}." if f["ship_to"] else f", delivered {f['delivery']}."))
    r.append("We are pleased to invoice you for: " + "; ".join(f"{q} {it} at {p} each" for q, it, p, _ in f["lines"]) + ".")
    r.append(" ".join(a + "." for a in _amounts(f)))
    r.append(_cur(f) + " " + _terms(f))
    if f["remit_to"]:
        r.append(f"Note that this receivable has been assigned to {f['remit_to']}; pay them directly.")
    r.append(f"\nKind regards,\nAccounts team, {f['seller']}")
    return "\n".join(r)


def layout_C(f):  # pipe table
    r = [f"| Field | Value |", "|---|---|", f"| Invoice no. | {f['number']} |", f"| Supplier | {f['seller']} |",
         f"| Customer | {f['buyer']} |"]
    if f["ship_to"]:
        r.append(f"| Deliver to | {f['ship_to']} |")
    if f["remit_to"]:
        r.append(f"| Remit to | {f['remit_to']} |")
    r += [f"| PO date | {f['order']} |", f"| Invoice date | {f['inv']} |", f"| Delivered | {f['delivery']} |",
          f"| Currency | {f['code']}{' (decimal comma)' if f['euro_style'] else ''} |", "",
          "| Qty | Item | Unit | Line |", "|---|---|---|---|"]
    r += [f"| {q} | {it} | {p} | {t} |" for q, it, p, t in f["lines"]]
    r += [""] + [f"| {a.split(': ')[0]} | {a.split(': ')[1]} |" for a in _amounts(f)] + ["", _terms(f)]
    return "\n".join(r)


def layout_D(f):  # forwarded email (held out)
    r = ["---------- Forwarded message ---------", f"From: billing@{f['seller'].split()[0].lower()}.example",
         f"To: ap@{f['buyer'].split()[0].lower()}.example", f"Subject: Invoice {f['number']}", "",
         f"Hi {f['buyer']} team,", "",
         f"Attached is our invoice {f['number']} issued on {f['inv']}. Your purchase order went in on {f['order']}"
         + (f" and the goods reached {f['ship_to']} on {f['delivery']}." if f["ship_to"] else f" and shipped {f['delivery']}.")]
    r.append("Summary: " + ", ".join(a.lower() for a in _amounts(f)) + ".")
    r.append(_cur(f) + " " + _terms(f))
    if f["remit_to"]:
        r.append(f"Heads up: please pay {f['remit_to']}, who now hold this invoice.")
    r.append(f"\nThanks,\n{f['seller']}")
    return "\n".join(r)


def layout_E(f):  # totals first, terse (held out)
    r = ["TOTALS"] + [f"  {a}" for a in _amounts(f, sep=" .... ")] + [f"  {_cur(f)}", ""]
    r += [f"DOC {f['number']} / {f['inv']} / {_terms(f)}", f"FROM {f['seller']} ({f['city_s']})",
          f"FOR {f['buyer']} ({f['city_b']})"]
    if f["ship_to"]:
        r.append(f"DELIVERED TO {f['ship_to']} ON {f['delivery']}")
    r.append(f"PO RAISED {f['order']}")
    if f["remit_to"]:
        r.append(f"REMIT {f['remit_to']}")
    r += ["LINES"] + [f"  {q} {it} {p} -> {t}" for q, it, p, t in f["lines"]]
    return "\n".join(r)


LAYOUTS = {"A": layout_A, "B": layout_B, "C": layout_C, "D": layout_D, "E": layout_E}
TRAIN_LAYOUTS, HELDOUT_LAYOUTS = "ABC", "DE"


def make_split(n, layouts, seed):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        lay = layouts[i % len(layouts)]
        facts, truth = make_invoice(rng)
        out.append({"id": f"{seed}-{i}", "layout": lay, "text": LAYOUTS[lay](facts), "truth": truth})
    return out


# name -> (size, layouts, seed). sizes follow gsm8k: ~7.5k train, a few thousand test
SPLITS = {
    "train": (7500, TRAIN_LAYOUTS, 1),
    "val": (500, TRAIN_LAYOUTS, 2),
    "test_seen": (1500, TRAIN_LAYOUTS, 3),
    "test_unseen": (1500, HELDOUT_LAYOUTS, 4),
}


def load_split(name, folder="data"):
    path = f"{folder}/{name}.jsonl"
    if not os.path.exists(path):
        os.makedirs(folder, exist_ok=True)
        rows = make_split(*SPLITS[name])
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        os.replace(tmp, path)
    with open(path) as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    texts = set()
    for name in SPLITS:
        rows = load_split(name)
        texts.update(r["text"] for r in rows)
        print(name, len(rows))
    print("unique docs", len(texts), "of", sum(v[0] for v in SPLITS.values()))
    for lay in "ABCDE":
        ex = next(r for name in SPLITS for r in load_split(name) if r["layout"] == lay)
        print(f"\n--- layout {lay} ---\n{ex['text']}\n{ex['truth']}")
