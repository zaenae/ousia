import json

from data import FIELDS

INSTRUCTION = """Read the invoice and reply with only a JSON object with these keys:
seller (company that issued it), buyer (company billed), invoice_date (YYYY-MM-DD),
due_date (YYYY-MM-DD), total_due (amount still owed, a number), currency (ISO code like EUR).

"""


def build_prompt(tok, doc):
    messages = [{"role": "user", "content": INSTRUCTION + doc["text"]}]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def target_text(doc):
    # what a perfect answer looks like, used as the sft label
    return json.dumps({k: doc["truth"][k] for k in FIELDS})
