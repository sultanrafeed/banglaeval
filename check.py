from collections import Counter

from banglaeval.schema import load_items

items = load_items("data/all.jsonl")
print(len(items), Counter(i.track for i in items))