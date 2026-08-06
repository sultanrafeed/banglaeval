import json

with open("runs/responses.jsonl", encoding="utf-8") as fh:
    for line in fh:
        r = json.loads(line)
        print(f"\n=== {r['item_id']} | {r['model_id']} | {r['latency_s']}s ===")
        print(r["text"][:600])