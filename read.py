import json

for line in open("runs/responses.jsonl", encoding="utf-8"):
    r = json.loads(line)
    print(f"\n=== {r['item_id']} | {r['model_id']} | {r['latency_s']}s ===")
    print(r["text"][:600])