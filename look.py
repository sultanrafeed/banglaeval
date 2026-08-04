import json

for line in open("runs/judgements.jsonl", encoding="utf-8"):
    r = json.loads(line)
    print(f"\n[{r['score']}/6] {r['item_id']} — judged by {r['judge_id']}")
    print(f"    {r['rationale']}")