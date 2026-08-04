from pathlib import Path

parts = [
    "data/banglaeval_v0_legalrag.jsonl",
    "data/banglaeval_refusal_v0.jsonl",
    "data/banglaeval_v0.jsonl",
]

lines = []
for path in parts:
    kept = [
        line
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("//") and '"ref-00' not in line
    ]
    print(f"{path}: {len(kept)} items")
    lines.extend(kept)

Path("data/all.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"wrote data/all.jsonl ({len(lines)} items)")