import os
from pathlib import Path

p = Path(".env")
print("cwd:", Path.cwd())
print(".env exists:", p.exists())
if p.exists():
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            print("   line:", repr(line[:20]))

from dotenv import load_dotenv

load_dotenv()
for name in ("GROQ_API_KEY", "HF_TOKEN"):
    v = os.environ.get(name)
    print(f"{name}: {'OK ' + v[:6] if v else 'MISSING'}")