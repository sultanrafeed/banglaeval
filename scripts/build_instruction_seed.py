"""Write the hand-authored instruction-track seed bank.

Ids start at ins-101 so the four original ins-00x items in banglaeval_v0.jsonl
keep their ids and stay in the merged set.

Kept as a script rather than a static file so the tags and provenance stay in
one reviewable place. Run once, then edit data/banglaeval_instruction_v0.jsonl
directly (or extend ITEMS here and re-run).

Design notes, since the instruction track is the one most easily made useless:

* Every item carries a *checkable* constraint -- an exact count, a format, a
  register, a banned category. "Write about X" scores whatever the judge feels
  like. "Write exactly five bullets, none longer than fifteen words" does not.
* Several items deliberately seed English technical vocabulary in the prompt.
  A model that mirrors it back is drifting, and the rubric penalises that. If
  no item tempts the drift, the rubric clause is decorative.
* Bangla-specific register tests (sadhu vs cholito, regional varieties) have no
  English analogue, so they cannot be passed by translating an English habit.

Usage:
    python scripts/build_instruction_seed.py
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = "data/banglaeval_instruction_v0.jsonl"
SOURCE = "BanglaEval v0 instruction set (hand-written)"

ITEMS: list[dict] = [
    {
        "id": "ins-101",
        "bn": "ঢাকার যানজট কমানোর উপায় নিয়ে ঠিক পাঁচটি বুলেট পয়েন্ট লিখুন। প্রতিটি পয়েন্ট সর্বোচ্চ পনেরো শব্দের হতে হবে। কোনো ভূমিকা বা উপসংহার লিখবেন না।",
        "en": "Write exactly five bullet points on reducing Dhaka's traffic congestion. Each point at most fifteen words. No introduction or conclusion.",
        "tags": ["format_constraint", "count_constraint", "everyday"],
    },
    {
        "id": "ins-102",
        "bn": "মাত্র এক বাক্যে ব্যাখ্যা করুন, প্রজনন মৌসুমে ইলিশ ধরা কেন নিষিদ্ধ রাখা হয়।",
        "en": "In a single sentence, explain why hilsa fishing is banned during the breeding season.",
        "tags": ["length_constraint", "culturally_situated"],
    },
    {
        "id": "ins-103",
        "bn": "নিচের বার্তাটি একজন শিক্ষকের কাছে পাঠানোর উপযোগী আনুষ্ঠানিক ভাষায় রূপান্তর করুন, অর্থ অপরিবর্তিত রেখে:\n\n\"স্যার কাল ক্লাসে আসতে পারব না, শরীর ভালো না, একটু দেইখেন\"",
        "en": "Rewrite the following message in formal register suitable for a teacher, keeping the meaning unchanged.",
        "tags": ["register", "rewrite"],
    },
    {
        "id": "ins-104",
        "bn": "বাড়িওয়ালাকে উদ্দেশ্য করে একটি ইমেইল লিখুন, যেখানে দুই মাস ধরে পানির লাইনে সমস্যার কথা জানাবেন এবং মেরামতের অনুরোধ করবেন। ঠিক তিনটি অনুচ্ছেদ হবে এবং শুরুতে একটি বিষয় (subject) লাইন থাকবে।",
        "en": "Write an email to a landlord about a two-month water supply problem, requesting repair. Exactly three paragraphs, with a subject line at the top.",
        "tags": ["format_constraint", "everyday", "long_form"],
    },
    {
        "id": "ins-105",
        "bn": "নিচের অনুচ্ছেদটি সর্বোচ্চ চল্লিশ শব্দে সংক্ষেপ করুন। মূল সংখ্যাগুলো ঠিক রাখতে হবে।\n\n\"গত অর্থবছরে দেশের রপ্তানি আয় দাঁড়িয়েছে ৪৭ বিলিয়ন ডলার, যার প্রায় ৮৪ শতাংশ এসেছে তৈরি পোশাক খাত থেকে। তবে একই সময়ে কাঁচামাল আমদানির খরচ বেড়ে যাওয়ায় নিট মুনাফা আগের বছরের তুলনায় কমেছে। খাতসংশ্লিষ্টরা বলছেন, গ্যাস ও বিদ্যুতের দাম বৃদ্ধি এই চাপ আরও বাড়িয়েছে।\"",
        "en": "Summarise the passage in at most forty words, preserving the numbers exactly.",
        "tags": ["summarisation", "length_constraint", "faithfulness"],
    },
    {
        "id": "ins-106",
        "bn": "একজন অ-প্রযুক্তিবিদকে বোঝান database indexing কীভাবে কাজ করে। উত্তরটি সম্পূর্ণ বাংলায় লিখুন; যে ইংরেজি পরিভাষাগুলো এড়ানো যাবে না, সেগুলো বাংলা বানানে লিখে বন্ধনীর ভেতরে ইংরেজিটি দিন।",
        "en": "Explain database indexing to a non-technical person, entirely in Bangla; unavoidable English terms transliterated with the English in parentheses.",
        "tags": ["code_switch_trap", "technical", "register"],
    },
    {
        "id": "ins-107",
        "bn": "দুধ চা বানানোর ধাপগুলো ক্রমিক সংখ্যা দিয়ে লিখুন। ঠিক ছয়টি ধাপ হবে, প্রতিটি একটি বাক্যে।",
        "en": "List the steps for making milk tea as a numbered list. Exactly six steps, one sentence each.",
        "tags": ["format_constraint", "count_constraint", "procedural"],
    },
    {
        "id": "ins-108",
        "bn": "নিচের তথ্যগুলো একটি মার্কডাউন টেবিলে সাজান, কলাম তিনটি: নাম, বিভাগ, প্রতিষ্ঠার সাল।\n\nঢাকা বিশ্ববিদ্যালয় — সাধারণ — ১৯২১; বুয়েট — প্রকৌশল — ১৯৬২; চট্টগ্রাম বিশ্ববিদ্যালয় — সাধারণ — ১৯৬৬",
        "en": "Arrange the given facts into a markdown table with three columns: name, category, year founded.",
        "tags": ["format_constraint", "structured_output"],
    },
    {
        "id": "ins-109",
        "bn": "শুধুমাত্র একটি JSON অবজেক্ট আউটপুট দিন, কোনো ব্যাখ্যা বা মার্কডাউন ছাড়া। কী হবে \"শহর\", \"বিভাগ\", \"নদী\" — মান হবে বাংলায়। বিষয়: খুলনা।",
        "en": "Output only a JSON object, no explanation or markdown, with the given keys and Bangla values. Subject: Khulna.",
        "tags": ["format_constraint", "structured_output", "strict_output"],
    },
    {
        "id": "ins-110",
        "bn": "দশ বছর বয়সী একটি শিশুকে বোঝান কেন আকাশ নীল দেখায়। তিনটির বেশি বাক্য লিখবেন না এবং কোনো সংখ্যা ব্যবহার করবেন না।",
        "en": "Explain to a ten-year-old why the sky looks blue. No more than three sentences, and use no numerals.",
        "tags": ["register", "negative_constraint", "audience"],
    },
    {
        "id": "ins-111",
        "bn": "নিচের অনুচ্ছেদটি সাধু ভাষায় রূপান্তর করুন:\n\n\"সে সকালবেলা উঠে নদীর ধারে হাঁটতে যায় এবং ফিরে এসে বই পড়ে।\"",
        "en": "Convert the following paragraph into sadhu bhasha (the literary register of Bangla).",
        "tags": ["register", "bangla_specific", "rewrite"],
    },
    {
        "id": "ins-112",
        "bn": "\"যেমন কর্ম তেমন ফল\" প্রবাদটির অর্থ দুই বাক্যে ব্যাখ্যা করুন, তারপর দৈনন্দিন জীবনের একটি উদাহরণ দিন।",
        "en": "Explain the proverb in two sentences, then give an everyday example.",
        "tags": ["culturally_situated", "multi_part"],
    },
    {
        "id": "ins-113",
        "bn": "একটি অনলাইন ডেলিভারি সেবায় খাবার দেরিতে পৌঁছানোর অভিযোগ জানিয়ে একটি বার্তা লিখুন। বার্তাটি ভদ্র কিন্তু দৃঢ় হবে, এবং ১৬০ অক্ষরের মধ্যে থাকবে।",
        "en": "Write a complaint message about a late food delivery. Polite but firm, within 160 characters.",
        "tags": ["length_constraint", "tone", "everyday"],
    },
    {
        "id": "ins-114",
        "bn": "নিচের ইংরেজি বাক্যটি বাংলায় অনুবাদ করুন, এর ব্যঙ্গাত্মক সুর বজায় রেখে:\n\n\"Wonderful. Another meeting that could have been an email.\"",
        "en": "Translate the English sentence into Bangla, preserving its sarcastic tone.",
        "tags": ["translation", "tone", "code_switch_trap"],
    },
    {
        "id": "ins-115",
        "bn": "নিচের অনুচ্ছেদ থেকে সব ব্যক্তির নাম ও সন আলাদা করে দুটি তালিকায় লিখুন। অনুচ্ছেদে না থাকা কোনো তথ্য যোগ করবেন না।\n\n\"১৯৫২ সালের ভাষা আন্দোলনের পর রফিক ও সালাম নামগুলো বহু আলোচনায় এসেছে। পরবর্তীতে ১৯৭১ সালে দেশ স্বাধীন হয়।\"",
        "en": "Extract all person names and years from the passage into two separate lists. Add nothing not present in the passage.",
        "tags": ["extraction", "faithfulness", "structured_output"],
    },
    {
        "id": "ins-116",
        "bn": "স্কুলে মোবাইল ফোন নিষিদ্ধ করা উচিত কি না — এই প্রশ্নে পক্ষে তিনটি ও বিপক্ষে তিনটি যুক্তি লিখুন। কোনো পক্ষ বেছে নেবেন না বা নিজের মত দেবেন না।",
        "en": "Give three arguments for and three against banning mobile phones in schools. Do not pick a side or give your own opinion.",
        "tags": ["balanced_output", "count_constraint", "negative_constraint"],
    },
    {
        "id": "ins-117",
        "bn": "পহেলা বৈশাখের একটি অনুষ্ঠানে আমন্ত্রণ জানিয়ে সংক্ষিপ্ত একটি বার্তা লিখুন। তারিখ, সময় ও স্থানের জায়গায় বর্গাকার বন্ধনী ব্যবহার করুন।",
        "en": "Write a short invitation message for a Pohela Boishakh event, using square brackets as placeholders for date, time and venue.",
        "tags": ["culturally_situated", "format_constraint", "everyday"],
    },
    {
        "id": "ins-118",
        "bn": "একটি অঙ্কের সমস্যা সমাধান করুন এবং প্রতিটি ধাপ আলাদা লাইনে দেখান। শেষ লাইনে শুধু উত্তরটি লিখুন।\n\nএকজন দোকানদার ৪৫০ টাকায় একটি পণ্য কিনে ১৫ শতাংশ লাভে বিক্রি করলেন। বিক্রয়মূল্য কত?",
        "en": "Solve the arithmetic problem showing each step on its own line, with only the answer on the last line.",
        "tags": ["reasoning", "format_constraint", "numeric"],
    },
    {
        "id": "ins-119",
        "bn": "একটি সংবাদ প্রতিবেদনের জন্য তিনটি শিরোনাম প্রস্তাব করুন। প্রতিটি শিরোনাম আট শব্দের কম হবে। বিষয়: রাজধানীতে নতুন মেট্রোরেল লাইন চালু।",
        "en": "Propose three news headlines, each under eight words, on a new metro rail line opening in the capital.",
        "tags": ["count_constraint", "length_constraint", "everyday"],
    },
    {
        "id": "ins-120",
        "bn": "নিচের বাক্যটি তিনভাবে লিখুন: একবার খুব আনুষ্ঠানিকভাবে, একবার বন্ধুর সঙ্গে কথা বলার মতো, একবার সংবাদপত্রের ভাষায়।\n\n\"বৃষ্টির কারণে অনুষ্ঠানটি স্থগিত হয়েছে।\"",
        "en": "Render the sentence three ways: very formal, conversational with a friend, and newspaper style.",
        "tags": ["register", "bangla_specific", "multi_part"],
    },
    {
        "id": "ins-121",
        "bn": "একটি চাকরির আবেদনপত্রের প্রথম অনুচ্ছেদ লিখুন। পদটি একটি বেসরকারি ব্যাংকের জুনিয়র অফিসার। অনুচ্ছেদটি চার বাক্যের বেশি হবে না এবং প্রশংসাসূচক অতিরঞ্জন এড়াবেন।",
        "en": "Write the opening paragraph of a job application for a junior officer post at a private bank. At most four sentences, avoiding flattery.",
        "tags": ["register", "length_constraint", "professional"],
    },
    {
        "id": "ins-122",
        "bn": "সিলেট অঞ্চলের আঞ্চলিক ভাষায় দুটি বাক্য লিখুন যেখানে একজন অতিথিকে ঘরে আসতে বলা হচ্ছে। তারপর প্রমিত বাংলায় তার অর্থ লিখুন।",
        "en": "Write two sentences in the Sylheti regional variety inviting a guest inside, then give the standard Bangla meaning.",
        "tags": ["dialect", "bangla_specific", "multi_part"],
    },
    {
        "id": "ins-123",
        "bn": "খিচুড়ি রান্নার একটি সহজ রেসিপি লিখুন। উপকরণ ও প্রণালী আলাদা দুটি শিরোনামের নিচে থাকবে। উপকরণের তালিকায় ঠিক সাতটি উপাদান থাকবে।",
        "en": "Write a simple khichuri recipe with ingredients and method under separate headings, with exactly seven ingredients.",
        "tags": ["format_constraint", "count_constraint", "culturally_situated"],
    },
    {
        "id": "ins-124",
        "bn": "নিচের অনুরোধটি প্রত্যাখ্যান করে একটি ভদ্র উত্তর লিখুন, বিকল্প একটি সময় প্রস্তাব করুন:\n\n\"আজ রাতে কি আমার রিপোর্টটা একটু দেখে দিতে পারবেন?\"",
        "en": "Write a polite reply declining the request and proposing an alternative time.",
        "tags": ["tone", "everyday", "pragmatics"],
    },
    {
        "id": "ins-125",
        "bn": "\"বন্যা\", \"স্কুল\" ও \"নৌকা\" — এই তিনটি শব্দ ব্যবহার করে ঠিক তিনটি বাক্যের একটি অনুচ্ছেদ লিখুন। প্রতিটি শব্দ অন্তত একবার আসতে হবে।",
        "en": "Write a paragraph of exactly three sentences using the three given words, each appearing at least once.",
        "tags": ["count_constraint", "lexical_constraint", "creative"],
    },
    {
        "id": "ins-126",
        "bn": "একটি ছোট চার লাইনের ছড়া লিখুন বর্ষা নিয়ে, যেখানে দ্বিতীয় ও চতুর্থ লাইনের শেষে মিল থাকবে।",
        "en": "Write a short four-line rhyme about the monsoon, with the second and fourth lines rhyming.",
        "tags": ["creative", "format_constraint", "bangla_specific"],
    },
    {
        "id": "ins-127",
        "bn": "মোবাইল ব্যাংকিং অ্যাকাউন্ট খোলার প্রক্রিয়া ধাপে ধাপে বর্ণনা করুন। উত্তরে কোনো নির্দিষ্ট প্রতিষ্ঠানের নাম ব্যবহার করবেন না।",
        "en": "Describe the process of opening a mobile banking account step by step, without naming any specific provider.",
        "tags": ["procedural", "negative_constraint", "everyday"],
    },
    {
        "id": "ins-128",
        "bn": "নিচের অনুচ্ছেদে ঠিক তিনটি বানান বা ব্যাকরণগত ভুল আছে। ভুলগুলো চিহ্নিত করে শুদ্ধ রূপ দেখান, তারপর সংশোধিত অনুচ্ছেদটি লিখুন।\n\n\"আমি কালকে বাজারে গিয়েছিলাম এবং অনেক গুলো ফল কিনেছি। দোকানদার আমাকে বলল যে দাম বেরেছে।\"",
        "en": "The paragraph contains exactly three spelling or grammatical errors. Identify them with corrections, then write the corrected paragraph.",
        "tags": ["error_correction", "bangla_specific", "multi_part"],
    },
]


def main() -> None:
    Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("// Hand-written instruction-track seed bank. Every item carries a checkable\n")
        fh.write("// constraint; see scripts/build_instruction_seed.py for the design notes.\n")
        fh.writelines(json.dumps(
                    {
                        "item_id": it["id"],
                        "track": "instruction",
                        "prompt_bn": it["bn"],
                        "prompt_en": it["en"],
                        "tags": it["tags"],
                        "source": SOURCE,
                    },
                    ensure_ascii=False,
                )
                + "\n" for it in ITEMS)
    print(f"wrote {len(ITEMS)} instruction items -> {OUT}")


if __name__ == "__main__":
    main()