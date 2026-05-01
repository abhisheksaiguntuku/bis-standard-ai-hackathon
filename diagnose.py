import json, re

def normalize_std(s):
    return str(s).replace(" ", "").lower()

with open("data/public_test_set.json") as f:
    test = json.load(f)
with open("data/public_results.json") as f:
    results = json.load(f)

results_by_id = {r["id"]: r for r in results}

for item in test:
    qid = item["id"]
    expected = [normalize_std(e) for e in item["expected_standards"]]
    retrieved = [normalize_std(r) for r in results_by_id[qid]["retrieved_standards"]]
    
    hit3 = any(e in retrieved[:3] for e in expected)
    rank = None
    for i, r in enumerate(retrieved[:5], 1):
        if r in expected:
            rank = i
            break
    
    print(f"{qid}: expected={item['expected_standards']}")
    print(f"       retrieved={results_by_id[qid]['retrieved_standards']}")
    print(f"       Hit@3={hit3}, Rank={rank}, MRR={1/rank if rank else 0:.2f}")
    print()
