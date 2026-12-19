"""NLI-only control with as many pairs as masked NLI (Table 3, "NLI only, 93 random pairs"):
shuffle the NLI pairs with seed 0 and keep the first 93. Run after gemma4_pool_pairs.py."""
import json, os, random
D = "rl_preference_data_gemma4_shared"
p = json.load(open(f"{D}/nli/preference_pairs.json"))
random.Random(0).shuffle(p)
os.makedirs(f"{D}/nli_n93", exist_ok=True)
json.dump(p[:93], open(f"{D}/nli_n93/preference_pairs.json", "w"), ensure_ascii=False, indent=1)
print("nli_n93", len(p[:93]), "pairs")
