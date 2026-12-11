import json
from engine.providers import describe
json.dump(describe(), open("providers.json", "w"), indent=1)
print("wrote providers.json")
