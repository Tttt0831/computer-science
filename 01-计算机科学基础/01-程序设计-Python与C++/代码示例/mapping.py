scores = {"Lin": 80, "Mei": 95}
scores["Lin"] = 85
print(scores["Lin"], scores.get("Bo", 0))
print("Bo" in scores)
for name, score in scores.items():
    print(name, score)
names = {"Lin", "Mei", "Lin"}
print(len(names), "Lin" in names)
print(sorted(names & {"Mei", "Bo"}))
