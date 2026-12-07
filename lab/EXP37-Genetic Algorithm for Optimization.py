import random

population = [random.randint(0, 31) for _ in range(10)]

for _ in range(20):
    population.sort(key=lambda x: x*x, reverse=True)
    parents = population[:5]
    population = parents + [
        max(0, min(31, random.choice(parents) + random.randint(-2, 2)))
        for _ in range(5)
    ]

best = max(population, key=lambda x: x*x)
print("Best Solution:", best)
print("Maximum Value:", best*best)