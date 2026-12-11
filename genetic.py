"""Two-gene genetic search for batch size and hidden activation."""

import math
import random
from statistics import mean


ACTIVATIONS = ("relu", "sigmoid", "tanh")
MIN_BATCH, MAX_BATCH = 16, 1024


def random_batch(rng):
    # Give small and large batches similar coverage on a multiplicative scale.
    return round(2 ** rng.uniform(math.log2(MIN_BATCH), math.log2(MAX_BATCH)))


def choose_parent(population, rng):
    scores = [member["fitness"] for member in population]
    if sum(scores) == 0:
        return rng.choice(population)
    return rng.choices(population, weights=scores, k=1)[0]


def crossover(first, second):
    # Only one cut exists in a two-gene chromosome: (batch | activation).
    return ((first["batch"], second["activation"]),
            (second["batch"], first["activation"]))


def mutate(batch, activation, rate, rng):
    if rng.random() < rate:
        if rng.randrange(2) == 0:
            batch = random_batch(rng)
        else:
            activation = rng.choice([name for name in ACTIVATIONS if name != activation])
    return batch, activation


def run_ga(evaluate, seed=490, population_size=6, generations=5,
           offspring_count=2, mutation_rate=0.3, evaluation_budget=None):
    """Return each population and the best member of the last population.

    An optional budget counts distinct fitness evaluations. If it is reached
    mid-generation, the children produced so far replace that many oldest
    residents. The generation limit also bounds searches with little diversity.
    """
    if population_size < 2 or generations < 1 or not 1 <= offspring_count <= population_size:
        raise ValueError("Use at least 2 individuals, 1 generation, and 1..population_size offspring.")
    if not 0 <= mutation_rate <= 1:
        raise ValueError("mutation_rate must lie in [0, 1]")
    if evaluation_budget is not None:
        space_size = (MAX_BATCH - MIN_BATCH + 1) * len(ACTIVATIONS)
        if not isinstance(evaluation_budget, int) or not population_size <= evaluation_budget <= space_size:
            raise ValueError(f"evaluation_budget must be an integer from {population_size} to {space_size}.")

    rng = random.Random(seed)
    cache = {}
    next_id = 0

    def individual(batch, activation, birth):
        nonlocal next_id
        pair = (batch, activation)
        if pair not in cache:
            score = float(evaluate(batch, activation))
            if not 0 <= score <= 1:
                raise ValueError("Macro-F1 must be a finite value in [0, 1].")
            cache[pair] = score
        member = {"id": next_id, "batch": batch, "activation": activation,
                  "fitness": cache[pair], "birth": birth}
        next_id += 1
        return member

    batches = [MIN_BATCH, MAX_BATCH] + [random_batch(rng) for _ in range(population_size - 2)]
    activations = [ACTIVATIONS[i % len(ACTIVATIONS)] for i in range(population_size)]
    rng.shuffle(activations)
    population = [individual(b, a, 1) for b, a in zip(batches, activations)]
    history = []
    for generation in range(1, generations + 1):
        if generation > 1:
            newborns = []
            while len(newborns) < offspring_count and len(cache) != evaluation_budget:
                first = choose_parent(population, rng)
                second = choose_parent(population, rng)
                for batch, activation in crossover(first, second):
                    batch, activation = mutate(batch, activation, mutation_rate, rng)
                    newborns.append(individual(batch, activation, generation))
                    if len(newborns) == offspring_count or len(cache) == evaluation_budget:
                        break
            # Birth order breaks age ties. The oldest individuals always leave first.
            population = population[len(newborns):] + newborns
        scores = [member["fitness"] for member in population]
        history.append({"generation": generation, "mean_fitness": mean(scores),
                        "best_fitness": max(scores),
                        "population": [dict(member, age=generation - member["birth"])
                                       for member in population]})
        if len(cache) == evaluation_budget:
            break

    if evaluation_budget is not None and len(cache) < evaluation_budget:
        raise RuntimeError(f"GA reached {generations} generations after {len(cache)} distinct "
                           f"evaluations; the requested budget was {evaluation_budget}.")

    best = max(population, key=lambda member: member["fitness"])
    settings = {"seed": seed, "population_size": population_size,
                "generations": generations, "offspring_count": offspring_count,
                "mutation_rate": mutation_rate}
    if evaluation_budget is not None:
        settings["evaluation_budget"] = evaluation_budget
    return {"winner": {key: best[key] for key in ("batch", "activation", "fitness")},
            "generations": history, "unique_evaluations": len(cache), "settings": settings}
