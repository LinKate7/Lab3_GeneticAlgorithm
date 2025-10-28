import random
import math
import time
from copy import deepcopy
import itertools
import os
import sys

import matplotlib.pyplot as plt

try:
    import yaml
    yaml_available = True
except Exception as e:
    yaml_available = False

DEFAULT_YAML_PATH = "./params.yml"

default_params = {
    "n_cities": 9,   
    "pop_size": 200,
    "generations": 400,
    "elite_frac": 0.05,   
    "mutation_rate": 0.02,
    "tournament_size": 5,
    "selection_method": "tournament",
    "do_bruteforce": True,
    "max_bruteforce_cities": 10,
    "random_seed": 42
}

sample_yaml = f"""# GA TSP parameters (YAML)
n_cities: {default_params['n_cities']}
pop_size: {default_params['pop_size']}
generations: {default_params['generations']}
elite_frac: {default_params['elite_frac']}
mutation_rate: {default_params['mutation_rate']}
tournament_size: {default_params['tournament_size']}
selection_method: {default_params['selection_method']}
do_bruteforce: {str(default_params['do_bruteforce']).lower()}
max_bruteforce_cities: {default_params['max_bruteforce_cities']}
random_seed: {default_params['random_seed']}
"""


if not yaml_available:
    print("PyYAML not available in this environment. Saved a sample YAML to", DEFAULT_YAML_PATH)
    print("To use a YAML config, install PyYAML locally with: pip install pyyaml")
    print("Continuing run with default parameters embedded in the script.\n")
    params = default_params.copy()
else:
    with open(DEFAULT_YAML_PATH, "r") as f:
        params = yaml.safe_load(f)
    
    for k, v in default_params.items():
        if k not in params:
            params[k] = v


def euclidean(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

def create_distance_matrix(cities):
    n = len(cities)
    mat = [[0.0]*n for _ in range(n)]
    for i in range(n):
        for j in range(i+1, n):
            d = euclidean(cities[i], cities[j])
            mat[i][j] = d
            mat[j][i] = d
    return mat

def route_distance(route, distmat):
    d = 0.0
    for i in range(len(route)):
        a = route[i]
        b = route[(i+1) % len(route)]
        d += distmat[a][b]
    return d

def create_route(n):
    route = list(range(n))
    random.shuffle(route)
    return route

def initial_population(pop_size, n_cities):
    return [create_route(n_cities) for _ in range(pop_size)]

def rank_population(population, distmat):
    fitness_results = [(i, route_distance(route, distmat)) for i, route in enumerate(population)]
    fitness_results.sort(key=lambda x: x[1])
    return fitness_results

# --- Selection methods ---
def tournament_selection(population, distmat, tournament_size):
    selected_index = None
    best_dist = float('inf')
    for _ in range(tournament_size):
        i = random.randrange(len(population))
        d = route_distance(population[i], distmat)
        if d < best_dist:
            best_dist = d
            selected_index = i
    return deepcopy(population[selected_index])

def roulette_wheel_selection(population, distmat):
    fitness = []
    for route in population:
        d = route_distance(route, distmat)
        fitness.append(1.0 / (d + 1e-9))
    total = sum(fitness)
    if total == 0 or math.isinf(total) or math.isnan(total):
        return deepcopy(random.choice(population))
    probs = [f/total for f in fitness]
    idx = random.choices(range(len(population)), weights=probs, k=1)[0]
    return deepcopy(population[idx])

def rank_selection(population, distmat):
    ranked = rank_population(population, distmat)
    n = len(ranked)
    
    weights = [0]*n
    for rank_idx, (i, _) in enumerate(ranked):
        weights[rank_idx] = n - rank_idx
    
    indices = [i for i, _ in ranked]
    chosen_rank_pos = random.choices(range(n), weights=weights, k=1)[0]
    chosen_index = indices[chosen_rank_pos]
    return deepcopy(population[chosen_index])

def select_one(population, distmat, method="tournament", tournament_size=5):
    if method == "tournament":
        return tournament_selection(population, distmat, tournament_size)
    elif method == "roulette":
        return roulette_wheel_selection(population, distmat)
    elif method == "rank":
        return rank_selection(population, distmat)
    else:
        return tournament_selection(population, distmat, tournament_size)

def ordered_crossover(parent1, parent2):
    size = len(parent1)
    child = [-1] * size
    start = random.randrange(size)
    end = random.randrange(size)
    if start > end:
        start, end = end, start
    for i in range(start, end + 1):
        child[i] = parent1[i]
    p2_idx = 0
    for i in range(size):
        if child[i] == -1:
            while parent2[p2_idx] in child:
                p2_idx += 1
            child[i] = parent2[p2_idx]
            p2_idx += 1
    return child

def swap_mutation(route, mutation_rate):
    for swapped in range(len(route)):
        if random.random() < mutation_rate:
            swap_with = random.randrange(len(route))
            route[swapped], route[swap_with] = route[swap_with], route[swapped]
    return route

def inversion_mutation(route, mutation_rate):
    if random.random() < mutation_rate:
        a = random.randrange(len(route))
        b = random.randrange(len(route))
        if a > b:
            a, b = b, a
        route[a:b+1] = list(reversed(route[a:b+1]))
    return route

def breed_population(mating_pool, elite_size):
    children = []
    pool = deepcopy(mating_pool)
    random.shuffle(pool)
    
    for i in range(elite_size):
        children.append(deepcopy(pool[i]))

    length = len(pool) - elite_size
    for i in range(length):
        parent1 = pool[i]
        parent2 = pool[len(pool)-i-1]
        child = ordered_crossover(parent1, parent2)
        children.append(child)
    return children

def mutate_population(population, mutation_rate, elite_size, mutation_type="swap"):
    mutated_pop = []
    for i in range(len(population)):
        if i < elite_size:
            mutated_pop.append(deepcopy(population[i]))
        else:
            if mutation_type == "swap":
                mutated_pop.append(swap_mutation(deepcopy(population[i]), mutation_rate))
            else:
                mutated_pop.append(inversion_mutation(deepcopy(population[i]), mutation_rate))
    return mutated_pop


def next_generation(current_pop, distmat, elite_size, selection_method, tournament_size, mutation_rate, mutation_type):
    ranked = rank_population(current_pop, distmat)
   
    mating_pool = []
    for _ in range(len(current_pop)):
        mating_pool.append(select_one(current_pop, distmat, method=selection_method, tournament_size=tournament_size))
    children = breed_population(mating_pool, elite_size)
    next_pop = mutate_population(children, mutation_rate, elite_size)
    
    return next_pop, ranked[0]


def brute_force_tsp(distmat, max_permutations=None):
    n = len(distmat)
    best_route = None
    best_dist = float('inf')
    perms = itertools.permutations(range(1, n))
    count = 0
    for perm in perms:
        route = (0,) + perm
        d = 0.0
        for i in range(n):
            a = route[i]
            b = route[(i+1) % n]
            d += distmat[a][b]
        if d < best_dist:
            best_dist = d
            best_route = list(route)
        count += 1
        if max_permutations and count >= max_permutations:
            break
    return best_route, best_dist, count


def genetic_algorithm(cities, params, verbose=True):
    random.seed(params.get("random_seed", None))
    distmat = create_distance_matrix(cities)
    n = len(cities)
    pop_size = int(params.get("pop_size", 100))
    generations = int(params.get("generations", 300))
    elite_size = max(1, int(pop_size * float(params.get("elite_frac", 0.05))))
    mutation_rate = float(params.get("mutation_rate", 0.01))
    tournament_size = int(params.get("tournament_size", 5))
    selection_method = params.get("selection_method", "tournament")
    mutation_type = params.get("mutation_type", "swap")
    pop = initial_population(pop_size, n)
    progress =  []
    best_route = None
    best_dist = float('inf')
    start_time = time.time()
    for gen in range(generations):
        pop, best_info = next_generation(pop, distmat, elite_size, selection_method, tournament_size, mutation_rate, mutation_type)
        _, gen_best_dist = best_info
        progress.append(gen_best_dist)
        if gen_best_dist < best_dist:
            best_dist = gen_best_dist
            ranked_now = rank_population(pop, distmat)
            best_idx = ranked_now[0][0]
            best_route = deepcopy(pop[best_idx])
        if verbose and (gen % max(1, generations//10) == 0 or gen == generations-1):
            print(f"Gen {gen+1}/{generations} best distance: {gen_best_dist:.6f}")
    end_time = time.time()
    if verbose:
        print(f"GA finished — best distance: {best_dist:.6f} (time {end_time-start_time:.2f}s)")
    return best_route, best_dist, progress

random.seed(params.get("random_seed", None))

n_cities = int(params.get("n_cities", 9))

cities = [(random.random()*100, random.random()*100) for _ in range(n_cities)]
distmat = create_distance_matrix(cities)

print("Parameters used:")
for k in ["n_cities","pop_size","generations","elite_frac","mutation_rate","tournament_size","selection_method","do_bruteforce","max_bruteforce_cities"]:
    print(f"  {k}: {params.get(k)}")

best_route_ga, best_dist_ga, progress = genetic_algorithm(cities, params, verbose=True)

do_bruteforce = bool(params.get("do_bruteforce", False))
max_bf = int(params.get("max_bruteforce_cities", 10))
bf_route = None
bf_dist = None
bf_count = 0
if do_bruteforce:
    if n_cities <= max_bf:
        print("\nRunning brute-force exact TSP solver (fixing start city to 0)...")
        bf_route, bf_dist, bf_count = brute_force_tsp(distmat)
        print(f"Brute-force examined {bf_count} permutations; exact best distance = {bf_dist:.6f}")
    else:
        print(f"\nSkipping brute-force: n_cities={n_cities} > max_bruteforce_cities={max_bf}")

print("\n--- Comparison ---")
print("GA best distance:", best_dist_ga)
print("GA best route:", best_route_ga)
if bf_route is not None:
    print("Exact best distance:", bf_dist)
    print("Exact best route (start fixed to city 0):", bf_route)
    if abs(best_dist_ga - bf_dist) < 1e-6:
        print("GA found the exact optimum!")
    else:
        print(f"GA gap: {best_dist_ga - bf_dist:.6f}")


out_dir = "."

ordered_coords = [cities[i] for i in best_route_ga] + [cities[best_route_ga[0]]]
xs = [p[0] for p in ordered_coords]
ys = [p[1] for p in ordered_coords]

plt.figure(figsize=(8,6))
plt.plot(xs, ys, marker='o', linestyle='-', linewidth=2, label=f"GA best (dist={best_dist_ga:.6f})")
plt.title("GA best route")
plt.xlabel("X")
plt.ylabel("Y")
plt.grid(True)
plt.legend()
plt.gca().set_aspect('equal', adjustable='box')

ga_path = os.path.join(out_dir, "ga_best_route.png")
plt.savefig(ga_path, dpi=200, bbox_inches='tight')
plt.show()
print(f"Saved GA route plot to: {ga_path}")

plt.figure(figsize=(8,4))
plt.plot(progress)
plt.title("Convergence: best distance vs generation (GA)")
plt.xlabel("Generation")
plt.ylabel("Distance")
plt.grid(True)

conv_path = os.path.join(out_dir, "convergence.png")
plt.savefig(conv_path, dpi=200, bbox_inches='tight')
plt.show()
print(f"Saved convergence plot to: {conv_path}")

if bf_route is not None:
    
    ordered_coords_bf = [cities[i] for i in bf_route] + [cities[bf_route[0]]]
    xs_bf = [p[0] for p in ordered_coords_bf]
    ys_bf = [p[1] for p in ordered_coords_bf]

    plt.figure(figsize=(8,6))
    plt.plot(xs_bf, ys_bf, marker='s', linestyle='--', linewidth=2, label=f"Exact best (dist={bf_dist:.6f})")
    plt.title("Brute-force exact best route")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.grid(True)
    plt.legend()
    plt.gca().set_aspect('equal', adjustable='box')

    bf_path = os.path.join(out_dir, "bruteforce_best_route.png")
    plt.savefig(bf_path, dpi=200, bbox_inches='tight')
    plt.show()
    print(f"Saved brute-force route plot to: {bf_path}")

    plt.figure(figsize=(8,6))
   
    plt.plot(xs, ys, marker='o', linestyle='-', linewidth=2, label=f"GA best (dist={best_dist_ga:.6f})")
    
    plt.plot(xs_bf, ys_bf, marker='s', linestyle='--', linewidth=2, label=f"Exact best (dist={bf_dist:.6f})")
    plt.title("TSP route comparison: GA vs Exact")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.grid(True)
    plt.legend()
    plt.gca().set_aspect('equal', adjustable='box')

    combined_path = os.path.join(out_dir, "routes_comparison.png")
    plt.savefig(combined_path, dpi=200, bbox_inches='tight')
    plt.show()
    print(f"Saved combined GA vs Exact plot to: {combined_path}")
