#!/usr/bin/env python3
"""
Cargo ship loading — DAA project

This file implements several algorithms for loading containers onto a cargo ship:
- Single-capacity 0/1 Knapsack (maximize value): dynamic programming (exact)
- Branch-and-bound 0/1 knapsack (exact, best-first)
- Greedy heuristics: sort by value/weight ratio, value, or weight (approx)
- Multi-bay packing: First Fit Decreasing (FFD), balancing heuristic + local search

Usage:
    python cargo_loading.py

The script runs example scenarios. You can adapt items and capacities at the end
or extend parsing (CSV, JSON) as required for your project submission.

Author: ChatGPT (for your DAA project)
"""

import random
import heapq
import math
import time
from typing import List, Tuple, Dict, NamedTuple, Optional

# -------------------------
# Data structures
# -------------------------

class Container(NamedTuple):
    id: int
    weight: int
    value: int

class PackingResult(NamedTuple):
    selected: List[int]        # list of container ids selected (for single-capacity)
    total_weight: int
    total_value: int
    runtime_s: float

class MultiBayResult(NamedTuple):
    bay_assignments: Dict[int, List[int]]  # bay_id -> list of container ids
    bay_weights: Dict[int, int]            # bay_id -> total weight
    total_value: int
    runtime_s: float

# -------------------------
# Utility helpers
# -------------------------

def total_weight(selected_ids: List[int], containers: Dict[int, Container]) -> int:
    return sum(containers[i].weight for i in selected_ids)

def total_value(selected_ids: List[int], containers: Dict[int, Container]) -> int:
    return sum(containers[i].value for i in selected_ids)

# -------------------------
# 0/1 Knapsack - Dynamic Programming (Exact)
# -------------------------

def knapsack_dp(containers: List[Container], capacity: int) -> PackingResult:
    """
    Classic DP for 0/1 knapsack.
    Time complexity O(n * capacity) — exact solution.
    Returns selected list of container ids, total weight, total value, runtime.
    """
    t0 = time.time()
    n = len(containers)
    if n == 0 or capacity <= 0:
        return PackingResult([], 0, 0, time.time() - t0)

    # We'll use 2-row optimization for memory if capacity moderate.
    # Keep parent pointers to reconstruct selected items.
    dp = [0] * (capacity + 1)
    parent = [[False] * (capacity + 1) for _ in range(n)]  # parent[i][w] True if item i used at weight w

    for i, item in enumerate(containers):
        w, v = item.weight, item.value
        # iterate weights from capacity down to w
        for cap in range(capacity, w - 1, -1):
            if dp[cap - w] + v > dp[cap]:
                dp[cap] = dp[cap - w] + v
                parent[i][cap] = True

    # reconstruct
    res_ids = []
    cap = capacity
    for i in range(n - 1, -1, -1):
        if parent[i][cap]:
            res_ids.append(containers[i].id)
            cap -= containers[i].weight

    tv = dp[capacity]
    tw = sum(containers[i].weight for i in range(n) if containers[i].id in res_ids)  # note: container ids may not match index; we'll compute properly below
    # fix tw: use containers map
    containers_map = {c.id: c for c in containers}
    tw = total_weight(res_ids, containers_map)
    runtime = time.time() - t0
    return PackingResult(list(reversed(res_ids)), tw, tv, runtime)

# -------------------------
# Branch and Bound (Best-first) for 0/1 Knapsack (Exact)
# -------------------------

class BBNode:
    def __init__(self, level: int, value: int, weight: int, taken: List[int], bound: float):
        self.level = level      # next item index to consider
        self.value = value
        self.weight = weight
        self.taken = taken      # list of item indices (not IDs) taken so far
        self.bound = bound

    def __lt__(self, other):
        # For max-heap behavior with heapq (which is min-heap), we'll invert bound in heap usage.
        return self.bound > other.bound

def compute_bound(node: BBNode, capacity: int, items_sorted: List[Container]) -> float:
    """
    Compute optimistic bound (fractional knapsack relaxation).
    items_sorted are sorted by value/weight ratio descending.
    node.level is index of next item to consider.
    """
    if node.weight >= capacity:
        return 0.0
    bound = node.value
    totweight = node.weight
    n = len(items_sorted)
    lvl = node.level
    while lvl < n and totweight + items_sorted[lvl].weight <= capacity:
        totweight += items_sorted[lvl].weight
        bound += items_sorted[lvl].value
        lvl += 1
    if lvl < n:
        # take fraction
        remain = capacity - totweight
        bound += items_sorted[lvl].value * (remain / items_sorted[lvl].weight)
    return bound

def knapsack_branch_and_bound(containers: List[Container], capacity: int, time_limit_s: float = 5.0) -> PackingResult:
    """
    Branch and bound using best-first (priority queue on bound).
    Good for small-medium instances. We also accept a time limit to avoid extremely long runs.
    """
    t0 = time.time()
    n = len(containers)
    if n == 0 or capacity <= 0:
        return PackingResult([], 0, 0, time.time() - t0)

    # sort items by value/weight ratio
    items_sorted = sorted(containers, key=lambda c: c.value / c.weight if c.weight > 0 else float('inf'), reverse=True)

    # We'll keep mapping from sorted index -> original id and weight/value.
    # Root node
    root = BBNode(level=0, value=0, weight=0, taken=[], bound=0.0)
    root.bound = compute_bound(root, capacity, items_sorted)
    # max value found so far
    max_value = 0
    best_taken = []
    # priority queue (max-heap by bound) -> Python heapq is min-heap; we use (-bound, node)
    heap = [(-root.bound, root)]

    while heap:
        if time.time() - t0 > time_limit_s:
            # time limit reached: return best found
            break
        _, node = heapq.heappop(heap)
        if node.bound <= max_value:
            continue  # cannot improve
        if node.level >= n:
            continue
        # consider taking next item
        item = items_sorted[node.level]
        # child: take
        wt_take = node.weight + item.weight
        if wt_take <= capacity:
            value_take = node.value + item.value
            taken_take = node.taken + [node.level]
            if value_take > max_value:
                max_value = value_take
                best_taken = taken_take[:]
            child_take = BBNode(level=node.level + 1, value=value_take, weight=wt_take, taken=taken_take, bound=0.0)
            child_take.bound = compute_bound(child_take, capacity, items_sorted)
            if child_take.bound > max_value:
                heapq.heappush(heap, (-child_take.bound, child_take))
        # child: don't take
        child_not = BBNode(level=node.level + 1, value=node.value, weight=node.weight, taken=node.taken[:], bound=0.0)
        child_not.bound = compute_bound(child_not, capacity, items_sorted)
        if child_not.bound > max_value:
            heapq.heappush(heap, (-child_not.bound, child_not))

    # map best_taken (which uses indices in items_sorted) back to ids
    selected_ids = [items_sorted[i].id for i in best_taken]
    containers_map = {c.id: c for c in containers}
    tw = total_weight(selected_ids, containers_map)
    tv = total_value(selected_ids, containers_map)
    runtime = time.time() - t0
    return PackingResult(selected_ids, tw, tv, runtime)

# -------------------------
# Greedy Heuristics (for knapsack)
# -------------------------

def knapsack_greedy(containers: List[Container], capacity: int, key: str = "ratio") -> PackingResult:
    """
    Greedy selection by a key:
      - "ratio": value/weight
      - "value": value descending
      - "weight": smallest weight first
    Not optimal for 0/1 knapsack but fast.
    """
    t0 = time.time()
    if capacity <= 0:
        return PackingResult([], 0, 0, time.time() - t0)
    if key == "ratio":
        items_sorted = sorted(containers, key=lambda c: (c.value / c.weight) if c.weight > 0 else float('inf'), reverse=True)
    elif key == "value":
        items_sorted = sorted(containers, key=lambda c: c.value, reverse=True)
    elif key == "weight":
        items_sorted = sorted(containers, key=lambda c: c.weight)
    else:
        raise ValueError("Invalid key for greedy: choose 'ratio', 'value', or 'weight'.")

    cap = capacity
    selected = []
    for item in items_sorted:
        if item.weight <= cap:
            selected.append(item.id)
            cap -= item.weight
    containers_map = {c.id: c for c in containers}
    tw = total_weight(selected, containers_map)
    tv = total_value(selected, containers_map)
    runtime = time.time() - t0
    return PackingResult(selected, tw, tv, runtime)

# -------------------------
# Multi-bay packing (balancing) — FFD + local improvement
# -------------------------

def first_fit_decreasing(containers: List[Container], bay_capacity: int, num_bays: int) -> MultiBayResult:
    """
    First Fit Decreasing (FFD) variant for multi-bay assignment.
    We sort containers by weight descending and place each in the first bay with enough remaining capacity.
    If item doesn't fit in any bay, it is skipped (not loaded).
    Returns bay assignments and bay weights, and total value.
    """
    t0 = time.time()
    sorted_items = sorted(containers, key=lambda c: c.weight, reverse=True)
    bay_rem = {b: bay_capacity for b in range(num_bays)}
    bay_assign = {b: [] for b in range(num_bays)}
    bay_weights = {b: 0 for b in range(num_bays)}
    for item in sorted_items:
        placed = False
        for b in range(num_bays):
            if bay_rem[b] >= item.weight:
                bay_assign[b].append(item.id)
                bay_rem[b] -= item.weight
                bay_weights[b] += item.weight
                placed = True
                break
        if not placed:
            # skip item
            continue
    containers_map = {c.id: c for c in containers}
    total_val = sum(total_value(bay_assign[b], containers_map) for b in bay_assign)
    runtime = time.time() - t0
    return MultiBayResult(bay_assign, bay_weights, total_val, runtime)

def greedy_balance_by_ratio(containers: List[Container], bay_capacity: int, num_bays: int) -> MultiBayResult:
    """
    Greedy approach: sort by value/weight ratio descending, for each container place it into the bay
    that results in the minimum max bay weight (i.e., best balance) while respecting capacity.
    """
    t0 = time.time()
    items_sorted = sorted(containers, key=lambda c: (c.value / c.weight) if c.weight > 0 else float('inf'), reverse=True)
    bay_rem = {b: bay_capacity for b in range(num_bays)}
    bay_assign = {b: [] for b in range(num_bays)}
    bay_weights = {b: 0 for b in range(num_bays)}
    for item in items_sorted:
        best_b = None
        best_max_after = None
        for b in range(num_bays):
            if bay_rem[b] >= item.weight:
                max_after = max(bay_weights[b] + item.weight, *(bay_weights[x] for x in range(num_bays) if x != b))
                if best_max_after is None or max_after < best_max_after:
                    best_max_after = max_after
                    best_b = b
        if best_b is not None:
            bay_assign[best_b].append(item.id)
            bay_rem[best_b] -= item.weight
            bay_weights[best_b] += item.weight
    containers_map = {c.id: c for c in containers}
    total_val = sum(total_value(bay_assign[b], containers_map) for b in bay_assign)
    runtime = time.time() - t0
    return MultiBayResult(bay_assign, bay_weights, total_val, runtime)

def local_search_swap_improve(mb_result: MultiBayResult, containers: Dict[int, Container], bay_capacity: int, max_iters: int = 1000) -> MultiBayResult:
    """
    Local search: try pairwise swaps between bays to improve total value or reduce imbalance while keeping valid weights.
    Strategy:
      - Iterate through random pairs of containers from different bays and try swapping them if both bays still satisfy capacities
      - Accept swaps that increase total value or improve load balance (reduce max bay weight)
    """
    t0 = time.time()
    bay_assign = {b: list(ids) for b, ids in mb_result.bay_assignments.items()}
    bay_weights = {b: w for b, w in mb_result.bay_weights.items()}
    total_val = mb_result.total_value

    # helper
    def current_max_weight():
        return max(bay_weights.values()) if bay_weights else 0

    bays = list(bay_assign.keys())
    rng = random.Random(12345)

    it = 0
    improved = True
    while it < max_iters and improved:
        improved = False
        it += 1
        # pick random distinct pair of bays
        b1, b2 = rng.sample(bays, 2) if len(bays) >= 2 else (bays[0], bays[0])
        if not bay_assign[b1] or not bay_assign[b2]:
            continue
        i1 = rng.choice(bay_assign[b1])
        i2 = rng.choice(bay_assign[b2])
        c1 = containers[i1]
        c2 = containers[i2]
        # swap feasibility: new weights
        new_w1 = bay_weights[b1] - c1.weight + c2.weight
        new_w2 = bay_weights[b2] - c2.weight + c1.weight
        if new_w1 <= bay_capacity and new_w2 <= bay_capacity:
            # evaluate swap: either improves total value (same total value actually) OR reduces max bay weight
            old_max = current_max_weight()
            # swapping doesn't change total value across both bays — but might allow inclusion/exclusion later.
            # We'll accept if swap reduces max weight or keeps equal but reduces variance
            new_weights = bay_weights.copy()
            new_weights[b1] = new_w1
            new_weights[b2] = new_w2
            new_max = max(new_weights.values())
            if new_max < old_max:
                # perform swap
                bay_assign[b1].remove(i1); bay_assign[b1].append(i2)
                bay_assign[b2].remove(i2); bay_assign[b2].append(i1)
                bay_weights[b1] = new_w1; bay_weights[b2] = new_w2
                improved = True
    runtime = time.time() - t0
    total_val = sum(total_value(bay_assign[b], containers) for b in bay_assign)
    return MultiBayResult(bay_assign, bay_weights, total_val, runtime)

# -------------------------
# Utilities to generate / parse test datasets
# -------------------------

def generate_random_containers(n: int, weight_range: Tuple[int,int]=(1,50), value_range: Tuple[int,int]=(1,100), seed: Optional[int]=None) -> List[Container]:
    rng = random.Random(seed)
    containers = []
    for i in range(n):
        w = rng.randint(*weight_range)
        v = rng.randint(*value_range)
        containers.append(Container(id=i+1, weight=w, value=v))
    return containers

def print_packing_result(pr: PackingResult):
    print("Single-capacity knapsack result:")
    print(f"  Selected containers (ids): {pr.selected}")
    print(f"  Total weight: {pr.total_weight}")
    print(f"  Total value: {pr.total_value}")
    print(f"  Runtime: {pr.runtime_s:.6f} s")

def print_multibay_result(mr: MultiBayResult):
    print("Multi-bay packing result:")
    for b, ids in mr.bay_assignments.items():
        print(f"  Bay {b}: containers {ids} | weight {mr.bay_weights[b]}")
    print(f"  Total value loaded: {mr.total_value}")
    print(f"  Runtime: {mr.runtime_s:.6f} s")
    # imbalance metrics
    ws = list(mr.bay_weights.values())
    if ws:
        print(f"  Max bay weight: {max(ws)}, Min bay weight: {min(ws)}, Mean: {sum(ws)/len(ws):.2f}, Std dev: {math.sqrt(sum((x-sum(ws)/len(ws))**2 for x in ws)/len(ws)):.2f}")

# -------------------------
# Example runs (main)
# -------------------------

def example_single_knapsack_demo():
    print("\n=== Single-capacity knapsack demo ===")
    # sample containers (can be replaced with file input)
    containers = [
        Container(1, 12, 4),
        Container(2, 2, 2),
        Container(3, 1, 2),
        Container(4, 1, 1),
        Container(5, 4, 10),
        Container(6, 1, 2),
        Container(7, 3, 7),
    ]
    capacity = 15
    print(f"Capacity = {capacity}, Containers:")
    for c in containers:
        print(f"  id={c.id}, weight={c.weight}, value={c.value}")

    # DP exact
    res_dp = knapsack_dp(containers, capacity)
    print("\n[DP exact]")
    print_packing_result(res_dp)

    # Branch-and-bound (time-limited)
    res_bb = knapsack_branch_and_bound(containers, capacity, time_limit_s=2.0)
    print("\n[Branch and Bound exact (time-limited)]")
    print_packing_result(res_bb)

    # Greedy by ratio
    res_greedy = knapsack_greedy(containers, capacity, key="ratio")
    print("\n[Greedy ratio]")
    print_packing_result(res_greedy)

def example_multibay_demo():
    print("\n=== Multi-bay demo (balancing) ===")
    # generate 20 containers
    containers = generate_random_containers(20, weight_range=(1,30), value_range=(1,100), seed=42)
    containers_map = {c.id: c for c in containers}
    print("Containers (id, weight, value):")
    for c in containers:
        print(f"  {c.id:2d}  w={c.weight:2d}  v={c.value:3d}")

    num_bays = 3
    bay_capacity = 80
    print(f"\nNumber of bays = {num_bays}, bay_capacity = {bay_capacity}")

    # FFD
    mr_ffd = first_fit_decreasing(containers, bay_capacity, num_bays)
    print("\n[First Fit Decreasing]")
    print_multibay_result(mr_ffd)

    # greedy balance by ratio
    mr_gb = greedy_balance_by_ratio(containers, bay_capacity, num_bays)
    print("\n[Greedy balance by ratio]")
    print_multibay_result(mr_gb)

    # local search to improve FFD
    mr_local = local_search_swap_improve(mr_ffd, containers_map, bay_capacity, max_iters=2000)
    print("\n[Local search (improve FFD)]")
    print_multibay_result(mr_local)

def example_compare_algorithms_random():
    print("\n=== Compare algorithms on random instance ===")
    containers = generate_random_containers(30, weight_range=(1,40), value_range=(1,200), seed=123)
    capacity = 200
    print(f"Instance: n={len(containers)}, capacity={capacity}")

    # DP might be heavy if capacity large; try but guard memory/time
    try:
        res_dp = knapsack_dp(containers, capacity)
        print("\n[DP exact]")
        print_packing_result(res_dp)
    except MemoryError:
        print("DP failed due to memory.")

    res_bb = knapsack_branch_and_bound(containers, capacity, time_limit_s=3.0)
    print("\n[Branch-and-bound (3s limit)]")
    print_packing_result(res_bb)

    res_g_ratio = knapsack_greedy(containers, capacity, key="ratio")
    res_g_value = knapsack_greedy(containers, capacity, key="value")
    res_g_weight = knapsack_greedy(containers, capacity, key="weight")
    print("\n[Greedy ratio]")
    print_packing_result(res_g_ratio)
    print("\n[Greedy value]")
    print_packing_result(res_g_value)
    print("\n[Greedy weight]")
    print_packing_result(res_g_weight)

if __name__ == "__main__":
    print("Cargo ship loading — DAA project demo\n")
    example_single_knapsack_demo()
    example_multibay_demo()
    example_compare_algorithms_random()
    print("\nEnd of demo. Edit the containers / capacities or add file parsing to integrate into your assignment.")
