"""Sorting and pathfinding algorithms written as *generators*.

A generator can pause with `yield`, so the visualiser can draw one step at a time.
No pygame in this file: the algorithms are pure Python and easy to test.
"""
import heapq
from collections import deque


# ======================= SORTING =======================
# Each sorter yields (array, highlighted_indices) after every meaningful step.

def bubble_sort(a):
    n = len(a)
    for i in range(n):
        for j in range(n - i - 1):
            if a[j] > a[j + 1]:
                a[j], a[j + 1] = a[j + 1], a[j]
            yield a, (j, j + 1)
    yield a, ()


def insertion_sort(a):
    for i in range(1, len(a)):
        j = i
        while j > 0 and a[j - 1] > a[j]:
            a[j - 1], a[j] = a[j], a[j - 1]
            yield a, (j - 1, j)
            j -= 1
    yield a, ()


def selection_sort(a):
    n = len(a)
    for i in range(n):
        m = i
        for j in range(i + 1, n):
            if a[j] < a[m]:
                m = j
            yield a, (i, j, m)
        a[i], a[m] = a[m], a[i]
    yield a, ()


def merge_sort(a):
    def sort(lo, hi):  # sorts a[lo:hi]
        if hi - lo < 2:
            return
        mid = (lo + hi) // 2
        yield from sort(lo, mid)
        yield from sort(mid, hi)
        left, right = a[lo:mid], a[mid:hi]
        i = j = 0
        k = lo
        while i < len(left) and j < len(right):
            if left[i] <= right[j]:
                a[k] = left[i]
                i += 1
            else:
                a[k] = right[j]
                j += 1
            yield a, (k,)
            k += 1
        while i < len(left):
            a[k] = left[i]
            i += 1
            yield a, (k,)
            k += 1
        while j < len(right):
            a[k] = right[j]
            j += 1
            yield a, (k,)
            k += 1

    yield from sort(0, len(a))
    yield a, ()


def quick_sort(a):
    def sort(lo, hi):  # sorts a[lo..hi] inclusive
        if lo >= hi:
            return
        pivot = a[hi]
        i = lo
        for j in range(lo, hi):
            if a[j] < pivot:
                a[i], a[j] = a[j], a[i]
                i += 1
            yield a, (i, j, hi)
        a[i], a[hi] = a[hi], a[i]
        yield a, (i, hi)
        yield from sort(lo, i - 1)
        yield from sort(i + 1, hi)

    yield from sort(0, len(a) - 1)
    yield a, ()


SORTERS = {
    "Bubble": bubble_sort,
    "Insertion": insertion_sort,
    "Selection": selection_sort,
    "Merge": merge_sort,
    "Quick": quick_sort,
}


# ======================= PATHFINDING =======================
# A grid is a set of wall cells plus rows/cols. Cells are (row, col).
# Each pathfinder yields (visited, frontier, path). `path` is None until found.

def neighbours(cell, rows, cols, walls):
    r, c = cell
    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) not in walls:
            yield (nr, nc)


def reconstruct(came_from, end):
    path = [end]
    while came_from[path[-1]] is not None:
        path.append(came_from[path[-1]])
    return path[::-1]


def bfs(start, end, rows, cols, walls):
    """Breadth-first search: explores in rings, finds the shortest path."""
    came_from = {start: None}
    queue = deque([start])
    while queue:
        cur = queue.popleft()
        if cur == end:
            yield set(came_from), set(), reconstruct(came_from, end)
            return
        for nb in neighbours(cur, rows, cols, walls):
            if nb not in came_from:
                came_from[nb] = cur
                queue.append(nb)
        yield set(came_from) - set(queue), set(queue), None
    yield set(came_from), set(), []  # no path


def dfs(start, end, rows, cols, walls):
    """Depth-first search: dives deep first. Finds A path, not the shortest."""
    came_from = {start: None}
    stack = [start]
    visited = set()
    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        visited.add(cur)
        if cur == end:
            yield visited, set(), reconstruct(came_from, end)
            return
        for nb in neighbours(cur, rows, cols, walls):
            if nb not in visited:
                came_from[nb] = cur
                stack.append(nb)
        yield visited, set(stack) - visited, None
    yield visited, set(), []


def a_star(start, end, rows, cols, walls):
    """A*: like Dijkstra but guided by a heuristic (Manhattan distance to the goal).

    Priority = g (cost so far) + h (estimated cost left). Because h never
    overestimates on a 4-direction grid, A* is optimal and explores fewer cells.
    """
    def h(cell):
        return abs(cell[0] - end[0]) + abs(cell[1] - end[1])

    came_from = {start: None}
    g = {start: 0}
    heap = [(h(start), 0, start)]
    visited = set()
    counter = 0  # tie-breaker so the heap never compares cells
    while heap:
        _, _, cur = heapq.heappop(heap)
        if cur in visited:
            continue
        visited.add(cur)
        if cur == end:
            yield visited, set(), reconstruct(came_from, end)
            return
        for nb in neighbours(cur, rows, cols, walls):
            new_g = g[cur] + 1
            if new_g < g.get(nb, float("inf")):
                g[nb] = new_g
                came_from[nb] = cur
                counter += 1
                heapq.heappush(heap, (new_g + h(nb), counter, nb))
        yield visited, {c for _, _, c in heap} - visited, None
    yield visited, set(), []


PATHFINDERS = {"BFS": bfs, "DFS": dfs, "A*": a_star}
