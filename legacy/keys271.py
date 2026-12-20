"""Independent reconstruction of the AC27 integer keys from the fixed tasks.
Run python3 -IB legacy/keys271.py [data/ac27.json] with the Python standard library.
Only i, A, B, ga and gb are used. Prints a comparison without altering scores.
"""
from collections import Counter, deque
from fractions import Fraction as F
from hashlib import sha256
from itertools import permutations, product
from math import comb, factorial
import json
from pathlib import Path
import sys

STATEMENTS = "b455991a608447bceb1ecb7312e21a05c64408f30408f35723347641470e3d1a"


def fraction_score(q):
    return q.numerator + q.denominator


def adjacent_distance(start):
    """Adjacent swaps are unweighted edges. Search breadth first for the shortest path."""
    end = tuple(sorted(start))
    visited, queue = {start}, deque([(start, 0)])
    while queue:
        x, d = queue.popleft()
        if x == end:
            return d
        for j in range(len(x) - 1):
            y = x[:j] + (x[j+1], x[j]) + x[j+2:]
            if y not in visited:
                visited.add(y)
                queue.append((y, d+1))
    raise RuntimeError("Target is unreachable")


def knight_two(x, y):
    moves = [(a, b) for a, b in product(range(-2, 3), repeat=2) if a*a + b*b == 5]
    two = Counter()
    for a, b in moves:
        u, v = x+a, y+b
        if 0 <= u <= 7 and 0 <= v <= 7:
            for c, d in moves:
                if 0 <= u+c <= 7 and 0 <= v+d <= 7:
                    two[u+c, v+d] += 1
    return two


def evaluate():
    keys = {}
    # 00 Each non-root vertex contributes one incoming edge.
    def leaves(counts):
        return 1 + sum((degree-1)*number for degree, number in counts.items())
    keys[0] = leaves({2:17}), leaves({2:5, 3:7, 4:9})

    # 01 The transient HTH states are empty, H, HT. Each advance to H and HT takes two flips on average.
    # A failure at HT returns to empty. Thus E = 2 + 2 + 1 + E/2.
    keys[1] = (50-10) + 5 + 1, F(2+2+1) / (1-F(1,2))

    # 02 Count how many terms reach each integer threshold through 28.
    keys[2] = F(5**2*9, 3), sum(5*k+2 >= 7*j for k in range(1,41) for j in range(1,29))
    keys[3] = 3**4 % 17, (2**123 + 5**80) % 19

    # 04 Enumerate bit strings and count the union exactly once.
    keys[4] = 1+10, sum(min(bin(x).count('1'), bin(x ^ 0b111000000).count('1')) <= 2
                        for x in range(1 << 9))
    keys[5] = next(j for j in range(20) if 2**j == 8192), adjacent_distance((8,3,6,1,7,2,5,4))

    # 06 Meet in the middle after two jumps, reversing the last two jumps.
    start, end = knight_two(0,0), knight_two(4,4)
    keys[6] = F(49-5, 7-3), sum(n*end[pos] for pos,n in start.items())

    # 07 Intersect open left half-planes of a counterclockwise convex polygon. Exclude boundary points.
    vertices = [(0,0),(9,0),(12,4),(6,10),(0,7)]
    edges = list(zip(vertices, vertices[1:]+vertices[:1]))
    interior = sum(all((c-a)*(y-b) > (d-b)*(x-a) for (a,b),(c,d) in edges)
                   for x,y in product(range(13),range(11)))
    keys[7] = (8-1)*(5-1), interior

    # 08 Count products under a threshold row by row, including duplicates.
    rank = next(q for q in range(1,145) if sum(min(12,q//i) for i in range(1,13)) >= 85)
    keys[8] = 3*4**2, rank

    # 09 Group binomial terms by the four powers of i using integer arithmetic.
    t = [comb(5,j)*2**(5-j) for j in range(6)]
    re, im = t[0]-t[2]+t[4], t[1]-t[3]+t[5]
    keys[9] = 2*3*4, re+3*im

    # 10 Record gaps from a white bead, identifying rotations only.
    gap_orbits = {min(g[j:]+g[:j] for j in range(4))
                  for g in product(range(7), repeat=4) if sum(g)==6}
    keys[10] = factorial(6-1), len(gap_orbits)

    # 11 Evaluate the Lagrange polynomial at 8.
    p8 = F(0)
    for j,y in enumerate((5,8,19,50)):
        r = F(y)
        for k in range(4):
            if k != j:
                r *= F(8-k, j-k)
        p8 += r
    keys[11] = fraction_score(F(27,99)), p8

    # 12 Accumulate the reduced fractions exactly.
    def reciprocal_sum(n, shift):
        return sum(F(1,k*(k+shift)) for k in range(1,n+1))
    keys[12] = fraction_score(reciprocal_sum(8,1)), fraction_score(reciprocal_sum(10,2))

    # 13 Enumerate ordered draws of distinct labeled balls. Both urns have equally many draws.
    def favorable(red):
        return sum(sum(ball < red for ball in seq)==2 for seq in permutations(range(8),3))
    x, y = favorable(5), favorable(2)
    keys[13] = 3*7**2, fraction_score(F(2*x, 2*x+y))

    # 14 With positive weights idle time cannot help. Try all 24 permutations.
    def objective(order):
        elapsed = value = 0
        for duration, weight in order:
            elapsed += duration
            value += weight * elapsed
        return value
    jobs = [(5,6),(3,5),(4,1),(2,4)]
    keys[14] = F(72*1000*15, 3600), min(map(objective,permutations(jobs)))

    def parallel(a,b):
        return 1 / (1/F(a) + 1/F(b))
    keys[15] = parallel(15,30), parallel(14+parallel(8,24),18+parallel(18,36))

    if any(F(v).denominator != 1 for pair in keys.values() for v in pair):
        raise ArithmeticError("Expected only integer results")
    return {i:tuple(map(int,pair)) for i,pair in keys.items()}


def main(path):
    with path.open(encoding="utf8") as stream:
        tasks = json.load(stream)["tasks"]
    canonical = sorted((r["i"], r["A"], r["B"]) for r in tasks)
    digest = sha256(json.dumps(canonical,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()
    if digest != STATEMENTS:
        raise ValueError("Expected the 16 fixed AC27 pairs and their IDs")
    computed = evaluate()
    expected = {r["i"]:(r["ga"],r["gb"]) for r in tasks}
    if any(type(v) is not int for pair in expected.values() for v in pair):
        raise ValueError("Non-integer reference")
    mismatches = []
    for i in range(16):
        bad = [label for label, u, v in zip("AB",computed[i],expected[i]) if u!=v]
        mismatches.extend((i, label) for label in bad)
        print(f"{i:02d}  A={computed[i][0]:>3}  B={computed[i][1]:>3}  " +
              ("mismatch " + ",".join(bad) if bad else "match"))
    print(f"Task text SHA-256 {digest}\nmatch {32-len(mismatches)}/32")
    return int(bool(mismatches))


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    default = base.parent/"data"/"ac27.json"
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv)>1 else default))
