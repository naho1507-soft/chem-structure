"""isomer_graphs の動作確認(RDKit不要)。総当たりの正準化で小さい分子の異性体数を確認する。
新方式(頂点追加)と旧方式(結合追加)の件数が一致することも確かめる。"""
from itertools import permutations
from isomer_graphs import grow_graphs, grow_graphs_bonds


def brute_key(types, edges):
    """頂点の並べ替えに依存しない正準キー(総当たり)。RDKitの正準SMILES相当。"""
    n = len(types)
    best = None
    for perm in permutations(range(n)):      # 頂点 i を perm[i] 番目へ移す
        t2 = [None] * n
        for i in range(n):
            t2[perm[i]] = types[i]
        mapped = tuple(sorted((min(perm[i], perm[j]), max(perm[i], perm[j]), o)
                              for (i, j), o in edges.items()))
        cand = (tuple(t2), mapped)
        if best is None or cand < best:
            best = cand
    return best


def make(formula):
    heavy, h = [], 0
    for el, c in formula:
        if el == "H":
            h = c
        else:
            heavy += [el] * c
    return heavy, h


# (組成, 期待される構造異性体数[価数を満たす連結グラフ])
cases = [
    ([("C", 4), ("H", 10)], 2),
    ([("C", 5), ("H", 12)], 3),
    ([("C", 6), ("H", 14)], 5),
    ([("C", 2), ("H", 6), ("O", 1)], 2),
    ([("C", 3), ("H", 8), ("O", 1)], 3),
    ([("C", 4), ("H", 10), ("O", 1)], 7),
    ([("C", 2), ("H", 4), ("O", 1)], 3),
    ([("C", 3), ("H", 6), ("O", 1)], 9),
    ([("C", 4), ("H", 8)], 5),
    ([("C", 5), ("H", 10)], 10),
    ([("C", 4), ("H", 6)], 9),
    ([("C", 6), ("H", 12)], 25),
    ([("C", 1), ("H", 4)], 1),
    ([("C", 1), ("H", 2)], 0),     # CH2 は不可能
]
ok = True
for f, expected in cases:
    heavy, h = make(f)
    g_new, s_new = grow_graphs(heavy, h, brute_key)
    new = len(g_new)
    if s_new == "ok" and heavy and len(heavy) <= 6:
        g_old, s_old = grow_graphs_bonds(heavy, h, brute_key)
        old = len(g_old) if s_old == "ok" else 0
    else:
        old = new
    good = (new == expected) and (old == expected)
    ok &= good
    name = "".join(f"{e}{c}" for e, c in f)
    print("OK " if good else "NG ", name, "新:", new, "旧:", old, "期待:", expected, s_new)
print("ALL OK" if ok else "FAILED")
