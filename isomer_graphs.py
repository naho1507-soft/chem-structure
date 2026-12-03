"""構造異性体の骨格(多重グラフ)を列挙するモジュール。RDKit非依存。

grow_graphs: 頂点(重原子)を1つずつ足して連結グラフだけを育てる方式(本番用)。
grow_graphs_bonds: 結合を1つずつ足す旧方式(照合テスト用)。

重原子だけを頂点とし、結合次数(1〜3)を1ずつ足していく幅優先探索で
「価数を満たす連結グラフ」をすべて作る。水素は暗黙扱い(価数 - 結合次数の和)。
同型グラフの重複は、呼び出し側から渡される key_fn(正準キー)で各段階ごとに除去する。
"""
import time
from collections import Counter

VALENCE = {"C": 4, "N": 3, "O": 2, "S": 2, "P": 3, "F": 1, "Cl": 1, "Br": 1, "I": 1}


def _feasible(n, val, edges, remaining):
    """途中経過のグラフが、残り remaining 単位の結合追加で連結にできる見込みがあるか。"""
    used = [0] * n
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for (i, j), o in edges.items():
        used[i] += o
        used[j] += o
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    roots = {find(v) for v in range(n)}
    comps = len(roots)
    if comps > 1:
        if remaining < comps - 1:
            return False
        free = {}
        for v in range(n):
            r = find(v)
            free[r] = free.get(r, 0) + val[v] - used[v]
        if any(f <= 0 for f in free.values()):
            return False
    return True


def grow_graphs_bonds(heavy, n_h, key_fn, time_limit=40.0, max_states=300000):
    """heavy: 重原子の元素記号リスト, n_h: 水素の総数。

    戻り値: (edge辞書のリスト, 状態文字列)
      状態: "ok" / "timeout" / "too_many" / "impossible"
    """
    n = len(heavy)
    val = [VALENCE[e] for e in heavy]
    two_b = sum(val) - n_h
    if two_b < 0 or two_b % 2 or two_b // 2 < n - 1:
        return [], "impossible"
    total_units = two_b // 2

    deadline = time.time() + time_limit
    level = {key_fn(heavy, {}): {}}

    for step in range(total_units):
        remaining_after = total_units - step - 1
        nxt = {}
        for edges in level.values():
            if time.time() > deadline:
                return [], "timeout"
            used = [0] * n
            for (i, j), o in edges.items():
                used[i] += o
                used[j] += o
            for i in range(n):
                if used[i] >= val[i]:
                    continue
                for j in range(i + 1, n):
                    if used[j] >= val[j]:
                        continue
                    o = edges.get((i, j), 0)
                    if o >= 3:
                        continue
                    new = dict(edges)
                    new[(i, j)] = o + 1
                    if not _feasible(n, val, new, remaining_after):
                        continue
                    k = key_fn(heavy, new)
                    if k not in nxt:
                        nxt[k] = new
            if len(nxt) > max_states:
                return [], "too_many"
        level = nxt

    return list(level.values()), "ok"


def _assignments(cap, lo, hi):
    """既存頂点への結合次数の割り当て(合計が lo..hi、各頂点 cap 以下)を列挙。"""
    k = len(cap)
    suffix = [0] * (k + 1)
    for i in range(k - 1, -1, -1):
        suffix[i] = suffix[i + 1] + max(cap[i], 0)
    out, cur = [], []

    def rec(i, s):
        if s + suffix[i] < lo:
            return
        if i == k:
            out.append(tuple(cur))
            return
        for o in range(0, min(max(cap[i], 0), hi - s) + 1):
            if o:
                cur.append((i, o))
            rec(i + 1, s + o)
            if o:
                cur.pop()

    rec(0, 0)
    return out


def grow_graphs(heavy, n_h, key_fn, progress=None, cancel=None, max_states=1500000):
    """頂点追加方式で、価数を満たす連結多重グラフをすべて列挙する。

    どんな連結グラフも「切断点でない頂点」を1つ取り除くと連結グラフに戻るので、
    連結グラフに頂点を1つずつ足していけば漏れなく作れる(同型は key_fn で除去)。

    戻り値: ([(types, edges), ...], 状態)  状態: ok / impossible / cancelled / too_many
      types: 頂点ごとの元素記号リスト, edges: {(i, j): 結合次数} (i < j)
    progress(k, n, states): k 個目まで頂点を足し終えた時点の状態数を通知
    cancel(): True を返したら中止
    """
    n = len(heavy)
    two_b = sum(VALENCE[e] for e in heavy) - n_h
    if two_b < 0 or two_b % 2:
        return [], "impossible"
    total_units = two_b // 2
    if total_units < n - 1 or (n == 1 and total_units != 0):
        return [], "impossible"

    full = Counter(heavy)
    level = {}
    for e in full:
        t = [e]
        level[key_fn(t, {})] = (t, {})
    if progress:
        progress(1, n, len(level))

    for k in range(1, n):
        last = (k + 1 == n)
        nxt = {}
        for count, (types, edges) in enumerate(level.values()):
            if cancel and cancel():
                return [], "cancelled"
            if progress and count % 2000 == 0:
                progress(k, n, len(nxt))
            used = [0] * k
            for (i, j), o in edges.items():
                used[i] += o
                used[j] += o
            units = sum(edges.values())
            cap = [min(3, VALENCE[types[i]] - used[i]) for i in range(k)]
            remaining = full - Counter(types)
            room = total_units - units - (n - k - 1)   # この頂点が持てる結合の上限(残りの頂点も各1以上必要)
            for e in remaining:
                ve = VALENCE[e]
                if last:
                    need = total_units - units
                    if need < 1 or need > ve:
                        continue
                    lo = hi = need
                else:
                    lo, hi = 1, min(ve, room)
                    if hi < 1:
                        continue
                for assign in _assignments(cap, lo, hi):
                    types2 = types + [e]
                    edges2 = dict(edges)
                    s = 0
                    for i, o in assign:
                        edges2[(i, k)] = o
                        s += o
                    if not last:
                        # 残りの頂点をつなぐための空き価数が必要
                        free = sum(VALENCE[t] for t in types2) - 2 * (units + s)
                        if free < 1:
                            continue
                    key = key_fn(types2, edges2)
                    if key not in nxt:
                        nxt[key] = (types2, edges2)
            if len(nxt) > max_states:
                return [], "too_many"
        level = nxt
        if progress:
            progress(k + 1, n, len(level))

    return list(level.values()), "ok"
