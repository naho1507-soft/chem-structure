"""化合物解析の中核ロジック (RDKit)"""
import math
from collections import Counter
from functools import reduce
from math import gcd

from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolTransforms
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions

from isomer_graphs import VALENCE, grow_graphs

BOND = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}


# ---------------------------------------------------------------- 基本情報
def mol_from_smiles(smiles):
    smiles = (smiles or "").strip()
    if not smiles:
        raise ValueError("構造式が空です。描画するか、写真から読み取ってください。")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("構造式(SMILES)を解釈できませんでした。価数などを確認してください。")
    return mol


def atom_counts(mol):
    mh = Chem.AddHs(mol)
    return Counter(a.GetSymbol() for a in mh.GetAtoms())


def hill_formula(counts):
    """ヒル方式(C, H, 残りはアルファベット順)で化学式の文字列を作る。"""
    if "C" in counts:
        order = ["C"] + (["H"] if "H" in counts else []) + sorted(
            k for k in counts if k not in ("C", "H"))
    else:
        order = sorted(counts)
    return "".join(f"{e}{counts[e] if counts[e] > 1 else ''}" for e in order)


def mol_svg(mol, w=260, h=200, annotate=False):
    d = rdMolDraw2D.MolDraw2DSVG(w, h)
    d.drawOptions().clearBackground = False
    if annotate:
        d.drawOptions().addStereoAnnotation = True   # R/S, E/Z を表示
    rdMolDraw2D.PrepareAndDrawMolecule(d, mol)
    d.FinishDrawing()
    return d.GetDrawingText()


def basic_info(mol):
    counts = atom_counts(mol)
    g = reduce(gcd, counts.values())
    empirical = {k: v // g for k, v in counts.items()}
    return {
        "smiles": Chem.MolToSmiles(mol),
        "molecular_formula": hill_formula(counts),   # 分子式
        "empirical_formula": hill_formula(empirical),  # 組成式(最簡式)
        "empirical_multiple": g,
        "mol_weight": round(Descriptors.MolWt(mol), 3),
        "exact_mass": round(Descriptors.ExactMolWt(mol), 4),
        "charge": Chem.GetFormalCharge(mol),
        "fragments": len(Chem.GetMolFrags(mol)),
        "heavy_atoms": mol.GetNumAtoms(),
        "svg": mol_svg(mol, 320, 240),
    }


# ---------------------------------------------------------------- 構造異性体
def _canon_key(heavy, edges):
    """途中経過グラフ(価数未充足でもよい)の正準キー。RDKitの正準SMILESを利用。"""
    rw = Chem.RWMol()
    for el in heavy:
        a = Chem.Atom(el)
        a.SetNoImplicit(True)
        rw.AddAtom(a)
    for (i, j), o in edges.items():
        rw.AddBond(i, j, BOND[o])
    m = rw.GetMol()
    m.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(m)
    return Chem.MolToSmiles(m)


def _build_mol(types, edges):
    rw = Chem.RWMol()
    for el in types:
        rw.AddAtom(Chem.Atom(el))
    for (i, j), o in edges.items():
        rw.AddBond(i, j, BOND[o])
    m = rw.GetMol()
    Chem.SanitizeMol(m)
    return m


_UNSTABLE_SMARTS = [Chem.MolFromSmarts(s) for s in (
    "[#6]=[#6]=[#6]",   # アレン(累積二重結合)
    "[OX2][OX2]",       # 過酸化物
)]


def _looks_unstable(m):
    for p in _UNSTABLE_SMARTS:
        if m.HasSubstructMatch(p):
            return True
    for b in m.GetBonds():
        t = b.GetBondType()
        if t == Chem.BondType.TRIPLE and any(b.IsInRingSize(k) for k in range(3, 8)):
            return True   # 小〜中員環中の三重結合
        if t == Chem.BondType.DOUBLE and b.IsInRingSize(3):
            return True   # 三員環中の二重結合
    return False


_FG = [(name, Chem.MolFromSmarts(s)) for name, s in (
    ("カルボン酸", "[CX3](=O)[OX2H1]"),
    ("エステル", "[CX3](=O)[OX2][#6]"),
    ("アミド", "[CX3](=O)[NX3]"),
    ("アルデヒド", "[CX3;H1,H2]=O"),
    ("ケトン", "[#6][CX3](=O)[#6]"),
    ("アルコール", "[CX4][OX2H]"),
    ("フェノール", "c[OX2H]"),
    ("エーテル", "[OD2;!$(O[CX3]=O)]([#6])[#6]"),
    ("アミン", "[NX3;!$(N[CX3]=O)]"),
    ("ニトリル", "C#N"),
    ("イミン", "[CX3]=[NX2]"),
    ("アルケン", "[CX3]=[CX3]"),
    ("アルキン", "[CX2]#[CX2]"),
    ("芳香環", "a"),
    ("ハロゲン化物", "[F,Cl,Br,I]"),
    ("チオール", "[SX2H]"),
    ("チオエーテル", "[SX2]([#6])[#6]"),
)]


def _tags(m, only_ch):
    tags = [name for name, p in _FG if m.HasSubstructMatch(p)]
    ri = m.GetRingInfo()
    if ri.NumRings() > 0 and "芳香環" not in tags:
        tags.append("環状(非芳香族)")
    if not tags:
        tags.append("アルカン" if only_ch else "その他")
    return tags


def _check_isomer_input(mol):
    if len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError("構造異性体の列挙は、単一の分子(塩や混合物ではないもの)のみ対応です。")
    if any(a.GetFormalCharge() or a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
        raise ValueError("電荷やラジカルを含む構造は、構造異性体の列挙に対応していません。")
    counts = atom_counts(mol)
    bad = [e for e in counts if e != "H" and e not in VALENCE]
    if bad:
        raise ValueError(f"未対応の元素を含みます: {', '.join(bad)} "
                         f"(対応: {', '.join(VALENCE)} と H)")
    return counts


def stereo_variants(m):
    """構造 m の立体異性体(不斉中心の R/S、二重結合の E/Z)を、重複なしで列挙する。"""
    opts = StereoEnumerationOptions(tryEmbedding=False, unique=True,
                                    onlyUnassigned=True, maxIsomers=0)
    out = {Chem.MolToSmiles(x) for x in EnumerateStereoisomers(m, options=opts)}
    return sorted(out) or [Chem.MolToSmiles(m)]


def run_isomer_enumeration(mol, filter_unstable=False, progress=None, cancel=None):
    """分子式が同じ構造異性体を全列挙し、それぞれの立体異性体も数え上げる。

    progress(phase, cur, total, states) / cancel() は進捗表示・中止用。
    """
    counts = _check_isomer_input(mol)
    heavy = []
    for el in sorted((e for e in counts if e != "H"), key=lambda e: (e != "C", e)):
        heavy += [el] * counts[el]
    n_h = counts.get("H", 0)
    formula = hill_formula(counts)

    def on_grow(k, n, states):
        if progress:
            progress("grow", k, n, states)

    graphs, status = grow_graphs(heavy, n_h, _canon_key, progress=on_grow, cancel=cancel)
    base = {"formula": formula, "status": status, "total": 0, "total_stereo": 0,
            "items": [], "tag_counts": {}, "note": ""}
    if status == "impossible":
        base["note"] = "この組成では、価数を満たす連結構造が作れません。"
        return base
    if status == "too_many":
        base["note"] = ("途中経過の候補が多すぎて、メモリ保護のため中止しました。"
                        "この大きさの分子は、全列挙できていません。")
        return base
    if status == "cancelled":
        base["note"] = "中止しました。"
        return base

    only_ch = set(counts) <= {"C", "H"}
    own_flat = Chem.MolToSmiles(mol, isomericSmiles=False)
    own_iso = Chem.MolToSmiles(mol)
    seen, items = set(), []
    total_graphs = len(graphs)
    for idx, (types, edges) in enumerate(graphs):
        if idx % 200 == 0:
            if cancel and cancel():
                base["status"], base["note"] = "cancelled", "中止しました。"
                return base
            if progress:
                progress("build", idx, total_graphs, 0)
        try:
            m = _build_mol(types, edges)
        except Exception:
            continue
        smi = Chem.MolToSmiles(m)
        if smi in seen:
            continue
        seen.add(smi)
        is_input = (smi == own_flat)
        if filter_unstable and _looks_unstable(m) and not is_input:
            continue
        stereo = stereo_variants(m)
        items.append({
            "smiles": smi,
            "rings": m.GetRingInfo().NumRings(),
            "tags": _tags(m, only_ch),
            "stereo": stereo,
            "is_input": is_input,
            "input_stereo": stereo.index(own_iso) if is_input and own_iso in stereo else -1,
        })

    items.sort(key=lambda t: (t["rings"], t["smiles"]))
    tag_counts = Counter(t for it in items for t in it["tags"])
    base.update({
        "total": len(items),
        "total_stereo": sum(len(it["stereo"]) for it in items),
        "items": items,
        "tag_counts": dict(tag_counts),
    })
    return base


def render_isomer_items(items, start_no=1):
    """ページ表示用に、構造異性体(と立体異性体)の構造式SVGを作る。"""
    out = []
    for no, it in enumerate(items, start=start_no):
        svgs = []
        for smi in it["stereo"]:
            m = Chem.MolFromSmiles(smi)
            svgs.append(mol_svg(m, 210, 160, annotate=True))
        out.append({
            "no": no,
            "tags": it["tags"],
            "is_input": it["is_input"],
            "input_stereo": it["input_stereo"],
            "smiles": it["smiles"],
            "stereo_smiles": it["stereo"],
            "svgs": svgs,
        })
    return out


# ---------------------------------------------------------------- 配座異性体
_ROT = Chem.MolFromSmarts("[!D1&!$(*#*)]-&!@[!D1&!$(*#*)]")


def _projection_svg(mh, cid):
    """配座を主軸方向から見た2D投影図(重原子のみ)。"""
    try:
        m1 = Chem.Mol(mh, False, cid)
        conf = m1.GetConformer()
        rdMolTransforms.CanonicalizeConformer(conf)
        m2 = Chem.RemoveHs(m1)
        m2 = rdMolDraw2D.PrepareMolForDrawing(m2, kekulize=True, addChiralHs=False,
                                              wedgeBonds=False)
        d = rdMolDraw2D.MolDraw2DSVG(260, 200)
        d.drawOptions().clearBackground = False
        d.DrawMolecule(m2, confId=m2.GetConformer().GetId())
        d.FinishDrawing()
        return d.GetDrawingText()
    except Exception:
        return None


def conformers(mol, num_confs=None, max_show=200, temperature=298.15):
    """ETKDGで配座を発生 → MMFF94(不可ならUFF)で最適化 → 重複を除いてエネルギー順に返す。"""
    if len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError("配座の探索は、単一の分子のみ対応です。")
    mh = Chem.AddHs(mol)
    if not num_confs:   # 自動: 回転可能な結合が多いほど多く発生させる
        n_rot = len(Chem.RemoveHs(mh).GetSubstructMatches(_ROT))
        num_confs = 50 if n_rot <= 3 else 200 if n_rot <= 7 else 500 if n_rot <= 12 else 1000

    params = AllChem.ETKDGv3()
    params.randomSeed = 0xF00D
    params.pruneRmsThresh = 0.1
    params.numThreads = 0
    cids = list(AllChem.EmbedMultipleConfs(mh, num_confs, params))
    if not cids:
        params.useRandomCoords = True
        cids = list(AllChem.EmbedMultipleConfs(mh, num_confs, params))
    if not cids:
        raise ValueError("3次元構造を生成できませんでした。")

    if AllChem.MMFFHasAllMoleculeParams(mh):
        method = "MMFF94"
        res = AllChem.MMFFOptimizeMoleculeConfs(mh, numThreads=0, maxIters=5000)
    else:
        method = "UFF"
        res = AllChem.UFFOptimizeMoleculeConfs(mh, numThreads=0, maxIters=5000)
    energies = [e for (_, e) in res]

    order = sorted(range(len(cids)), key=lambda k: energies[k])
    kept = []
    for k in order:
        # エネルギーが(ほぼ)同じものは、同一または鏡像の配座としてまとめる
        if all(abs(energies[k] - energies[q]) > 0.05 for q in kept):
            kept.append(k)
    e0 = energies[kept[0]]

    heavy = Chem.RemoveHs(mh)
    rot = heavy.GetSubstructMatches(_ROT)
    kT = 0.0019872041 * temperature
    weights = [math.exp(-(energies[k] - e0) / kT) for k in kept]
    wsum = sum(weights)

    out = []
    for rank, (k, w) in enumerate(zip(kept, weights), start=1):
        if rank > max_show:
            break
        cid = cids[k]
        conf = mh.GetConformer(cid)
        tors = []
        for b, c in rot:
            a = next((x.GetIdx() for x in heavy.GetAtomWithIdx(b).GetNeighbors()
                      if x.GetIdx() != c), None)
            d = next((x.GetIdx() for x in heavy.GetAtomWithIdx(c).GetNeighbors()
                      if x.GetIdx() != b), None)
            if a is None or d is None or a == d:
                continue
            ang = rdMolTransforms.GetDihedralDeg(conf, a, b, c, d)
            lab = "–".join(f"{heavy.GetAtomWithIdx(i).GetSymbol()}{i + 1}"
                           for i in (a, b, c, d))
            tors.append({"label": lab, "angle": round(ang, 1)})
        out.append({
            "rank": rank,
            "rel_energy": round(energies[k] - e0, 3),
            "population": round(100 * w / wsum, 1),
            "torsions": tors,
            "molblock": Chem.MolToMolBlock(mh, confId=cid),
            "svg": _projection_svg(mh, cid),
        })
    return {
        "method": method,
        "generated": len(cids),
        "unique": len(kept),
        "shown": len(out),
        "rotatable_bonds": len(rot),
        "conformers": out,
        "temperature": temperature,
        "requested": num_confs,
    }
