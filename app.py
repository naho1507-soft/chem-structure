"""構造式解析Webアプリ (Flask + RDKit)

起動:  python app.py   →  http://127.0.0.1:5000
"""
import os
import threading
import time
import uuid

from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_from_directory
from rdkit import Chem

import chem_core

load_dotenv()
app = Flask(__name__, static_folder="static", static_url_path="/static")

MODEL = os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5")
RECOGNIZE_PROMPT = (
    "この画像には有機化合物などの構造式が描かれています。"
    "描かれている構造式(複数ある場合は最も大きいもの1つ)を、"
    "原子・結合・環・二重結合/三重結合・置換基を正確に読み取り、"
    "SMILES で出力してください。出力はSMILES文字列のみ(説明・コードブロック不要)。"
    "構造式として読み取れない場合は ERROR とだけ出力してください。"
)


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.errorhandler(ValueError)
def handle_value_error(e):
    return jsonify({"error": str(e)}), 400


@app.errorhandler(Exception)
def handle_unexpected(e):
    app.logger.exception("unexpected error")
    return jsonify({"error": f"内部エラー: {e}"}), 500


def _mol():
    data = request.get_json(force=True) or {}
    return chem_core.mol_from_smiles(data.get("smiles")), data


@app.post("/api/basic")
def api_basic():
    mol, _ = _mol()
    return jsonify(chem_core.basic_info(mol))


# ---------------------------------------------------------------- 構造異性体(バックグラウンド実行)
JOBS = {}
JOBS_LOCK = threading.Lock()


class Job:
    def __init__(self):
        self.id = uuid.uuid4().hex[:12]
        self.state = "running"      # running / done / cancelled / error
        self.phase = "grow"
        self.cur = self.total = self.states = 0
        self.cancel = False
        self.result = None
        self.error = None
        self.started = time.time()
        self.finished = None


def _run_job(job, mol, filter_unstable):
    def progress(phase, cur, total, states):
        job.phase, job.cur, job.total, job.states = phase, cur, total, states

    try:
        res = chem_core.run_isomer_enumeration(
            mol, filter_unstable=filter_unstable,
            progress=progress, cancel=lambda: job.cancel)
        job.result = res
        job.state = "cancelled" if res["status"] == "cancelled" else "done"
    except Exception as e:  # noqa
        app.logger.exception("isomer job failed")
        job.error = str(e)
        job.state = "error"
    job.finished = time.time()


def _get_job():
    jid = request.values.get("job") or (request.get_json(silent=True) or {}).get("job")
    job = JOBS.get(jid)
    if job is None:
        raise ValueError("計算ジョブが見つかりません。もう一度解析してください。")
    return job


@app.post("/api/isomers/start")
def api_isomers_start():
    mol, data = _mol()
    chem_core._check_isomer_input(mol)           # 対象外の分子は、ここで即エラーにする
    job = Job()
    with JOBS_LOCK:
        for old in sorted(JOBS.values(), key=lambda j: j.started)[:-4]:
            old.cancel = True
            JOBS.pop(old.id, None)
        JOBS[job.id] = job
    threading.Thread(target=_run_job, args=(job, mol, bool(data.get("filter_unstable", False))),
                     daemon=True).start()
    return jsonify({"job": job.id})


@app.get("/api/isomers/status")
def api_isomers_status():
    job = _get_job()
    out = {"state": job.state, "phase": job.phase, "cur": job.cur, "total": job.total,
           "states": job.states, "elapsed": round((job.finished or time.time()) - job.started, 1)}
    if job.state == "error":
        out["error"] = job.error
    if job.result is not None:
        r = job.result
        out.update({"formula": r["formula"], "status": r["status"], "note": r["note"],
                    "total_isomers": r["total"], "total_stereo": r["total_stereo"],
                    "tag_counts": r["tag_counts"]})
    return jsonify(out)


@app.post("/api/isomers/cancel")
def api_isomers_cancel():
    _get_job().cancel = True
    return jsonify({"ok": True})


@app.get("/api/isomers/page")
def api_isomers_page():
    job = _get_job()
    if job.result is None or job.result["status"] != "ok":
        raise ValueError("結果がまだありません。")
    tag = request.args.get("tag") or None
    offset = max(0, int(request.args.get("offset", 0)))
    limit = max(1, min(int(request.args.get("limit", 24)), 100))
    numbered = [(i + 1, it) for i, it in enumerate(job.result["items"])
                if not tag or tag in it["tags"]]
    page = numbered[offset:offset + limit]
    rendered = []
    for no, it in page:
        rendered += chem_core.render_isomer_items([it], start_no=no)
    return jsonify({"matching": len(numbered), "offset": offset, "items": rendered,
                    "has_more": offset + limit < len(numbered)})


@app.post("/api/conformers")
def api_conformers():
    mol, data = _mol()
    num = data.get("num_confs")
    num = max(1, min(int(num), 2000)) if num else None   # 省略 = 自動
    return jsonify(chem_core.conformers(mol, num_confs=num))


def _clean_smiles(text):
    text = text.strip().replace("```", "\n")
    for line in text.splitlines():
        line = line.strip().strip("`").strip()
        if line and line.lower() != "smiles":
            return line.split()[0]
    return ""


@app.post("/api/recognize")
def api_recognize():
    """写真から構造式を読み取り、SMILESを返す(Claude API のビジョン機能を使用)。"""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise ValueError("ANTHROPIC_API_KEY が未設定です。.env ファイルに設定してください。")
    import anthropic

    data = request.get_json(force=True) or {}
    b64 = data.get("image")
    media_type = data.get("media_type", "image/jpeg")
    if not b64:
        raise ValueError("画像がありません。")
    if media_type not in ("image/jpeg", "image/png", "image/gif", "image/webp"):
        raise ValueError("対応していない画像形式です(JPEG/PNG/GIF/WebP)。")

    client = anthropic.Anthropic()
    messages = [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": b64}},
        {"type": "text", "text": RECOGNIZE_PROMPT},
    ]}]
    for _ in range(2):  # 解釈できないSMILESが返ったら1回だけやり直す
        resp = client.messages.create(model=MODEL, max_tokens=600, messages=messages)
        text = "".join(b.text for b in resp.content if b.type == "text")
        smi = _clean_smiles(text)
        if not smi or smi.upper() == "ERROR":
            raise ValueError("画像から構造式を読み取れませんでした。より鮮明な画像でお試しください。")
        m = Chem.MolFromSmiles(smi)
        if m is not None:
            return jsonify({"smiles": Chem.MolToSmiles(m)})
        messages += [
            {"role": "assistant", "content": text},
            {"role": "user", "content":
                "そのSMILESはRDKitで解釈できませんでした(価数や括弧・環番号の誤りなど)。"
                "画像をもう一度よく見て、正しいSMILESだけを出力してください。"},
        ]
    raise ValueError("読み取った結果を有効な構造として解釈できませんでした。手動で修正してください。")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
