from pathlib import Path
import io
import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "models.joblib"
BACKTEST_PATH = BASE / "backtest_2026_races.csv"
SUMMARY_PATH = BASE / "hit_rate_summary.csv"
NUM = ["age", "term", "gear", "race_score", "win_rate_4m", "top2_rate_4m", "top3_rate_4m", "nige_4m", "maku_4m", "mark_num"]
REQ = ["race_id", "banum", "player_class", "running_style", "mark"] + NUM

st.set_page_config(page_title="KEIRIN VALUE AI", page_icon="🚴", layout="centered")
st.title("🚴 KEIRIN VALUE AI")
st.caption("男子7車立て想定｜2車単・2車複ランキング｜過去データ学習モデル")

@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)

def read_csv(upload):
    raw = upload.getvalue()
    last_error = None
    for enc in ("utf-8-sig", "cp932", "utf-8"):
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=enc, low_memory=False)
        except UnicodeDecodeError as e:
            last_error = e
    raise ValueError(f"CSVの文字コードを読み取れません。UTF-8またはShift-JISで保存してください。詳細: {last_error}")

def template_df():
    return pd.DataFrame({
        "race_id": ["サンプルレース"] * 7,
        "banum": list(range(1, 8)),
        "player_class": ["A1"] * 7,
        "running_style": ["逃", "追", "両", "追", "逃", "追", "両"],
        "mark": ["◎", "○", "▲", "△", "注", "×", "△"],
        "age": [30, 34, 29, 38, 32, 41, 35],
        "term": [100, 95, 110, 88, 105, 80, 92],
        "gear": [3.92] * 7,
        "race_score": [95, 90, 88, 84, 80, 78, 75],
        "win_rate_4m": [.35, .25, .22, .18, .15, .12, .10],
        "top2_rate_4m": [.55, .45, .42, .35, .30, .25, .22],
        "top3_rate_4m": [.70, .62, .58, .50, .45, .40, .36],
        "nige_4m": [8, 0, 2, 0, 6, 0, 1],
        "maku_4m": [2, 1, 5, 0, 3, 1, 4],
        "mark_num": [1, 2, 3, 4, 5, 6, 7],
    })

def predict(df, bundle, top_n=5):
    missing = sorted(set(REQ) - set(df.columns))
    if missing:
        raise ValueError("不足している列: " + ", ".join(missing))
    d = df.copy()
    d["player_class"] = d["player_class"].astype(str).str.strip().str.upper()
    d = d[d.player_class.ne("L1")].copy()
    for c in NUM + ["banum"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["style_code"] = d.running_style.map({"逃": 0, "両": 1, "追": 2}).fillna(3)
    d["class_code"] = d.player_class.map({"A3": 0, "A2": 1, "A1": 2, "S2": 3, "S1": 4, "SS": 5}).fillna(-1)
    d["mark_code"] = d.mark.map({"◎": 0, "○": 1, "▲": 2, "△": 3, "注": 4, "×": 5}).fillna(6)
    features = bundle["features"]
    outputs, skipped = [], []
    for rid, g in d.groupby("race_id", sort=False):
        if len(g) != 7 or g.banum.nunique() != 7 or g.banum.isna().any():
            skipped.append((str(rid), "L1除外後に7人・車番重複なしになっていません"))
            continue
        X = g[features].replace([np.inf, -np.inf], np.nan).fillna(-999)
        p1 = bundle["win"].predict_proba(X)[:, 1]
        p2 = bundle["second"].predict_proba(X)[:, 1]
        nums = g.banum.astype(int).to_numpy()
        ordered = [(int(nums[i]), int(nums[j]), float(p1[i] * p2[j])) for i in range(7) for j in range(7) if i != j]
        total = sum(x[2] for x in ordered)
        if not np.isfinite(total) or total <= 0:
            skipped.append((str(rid), "スコアを計算できません"))
            continue
        ordered = sorted([(a, b, s / total) for a, b, s in ordered], key=lambda x: x[2], reverse=True)
        pairs = {}
        for a, b, score in ordered:
            key = tuple(sorted((a, b)))
            pairs[key] = pairs.get(key, 0.0) + score
        unordered = sorted([(a, b, s) for (a, b), s in pairs.items()], key=lambda x: x[2], reverse=True)
        for kind, rows in [("2車単", ordered), ("2車複", unordered)]:
            for rank, (a, b, score) in enumerate(rows[:top_n], 1):
                outputs.append({"レースID": str(rid), "券種": kind, "順位": rank, "買い目": f"{a}-{b}", "スコア(%)": round(score * 100, 2)})
    return pd.DataFrame(outputs), skipped

with st.expander("📌 使い方・入力データについて", expanded=True):
    st.write("1. 下のテンプレートCSVを保存します。")
    st.write("2. 1レースにつき選手7人分の数値を入力し、CSVで保存します。")
    st.write("3. CSVをアップロードして「予測する」を押します。")
    st.warning("現在のモデルはライン・番手の実データを直接学習していません。入力値は出走表時点で分かる情報に限定してください。")

sample = template_df()
st.download_button("📄 入力テンプレートCSVをダウンロード", sample.to_csv(index=False).encode("utf-8-sig"), file_name="keirin_input_template.csv", mime="text/csv", use_container_width=True)

with st.expander("入力列の意味"):
    st.code("\n".join(REQ), language="text")
    st.caption("running_style：逃・両・追／player_class：A3・A2・A1・S2・S1・SS／mark：◎○▲△注×。勝率・連対率・3連対率は直近4か月の0〜1表記（例：25%なら0.25）。")

upload = st.file_uploader("出走表CSVをアップロード", type=["csv"])
top_n = st.slider("各券種の表示候補数", 1, 10, 5)
if upload is not None:
    try:
        raw_df = read_csv(upload)
        st.success(f"CSV読み込み成功：{len(raw_df)}行")
        if st.button("🔍 予測する", type="primary", use_container_width=True):
            if not MODEL_PATH.exists():
                st.error("models.joblib がありません。ZIP内のファイル一式を同じフォルダに置いてください。")
            else:
                with st.spinner("予測中…"):
                    result, skipped = predict(raw_df, load_bundle(), top_n)
                if not result.empty:
                    race_ids = result["レースID"].drop_duplicates().tolist()
                    chosen = st.selectbox("表示するレース", race_ids)
                    view = result[result["レースID"] == chosen]
                    st.subheader("2車複ランキング")
                    st.dataframe(view[view["券種"] == "2車複"][["順位", "買い目", "スコア(%)"]], hide_index=True, use_container_width=True)
                    st.subheader("2車単ランキング")
                    st.dataframe(view[view["券種"] == "2車単"][["順位", "買い目", "スコア(%)"]], hide_index=True, use_container_width=True)
                    st.download_button("📥 全レースの予測結果をCSV保存", result.to_csv(index=False).encode("utf-8-sig"), file_name="keirin_value_ai_predictions.csv", mime="text/csv", use_container_width=True)
                    st.caption("スコアは候補の相対順位付け用です。校正済み的中確率ではありません。")
                else:
                    st.error("予測できるレースがありません。必須列と各レース7人分のデータを確認してください。")
                if skipped:
                    st.warning(f"{len(skipped)}レースを除外しました。")
                    st.dataframe(pd.DataFrame(skipped, columns=["レースID", "除外理由"]), hide_index=True, use_container_width=True)
    except Exception as e:
        st.error(f"読み込み・予測エラー：{e}")

st.divider()
st.header("📊 2026年の過去検証結果")
st.caption("2022〜2025年で学習、2026年10,201レースを時系列ホールドアウトした既存検証結果。")
metrics = [
    ("2車単 1点的中率", "12.30%"), ("2車単 上位5候補以内", "40.98%"),
    ("2車単 1点回収率", "68.96%"), ("2車複 1点的中率", "20.60%"),
    ("2車複 上位5候補以内", "62.22%"),
]
for start in range(0, len(metrics), 2):
    cols = st.columns(2)
    for col, (label, value) in zip(cols, metrics[start:start+2]):
        col.metric(label, value)
st.warning("2車複の払戻データが元データにないため、2車複の回収率は未検証です。ワイド払戻を2車複として代用していません。")
st.markdown("**モデルの限界**\n- 男子7車立てはL1除外による近似で、性別列による完全判定ではありません。\n- 実ライン・番手情報は未学習です。\n- スコアは的中確率として校正されていません。\n- 現在の検証成績は将来の的中・利益を保証しません。\n- 自動投票は行いません。")
