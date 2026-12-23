"""Crisis Message Dashboard (Member 4).

Run from the repository root:
    streamlit run app/dashboard.py

Tabs: classify a message (live RoBERTa), message queue (4 models), model
comparison, priority safety, confusion matrix, and the manual error analysis.
"""
import glob
import html
import os
from pathlib import Path
import re
import sys
import traceback

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
sys.path.insert(0, ROOT)
try:
    from src.priority import PRIORITY_MAP
except Exception:
    PRIORITY_MAP = {
        "requests_or_urgent_needs": "high", "injured_or_dead_people": "high",
        "missing_or_found_people": "high", "displaced_people_and_evacuations": "high",
        "infrastructure_and_utility_damage": "normal", "caution_and_advice": "normal",
        "rescue_volunteering_or_donation_effort": "normal",
        "other_relevant_information": "normal", "sympathy_and_support": "normal",
        "not_humanitarian": "normal",
    }

MODELS = {"SVM": "svm", "DistilBERT": "distilbert",
          "BERTweet": "bertweet", "RoBERTa": "roberta"}
SCORE_NAME = {"svm": "Confidence", "distilbert": "Confidence",
              "bertweet": "Seed agreement", "roberta": "Seed agreement"}
PRIO_COLORS = alt.Scale(domain=["high", "normal"], range=["#d62728", "#2ca02c"])

# Fine-tuned RoBERTa (seed 42) stored on the Hugging Face Hub. Set it to your own
# repository, or define HF_MODEL in the app's secrets / environment.
HF_MODEL = os.environ.get("HF_MODEL", "bread0101010/humaid-roberta-seed42")
HF_SUBFOLDER = os.environ.get("HF_SUBFOLDER", "seed_42")  # folder inside the repo
BASE_TOKENIZER = "roberta-base"  # fine-tuning does not change the tokenizer
MAX_LENGTH = 64  # same maximum length as in training

EXAMPLES = {
    "Urgent request": "We are trapped on the roof with two children, the water keeps rising. Please send a boat!",
    "Casualties": "At least 12 people have died and dozens are injured after the earthquake.",
    "Damaged road": "The main bridge into town has collapsed and the highway is flooded.",
}

st.set_page_config(page_title="Crisis Message Dashboard", layout="wide")


# ----------------------------------------------------- live classifier
def split_hashtag(m):
    w = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", m.group(1))
    return re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", " ", w)


def clean_text(t):
    """Approximation of the cleaning used for the training data (matches 99% of
    the cleaned_text column). Replace with the team's own function if you have it."""
    t = html.unescape(t)
    t = re.sub(r"^RT\s+@\w+", "", t)
    t = re.sub(r"@\w+", " @USER ", t)
    t = re.sub(r"#(\w+)", split_hashtag, t)
    t = re.sub(r"\bRT\b", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _resolve_hf_model_and_token():
    model_source = HF_MODEL
    hf_token = os.environ.get("HF_TOKEN")
    try:
        secret_model = st.secrets.get("HF_MODEL")
        if secret_model:
            model_source = secret_model
    except Exception:
        pass
    try:
        secret_token = st.secrets.get("HF_TOKEN")
        if secret_token:
            hf_token = secret_token
    except Exception:
        pass
    return model_source, hf_token


@st.cache_resource(show_spinner="Loading the RoBERTa model (about a minute the first time)...")
def load_classifier():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_source, hf_token = _resolve_hf_model_and_token()
    if not model_source:
        raise ValueError("HF_MODEL is empty or None.")

    local_dir = Path(model_source)
    if local_dir.exists() and local_dir.is_dir() and not any(local_dir.iterdir()):
        raise FileNotFoundError(f"Model directory is empty: {local_dir}")

    kwargs = {"subfolder": HF_SUBFOLDER}
    if hf_token:
        kwargs["token"] = hf_token
    try:
        # Use the tokenizer saved with the model if it is complete...
        tok = AutoTokenizer.from_pretrained(model_source, use_fast=True, **kwargs)
    except Exception:
        # ...otherwise fall back to the original roberta-base tokenizer
        # (fine-tuning does not change it).
        tok = AutoTokenizer.from_pretrained(BASE_TOKENIZER)

    model = AutoModelForSequenceClassification.from_pretrained(model_source, **kwargs)
    model.eval()
    return tok, model


def classify(text):
    """Return [(category, probability), ...] sorted from most to least likely."""
    import torch
    tok, model = load_classifier()
    enc = tok(clean_text(text), truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
    with torch.no_grad():
        probs = torch.softmax(model(**enc).logits, dim=-1)[0].tolist()
    labels = [model.config.id2label[i] for i in range(len(probs))]
    return sorted(zip(labels, probs), key=lambda x: -x[1])


def set_example(name):
    st.session_state.user_msg = EXAMPLES[name]


# ------------------------------------------------------------------ data
def _seed(path):
    m = re.search(r"seed(\d+)", os.path.basename(path))
    return int(m.group(1)) if m else 0


@st.cache_data
def load_data():
    """Return (base, runs, scores). runs: model -> list of (run, DataFrame)."""
    base, runs, scores = None, {}, {}
    for key in ["svm", "distilbert"]:
        p = os.path.join(RES, f"{key}_test_predictions.csv")
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p)
        if base is None:
            base = d[["tweet_id", "event", "tweet_text", "true_label"]].rename(
                columns={"true_label": "class_label"})
        runs[key] = [(key, d[["tweet_id", "predicted_label"]].rename(
            columns={"predicted_label": "prediction"}))]
        scores[key] = d.set_index("tweet_id")["confidence"]
    for key in ["bertweet", "roberta"]:
        files = glob.glob(os.path.join(RES, "training_logs", f"{key}_*_predictions.csv"))
        files = sorted(files, key=lambda f: (_seed(f) != 42, _seed(f)))  # seed 42 first
        lst = []
        for f in files:
            d = pd.read_csv(f)
            if base is None:
                base = d[["tweet_id", "event", "class_label"]].copy()
                base["tweet_text"] = "(text not available)"
            lst.append((f"{key}_seed{_seed(f)}", d[["tweet_id", "prediction"]]))
        if lst:
            runs[key] = lst
    return base, runs, scores


def build_views(base, runs, scores):
    """One DataFrame per model with its main prediction and a score column."""
    views = {}
    for key, lst in runs.items():
        main = lst[0][1]
        df = base.merge(main, on="tweet_id", how="inner")
        if key in scores:
            df["score"] = df["tweet_id"].map(scores[key])
        elif len(lst) > 1:
            agree = []
            for _, r in lst:
                p = r.set_index("tweet_id")["prediction"].reindex(df["tweet_id"]).values
                agree.append(p == df["prediction"].values)
            df["score"] = np.mean(agree, axis=0)
        else:
            df["score"] = np.nan
        df["priority"] = df["prediction"].map(PRIORITY_MAP)
        df["true_priority"] = df["class_label"].map(PRIORITY_MAP)
        views[key] = df
    return views


def safety_table(base, runs):
    rows = []
    for key, lst in runs.items():
        mh, fa = [], []
        for _, r in lst:
            m = base[["tweet_id", "class_label"]].merge(r, on="tweet_id")
            yt, yp = m["class_label"].map(PRIORITY_MAP), m["prediction"].map(PRIORITY_MAP)
            mh.append(((yt == "high") & (yp == "normal")).sum())
            fa.append(((yt == "normal") & (yp == "high")).sum())
        n_high = (base["class_label"].map(PRIORITY_MAP) == "high").sum()
        name = [k for k, v in MODELS.items() if v == key][0]
        rows.append({"model": name,
                     "Missed urgent (ranked normal)": round(np.mean(mh)),
                     "False alarm (normal ranked urgent)": round(np.mean(fa)),
                     "Missed share of urgent": float(np.mean(mh)) / n_high})
    return pd.DataFrame(rows)


def read_csv_safe(name, **kw):
    p = os.path.join(RES, name)
    return pd.read_csv(p, **kw) if os.path.exists(p) else None


# ------------------------------------------------------------------ app
base, runs, scores = load_data()
if base is None or not runs:
    st.error("No prediction files found in results/. Run the training scripts first.")
    st.stop()
views = build_views(base, runs, scores)
available = [n for n, k in MODELS.items() if k in views]

st.title("Crisis Message Dashboard")
st.caption("HumAID test set: messages are classified into a humanitarian category "
           "and ranked by a high/normal priority proxy (not a human urgency label).")

tab_try, tab_q, tab_cmp, tab_safe, tab_cm, tab_err = st.tabs(
    ["Classify a message", "Message queue", "Model comparison", "Priority safety",
     "Confusion matrix", "Error analysis"])

# ------------------------------------------------- 0) classify a message
with tab_try:
    st.subheader("Classify a message")
    st.write("Type or paste an English message or tweet. The fine-tuned RoBERTa model "
             "predicts its humanitarian category and a high/normal priority.")
    st.caption("Try an example:")
    ex_cols = st.columns(len(EXAMPLES))
    for col, name in zip(ex_cols, EXAMPLES):
        col.button(name, on_click=set_example, args=(name,), key=f"ex_{name}")
    user_text = st.text_area("Message", key="user_msg", height=120,
                             placeholder="Example: Our village is flooded and we need help evacuating.")
    col_btn, col_clr = st.columns([1, 1])
    run_classify = col_btn.button("Classify", type="primary")
    if col_clr.button("Clear model cache"):
        st.cache_resource.clear()
        st.success("Cleared cached RoBERTa model.")
    if run_classify:
        active_model, active_token = _resolve_hf_model_and_token()
        if not user_text.strip():
            st.warning("Enter a message first.")
        elif active_model.startswith("YOUR_HF_USERNAME"):
            st.info("The model is not connected yet: set HF_MODEL to your Hugging Face repository.")
        else:
            try:
                top = classify(user_text)
            except Exception as exc:
                st.error(f"The model could not be loaded or run: {type(exc).__name__}: {exc}")
                with st.expander("Traceback & debug info"):
                    st.code(traceback.format_exc())
                    st.write({
                        "HF_MODEL": active_model,
                        "HF_TOKEN_set": bool(active_token),
                        "RES_exists": os.path.isdir(RES),
                    })
            else:
                label, prob = top[0]
                prio = PRIORITY_MAP.get(label, "normal")
                m1, m2, m3 = st.columns(3)
                m1.metric("Predicted category", label)
                m2.metric("Confidence", f"{prob:.0%}")
                m3.metric("Priority", "🔴 HIGH" if prio == "high" else "🟢 normal")
                if prob < 0.5:
                    st.info("The model is not sure about this message: the top category has "
                            "less than 50% probability. A person should check it.")
                st.markdown("**Most likely categories**")
                top5 = pd.DataFrame(top[:5], columns=["Category", "Probability"])
                top5["Priority"] = top5["Category"].map(PRIORITY_MAP)
                st.dataframe(top5, hide_index=True, width="stretch",
                             column_config={"Probability": st.column_config.ProgressColumn(
                                 "Probability", min_value=0.0, max_value=1.0, format="%.2f")})
                with st.expander("Text given to the model"):
                    st.code(clean_text(user_text))
    st.caption("Prototype trained on English disaster tweets (HumAID). Priority is a rule "
               "based on the predicted category, not a human urgency judgement. "
               "Do not use it for real emergencies.")

# ---------------------------------------------------------- 1) queue
with tab_q:
    if "seed" not in st.session_state:
        st.session_state.seed = 0

    def new_batch():
        st.session_state.seed += 1

    with st.sidebar:
        st.header("Message queue controls")
        model_name = st.selectbox("Model", available)
        n = st.slider("Messages in the incoming batch", 20, 500, 50, step=10)
        st.button("Load a new batch of messages", on_click=new_batch)
        events = ["All"] + sorted(base["event"].unique())
        event = st.selectbox("Event", events)
        prio_filter = st.radio("Show priority", ["All", "high", "normal"])
        min_score = st.slider("Minimum confidence / agreement", 0.0, 1.0, 0.0, step=0.05)
        show_truth = st.checkbox("Evaluation mode: show the true category", value=False)

    key = MODELS[model_name]
    df = views[key]
    cats = pd.DataFrame({k: v.set_index("tweet_id")["prediction"] for k, v in views.items()})
    pool = df if event == "All" else df[df["event"] == event]
    batch = pool.sample(min(n, len(pool)), random_state=st.session_state.seed).copy()
    if prio_filter != "All":
        batch = batch[batch["priority"] == prio_filter]
    batch = batch[batch["score"].fillna(1.0) >= min_score]

    same = cats.reindex(batch["tweet_id"]).eq(batch["prediction"].values, axis=0).sum(axis=1)
    batch["agree"] = same.values
    batch["rank"] = batch["priority"].map({"high": 0, "normal": 1})
    batch = batch.sort_values(["rank", "score"], ascending=[True, False])
    batch["Priority"] = batch["priority"].map({"high": "🔴 HIGH", "normal": "🟢 normal"})
    batch["Models agreeing"] = batch["agree"].astype(str) + f" / {len(views)}"

    c1, c2, c3 = st.columns(3)
    c1.metric("Messages shown", len(batch))
    c2.metric("High priority", int((batch["priority"] == "high").sum()))
    c3.metric("Normal priority", int((batch["priority"] == "normal").sum()))
    st.caption(f"Score column for {model_name}: {SCORE_NAME[key]}. "
               + ("It is the model's own probability." if key in scores else
                  "BERTweet and RoBERTa export no probabilities, so this is the share "
                  "of the 3 training seeds that predict the same category."))

    if len(batch):
        cc = batch.groupby(["prediction", "priority"]).size().reset_index(name="messages")
        st.altair_chart(
            alt.Chart(cc).mark_bar().encode(
                y=alt.Y("prediction:N", sort="-x", title="Predicted category", axis=alt.Axis(labelLimit=380)),
                x=alt.X("messages:Q", title="Messages in this batch"),
                color=alt.Color("priority:N", scale=PRIO_COLORS, title="Priority"),
                tooltip=["prediction", "priority", "messages"]
            ).properties(height=260), width="stretch")

    cols = ["Priority", "tweet_text", "prediction", "score", "Models agreeing", "event"]
    names = {"tweet_text": "Message", "prediction": "Predicted category",
             "score": SCORE_NAME[key], "event": "Event"}
    if show_truth:
        batch["Correct?"] = np.where(batch["prediction"] == batch["class_label"], "✔", "✘")
        cols += ["class_label", "Correct?"]
        names["class_label"] = "True category"
    view = batch[cols].rename(columns=names)
    st.dataframe(
        view, width="stretch", hide_index=True, height=600,
        column_config={
            SCORE_NAME[key]: st.column_config.ProgressColumn(
                SCORE_NAME[key], min_value=0.0, max_value=1.0, format="%.2f"),
            "Message": st.column_config.TextColumn("Message", width="medium"),
        })

# ---------------------------------------------------- 2) comparison
with tab_cmp:
    m10 = read_csv_safe("metrics_10_classes.csv", index_col=0)
    pcf = read_csv_safe("per_class_f1.csv", index_col=0)
    st.subheader("Category classification (10 categories)")
    if m10 is not None:
        st.dataframe(m10.style.format("{:.4f}").highlight_max(axis=0, color="#1f5f3a"),
                     width="stretch")
        long = m10[["Accuracy", "Macro-F1", "Weighted-F1"]].reset_index().melt(
            "model", var_name="Metric", value_name="Score")
        st.altair_chart(
            alt.Chart(long).mark_bar().encode(
                x=alt.X("model:N", title=None, sort=list(m10.index)),
                xOffset="Metric:N", y=alt.Y("Score:Q", scale=alt.Scale(domain=[0.6, 0.85])),
                color="Metric:N", tooltip=["model", "Metric", alt.Tooltip("Score:Q", format=".4f")]
            ).properties(height=320), width="stretch")
        st.caption("BERTweet and RoBERTa: mean over 3 seeds. The y axis starts at 0.6.")
    else:
        st.info("results/metrics_10_classes.csv not found. Run python src/evaluate.py.")
    st.subheader("F1 per category")
    if pcf is not None:
        long = pcf.reset_index().rename(columns={pcf.index.name or "index": "category"})
        long = long.rename(columns={long.columns[0]: "category"}).melt(
            "category", var_name="model", value_name="F1")
        order = pcf.mean(axis=1).sort_values().index.tolist()
        st.altair_chart(
            alt.Chart(long).mark_bar().encode(
                y=alt.Y("category:N", sort=order, title=None, axis=alt.Axis(labelLimit=380)),
                yOffset="model:N", x=alt.X("F1:Q", scale=alt.Scale(domain=[0, 1])),
                color="model:N", tooltip=["category", "model", alt.Tooltip("F1:Q", format=".3f")]
            ).properties(height=520), width="stretch")
        st.caption("Categories are sorted from the hardest (top) to the easiest (bottom).")

# --------------------------------------------------- 3) priority safety
with tab_safe:
    st.subheader("High/normal priority")
    mp = read_csv_safe("metrics_priority.csv", index_col=0)
    if mp is not None:
        st.dataframe(mp.style.format("{:.4f}").highlight_max(axis=0, color="#1f5f3a"),
                     width="stretch")
    st.markdown("**The two kinds of priority mistake** (test set, mean over seeds)")
    sf = safety_table(base, runs)
    long = sf.melt("model", ["Missed urgent (ranked normal)",
                             "False alarm (normal ranked urgent)"],
                   var_name="Mistake", value_name="Messages")
    st.altair_chart(
        alt.Chart(long).mark_bar().encode(
            x=alt.X("model:N", title=None, sort=list(sf["model"])), xOffset="Mistake:N",
            y="Messages:Q", color=alt.Color("Mistake:N", scale=alt.Scale(
                domain=["Missed urgent (ranked normal)", "False alarm (normal ranked urgent)"],
                range=["#d62728", "#ff9896"]), legend=alt.Legend(orient="bottom", labelLimit=400)),
            tooltip=["model", "Mistake", "Messages"]).properties(height=320),
        width="stretch")
    st.dataframe(sf.style.format({"Missed share of urgent": "{:.1%}"}),
                 hide_index=True, width="stretch")
    st.caption("A missed urgent message is the dangerous error: it would be listed "
               "below normal messages in the queue.")

    st.markdown("**High-priority share per event**")
    pm = st.selectbox("Model", available, key="ev_model")
    v = views[MODELS[pm]]
    ev = v.groupby("event").agg(
        true_high=("true_priority", lambda s: (s == "high").mean()),
        predicted_high=("priority", lambda s: (s == "high").mean()),
        messages=("tweet_id", "count")).reset_index()
    long = ev.melt(["event", "messages"], ["true_high", "predicted_high"],
                   var_name="Share of", value_name="Share")
    st.altair_chart(
        alt.Chart(long).mark_bar().encode(
            y=alt.Y("event:N", sort="-x", title=None, axis=alt.Axis(labelLimit=380)), yOffset="Share of:N",
            x=alt.X("Share:Q", axis=alt.Axis(format="%")), color="Share of:N",
            tooltip=["event", "Share of", alt.Tooltip("Share:Q", format=".1%"), "messages"]
        ).properties(height=560), width="stretch")

# ---------------------------------------------------- 4) confusion matrix
with tab_cm:
    cm_name = st.selectbox("Model", available, key="cm_model")
    v = views[MODELS[cm_name]]
    ct = pd.crosstab(v["class_label"], v["prediction"], normalize="index")
    ct = ct.reindex(index=sorted(ct.index), columns=sorted(ct.index), fill_value=0)
    long = ct.reset_index().melt("class_label", var_name="predicted", value_name="share")
    heat = alt.Chart(long).mark_rect().encode(
        x=alt.X("predicted:N", title="Predicted category", axis=alt.Axis(labelLimit=380)),
        y=alt.Y("class_label:N", title="True category", axis=alt.Axis(labelLimit=380)),
        color=alt.Color("share:Q", scale=alt.Scale(scheme="viridis", domain=[0, 1]),
                        legend=None),
        tooltip=["class_label", "predicted", alt.Tooltip("share:Q", format=".2f")])
    txt = alt.Chart(long).mark_text(fontSize=11).encode(
        x="predicted:N", y="class_label:N",
        text=alt.Text("share:Q", format=".2f"),
        color=alt.condition(alt.datum.share > 0.5, alt.value("black"), alt.value("white")))
    st.altair_chart((heat + txt).properties(height=560), width="stretch")
    st.caption("Each row sums to 1: the share of true messages of that category "
               "that the model assigned to each predicted category. "
               + ("Shown for the seed-42 run." if MODELS[cm_name] in ("bertweet", "roberta") else ""))

# ---------------------------------------------------------- 5) errors
with tab_err:
    ea = read_csv_safe("error_analysis_50.csv")
    if ea is None:
        st.info("results/error_analysis_50.csv not found.")
    else:
        st.subheader("Manual analysis of 50 errors")
        st.caption("Sample: 5 errors per true category from RoBERTa (seed 42). "
                   "The counts describe this sample, not the real error rates.")
        left, right = st.columns(2)
        counts = ea["error_type"].value_counts().reset_index()
        counts.columns = ["error_type", "errors"]
        left.altair_chart(
            alt.Chart(counts).mark_bar().encode(
                y=alt.Y("error_type:N", sort="-x", title=None, axis=alt.Axis(labelLimit=380)), x="errors:Q",
                tooltip=["error_type", "errors"]).properties(height=240,
                title="Error types"), width="stretch")
        eff = ea.groupby(["error_type", "priority_effect"]).size().reset_index(name="errors")
        right.altair_chart(
            alt.Chart(eff).mark_bar().encode(
                y=alt.Y("error_type:N", title=None, axis=alt.Axis(labelLimit=380)), x="errors:Q",
                color=alt.Color("priority_effect:N", scale=alt.Scale(
                    domain=["missed_high", "false_alarm", "same_priority"],
                    range=["#d62728", "#ff7f0e", "#7f7f7f"])),
                tooltip=["error_type", "priority_effect", "errors"]
            ).properties(height=240, title="Effect on priority"), width="stretch")
        f1, f2 = st.columns(2)
        types = f1.multiselect("Error type", sorted(ea["error_type"].unique()))
        effects = f2.multiselect("Priority effect", sorted(ea["priority_effect"].unique()))
        sub = ea
        if types:
            sub = sub[sub["error_type"].isin(types)]
        if effects:
            sub = sub[sub["priority_effect"].isin(effects)]
        st.dataframe(
            sub[["tweet_text", "class_label", "prediction", "error_type",
                 "priority_effect", "comment"]].rename(columns={
                     "tweet_text": "Message", "class_label": "True category",
                     "prediction": "Predicted"}),
            width="stretch", hide_index=True, height=420,
            column_config={"Message": st.column_config.TextColumn(width="large"),
                           "comment": st.column_config.TextColumn("Comment", width="large")})
