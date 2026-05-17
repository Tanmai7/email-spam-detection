import re
import string
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_curve, auc)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

# Advanced preprocessing imports
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import emoji
from wordcloud import WordCloud

# Download required NLTK data
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

DEFAULT_DATA_PATHS = [
    Path("datasets/spam.csv"),
    Path("datasets/combined_data.csv"),
    Path("spam.csv"),
]

st.set_page_config(
    page_title="Email Spam Detection Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("📧 Email Spam Detection System")
st.markdown(
    "This dashboard trains and evaluates spam detection models using a CSV dataset."
)
st.markdown("---")


@st.cache_data(show_spinner=False)
def load_dataset_from_path(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, encoding="latin-1")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="utf-8", errors="replace")


def normalize_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(col).strip().lower() for col in df.columns]

    if "label" not in df.columns:
        if "v1" in df.columns and "v2" in df.columns:
            df = df.rename(columns={"v1": "label", "v2": "text"})
        elif "type" in df.columns and "message" in df.columns:
            df = df.rename(columns={"type": "label", "message": "text"})

    if "message" in df.columns and "text" not in df.columns:
        df = df.rename(columns={"message": "text"})

    df = df.loc[:, [col for col in df.columns if col in {"label", "text"}]]
    df = df.dropna(subset=["label", "text"]).reset_index(drop=True)

    df["label"] = (
        df["label"].astype(str)
        .str.strip()
        .str.lower()
        .replace({"ham": "ham", "spam": "spam"})
    )
    df["label"] = df["label"].apply(lambda value: "spam" if "spam" in value else "ham" if "ham" in value else None)
    df = df.dropna(subset=["label"]).reset_index(drop=True)
    df["text"] = df["text"].astype(str)
    df = df[df["text"].str.strip().astype(bool)].reset_index(drop=True)
    return df


def find_default_dataset() -> Path | None:
    for path in DEFAULT_DATA_PATHS:
        if path.exists():
            return path
    return None


def clean_text(text: str) -> str:
    text = str(text).lower()
    # Remove URLs
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    # Remove email addresses
    text = re.sub(r"\S+@\S+", " ", text)
    # Convert emojis to text descriptions
    text = emoji.demojize(text, delimiters=(" ", " "))
    # Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))
    # Remove numbers
    text = re.sub(r"\d+", " ", text)
    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()
    # Tokenize and lemmatize
    tokens = text.split()
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return ' '.join(tokens)


def train_models(X_train, X_test, y_train, y_test):
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words="english")

    model_definitions = {
        "Multinomial Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000, dual=False),
        "Support Vector Machine": SVC(kernel="linear", probability=True, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    }

    results = []
    trained_models = {}

    for model_name, classifier in model_definitions.items():
        pipeline = Pipeline(
            [
                ("tfidf", vectorizer),
                ("classifier", classifier),
            ]
        )
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        y_test_binary = y_test.map({"ham": 0, "spam": 1})
        y_pred_binary = pd.Series(y_pred).map({"ham": 0, "spam": 1})
        
        auc_score = None
        if hasattr(pipeline.named_steps["classifier"], "predict_proba"):
            y_pred_proba = pipeline.predict_proba(X_test)[:, 1]  # Probability of spam
            fpr, tpr, _ = roc_curve(y_test_binary, y_pred_proba)
            auc_score = auc(fpr, tpr)
        
        results.append(
            {
                "Model": model_name,
                "Accuracy": accuracy_score(y_test, y_pred),
                "Precision": precision_score(y_test, y_pred, pos_label="spam"),
                "Recall": recall_score(y_test, y_pred, pos_label="spam"),
                "F1-Score": f1_score(y_test, y_pred, pos_label="spam"),
                "AUC": auc_score,
            }
        )
        trained_models[model_name] = (pipeline, y_pred)

    return pd.DataFrame(results).round(3), trained_models


def display_feature_importance(model_pipeline: Pipeline):
    classifier = model_pipeline.named_steps["classifier"]
    if not hasattr(classifier, "coef_"):
        return

    vectorizer = model_pipeline.named_steps["tfidf"]
    feature_names = vectorizer.get_feature_names_out()
    coefficients = classifier.coef_[0]
    feature_scores = pd.Series(coefficients, index=feature_names)
    spam_terms = feature_scores.sort_values(ascending=False).head(20)
    ham_terms = feature_scores.sort_values().head(20)

    st.write("### Top Features for Spam and Ham")
    st.dataframe(
        pd.concat(
            [spam_terms.rename("spam_score"), ham_terms.rename("ham_score")],
            axis=1,
        ).reset_index().rename(columns={"index": "word"})
    )
    
    # Word Cloud for Spam terms
    st.write("### Spam Keywords Word Cloud")
    spam_dict = dict(zip(spam_terms.index, spam_terms.values))
    spam_wc = WordCloud(width=800, height=400, background_color='white').generate_from_frequencies(spam_dict)
    fig_spam, ax_spam = plt.subplots(figsize=(10, 5))
    ax_spam.imshow(spam_wc, interpolation='bilinear')
    ax_spam.axis('off')
    ax_spam.set_title('Spam Keywords')
    st.pyplot(fig_spam)


def main():
    st.sidebar.markdown("## Dataset & Model Settings")
    uploaded_file = st.sidebar.file_uploader("Upload a CSV dataset", type="csv")
    selected_model_name = st.sidebar.selectbox(
        "Select classification model",
        ["Multinomial Naive Bayes", "Logistic Regression", "Support Vector Machine", "Random Forest"],
    )
    test_size = st.sidebar.slider("Test set size (%)", 10, 40, 20, 5)
    st.sidebar.markdown(
        "Upload a dataset or use the default `datasets/spam.csv` file if available."
    )

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.success("✅ Uploaded dataset loaded successfully.")
    else:
        default_path = find_default_dataset()
        if default_path is None:
            st.error(
                "No dataset found. Upload a CSV file or place `spam.csv` in the `datasets/` folder."
            )
            return
        df = load_dataset_from_path(default_path)
        st.info(f"Loaded default dataset from `{default_path}`.")

    df = normalize_dataset(df)
    if df.empty:
        st.error("The dataset does not contain valid `label` and `text` columns.")
        return

    df["clean_text"] = df["text"].apply(clean_text)

    st.subheader("Dataset Summary")
    st.write(f"Rows: {len(df)} | Spam: {df['label'].eq('spam').sum()} | Ham: {df['label'].eq('ham').sum()}")
    st.dataframe(df[["label", "text"]].head(5))

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.countplot(data=df, x="label", palette=["#34a853", "#ea4335"], ax=ax)
    ax.set_title("Spam vs Ham Distribution")
    ax.set_xlabel("")
    st.pyplot(fig)

    X = df["clean_text"]
    y = df["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size / 100.0, random_state=42, stratify=y
    )

    metrics_df, trained_models = train_models(X_train, X_test, y_train, y_test)
    st.subheader("Model Performance")
    st.dataframe(metrics_df)

    if selected_model_name not in trained_models:
        st.error("Selected model is not available.")
        return

    selected_pipeline, selected_pred = trained_models[selected_model_name]
    st.markdown(f"## Selected model: **{selected_model_name}**")

    st.write(
        "### Evaluation Metrics for the selected model on the test set"
    )
    selected_metrics = metrics_df[metrics_df["Model"] == selected_model_name].iloc[0]
    cols = st.columns(5)
    cols[0].metric("Accuracy", f"{selected_metrics['Accuracy']:.3f}")
    cols[1].metric("Precision", f"{selected_metrics['Precision']:.3f}")
    cols[2].metric("Recall", f"{selected_metrics['Recall']:.3f}")
    cols[3].metric("F1 Score", f"{selected_metrics['F1-Score']:.3f}")
    cols[4].metric("AUC", f"{selected_metrics['AUC']:.3f}" if selected_metrics['AUC'] is not None else "N/A")

    cm = confusion_matrix(y_test, selected_pred, labels=["ham", "spam"])
    fig_cm, ax_cm = plt.subplots(figsize=(6, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Ham", "Spam"],
        yticklabels=["Ham", "Spam"],
        ax=ax_cm,
    )
    ax_cm.set_xlabel("Predicted")
    ax_cm.set_ylabel("Actual")
    st.pyplot(fig_cm)

    st.markdown("### Classification Report")
    st.code(classification_report(y_test, selected_pred, target_names=["Ham", "Spam"]))

    display_feature_importance(selected_pipeline)

    st.markdown("---")
    st.subheader("Single Message Prediction")
    user_text = st.text_area("Enter a message to classify as spam or ham")
    if user_text:
        prediction = selected_pipeline.predict([clean_text(user_text)])[0]
        result_text = "🚨 Spam" if prediction == "spam" else "✅ Ham"
        st.write(f"**Prediction:** {result_text}")
        if hasattr(selected_pipeline, "predict_proba"):
            proba = selected_pipeline.predict_proba([clean_text(user_text)])[0]
            spam_idx = list(selected_pipeline.classes_).index("spam")
            ham_idx = list(selected_pipeline.classes_).index("ham")
            st.write(f"Spam probability: {proba[spam_idx]:.3f}")
            st.write(f"Ham probability: {proba[ham_idx]:.3f}")

    st.markdown("---")
    st.subheader("Sample Predictions from the Test Set")
    sample_size = min(5, len(X_test))
    sample_indices = X_test.sample(sample_size, random_state=42).index
    sample_messages = X_test.loc[sample_indices]
    sample_labels = y_test.loc[sample_indices]

    sample_df = pd.DataFrame(
        {
            "Message": sample_messages.values,
            "True Label": sample_labels.values,
        }
    )
    sample_df["Predicted"] = sample_df["Message"].apply(
        lambda text: selected_pipeline.predict([text])[0]
    )
    st.dataframe(sample_df.reset_index(drop=True))

    st.markdown("---")
    st.success("✅ Spam detection dashboard is running successfully.")


if __name__ == "__main__":
    main()
