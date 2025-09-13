import re
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
import xgboost as xgb
import torch
from transformers import AutoTokenizer, AutoModel


class TextClassifier:
    def __init__(self, embedding_method="bert", model_name="distilbert-base-uncased"):
        """Initialize the text classifier with the specified embedding method."""
        self.embedding_method = embedding_method
        self.vectorizer = None
        self.classifier = None
        self.label_mapping = {}
        self.reverse_label_mapping = {}

        if embedding_method == "bert":
            print("🔄 Loading Hugging Face BERT model...")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name)

    def preprocess_data(self, file_path):
        """Extract only ticket number and classify issue."""
        print(f"📂 Reading from {file_path}")
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
        except FileNotFoundError:
            print(f"❌ Error: File not found at {file_path}")
            return pd.DataFrame()

        rows = []
        ticket_pattern = re.findall(
            r"(Ticket\s*#\w+-\d+.*?)(?=Ticket\s*#|\Z)", 
            content, 
            re.DOTALL | re.IGNORECASE
        )

        for ticket_text in ticket_pattern:
            ticket_number_match = re.search(r"(Ticket\s*#\w+-\d+)", ticket_text)
            if not ticket_number_match:
                continue

            ticket_number = ticket_number_match.group(1).strip()
            issue_text = ticket_text.lower()

            # Rule-based classification
            if "database" in issue_text:
                y_label = "database crash"
            elif "software" in issue_text or "application" in issue_text:
                y_label = "software crash"
            elif "server" in issue_text or "power supply" in issue_text:
                y_label = "server crash"
            elif any(k in issue_text for k in ["system", "cpu", "memory", "blue screen", "thermal"]):
                y_label = "system crash"
            elif any(k in issue_text for k in ["network", "connection", "nic", "ethernet"]):
                y_label = "network issue"
            else:
                y_label = "other issue"

            rows.append({
                "x_text": issue_text,
                "y_label": y_label,
                "ticket_number": ticket_number
            })

        df = pd.DataFrame(rows)
        print(f"✅ Found {len(df)} tickets.")
        return df

    def create_embeddings(self, texts):
        """Generate embeddings based on chosen method."""
        print(f"🔢 Embedding with: {self.embedding_method}")

        if self.embedding_method == "count":
            if self.vectorizer is None:
                self.vectorizer = CountVectorizer()
                return self.vectorizer.fit_transform(texts).toarray()
            return self.vectorizer.transform(texts).toarray()

        elif self.embedding_method == "tfidf":
            if self.vectorizer is None:
                self.vectorizer = TfidfVectorizer()
                return self.vectorizer.fit_transform(texts).toarray()
            return self.vectorizer.transform(texts).toarray()

        elif self.embedding_method == "bert":
            inputs = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True)
            with torch.no_grad():
                outputs = self.model(**inputs)
            return outputs.last_hidden_state.mean(dim=1).numpy()

        else:
            raise ValueError(f"Unknown embedding method: {self.embedding_method}")

    def train_and_predict_all(self, df):
        """Train classifier and predict labels for all tickets."""
        if df.empty:
            print("❌ No data to train.")
            return df

        # Encode labels
        unique_labels = df["y_label"].unique()
        self.label_mapping = {lab: i for i, lab in enumerate(unique_labels)}
        self.reverse_label_mapping = {i: lab for lab, i in self.label_mapping.items()}
        y = df["y_label"].map(self.label_mapping).values

        embeddings = self.create_embeddings(df["x_text"].tolist())

        print("\n🚀 Training XGBoost model...")
        self.classifier = xgb.XGBClassifier(use_label_encoder=False, eval_metric="logloss")
        self.classifier.fit(embeddings, y)

        y_pred = self.classifier.predict(embeddings)
        df["predicted_label"] = [self.reverse_label_mapping[i] for i in y_pred]

        # Accuracy
        acc = accuracy_score(y, y_pred)
        print(f"\n📊 Accuracy on training data: {acc:.4f}")

        # Classification report
        print("\n📑 Classification Report:")
        print(classification_report(y, y_pred, target_names=unique_labels))

        # Display results
        print("\n--- Results on all tickets ---")
        print(df[["ticket_number", "y_label", "predicted_label"]].to_string(index=False))

        out_file = f"ticket_predictions_{self.embedding_method}.csv"
        df.to_csv(out_file, index=False)
        print(f"\n💾 Saved predictions to {out_file}")

        return df


if __name__ == "__main__":
    combined_file_path = "C:/Users/shkso/OneDrive/Desktop/html_text_project/data/combined_html_content.txt"
    methods = ["count", "tfidf", "bert"]

    for m in methods:
        print(f"\n================ {m.upper()} ================")
        clf = TextClassifier(embedding_method=m)
        df = clf.preprocess_data(combined_file_path)
        if not df.empty:
            clf.train_and_predict_all(df)
