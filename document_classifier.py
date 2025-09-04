import numpy as np
import pandas as pd
import re
import os
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import joblib
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# This classifier is INTENTIONALLY filename-based. It trains 5 models for experimentation.

class DocumentClassifier:
    def __init__(self):
        self.label_encoder = LabelEncoder()
        self.vectorizer = TfidfVectorizer(max_features=1000, ngram_range=(1, 2))
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.document_categories = {
            'letter': ['letter'], 'form': ['form'], 'email': ['email'], 'advertisement': ['ad'],
            'scientific_report': ['report'], 'scientific_publication': ['publication', 'paper'],
            'specification': ['spec'], 'news_article': ['news', 'article'], 'budget': ['budget'],
            'invoice': ['invoice', 'bill', 'receipt'], 'presentation': ['presentation', 'slides'],
            'questionnaire': ['questionnaire', 'survey'], 'resume': ['resume', 'cv'], 'memo': ['memo']
        }

    def preprocess_filename(self, filename):
        name = os.path.splitext(filename)[0].lower()
        name = re.sub(r'[._-]', ' ', name)
        name = re.sub(r'[^a-z\s]', '', name)
        return ' '.join(name.split())

    def extract_features(self, filenames):
        features_list = []
        for filename in tqdm(filenames, desc="Extracting filename features"):
            processed_name = self.preprocess_filename(filename)
            feature_dict = {'processed_text': processed_name}
            for category, keywords in self.document_categories.items():
                feature_dict[f'contains_{category}'] = any(kw in processed_name for kw in keywords)
            features_list.append(feature_dict)
        return pd.DataFrame(features_list)

    def train_and_evaluate(self, df_path, filename_column='filename', label_column='label'):
        print("--- Starting Full ML Model Training and Evaluation ---")
        df = pd.read_csv(df_path)
        
        features_df = self.extract_features(df[filename_column])
        text_features = self.vectorizer.fit_transform(features_df['processed_text'])
        text_features_df = pd.DataFrame(text_features.toarray(), columns=self.vectorizer.get_feature_names_out())
        X = pd.concat([features_df.drop('processed_text', axis=1), text_features_df], axis=1)
        y = self.label_encoder.fit_transform(df[label_column])
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        
        models_to_train = {
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'SVM': SVC(kernel='linear', probability=True, random_state=42), # probability=True is key
            'Naive Bayes': MultinomialNB(),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
        }

        print("\n--- Training All Models ---")
        for name, model in models_to_train.items():
            print(f"Training {name}...")
            model.fit(X_train, y_train)
            self.models[name] = model

        print("\n--- Evaluating All Models ---")
        results = {}
        for name, model in self.models.items():
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            results[name] = accuracy
            print(f"{name} Accuracy: {accuracy:.4f}")

        self.best_model_name = max(results, key=results.get)
        self.best_model = self.models[self.best_model_name]
        print(f"\nBest performing model is '{self.best_model_name}' with accuracy: {results[self.best_model_name]:.4f}")
        
        self.detailed_evaluation(X_test, y_test)
        self._save_evaluation_results(results, self.best_model_name)

    def detailed_evaluation(self, X_test, y_test):
        print(f"\n--- Detailed Report for Best Model: {self.best_model_name} ---")
        y_pred = self.best_model.predict(X_test)
        print(classification_report(y_test, y_pred, target_names=self.label_encoder.classes_))
        
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.label_encoder.classes_,
                   yticklabels=self.label_encoder.classes_)
        plt.title(f'Confusion Matrix - {self.best_model_name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        os.makedirs('visualizations', exist_ok=True)
        plt.savefig('visualizations/confusion_matrix_best_model.png')
        plt.close()
        print("Confusion matrix for the best model saved to 'visualizations/'.")

    def predict(self, filenames: list):
        if self.best_model is None:
            raise ValueError("Model is not loaded or trained.")
        
        features_df = self.extract_features(filenames)
        text_features = self.vectorizer.transform(features_df['processed_text'])
        text_features_df = pd.DataFrame(text_features.toarray(), columns=self.vectorizer.get_feature_names_out())
        X_new = pd.concat([features_df.drop('processed_text', axis=1), text_features_df], axis=1)
        
        probabilities = self.best_model.predict_proba(X_new)
        best_class_indices = np.argmax(probabilities, axis=1)
        confidences = probabilities[np.arange(len(best_class_indices)), best_class_indices]
        predictions_encoded = self.best_model.predict(X_new)
        predicted_labels = self.label_encoder.inverse_transform(predictions_encoded)
        
        return list(zip(predicted_labels, confidences))

    def save_model_artifacts(self, output_dir='models'):
        os.makedirs(output_dir, exist_ok=True)
        joblib.dump(self.best_model, os.path.join(output_dir, 'best_model.pkl'))
        joblib.dump(self.vectorizer, os.path.join(output_dir, 'vectorizer.pkl'))
        joblib.dump(self.label_encoder, os.path.join(output_dir, 'label_encoder.pkl'))
        print(f"\nBest model ('{self.best_model_name}') and artifacts saved to '{output_dir}/'")

    def _save_evaluation_results(self, results, best_model_name, output_dir='visualizations'):
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, 'model_results.json')
        data_to_save = {
            'model_accuracies': results,
            'best_model_name': best_model_name,
        }
        with open(output_path, 'w') as f:
            json.dump(data_to_save, f, indent=4)
        print(f"Evaluation results for all models saved to '{output_path}'")

def main():
    dataset_path = "business_documents_dataset_cleaned.csv"
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset '{dataset_path}' not found.")
        return
        
    classifier = DocumentClassifier()
    classifier.train_and_evaluate(dataset_path)
    classifier.save_model_artifacts()

if __name__ == "__main__":
    main()