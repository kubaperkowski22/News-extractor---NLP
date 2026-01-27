import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

TRAIN_FILE = 'training_set.csv'
TEST_FILE = 'testing_set.csv'

MODEL_FILENAME = 'event_classifier_rf.pkl' 

def train_and_evaluate_rf():
    print("--- 1. Ładowanie danych ---")
    try:
        df_train = pd.read_csv(TRAIN_FILE, sep=";")
        df_test = pd.read_csv(TEST_FILE, sep=";")
        
        df_train = df_train.dropna(subset=['text', 'label'])
        df_test = df_test.dropna(subset=['text', 'label'])

    except FileNotFoundError:
        print("Nie znaleziono plików CSV.")
        return

    print("\n--- 2. Pipeline ---")
    
    model = Pipeline([
        ('tfidf', TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            min_df=2
        )),
        
        ('clf', RandomForestClassifier(
            n_estimators=100,   #liczba drzew w lesie
            class_weight='balanced',
            random_state=42,
            n_jobs=-1   #wszystkie rdzenie procesora do szybszego liczenia
        )) 
    ])

    print("\n--- 3. Trenowanie modelu ---")
    model.fit(df_train['text'], df_train['label'])
    print("Model wytrenowany.")

    print("\n--- 4. Ewaluacja na zbiorze testowym ---")
    predictions = model.predict(df_test['text'])

    # Raport
    print(classification_report(df_test['label'], predictions))
    
    acc = accuracy_score(df_test['label'], predictions)
    print(f"Dokładność (Accuracy): {acc:.4f}")

    print("\n--- 5. Generowanie macierzy pomylek ---")
    cm = confusion_matrix(df_test['label'], predictions)
    labels = sorted(df_test['label'].unique())

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=labels, yticklabels=labels, cmap='Greens') # Zmienilem kolor na zielony dla rozróżnienia
    plt.ylabel('Prawdziwa kategoria')
    plt.xlabel('Przewidziana kategoria')
    plt.title('Macierz Pomyłek - Random Forest')
    plt.show()
    plt.savefig("macierz_pomylek_rf.png", dpi=300, bbox_inches="tight")

    print(f"\n--- 6. Zapisywanie modelu ---")
    joblib.dump(model, MODEL_FILENAME)
    print("Model zapisany")

if __name__ == "__main__":
    train_and_evaluate_rf()