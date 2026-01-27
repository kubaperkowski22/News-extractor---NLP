import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

TRAIN_FILE = 'training_set.csv'
TEST_FILE = 'testing_set.csv'
MODEL_FILENAME = 'event_classifier_svm.pkl'

def train_and_evaluate():
    print("--- 1. Ładowanie danych ---")
    try:
        df_train = pd.read_csv(TRAIN_FILE, sep=";")
        df_test = pd.read_csv(TEST_FILE, sep=";")
        
        df_train = df_train.dropna(subset=['text', 'label'])
        df_test = df_test.dropna(subset=['text', 'label'])

        # liczba zdań w każdej kategorii
        print(f"\nLiczba zdań w zbiorze TRENINGOWYM ({len(df_train)}):")
        print(df_train['label'].value_counts())
        
        print(f"\nLiczba zdań w zbiorze TESTOWYM ({len(df_test)}):")
        print(df_test['label'].value_counts())
        #------

    except FileNotFoundError:
        print("Nie znaleziono plików csv.")
        return

    print("\n--- 2. Pipeline ---")
    
    model = Pipeline([
        ('tfidf', TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),  #patrzy na pary słów np "strzelił gola"
            min_df=2             #ignoruje słowa które wystąpiły tylko raz (szum)
        )),
        ('clf', SVC(
            kernel='linear', 
            probability=True,
            class_weight='balanced' #różna ilość zdań dla każdej kategorii ma mniejsze znaczenie
        )) 
    ])

    print("\n--- 3. Trenowanie modelu ---")
    model.fit(df_train['text'], df_train['label'])
    print("Model wytrenowany.")

    print("\n--- 4. Ewaluacja na zbiorze testowym ---")
    predictions = model.predict(df_test['text'])

    print(classification_report(df_test['label'], predictions))
    
    acc = accuracy_score(df_test['label'], predictions)
    print(f"Dokładność (Accuracy): {acc:.4f}")

    print("\n--- 5. generowanie macierzy pomyłek ---")
    cm = confusion_matrix(df_test['label'], predictions)
    labels = sorted(df_test['label'].unique())

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=labels, yticklabels=labels, cmap='Blues')
    plt.ylabel('Prawdziwa kategoria')
    plt.xlabel('Przewidziana kategoria')
    plt.title('Macierz Pomyłek')
    plt.show()
    plt.savefig("macierz_pomylek_svm.png", dpi=300, bbox_inches="tight")

    print(f"\n--- 6. Zapisywanie modelu ---")
    joblib.dump(model, MODEL_FILENAME)
    print("Model zapisany")

if __name__ == "__main__":
    train_and_evaluate()