import streamlit as st
import joblib
import spacy
import os

MODELS_DIR = "."
SPACY_MODEL = "pl_core_news_lg"

MODEL_FILES = {
    "SVM (Support Vector Machine)": "event_classifier_svm.pkl",
    "Random Forest (Las Losowy)": "event_classifier_rf.pkl",
    "Naive Bayes (Naiwny Bayes)": "event_classifier_nb.pkl"
}

TRIGGERS = {
    "biznes": ["kupić", "sprzedać", "zainwestować", "przejąć", "bankrutować", "zarobić", "podpisać", "stracić"],
    "polityka": ["głosować", "wygrać", "kandydować", "uchwalić", "mianować", "odwołać", "obiecać", "krytykować"],
    "jedzenie": ["zjeść", "ugotować", "zamówić", "upiec", "przyrządzić", "wypić", "smakować", "pokroić"],
    "szkoła": ["zdać", "oblać", "uczyć", "zaliczyć", "odrobić", "studiować", "wagarować", "napisać"],
    "sport": ["wygrać", "przegrać", "zremisować", "strzelić", "zdobyć", "trenować", "obronić", "faulować"]
}


@st.cache_resource
def load_nlp():
    try:
        return spacy.load(SPACY_MODEL)
    except OSError:
        return None

def load_classifier(model_filename):
    path = os.path.join(MODELS_DIR, model_filename)
    if not os.path.exists(path):
        return None
    return joblib.load(path)

def extract_details(text, category, nlp):
    if category == "brak_zdarzenia" or category not in TRIGGERS:
        return None

    doc = nlp(text)
    data = {"Trigger": "-", "Kto": "-", "Co": "-", "Gdzie": "-"}
    
    trigger = None
    allowed_triggers = TRIGGERS[category]

    for token in doc:
        if token.pos_ == "VERB" and token.lemma_ in allowed_triggers:
            trigger = token
            data["Trigger"] = token.text
            break
    
    if not trigger:
        for token in doc:
            if token.dep_ == "ROOT" and token.pos_ == "VERB":
                trigger = token
                data["Trigger"] = token.text + " (domniemany)"
                break

    if trigger:
        for child in trigger.children:
            if child.dep_ == "nsubj":
                data["Kto"] = child.text
            if child.dep_ in ["obj", "obl:arg"]:
                data["Co"] = child.text
            if child.dep_ == "obl":
                current = data["Gdzie"]
                data["Gdzie"] = child.text if current == "-" else current + ", " + child.text
    
    return data


def main():
    st.set_page_config(page_title="NLP Classifier",)
    
    st.title("System Klasyfikacji Zdarzeń")
    st.markdown("Wybierz model, wpisz tekst i sprawdź wynik.")

    st.sidebar.header("Konfiguracja")
    model_name = st.sidebar.radio(
        "Wybierz model klasyfikacyjny:",
        list(MODEL_FILES.keys())
    )
    
    selected_filename = MODEL_FILES[model_name]
    classifier = load_classifier(selected_filename)
    nlp = load_nlp()

    st.markdown("---")
    
    user_input = st.text_area("Wpisz zdanie do analizy:", height=100, placeholder="Np. Prezydent podpisał ustawę wczoraj wieczorem.")

    if st.button("OK", type="primary"):
        if not user_input.strip():
            st.warning("Proszę wpisać tekst!")
        elif classifier and nlp:
            prediction = classifier.predict([user_input])[0]
            
            try:
                proba = classifier.predict_proba([user_input]).max()
                confidence_str = f"(Pewność: {proba:.2%})"
            except:
                confidence_str = ""

            st.subheader(f"Wynik: {prediction.upper()} {confidence_str}")
            
            if prediction == "brak_zdarzenia":
                st.info("System nie wykrył żadnego ze zdefiniowanych zdarzeń.")
            else:
                st.success(f"Zidentyfikowano kategorię: {prediction}")
                
                st.markdown("Szczegóły (ekstrakcja informacji)")
                details = extract_details(user_input, prediction, nlp)
                
                if details:
                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("KTO (Podmiot)", details["Kto"])
                    col2.metric("CO ZROBIŁ", details["Trigger"])
                    col3.metric("KOGO/CO", details["Co"])
                    col4.metric("GDZIE/KIEDY", details["Gdzie"])
                else:
                    st.warning("Nie udało się wyodrębnić szczegółów gramatycznych.")

if __name__ == "__main__":
    main()