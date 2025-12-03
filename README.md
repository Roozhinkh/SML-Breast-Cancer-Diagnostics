Supervised Learning - Breast Cancer Wisconsin (Diagnostic)

0. Introduktion 
Målet med denna projekt är att göra EDA och bygga en klassificeringsmodell som förutsäger bröstcancer: malign (1) vs benign (0).
Vi använde oss av Breast Cancer Wisconsin (Diagnostic) från UCI (569 observationer x 30 numeriska bild-feature). Etiketten "diagnosis" mappas till M->1 och B->0.

1. Dataset
- Källa: UCI Machine Leaning Repository (Diagnostic Breast Cancer Wisconsin).
- Storlek: 569 rader, 30 features (alla numeriska).
- Target: "diagnosis" (binär: 1=malign - 0=benign).
- ID-kolumnen tas bort (identifierare, ingen prediktiv signal).

2. Datapreparering
- Läs in råfilen "wdbc.data" och skriv om till CSV med rubriker. 
- Ta bort "id" (undviker dataläckage).
- Imputering och skalning (sker i pipeline):
    * Numeriskt: median-imputering + StandardScaler
- Train/Test-split: default 80/20 med stratifiering. 
- Cross-validation: tex: CV=3 (snabbare) eller CV=5.

3. EDA
Automatiskt genererat i outputs/eda/:
- Beskrivande statistik (describe_all.csv), dtypes, head/tail.
- Missingness-översikt (tabell + diagram).
- Histogram för numeriska features; target-fördelning.
- Korrelation (värmekarta) för numeriska variabler.
- Cramér’s V för kategoriska (om sådana finns).

    Observationer att titta efter: många storleks-/form-relaterade variabler tenderar att korrelera (t.ex. radius, perimeter, area).

4. Modeller
Testade över en skyddad pipeline (förbehandling + modell i ett):
- Logistic Regression
- Random Forest
    * (Koden stödjer även KNN och Gradient Boosting vid behov.)
- Hyperparameter­sökning görs med GridSearchCV.
- Scoring: binärt läge använder ROC AUC (annars F1-macro).

5. Utvärdering
Filerna skapas i outputs/ per modell:
- Confusion Matrix (confusion_matrix_*.png)
- Classification Report (precision/recall/F1/accuracy i classification_report_*.json)
- ROC-kurva & AUC (roc_*.png)
- Precision-Recall-kurva (pr_*.png)
- Permutation Importance (permutation_importance_*.csv) – visar vilka features som bidrog mest på testset.
- Youden’s J-tröskel rapporteras i report.json (binärt fall) som förslag på optimal beslutströskel.

6. Körning
- Installera beroenden (en gång):
* python -m venv .venv
* source .venv/bin/activate
* pip install -r requirements.txt

- Kör pipeline (snabb körning med 2 modeller och CV=3):
python3 -m src.main \
  --data data/breast_cancer_wisconsin_diag.csv \
  --target diagnosis \
  --task classification \
  --cv 3 \
  --models log_reg,rf \
  --class-weight balanced

- Vill man testa flera modeller:
* python -m src.main --data data/breast_cancer_wisconsin_diag.csv --target diagnosis \
  --task classification --cv 5 --models log_reg,rf,knn,gb --class-weight balanced
