import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import scipy.stats as stats
import numpy as np
import sklearn.model_selection as train_test_split
import sklearn.neighbors as KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score
import joblib
import streamlit as st

# --- Préparation des données ---
data = pd.read_csv("C:\\Users\\miguel wesley\\Documents\\creditcard.csv", sep=";")
print(data.head())
print(data.describe())

df = data.copy()
df['target'] = data.target

n_instances, n_features = df.shape
print(f"Nombre d'instances : {n_instances}")
# On retire 1 si la dernière colonne est la classe (target)
print(f"Nombre de caractéristiques descriptives : {n_features - 1}")

print("\nTypes des caractéristiques :")
print(df.dtypes)

n_classes = df['target'].nunique()
print(f"\nNombre de classes : {n_classes}")

print("\nRépartition des instances par classe :")
print(df['target'].value_counts())

print("\nOrganisation des instances (5 premières lignes) :")
print(df.head())

# Vérifier s'il y a des valeurs manquantes
print("\nValeurs manquantes par colonne :")
print(df.isnull().sum())

# 1. Tracer le pairplot avec droites de régression (kind='reg')
# On exclut la colonne cible 'target' pour ne croiser que les variables descriptives
g = sns.pairplot(df, kind='reg', plot_kws={'line_kws':{'color':'red'}})
plt.suptitle("Croisement des variables et droites de régression", y=1.02)
plt.show()

# 2. Calculer et afficher les paramètres de régression (Pente et Intercept)
print("--- Paramètres des régressions linéaires ($y = ax + b$) ---")
cols = df.columns.drop('target') # On ne prend que les variables descriptives

for i, col_x in enumerate(cols):
    for j, col_y in enumerate(cols):
        if i != j: # On évite la diagonale (corrélation d'une variable avec elle-même)
            slope, intercept, r_value, p_value, std_err = stats.linregress(df[col_x], df[col_y])
            print(f"Couple [{col_x}] / [{col_y}] :")
            print(f"  > Pente (a) : {slope:.4f}")
            print(f"  > Intercept (b) : {intercept:.4f}")
            print(f"  > Coeff de corrélation (R) : {r_value:.4f}")
            print("-" * 30)

# On sépare les caractéristiques (X) de la cible (y)
X = df.drop('target', axis=1)
y = df['target']

# Division en set d'Apprentissage (80%) et Test (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42,stratify=y)

# Noralisation des données (KNN est sensible à l'échelle)
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# --- 1. KNN (K=3 par exemple) ---
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)

print(f"Score Apprentissage (KNN): {knn.score(X_train, y_train):.4f}")
print(f"Score Test (KNN): {knn.score(X_test, y_test):.4f}")

#Evaluation détaillée du modèle KNN
print("\n--- Évaluation détaillée du modèle KNN ---")
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)
#Test de prédiction
y_pred = knn.predict(X_test)

#accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy : {accuracy:.4f}")
# bon à savoir : dans les problèmes de classification déséquilibrée (comme la détection de fraude)
# l'accuracy peut être trompeuse. 
# Par exemple, si 99% des transactions sont normales, un modèle qui prédit toujours "normal" aura une accuracy de 99% mais ne détectera aucune fraude. 
# C'est pourquoi il est crucial d'examiner d'autres métriques comme la précision, le rappel et le F1-score pour évaluer correctement les performances du modèle.

#precision
precision = precision_score(y_test, y_pred)
print(f"Precision : {precision:.4f}")

#recall
recall = recall_score(y_test, y_pred)
print(f"Recall : {recall:.4f}")

#f1-score
f1 = f1_score(y_test, y_pred)
print(f"F1-Score : {f1:.4f}")

#rapport de classification complet 
print("\nRapport de classification complet :")
print(classification_report(y_test, y_pred))

# Matrice de confusion
y_pred = knn.predict(X_test)
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap=plt.cm.Blues)
plt.title("Matrice de Confusion - KNN")
plt.show()

# --- 2. Influence de 'k' ---
scores = []
k_range = range(1, 20)
for k in k_range:
    knn_k = KNeighborsClassifier(n_neighbors=k)
    knn_k.fit(X_train, y_train)
    scores.append(knn_k.score(X_test, y_test))
    

plt.plot(k_range, scores, marker='o')
plt.xlabel("Valeur de K")
plt.ylabel("F1-score")
plt.title("Influence du paramètre K sur le F1-score")
plt.show()

# --- 3. Comparaison avec d'autres modèles ---
models = {
    "LogReg": LogisticRegression(max_iter=200),
    "RandomForest": RandomForestClassifier(n_estimators=100)
}

for name, mod in models.items():
    mod.fit(X_train, y_train)
    print(f"Score {name}: {mod.score(X_test, y_test):.4f}")

# Supposons que 'knn' est le modèle entraîné
joblib.dump(knn, 'model.pkl')
print("Modèle sauvegardé sous le nom model.pkl")
joblib.dump(scaler, 'scaler.pkl') # Sauvegarde aussi le scaler !

# Configuration de la page
st.title("🚀 Déploiement de mon modèle KNN")
st.write("Saisissez les caractéristiques pour prédire la classe.")

# Chargement du modèle
model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')

# Création des champs de saisie (Exemple basé sur Iris, adaptez les noms)
st.write("Entrez les caractéristiques de la transaction :")

time = st.number_input("Temps (Time)", value=0.0)
amount = st.number_input("Montant (Amount)", value=0.0)

# Création automatique des V1 à V28
v_inputs = []
for i in range(1, 29):
    val = st.number_input(f"V{i}", value=0.0)
    v_inputs.append(val)

# Bouton de prédiction
if st.button("Prédire la fraude"):

    input_data = [time] + v_inputs + [amount]
    input_array = np.array(input_data).reshape(1, -1)

    # Normalisation
    input_scaled = scaler.transform(input_array)

    prediction = model.predict(input_scaled)

    # Affichage de la probabilité de fraude
    proba = model.predict_proba(input_scaled)[0][1]
    st.write(f"Probabilité de fraude : {proba:.4f}")

    # Définition d'un seuil de décision (exemple : 0.3)
    threshold = 0.3
    if proba >= threshold:
        st.error(f"⚠️ Alerte Fraude ! (Probabilité : {proba:.2f})")
    else:
        st.success(f"✅ Transaction saine (Probabilité : {proba:.2f})")

    st.balloons() # Petite animation pour fêter ça !
