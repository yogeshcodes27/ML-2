from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB

def build_models():
    return {
        "Logistic Regression": Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=3000, random_state=42))]),
        "Decision Tree": Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", DecisionTreeClassifier(random_state=42, min_samples_leaf=2))]),
        "K-Nearest Neighbors": Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("model", KNeighborsClassifier(n_neighbors=5))]),
        "Support Vector Machine": Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("model", SVC(kernel="rbf", C=1.0, gamma="scale"))]),
        "Gaussian Naive Bayes": Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", GaussianNB())]),
    }
