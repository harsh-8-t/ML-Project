import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from imblearn.over_sampling import SMOTE

def load_data(path="data/framingham.csv"):
    df = pd.read_csv(path)
    print("Dataset shape:", df.shape)
    print(df.head())
    return df

def check_missing(df):
    print("\nMissing Values (%):")
    print((df.isnull().sum() / len(df) * 100).sort_values(ascending=False))

def preprocess_data(df):
    df = df.dropna(thresh=len(df.columns) - 2)
    X = df.drop("TenYearCHD", axis=1)
    y = df["TenYearCHD"]
    numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy="median")),
        ('scaler', StandardScaler())
    ])
    preprocessor = ColumnTransformer([
        ('num', num_pipeline, numeric_cols)
    ])
    X_processed = preprocessor.fit_transform(X)
    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X_processed, y)
    return X_resampled, y_resampled, preprocessor
