from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from .data import FEATURES


def build(model, numeric=FEATURES, categorical=()):
    num = make_pipeline(SimpleImputer(strategy='median'), StandardScaler())
    cat = make_pipeline(SimpleImputer(strategy='most_frequent'), OneHotEncoder(handle_unknown='ignore'))
    transform = ColumnTransformer([('num',num,list(numeric)), ('cat',cat,list(categorical))])
    return Pipeline([('preprocess',transform), ('model',model)])
