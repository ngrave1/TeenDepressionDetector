import joblib
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, fbeta_score, make_scorer
from sklearn.metrics import RocCurveDisplay



def search_params(X_train_scaled, y_train):
    f2_scorer = make_scorer(fbeta_score, beta=2)
    param_grid = {
        'C': np.logspace(-2, 10, 10),
        'solver': ['liblinear', 'lbfgs']
    }
    logreg = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
    grid = GridSearchCV(
        logreg,
        param_grid,
        scoring=f2_scorer, 
        cv=5,         
        n_jobs=-1,
        verbose=1
    )

    grid.fit(X_train_scaled, y_train)
    return grid


def transform_data(df: pd.DataFrame):
    interaction = {
        'low': 0,
        'medium': 1,
        'high': 2,
    }
    df['male'] = 0
    df['female'] = 0
    df.loc[df['gender'] == 'male', ['male']] = 1
    df.loc[df['gender'] == 'female', ['female']] = 1

    df['Instagram'] = 0
    df['TikTok'] = 0
    df['Both'] = 0
    df.loc[df['platform_usage'] == 'Instagram', ['Instagram']] = 1
    df.loc[df['platform_usage'] == 'TikTok', ['TikTok']] = 1
    df.loc[df['platform_usage'] == 'Both', ['Both']] = 1

    df['social_interaction_low'] = 0
    df['social_interaction_medium'] = 0
    df['social_interaction_hight'] = 0
    df.loc[df['social_interaction_level'] == 'low', ['social_interaction_low']] = 1
    df.loc[df['social_interaction_level'] == 'medium', ['social_interaction_medium']] = 1
    df.loc[df['social_interaction_level'] == 'high', ['social_interaction_hight']] = 1

    df['social_interaction_index'] = df['social_interaction_level'].map(interaction)
    df = df.drop(columns=['gender', 'social_interaction_level', 'age', 'platform_usage'])

    df = df.drop(columns=['social_interaction_index'])

    X = df.drop(columns=['Both', 'social_interaction_hight', 'depression_label'])
    y = df['depression_label']

    return X, y


def main():
    df = pd.read_csv("Teen_Mental_Health_Dataset.csv")

    print(df.info())
    print(df['social_interaction_level'].head())
    
    num_features = [
    'daily_social_media_hours', 'sleep_hours', 'screen_time_before_sleep',
    'academic_performance', 'physical_activity',
    'stress_level', 'anxiety_level', 'addiction_level'
    ]

    bin_features = [
        'male', 'female', 'Instagram', 'TikTok',
        'social_interaction_low', 'social_interaction_medium'
    ]
    X, y = transform_data(df)
    X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer([
    ('num', StandardScaler(), num_features),
    ('bin', 'passthrough', bin_features),
    ])

    X_train_scaled = preprocessor.fit_transform(X_train)
    X_test_scaled = preprocessor.transform(X_test)

    all_cols = num_features + bin_features
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=all_cols)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=all_cols)

    grid = search_params(X_train_scaled, y_train)

    print(grid.best_params_)
    print(grid.best_score_)

    best_model = grid.best_estimator_

    y_pred_class = best_model.predict(X_test_scaled)
    y_pred_proba = best_model.predict_proba(X_test_scaled)[:, 1]

    accuracy = accuracy_score(y_test, y_pred_class)
    conf_matr = confusion_matrix(y_test, y_pred_class)
    roc_auc = roc_auc_score(y_test, y_pred_proba)

    print("Accuracy:", accuracy)
    print(conf_matr)
    print(roc_auc)

    RocCurveDisplay.from_predictions(y_test, y_pred_proba)
    plt.title('ROC-кривая')
    plt.savefig('figs_mental/roc_curve.png', dpi=150)


    print(grid.best_params_)
    print(grid.best_score_)


    joblib.dump(best_model, 'models/model.joblib')
    joblib.dump(preprocessor, 'preprocessors/preprocessor.joblib')

    plt.figure()
    sns.heatmap(conf_matr)
    plt.xlabel('y_pred', fontsize=12)
    plt.ylabel('y_true', fontsize=12)
    plt.savefig(f'figs_mental/conf_matr')


if __name__ == "__main__":
    main()