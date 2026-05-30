from scipy import stats
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def create_histogram(df: pd.DataFrame, type: str, feature: str, bins: int = 'auto'):
    plt.figure(figsize=(10,5))

    sns.histplot(
        data=df,
        x=feature,
        bins=bins,
        color="#3498db",
        edgecolor="black"
    )

    plt.title(f"распределение признака {feature}")
    plt.xlabel(feature, fontsize=12)
    plt.ylabel('распределение', fontsize=12)
    plt.savefig(f'figs_mental/{type}/{feature}')


def set_plots(df: pd.DataFrame):
    float_features = [
    'daily_social_media_hours',
    'sleep_hours',
    'screen_time_before_sleep',
    'academic_performance',
    'physical_activity',
    ]
    for feat in float_features: 
        create_histogram(df, 'float64', feat, bins=50)

    int_features = [
        'stress_level',
        'anxiety_level',
        'addiction_level',
        'depression_label',
        'social_interaction_index',
    ]
    for feat in int_features:
        create_histogram(df, 'int64', feat, bins=30)


def cramer(x, y):
    confusion_matrix = pd.crosstab(x, y)
    chi2 = stats.chi2_contingency(confusion_matrix)[0]
    n = confusion_matrix.sum().sum()
    phi2 = chi2 / n
    r, k = confusion_matrix.shape
    phi2corr = max(0, phi2 - (k - 1)*(r - 1)/(n - 1))
    rcorr = r - (r - 1)**2/(n - 1)
    kcorr = k - (k - 1)**2/(n - 1)
    return np.sqrt(phi2corr / min((kcorr - 1), (rcorr - 1)))


def eta_squared(y, x):
    try:
        groups = [y[x == cat] for cat in np.unique(x)]
        f_val, p_val = stats.f_oneway(*groups)
        ss_between = sum(len(g) * (g.mean() - y.mean())**2 for g in groups)
        ss_total = sum((y - y.mean())**2)
        return ss_between / ss_total if ss_total != 0 else 0
    except:
        return np.nan


def corr_matrix(df: pd.DataFrame):
    continuous_features = [
    'daily_social_media_hours', 'sleep_hours', 'screen_time_before_sleep',
    'academic_performance', 'physical_activity', 'stress_level',
    'anxiety_level', 'addiction_level'
    ]

    categorical_features = [
        'male', 'Instagram', 'TikTok', 'Both',
        'social_interaction_low', 'social_interaction_medium', 'social_interaction_hight',
        'depression_label'
    ]

    all_features = continuous_features + categorical_features
    num_cols = df.select_dtypes(include=[np.number]).columns.to_list()
    cat_cols = [c for c in df.columns if c not in num_cols]
    cols = df.columns

    corr_matr = pd.DataFrame(np.zeros_like((len(cols), len(cols))))

    for i, col1 in enumerate(cols):
        for j, col2 in enumerate(cols):
            if i > j:
                continue
            if col1 in num_cols and col2 in num_cols:
                corr, _ = stats.spearmanr(df[col1], df[col2], nan_policy='omit')
            elif col1 in cat_cols and col2 in cat_cols:
                corr = cramer(df[col1], df[col2])
            elif col1 in num_cols and col2 in cat_cols:
                corr = eta_squared(df[col1], df[col2])
            elif col2 in num_cols and col1 in cat_cols:
                corr = eta_squared(df[col2], df[col1])
            else:
                corr = np.nan
            corr_matr.loc[col1, col2] = corr 
            corr_matr.loc[col2, col1] = corr 
            
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr_matr.astype(float), annot=True, fmt='.2f', cmap='RdYlBu_r',
                center=0.5, vmin=0, vmax=1, square=True, linewidths=0.5)
    plt.title('Гибридная матрица связей: Спирмен, Крамер V, η²')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('figs_mental/matrix_corr')