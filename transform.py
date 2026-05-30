import pandas as pd

def raw_to_features(data: dict) -> pd.DataFrame:
    df = pd.DataFrame([data])

    df['male'] = (df['gender'] == 'male').astype(int)
    df['female'] = (df['gender'] == 'female').astype(int)

    df['Instagram'] = (df['platform_usage'] == 'Instagram').astype(int)
    df['TikTok'] = (df['platform_usage'] == 'TikTok').astype(int)

    df['social_interaction_low'] = (df['social_interaction_level'] == 'low').astype(int)
    df['social_interaction_medium'] = (df['social_interaction_level'] == 'medium').astype(int)

    num_features = [
        'daily_social_media_hours', 'sleep_hours', 'screen_time_before_sleep',
        'academic_performance', 'physical_activity',
        'stress_level', 'anxiety_level', 'addiction_level'
    ]
    bin_features = [
        'male', 'female', 'Instagram', 'TikTok',
        'social_interaction_low', 'social_interaction_medium'
    ]

    return df[num_features + bin_features]