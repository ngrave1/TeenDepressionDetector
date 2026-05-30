from pydantic import BaseModel


class PredictionDTO(BaseModel):
    age: int
    gender: str
    daily_social_media_hours: float
    platform_usage: str
    sleep_hours: float
    screen_time_before_sleep: float
    academic_performance: float
    physical_activity: float
    social_interaction_level: str
    stress_level: int
    anxiety_level: int
    addiction_level: int
