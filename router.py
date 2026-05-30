from fastapi import APIRouter, HTTPException
from tools import tools
from fastapi_schemes import PredictionDTO
from transform import raw_to_features

router = APIRouter()


@router.get('/health')
async def health_check():
    return {"status": "healthy"}


@router.post('/predict')
async def get_predict(dict: PredictionDTO):
    try:
        model = tools['model']
        preprocessor = tools['preprocessor']

        features = raw_to_features(dict.model_dump())
        X = preprocessor.transform(features)
        y_proba = model.predict_proba(X)[0, 1]

        pred = int(y_proba >= 0.5)

        return {
            "prediction": pred,
            "probability": float(y_proba)
        }
    
    except Exception as e:
       raise HTTPException(status_code=500, detail=f"Prediction failed: {e}") 

