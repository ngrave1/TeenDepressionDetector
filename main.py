import joblib
from fastapi import FastAPI
from tools import tools
from router import router


def lifespan(app: FastAPI):
    tools['model'] = joblib.load('models/model.joblib')
    tools['preprocessor'] = joblib.load('preprocessors/preprocessor.joblib')
    yield


app = FastAPI(lifespan=lifespan)
app.include_router(router)