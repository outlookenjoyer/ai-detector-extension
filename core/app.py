import uvicorn
import re
import numpy as np

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional

from models.binoculars_model import BinocularsPredictor


app = FastAPI(title='AI Detection API')

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'], 
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)

binoculars_predictor = None


class TextRequest(BaseModel):
    text: str
    text_type: str = 'general'


class DetectionResponse(BaseModel):
    score: float
    is_ai: bool
    verdict: str
    burstiness: float 
    tokens: List[str]
    token_scores: List[float]
    error: Optional[str] = None


def calculate_burstiness(text: str) -> float:
    sentences = re.split(r'[.!?]+', text)
    
    sentence_lengths = [len(s.split()) for s in sentences if s.strip()]
    
    if len(sentence_lengths) < 2:
        return 0.0
        
    return round(float(np.std(sentence_lengths)), 4)


@app.on_event('startup')
async def load_models():
    global binoculars_predictor
    binoculars_predictor = BinocularsPredictor()


@app.post('/predict', response_model=DetectionResponse)
async def predict(request: TextRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail='Текст не может быть пустым.')
    
    thresholds = {
        'wiki': 0.72,
        'scientific': 0.75,
        'general': 0.82,
        'creative': 0.88
    }

    current_threshold = thresholds.get(request.text_type, 0.82)    
    text = request.text
    
    burstiness_score = calculate_burstiness(text)
    
    result = binoculars_predictor.predict(text=text, threshold=current_threshold)
    
    print(burstiness_score)
    if result['is_ai'] and burstiness_score > 12.0:
        result['is_ai'] = False
    
    is_ai = result['is_ai']
    verdict = 'Сгенерировано ИИ' if is_ai else 'Написано человеком'
    
    return DetectionResponse(
        score=round(result['score'], 4),
        is_ai=is_ai,
        verdict=verdict,
        burstiness=burstiness_score,
        tokens=result['tokens'],
        token_scores=result['token_scores'],
        error=result.get('error')
    )

if __name__ == '__main__':
    uvicorn.run('app:app', host='0.0.0.0', port=8000, reload=False)