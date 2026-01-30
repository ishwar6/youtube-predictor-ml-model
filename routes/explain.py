from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter()

class ExplanationInput(BaseModel):
    title: str
    views: int
    views_per_hour: float
    like_ratio: float
    predicted_class: str

@router.post("/explain")
def explain(data: ExplanationInput):
    try:
        from ml.explain import get_llm_explanation
        
        row = data.dict()
        explanation = get_llm_explanation(row, data.predicted_class)
        return {"explanation": explanation}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
