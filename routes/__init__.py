from fastapi import APIRouter

router = APIRouter()

from .predict import router as predict_router
from .explain import router as explain_router

__all__ = ['router', 'predict_router', 'explain_router']
