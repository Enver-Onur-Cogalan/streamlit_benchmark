"""
Uygulama yapılandırma ayarları.

Bu modül, uygulama genelinde kullanılan sabit değerleri
ve yapılandırma ayarlarını içerir.
"""

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class ModelConfig:
    """Model yapılandırma bilgileri."""
    
    name: str
    model_id: str
    description: str
    task: str
    max_length: int = 512


# Desteklenen Text-to-Text modeller
AVAILABLE_MODELS: Dict[str, ModelConfig] = {
    "T5-Small": ModelConfig(
        name="T5-Small",
        model_id="google-t5/t5-small",
        description="Google'ın küçük T5 modeli - hızlı ve hafif",
        task="text2text-generation",
        max_length=512
    ),
    "T5-Base": ModelConfig(
        name="T5-Base",
        model_id="google-t5/t5-base",
        description="Google'ın orta boyutlu T5 modeli - dengeli performans",
        task="text2text-generation",
        max_length=512
    ),
    "FLAN-T5-Small": ModelConfig(
        name="FLAN-T5-Small",
        model_id="google/flan-t5-small",
        description="Instruction-tuned T5 modeli - küçük versiyon",
        task="text2text-generation",
        max_length=512
    ),
    "FLAN-T5-Base": ModelConfig(
        name="FLAN-T5-Base",
        model_id="google/flan-t5-base",
        description="Instruction-tuned T5 modeli - orta versiyon",
        task="text2text-generation",
        max_length=512
    ),
}

# Benchmark görevleri
BENCHMARK_TASKS: List[Dict[str, str]] = [
    {
        "id": "translation",
        "name": "Çeviri (EN→DE)",
        "prefix": "translate English to German: ",
        "example": "The weather is beautiful today."
    },
    {
        "id": "summarization",
        "name": "Özetleme",
        "prefix": "summarize: ",
        "example": "Machine learning is a subset of artificial intelligence that enables computers to learn from data without being explicitly programmed. It uses algorithms to identify patterns and make decisions with minimal human intervention."
    },
    {
        "id": "question_answering",
        "name": "Soru Cevaplama",
        "prefix": "question: What is the capital of France? context: ",
        "example": "Paris is the capital and largest city of France. It is located on the Seine River in the north of the country."
    },
]

# Streamlit sayfa ayarları
PAGE_CONFIG = {
    "page_title": "🤖 HuggingFace Model Benchmark",
    "page_icon": "🔬",
    "layout": "wide",
    "initial_sidebar_state": "expanded"
}

# UI renk teması
THEME_COLORS = {
    "primary": "#FF6B6B",
    "secondary": "#4ECDC4",
    "background": "#1A1A2E",
    "surface": "#16213E",
    "text": "#EAEAEA",
    "accent": "#E94560"
}

