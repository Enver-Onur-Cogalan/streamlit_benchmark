"""
HuggingFace model yönetimi.

Bu modül, HuggingFace modellerinin yüklenmesi ve
çıkarım işlemlerini yönetir.
"""

import time
from dataclasses import dataclass
from typing import Optional

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline

from .config import ModelConfig


@dataclass
class GenerationResult:
    """Metin üretimi sonucu."""
    
    generated_text: str
    inference_time: float
    input_tokens: int
    output_tokens: int
    max_context_length: int


class TextToTextModel:
    """
    Text-to-Text model sarmalayıcısı.
    
    HuggingFace modellerini yükler ve çıkarım işlemlerini gerçekleştirir.
    """
    
    def __init__(self, config: ModelConfig):
        """
        Model sınıfını başlatır.
        
        Args:
            config: Model yapılandırma bilgileri
        """
        self.config = config
        self._model: Optional[AutoModelForSeq2SeqLM] = None
        self._tokenizer: Optional[AutoTokenizer] = None
        self._pipeline = None
        self._is_loaded = False
    
    @property
    def is_loaded(self) -> bool:
        """Model yüklenmiş mi kontrol eder."""
        return self._is_loaded
    
    def load(self) -> float:
        """
        Modeli belleğe yükler.
        
        Returns:
            Yükleme süresi (saniye)
        """
        start_time = time.perf_counter()
        
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_id,
            model_max_length=self.config.max_length
        )
        
        self._model = AutoModelForSeq2SeqLM.from_pretrained(
            self.config.model_id
        )
        
        # Pipeline oluştur
        self._pipeline = pipeline(
            self.config.task,
            model=self._model,
            tokenizer=self._tokenizer,
            device="cuda" if torch.cuda.is_available() else "cpu"
        )
        
        self._is_loaded = True
        
        load_time = time.perf_counter() - start_time
        return load_time
    
    def generate(
        self,
        text: str,
        max_length: Optional[int] = None
    ) -> GenerationResult:
        """
        Verilen metin için çıkarım yapar.
        
        Args:
            text: Giriş metni
            max_length: Maksimum çıktı uzunluğu
            
        Returns:
            GenerationResult with all metrics
        """
        if not self._is_loaded:
            raise RuntimeError("Model henüz yüklenmedi. Önce load() çağırın.")
        
        max_len = max_length or self.config.max_length
        
        # Giriş token sayısını hesapla
        input_tokens = len(self._tokenizer.encode(text))
        
        start_time = time.perf_counter()
        
        result = self._pipeline(
            text,
            max_length=max_len,
            num_return_sequences=1
        )
        
        inference_time = time.perf_counter() - start_time
        
        generated_text = result[0]["generated_text"]
        
        # Çıktı token sayısını hesapla
        output_tokens = len(self._tokenizer.encode(generated_text))
        
        # Model context window bilgisi
        max_context = getattr(
            self._tokenizer, 
            'model_max_length', 
            self.config.max_length
        )
        # Çok büyük değerleri sınırla (bazı modeller çok büyük değer döner)
        if max_context > 100000:
            max_context = self.config.max_length
        
        return GenerationResult(
            generated_text=generated_text,
            inference_time=inference_time,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            max_context_length=max_context
        )
    
    def unload(self) -> None:
        """Modeli bellekten kaldırır."""
        if self._model is not None:
            del self._model
            del self._tokenizer
            del self._pipeline
            
            self._model = None
            self._tokenizer = None
            self._pipeline = None
            self._is_loaded = False
            
            # GPU belleğini temizle
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    
    def get_model_info(self) -> dict:
        """Model hakkında bilgi döndürür."""
        info = {
            "name": self.config.name,
            "model_id": self.config.model_id,
            "description": self.config.description,
            "task": self.config.task,
            "max_length": self.config.max_length,
            "is_loaded": self._is_loaded,
            "device": "GPU (CUDA)" if torch.cuda.is_available() else "CPU"
        }
        
        if self._is_loaded and self._model is not None:
            # Parametre sayısını hesapla
            param_count = sum(p.numel() for p in self._model.parameters())
            info["parameters"] = f"{param_count / 1e6:.1f}M"
        
        return info


class ModelManager:
    """
    Model yöneticisi.
    
    Birden fazla modeli yönetir ve önbellekleme sağlar.
    """
    
    def __init__(self):
        """Model yöneticisini başlatır."""
        self._models: dict[str, TextToTextModel] = {}
    
    def get_model(self, config: ModelConfig) -> TextToTextModel:
        """
        Modeli getirir veya oluşturur.
        
        Args:
            config: Model yapılandırması
            
        Returns:
            TextToTextModel instance
        """
        if config.name not in self._models:
            self._models[config.name] = TextToTextModel(config)
        
        return self._models[config.name]
    
    def clear_all(self) -> None:
        """Tüm modelleri bellekten kaldırır."""
        for model in self._models.values():
            model.unload()
        self._models.clear()

