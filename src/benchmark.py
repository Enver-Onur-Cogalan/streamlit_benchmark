"""
Benchmark mantığı.

Bu modül, model karşılaştırma ve performans ölçümü
işlemlerini yönetir.
"""

import time
from dataclasses import dataclass, field
from typing import List, Optional

import psutil

from .config import BENCHMARK_TASKS, ModelConfig
from .models import ModelManager, TextToTextModel


@dataclass
class BenchmarkResult:
    """Tek bir benchmark sonucu."""
    
    model_name: str
    task_name: str
    input_text: str
    output_text: str
    inference_time: float  # saniye
    load_time: float  # saniye
    memory_usage: float  # MB
    # Context window parametreleri
    input_tokens: int = 0
    output_tokens: int = 0
    max_context_length: int = 512
    
    @property
    def total_tokens(self) -> int:
        """Toplam token sayısı."""
        return self.input_tokens + self.output_tokens
    
    @property
    def context_utilization(self) -> float:
        """Context window kullanım yüzdesi."""
        if self.max_context_length == 0:
            return 0.0
        return (self.total_tokens / self.max_context_length) * 100


@dataclass
class BenchmarkReport:
    """Tüm benchmark raporu."""
    
    results: List[BenchmarkResult] = field(default_factory=list)
    total_time: float = 0.0
    timestamp: str = ""
    
    def add_result(self, result: BenchmarkResult) -> None:
        """Sonuç ekler."""
        self.results.append(result)
    
    def get_average_inference_time(self, model_name: str) -> float:
        """Belirli bir model için ortalama çıkarım süresini döndürür."""
        model_results = [r for r in self.results if r.model_name == model_name]
        if not model_results:
            return 0.0
        return sum(r.inference_time for r in model_results) / len(model_results)
    
    def get_results_by_model(self, model_name: str) -> List[BenchmarkResult]:
        """Model bazında sonuçları döndürür."""
        return [r for r in self.results if r.model_name == model_name]
    
    def get_results_by_task(self, task_name: str) -> List[BenchmarkResult]:
        """Görev bazında sonuçları döndürür."""
        return [r for r in self.results if r.task_name == task_name]


class BenchmarkRunner:
    """
    Benchmark çalıştırıcısı.
    
    Modelleri yükler, görevleri çalıştırır ve sonuçları toplar.
    """
    
    def __init__(self):
        """Benchmark çalıştırıcısını başlatır."""
        self._model_manager = ModelManager()
        self._current_report: Optional[BenchmarkReport] = None
    
    def _get_memory_usage(self) -> float:
        """Mevcut bellek kullanımını MB olarak döndürür."""
        process = psutil.Process()
        memory_info = process.memory_info()
        return memory_info.rss / (1024 * 1024)  # Bytes -> MB
    
    def run_single_benchmark(
        self,
        model: TextToTextModel,
        task: dict,
        custom_input: Optional[str] = None
    ) -> BenchmarkResult:
        """
        Tek bir benchmark çalıştırır.
        
        Args:
            model: Kullanılacak model
            task: Görev bilgileri
            custom_input: Özel giriş metni (opsiyonel)
            
        Returns:
            BenchmarkResult
        """
        # Model yüklü değilse yükle
        load_time = 0.0
        if not model.is_loaded:
            load_time = model.load()
        
        # Giriş metnini hazırla
        input_text = custom_input or task["example"]
        full_input = task["prefix"] + input_text
        
        # Bellek kullanımını ölç
        memory_before = self._get_memory_usage()
        
        # Çıkarım yap
        gen_result = model.generate(full_input)
        
        memory_after = self._get_memory_usage()
        memory_usage = max(0, memory_after - memory_before)
        
        return BenchmarkResult(
            model_name=model.config.name,
            task_name=task["name"],
            input_text=input_text,
            output_text=gen_result.generated_text,
            inference_time=gen_result.inference_time,
            load_time=load_time,
            memory_usage=memory_usage,
            input_tokens=gen_result.input_tokens,
            output_tokens=gen_result.output_tokens,
            max_context_length=gen_result.max_context_length
        )
    
    def run_full_benchmark(
        self,
        model_configs: List[ModelConfig],
        tasks: Optional[List[dict]] = None,
        custom_input: Optional[str] = None,
        progress_callback=None
    ) -> BenchmarkReport:
        """
        Tüm modeller ve görevler için benchmark çalıştırır.
        
        Args:
            model_configs: Test edilecek model yapılandırmaları
            tasks: Çalıştırılacak görevler (None ise tümü)
            custom_input: Özel giriş metni (tüm görevler için kullanılır)
            progress_callback: İlerleme geri çağırma fonksiyonu
            
        Returns:
            BenchmarkReport
        """
        from datetime import datetime
        
        tasks = tasks or BENCHMARK_TASKS
        report = BenchmarkReport(timestamp=datetime.now().isoformat())
        
        start_time = time.perf_counter()
        total_steps = len(model_configs) * len(tasks)
        current_step = 0
        
        for config in model_configs:
            model = self._model_manager.get_model(config)
            
            for task in tasks:
                current_step += 1
                
                if progress_callback:
                    progress_callback(
                        current_step / total_steps,
                        f"Test ediliyor: {config.name} - {task['name']}"
                    )
                
                try:
                    result = self.run_single_benchmark(model, task, custom_input)
                    report.add_result(result)
                except Exception as e:
                    # Hata durumunda boş sonuç ekle
                    input_text = custom_input if custom_input else task["example"]
                    report.add_result(BenchmarkResult(
                        model_name=config.name,
                        task_name=task["name"],
                        input_text=input_text,
                        output_text=f"Hata: {str(e)}",
                        inference_time=0.0,
                        load_time=0.0,
                        memory_usage=0.0,
                        input_tokens=0,
                        output_tokens=0,
                        max_context_length=config.max_length
                    ))
            
            # Her model sonrası belleği temizle
            model.unload()
        
        report.total_time = time.perf_counter() - start_time
        self._current_report = report
        
        return report
    
    def cleanup(self) -> None:
        """Tüm kaynakları temizler."""
        self._model_manager.clear_all()

