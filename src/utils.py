"""
Yardımcı fonksiyonlar ve araçlar.

Bu modül, uygulama genelinde kullanılan yardımcı
fonksiyonları içerir.
"""

from typing import List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .benchmark import BenchmarkReport, BenchmarkResult


def results_to_dataframe(report: BenchmarkReport) -> pd.DataFrame:
    """
    Benchmark sonuçlarını DataFrame'e dönüştürür.
    
    Args:
        report: Benchmark raporu
        
    Returns:
        pandas DataFrame
    """
    data = []
    for result in report.results:
        data.append({
            "Model": result.model_name,
            "Görev": result.task_name,
            "Giriş": result.input_text[:50] + "..." if len(result.input_text) > 50 else result.input_text,
            "Çıktı": result.output_text[:100] + "..." if len(result.output_text) > 100 else result.output_text,
            "Çıkarım Süresi (s)": round(result.inference_time, 4),
            "Yükleme Süresi (s)": round(result.load_time, 4),
            "Bellek (MB)": round(result.memory_usage, 2),
            # Context Window parametreleri
            "Giriş Token": result.input_tokens,
            "Çıktı Token": result.output_tokens,
            "Toplam Token": result.total_tokens,
            "Context Window": result.max_context_length,
            "Kullanım (%)": round(result.context_utilization, 1)
        })
    
    return pd.DataFrame(data)


def create_inference_time_chart(report: BenchmarkReport) -> go.Figure:
    """
    Çıkarım süresi karşılaştırma grafiği oluşturur.
    
    Args:
        report: Benchmark raporu
        
    Returns:
        Plotly figure
    """
    df = results_to_dataframe(report)
    
    # Neon renkler
    neon_colors = ["#00f5ff", "#ff00ff", "#7b2ff7", "#00ff80", "#ff6b6b"]
    
    fig = px.bar(
        df,
        x="Model",
        y="Çıkarım Süresi (s)",
        color="Görev",
        barmode="group",
        title="⚡ Model Çıkarım Süreleri Karşılaştırması",
        color_discrete_sequence=neon_colors
    )
    
    fig.update_layout(
        plot_bgcolor="rgba(10, 10, 30, 0.8)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#a0a0ff", family="Rajdhani"),
        title=dict(font=dict(size=20, color="#00f5ff")),
        xaxis=dict(
            gridcolor="rgba(0, 245, 255, 0.1)",
            linecolor="rgba(0, 245, 255, 0.3)",
            tickfont=dict(color="#c0c0ff")
        ),
        yaxis=dict(
            gridcolor="rgba(255, 0, 255, 0.1)",
            linecolor="rgba(255, 0, 255, 0.3)",
            tickfont=dict(color="#c0c0ff")
        ),
        legend=dict(
            bgcolor="rgba(10, 10, 30, 0.8)",
            bordercolor="rgba(0, 245, 255, 0.3)",
            font=dict(color="#c0c0ff")
        )
    )
    
    # Bar'lara glow efekti
    fig.update_traces(
        marker_line_color="rgba(255,255,255,0.3)",
        marker_line_width=1
    )
    
    return fig


def create_memory_usage_chart(report: BenchmarkReport) -> go.Figure:
    """
    Bellek kullanımı grafiği oluşturur.
    
    Args:
        report: Benchmark raporu
        
    Returns:
        Plotly figure
    """
    # Model bazında ortalama bellek kullanımı
    model_memory = {}
    for result in report.results:
        if result.model_name not in model_memory:
            model_memory[result.model_name] = []
        model_memory[result.model_name].append(result.memory_usage)
    
    models = list(model_memory.keys())
    avg_memory = [sum(v) / len(v) for v in model_memory.values()]
    
    # Neon gradient renkleri
    neon_colors = ["#00f5ff", "#ff00ff", "#7b2ff7", "#00ff80"][:len(models)]
    
    fig = go.Figure(data=[
        go.Bar(
            x=models,
            y=avg_memory,
            marker=dict(
                color=neon_colors,
                line=dict(color="rgba(255,255,255,0.4)", width=2)
            ),
            text=[f"{m:.1f} MB" for m in avg_memory],
            textposition="outside",
            textfont=dict(color="#00f5ff", size=14)
        )
    ])
    
    fig.update_layout(
        title=dict(
            text="💾 Ortalama Bellek Kullanımı",
            font=dict(size=20, color="#ff00ff")
        ),
        xaxis_title="Model",
        yaxis_title="Bellek (MB)",
        plot_bgcolor="rgba(10, 10, 30, 0.8)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#a0a0ff", family="Rajdhani"),
        xaxis=dict(
            gridcolor="rgba(0, 245, 255, 0.1)",
            linecolor="rgba(0, 245, 255, 0.3)",
            tickfont=dict(color="#c0c0ff")
        ),
        yaxis=dict(
            gridcolor="rgba(255, 0, 255, 0.1)",
            linecolor="rgba(255, 0, 255, 0.3)",
            tickfont=dict(color="#c0c0ff")
        )
    )
    
    return fig


def create_performance_summary(report: BenchmarkReport) -> go.Figure:
    """
    Genel performans özeti radar grafiği oluşturur.
    
    Args:
        report: Benchmark raporu
        
    Returns:
        Plotly figure
    """
    # Model bazında metrikleri topla
    metrics = {}
    for result in report.results:
        if result.model_name not in metrics:
            metrics[result.model_name] = {
                "inference_times": [],
                "load_times": [],
                "memory": []
            }
        metrics[result.model_name]["inference_times"].append(result.inference_time)
        metrics[result.model_name]["load_times"].append(result.load_time)
        metrics[result.model_name]["memory"].append(result.memory_usage)
    
    # Normalize edilmiş skorlar (düşük = iyi için ters çevir)
    fig = go.Figure()
    
    categories = ["⚡ Çıkarım Hızı", "📦 Yükleme Hızı", "💾 Bellek Verimliliği"]
    neon_colors = ["#00f5ff", "#ff00ff", "#7b2ff7", "#00ff80"]
    
    for i, (model_name, model_metrics) in enumerate(metrics.items()):
        avg_inference = sum(model_metrics["inference_times"]) / len(model_metrics["inference_times"])
        avg_load = sum(model_metrics["load_times"]) / max(len(model_metrics["load_times"]), 1)
        avg_memory = sum(model_metrics["memory"]) / max(len(model_metrics["memory"]), 1)
        
        # Normalize et (1-10 arası skor)
        scores = [
            max(1, 10 - avg_inference * 10),  # Düşük süre = yüksek skor
            max(1, 10 - avg_load),  # Düşük yükleme = yüksek skor
            max(1, 10 - avg_memory / 100)  # Düşük bellek = yüksek skor
        ]
        
        fig.add_trace(go.Scatterpolar(
            r=scores + [scores[0]],  # Kapatmak için ilk değeri tekrar ekle
            theta=categories + [categories[0]],
            fill="toself",
            name=model_name,
            line=dict(color=neon_colors[i % len(neon_colors)], width=3),
            fillcolor=f"rgba({int(neon_colors[i % len(neon_colors)][1:3], 16)}, "
                      f"{int(neon_colors[i % len(neon_colors)][3:5], 16)}, "
                      f"{int(neon_colors[i % len(neon_colors)][5:7], 16)}, 0.2)"
        ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 10],
                gridcolor="rgba(0, 245, 255, 0.2)",
                linecolor="rgba(255, 0, 255, 0.3)",
                tickfont=dict(color="#a0a0ff")
            ),
            angularaxis=dict(
                gridcolor="rgba(255, 0, 255, 0.2)",
                linecolor="rgba(0, 245, 255, 0.3)",
                tickfont=dict(color="#c0c0ff", size=12)
            ),
            bgcolor="rgba(10, 10, 30, 0.5)"
        ),
        showlegend=True,
        title=dict(
            text="🎯 Model Performans Radar",
            font=dict(size=20, color="#7b2ff7")
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#a0a0ff", family="Rajdhani"),
        legend=dict(
            bgcolor="rgba(10, 10, 30, 0.8)",
            bordercolor="rgba(0, 245, 255, 0.3)",
            font=dict(color="#c0c0ff")
        )
    )
    
    return fig


def format_time(seconds: float) -> str:
    """
    Süreyi okunabilir formata çevirir.
    
    Args:
        seconds: Saniye cinsinden süre
        
    Returns:
        Formatlanmış süre stringi
    """
    if seconds < 0.001:
        return f"{seconds * 1000000:.2f} µs"
    elif seconds < 1:
        return f"{seconds * 1000:.2f} ms"
    elif seconds < 60:
        return f"{seconds:.2f} s"
    else:
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes}m {secs:.1f}s"

