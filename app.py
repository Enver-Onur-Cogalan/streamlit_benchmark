"""
Streamlit HuggingFace Model Benchmark Uygulaması

Bu uygulama, farklı HuggingFace text-to-text modellerini
karşılaştırmak için interaktif bir arayüz sağlar.
"""

import streamlit as st

from src.benchmark import BenchmarkRunner
from src.config import AVAILABLE_MODELS, BENCHMARK_TASKS, PAGE_CONFIG
from src.utils import (
    create_inference_time_chart,
    create_memory_usage_chart,
    create_performance_summary,
    format_time,
    results_to_dataframe,
)

# Sayfa yapılandırması
st.set_page_config(**PAGE_CONFIG)

# Canlı ve modern CSS stilleri
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Rajdhani:wght@300;500;700&display=swap');
    
    /* Ana tema - Cyberpunk/Neon tarzı */
    .stApp {
        background: linear-gradient(135deg, #0a0a1a 0%, #1a0a2e 50%, #0a1a2e 100%);
    }
    
    /* Animasyonlu arka plan */
    .stApp::before {
        content: '';
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        background: 
            radial-gradient(ellipse at 20% 80%, rgba(120, 0, 255, 0.15) 0%, transparent 50%),
            radial-gradient(ellipse at 80% 20%, rgba(0, 255, 255, 0.1) 0%, transparent 50%),
            radial-gradient(ellipse at 50% 50%, rgba(255, 0, 128, 0.05) 0%, transparent 70%);
        pointer-events: none;
        z-index: -1;
    }
    
    /* Başlık stilleri - Neon efekti */
    .main-title {
        font-family: 'Orbitron', sans-serif;
        font-size: 3.5rem;
        font-weight: 900;
        text-align: center;
        padding: 2rem 0;
        letter-spacing: 4px;
        background: linear-gradient(90deg, #00f5ff, #ff00ff, #00f5ff);
        background-size: 200% auto;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: shine 3s linear infinite;
        text-shadow: 0 0 40px rgba(0, 245, 255, 0.5);
    }
    
    @keyframes shine {
        to { background-position: 200% center; }
    }
    
    .subtitle {
        font-family: 'Rajdhani', sans-serif;
        color: #a0a0ff;
        text-align: center;
        font-size: 1.3rem;
        font-weight: 300;
        letter-spacing: 3px;
        margin-bottom: 2rem;
        text-transform: uppercase;
    }
    
    /* Glowing divider */
    .custom-divider {
        height: 2px;
        background: linear-gradient(90deg, transparent, #00f5ff, #ff00ff, #00f5ff, transparent);
        margin: 2.5rem 0;
        box-shadow: 0 0 20px rgba(0, 245, 255, 0.5), 0 0 40px rgba(255, 0, 255, 0.3);
        animation: glow-pulse 2s ease-in-out infinite;
    }
    
    @keyframes glow-pulse {
        0%, 100% { opacity: 0.8; }
        50% { opacity: 1; }
    }
    
    /* Metrik kartları - Glassmorphism + Neon */
    .metric-card {
        background: linear-gradient(145deg, rgba(0, 245, 255, 0.08), rgba(255, 0, 255, 0.05));
        border: 1px solid rgba(0, 245, 255, 0.3);
        border-radius: 20px;
        padding: 1.8rem;
        margin: 0.5rem 0;
        backdrop-filter: blur(20px);
        transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275);
        position: relative;
        overflow: hidden;
    }
    
    .metric-card::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: conic-gradient(from 0deg, transparent, rgba(0, 245, 255, 0.1), transparent 30%);
        animation: rotate 4s linear infinite;
        opacity: 0;
        transition: opacity 0.3s;
    }
    
    .metric-card:hover::before {
        opacity: 1;
    }
    
    .metric-card:hover {
        transform: translateY(-8px) scale(1.02);
        border-color: #00f5ff;
        box-shadow: 
            0 20px 60px rgba(0, 245, 255, 0.3),
            0 0 30px rgba(255, 0, 255, 0.2),
            inset 0 0 30px rgba(0, 245, 255, 0.1);
    }
    
    @keyframes rotate {
        100% { transform: rotate(360deg); }
    }
    
    .metric-value {
        font-family: 'Orbitron', sans-serif;
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #00f5ff, #ff00ff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-shadow: 0 0 30px rgba(0, 245, 255, 0.5);
    }
    
    .metric-label {
        font-family: 'Rajdhani', sans-serif;
        font-size: 0.95rem;
        color: #a0a0ff;
        text-transform: uppercase;
        letter-spacing: 2px;
        margin-top: 0.5rem;
    }
    
    /* Model kartları */
    .model-card {
        background: linear-gradient(145deg, rgba(255, 0, 255, 0.1), rgba(0, 245, 255, 0.05));
        border: 1px solid rgba(255, 0, 255, 0.4);
        border-radius: 16px;
        padding: 1.2rem;
        margin: 0.8rem 0;
        transition: all 0.3s ease;
    }
    
    .model-card:hover {
        border-color: #ff00ff;
        box-shadow: 0 0 25px rgba(255, 0, 255, 0.4);
        transform: translateX(5px);
    }
    
    .model-name {
        font-family: 'Orbitron', sans-serif;
        font-size: 1.1rem;
        font-weight: 700;
        color: #ff00ff;
        text-shadow: 0 0 10px rgba(255, 0, 255, 0.5);
    }
    
    .model-desc {
        font-family: 'Rajdhani', sans-serif;
        font-size: 0.9rem;
        color: #c0c0ff;
        margin-top: 0.3rem;
    }
    
    /* Özel metin göstergesi */
    .custom-text-indicator {
        background: linear-gradient(90deg, rgba(0, 255, 128, 0.2), rgba(0, 245, 255, 0.2));
        border: 2px solid #00ff80;
        border-radius: 12px;
        padding: 1rem 1.5rem;
        margin: 1rem 0;
        animation: pulse-border 2s ease-in-out infinite;
    }
    
    @keyframes pulse-border {
        0%, 100% { border-color: #00ff80; box-shadow: 0 0 10px rgba(0, 255, 128, 0.3); }
        50% { border-color: #00f5ff; box-shadow: 0 0 20px rgba(0, 245, 255, 0.5); }
    }
    
    .custom-text-label {
        font-family: 'Orbitron', sans-serif;
        color: #00ff80;
        font-size: 0.9rem;
        font-weight: 700;
        letter-spacing: 1px;
    }
    
    .custom-text-content {
        font-family: 'Rajdhani', sans-serif;
        color: #ffffff;
        font-size: 1.1rem;
        margin-top: 0.5rem;
        padding: 0.5rem;
        background: rgba(0, 0, 0, 0.3);
        border-radius: 8px;
    }
    
    /* Buton stilleri - Neon glow */
    .stButton > button {
        font-family: 'Orbitron', sans-serif;
        background: linear-gradient(90deg, #7b2ff7, #f107a3);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 1rem 2.5rem;
        font-weight: 700;
        font-size: 1.1rem;
        letter-spacing: 2px;
        transition: all 0.3s ease;
        box-shadow: 0 0 20px rgba(123, 47, 247, 0.5);
    }
    
    .stButton > button:hover {
        transform: scale(1.05);
        box-shadow: 
            0 0 30px rgba(123, 47, 247, 0.8),
            0 0 60px rgba(241, 7, 163, 0.6),
            inset 0 0 20px rgba(255, 255, 255, 0.1);
    }
    
    .stButton > button:active {
        transform: scale(0.98);
    }
    
    /* Progress bar - Neon */
    .stProgress > div > div {
        background: linear-gradient(90deg, #00f5ff, #ff00ff, #7b2ff7);
        background-size: 200% auto;
        animation: progress-glow 1s linear infinite;
        box-shadow: 0 0 20px rgba(0, 245, 255, 0.5);
    }
    
    @keyframes progress-glow {
        to { background-position: 200% center; }
    }
    
    /* Section başlıkları */
    .section-title {
        font-family: 'Orbitron', sans-serif;
        font-size: 1.8rem;
        font-weight: 700;
        color: #00f5ff;
        margin: 1.5rem 0;
        text-shadow: 0 0 20px rgba(0, 245, 255, 0.5);
        display: flex;
        align-items: center;
        gap: 0.8rem;
    }
    
    .section-title::before {
        content: '';
        width: 4px;
        height: 30px;
        background: linear-gradient(180deg, #00f5ff, #ff00ff);
        border-radius: 2px;
        box-shadow: 0 0 10px rgba(0, 245, 255, 0.5);
    }
    
    /* Tab stilleri */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(0, 0, 0, 0.3);
        border-radius: 12px;
        padding: 0.5rem;
    }
    
    .stTabs [data-baseweb="tab"] {
        font-family: 'Rajdhani', sans-serif;
        background: rgba(0, 245, 255, 0.1);
        border-radius: 8px;
        color: #a0a0ff;
        font-weight: 500;
        letter-spacing: 1px;
        transition: all 0.3s ease;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        background: rgba(0, 245, 255, 0.2);
        color: #00f5ff;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(180deg, rgba(0, 245, 255, 0.3), rgba(255, 0, 255, 0.2));
        color: #ffffff;
        box-shadow: 0 0 15px rgba(0, 245, 255, 0.4);
    }
    
    /* Expander stilleri */
    .streamlit-expanderHeader {
        font-family: 'Rajdhani', sans-serif;
        background: rgba(123, 47, 247, 0.1);
        border: 1px solid rgba(123, 47, 247, 0.3);
        border-radius: 10px;
        color: #c0c0ff;
        font-weight: 500;
    }
    
    .streamlit-expanderHeader:hover {
        background: rgba(123, 47, 247, 0.2);
        border-color: #7b2ff7;
    }
    
    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(10, 10, 30, 0.95), rgba(30, 10, 50, 0.95));
        border-right: 1px solid rgba(0, 245, 255, 0.2);
    }
    
    section[data-testid="stSidebar"] .stMarkdown h2 {
        font-family: 'Orbitron', sans-serif;
        color: #00f5ff;
        text-shadow: 0 0 10px rgba(0, 245, 255, 0.5);
    }
    
    section[data-testid="stSidebar"] .stMarkdown h3 {
        font-family: 'Rajdhani', sans-serif;
        color: #ff00ff;
        font-weight: 700;
        letter-spacing: 1px;
    }
    
    /* Info box */
    .stAlert {
        background: rgba(0, 245, 255, 0.1);
        border: 1px solid rgba(0, 245, 255, 0.3);
        border-radius: 12px;
    }
    
    /* Data frame */
    .stDataFrame {
        border-radius: 12px;
        overflow: hidden;
    }
    
    /* Footer */
    .footer {
        text-align: center;
        padding: 2rem;
        font-family: 'Rajdhani', sans-serif;
        color: rgba(160, 160, 255, 0.6);
        font-size: 0.95rem;
        letter-spacing: 2px;
    }
    
    .footer-glow {
        color: #00f5ff;
        text-shadow: 0 0 10px rgba(0, 245, 255, 0.5);
    }
    
    /* Parçacık efekti için container */
    .particles {
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        pointer-events: none;
        z-index: -1;
        overflow: hidden;
    }
    
    /* Status metin */
    .status-text {
        font-family: 'Orbitron', sans-serif;
        color: #00ff80;
        font-size: 1rem;
        letter-spacing: 1px;
        animation: blink 1s ease-in-out infinite;
    }
    
    @keyframes blink {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.5; }
    }
</style>
""", unsafe_allow_html=True)


def render_header():
    """Sayfa başlığını render eder."""
    st.markdown('<h1 class="main-title">⚡ NEURAL BENCHMARK ⚡</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="subtitle">🔮 HuggingFace Text-to-Text Model Karşılaştırma Platformu 🔮</p>',
        unsafe_allow_html=True
    )
    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)


def render_sidebar():
    """Sidebar'ı render eder ve seçimleri döndürür."""
    with st.sidebar:
        st.markdown("## 🎛️ KONTROL PANELİ")
        st.markdown("---")
        
        # Model seçimi
        st.markdown("### 🤖 Model Seçimi")
        selected_models = st.multiselect(
            "Test edilecek modeller:",
            options=list(AVAILABLE_MODELS.keys()),
            default=["T5-Small", "FLAN-T5-Small"],
            help="Karşılaştırmak istediğiniz modelleri seçin"
        )
        
        # Seçili modellerin bilgilerini göster
        if selected_models:
            st.markdown("#### 📋 Aktif Modeller")
            for model_name in selected_models:
                model = AVAILABLE_MODELS[model_name]
                st.markdown(f"""
                <div class="model-card">
                    <div class="model-name">⚡ {model.name}</div>
                    <div class="model-desc">{model.description}</div>
                </div>
                """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Görev seçimi
        st.markdown("### 🎯 Görev Seçimi")
        task_names = [task["name"] for task in BENCHMARK_TASKS]
        selected_tasks = st.multiselect(
            "Test edilecek görevler:",
            options=task_names,
            default=task_names,
            help="Çalıştırılacak benchmark görevlerini seçin"
        )
        
        st.markdown("---")
        
        # Özel metin girişi - Daha belirgin
        st.markdown("### ✨ ÖZEL METİN GİRİŞİ")
        st.markdown("*Kendi metninizi test edin!*")
        custom_text = st.text_area(
            "Test metni:",
            placeholder="Buraya kendi test metninizi yazın...\n\nÖrnek: The quick brown fox jumps over the lazy dog.",
            help="Girdiğiniz metin TÜM görevlerde kullanılacak",
            height=120
        )
        
        if custom_text:
            st.success(f"✅ Özel metin aktif! ({len(custom_text)} karakter)")
        else:
            st.info("💡 Metin girilmezse varsayılan örnekler kullanılır")
        
        st.markdown("---")
        
        # Bilgi paneli
        st.markdown("### ℹ️ Bilgi")
        st.info("""
        🔬 **Ölçülen Metrikler:**
        
        ⏱️ Çıkarım süresi
        📦 Model yükleme süresi  
        💾 Bellek kullanımı
        """)
        
    return selected_models, selected_tasks, custom_text


def render_model_info_section():
    """Model bilgi bölümünü render eder."""
    st.markdown('<div class="section-title">📊 MEVCUT MODELLER</div>', unsafe_allow_html=True)
    
    cols = st.columns(len(AVAILABLE_MODELS))
    
    for i, (name, config) in enumerate(AVAILABLE_MODELS.items()):
        with cols[i]:
            st.markdown(f"""
            <div class="metric-card">
                <div class="model-name">🤖 {config.name}</div>
                <div class="model-desc" style="margin-top: 0.8rem; font-size: 0.95rem;">
                    {config.description}
                </div>
                <div style="margin-top: 1.2rem; font-size: 0.85rem; color: #808090;">
                    📝 <span style="color: #00f5ff;">Task:</span> {config.task}<br>
                    📏 <span style="color: #ff00ff;">Max Length:</span> {config.max_length}
                </div>
            </div>
            """, unsafe_allow_html=True)


def render_custom_text_display(custom_text: str):
    """Özel metin göstergesini render eder."""
    if custom_text:
        st.markdown(f"""
        <div class="custom-text-indicator">
            <div class="custom-text-label">🎯 AKTİF ÖZEL METİN</div>
            <div class="custom-text-content">"{custom_text[:200]}{'...' if len(custom_text) > 200 else ''}"</div>
        </div>
        """, unsafe_allow_html=True)


def render_benchmark_results(report):
    """Benchmark sonuçlarını render eder."""
    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">📈 BENCHMARK SONUÇLARI</div>', unsafe_allow_html=True)
    
    # Özet metrikler
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{len(report.results)}</div>
            <div class="metric-label">🧪 Toplam Test</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        avg_time = sum(r.inference_time for r in report.results) / len(report.results)
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{format_time(avg_time)}</div>
            <div class="metric-label">⚡ Ort. Çıkarım</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        total_memory = sum(r.memory_usage for r in report.results)
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{total_memory:.1f} MB</div>
            <div class="metric-label">💾 Toplam Bellek</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{format_time(report.total_time)}</div>
            <div class="metric-label">⏱️ Toplam Süre</div>
        </div>
        """, unsafe_allow_html=True)
    
    # Grafikler
    st.markdown('<div class="section-title">📊 VİZÜALİZASYONLAR</div>', unsafe_allow_html=True)
    
    tab1, tab2, tab3 = st.tabs(["⚡ Çıkarım Süreleri", "💾 Bellek Kullanımı", "🎯 Performans Radar"])
    
    with tab1:
        fig = create_inference_time_chart(report)
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        fig = create_memory_usage_chart(report)
        st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        fig = create_performance_summary(report)
        st.plotly_chart(fig, use_container_width=True)
    
    # Detaylı sonuçlar tablosu
    st.markdown('<div class="section-title">📋 DETAYLI SONUÇLAR</div>', unsafe_allow_html=True)
    df = results_to_dataframe(report)
    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Çıkarım Süresi (s)": st.column_config.NumberColumn(format="%.4f"),
            "Yükleme Süresi (s)": st.column_config.NumberColumn(format="%.4f"),
            "Bellek (MB)": st.column_config.NumberColumn(format="%.2f"),
            # Context Window sütunları
            "Giriş Token": st.column_config.NumberColumn(
                "📥 Giriş Token",
                help="Giriş metnindeki token sayısı"
            ),
            "Çıktı Token": st.column_config.NumberColumn(
                "📤 Çıktı Token", 
                help="Üretilen çıktıdaki token sayısı"
            ),
            "Toplam Token": st.column_config.NumberColumn(
                "📊 Toplam Token",
                help="Giriş + Çıktı token sayısı"
            ),
            "Context Window": st.column_config.NumberColumn(
                "🔲 Context Window",
                help="Modelin maksimum context uzunluğu"
            ),
            "Kullanım (%)": st.column_config.ProgressColumn(
                "📈 Kullanım",
                help="Context window kullanım yüzdesi",
                min_value=0,
                max_value=100,
                format="%.1f%%"
            ),
        }
    )
    
    # Context Window özet kartları
    st.markdown('<div class="section-title">🔲 CONTEXT WINDOW ANALİZİ</div>', unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    total_input_tokens = sum(r.input_tokens for r in report.results)
    total_output_tokens = sum(r.output_tokens for r in report.results)
    avg_utilization = sum(r.context_utilization for r in report.results) / len(report.results)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{total_input_tokens:,}</div>
            <div class="metric-label">📥 Toplam Giriş Token</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{total_output_tokens:,}</div>
            <div class="metric-label">📤 Toplam Çıktı Token</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{total_input_tokens + total_output_tokens:,}</div>
            <div class="metric-label">📊 Toplam Token</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{avg_utilization:.1f}%</div>
            <div class="metric-label">📈 Ort. Context Kullanımı</div>
        </div>
        """, unsafe_allow_html=True)
    
    # Çıktıları göster
    st.markdown('<div class="section-title">💬 MODEL ÇIKTILARI</div>', unsafe_allow_html=True)
    
    for result in report.results:
        with st.expander(f"🤖 {result.model_name} → {result.task_name} | ⚡ {format_time(result.inference_time)}"):
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**📥 GİRİŞ:**")
                st.code(result.input_text, language=None)
            with col2:
                st.markdown("**📤 ÇIKTI:**")
                st.code(result.output_text, language=None)


def main():
    """Ana uygulama fonksiyonu."""
    render_header()
    
    # Sidebar
    selected_models, selected_tasks, custom_text = render_sidebar()
    
    # Model bilgileri
    render_model_info_section()
    
    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
    
    # Benchmark çalıştırma
    st.markdown('<div class="section-title">🚀 BENCHMARK ÇALIŞTIR</div>', unsafe_allow_html=True)
    
    if not selected_models:
        st.warning("⚠️ Lütfen en az bir model seçin.")
        return
    
    if not selected_tasks:
        st.warning("⚠️ Lütfen en az bir görev seçin.")
        return
    
    # Özel metin gösterimi
    render_custom_text_display(custom_text)
    
    # Seçili görevleri filtrele
    filtered_tasks = [t for t in BENCHMARK_TASKS if t["name"] in selected_tasks]
    
    # Model configs
    model_configs = [AVAILABLE_MODELS[name] for name in selected_models]
    
    # Seçim özeti
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("🤖 Seçili Model", len(selected_models))
    with col2:
        st.metric("🎯 Seçili Görev", len(selected_tasks))
    with col3:
        st.metric("🧪 Toplam Test", len(selected_models) * len(selected_tasks))
    
    st.markdown("")
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        run_button = st.button(
            "⚡ BENCHMARK BAŞLAT ⚡",
            use_container_width=True,
            type="primary"
        )
    
    if run_button:
        st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
        
        # Progress bar
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        def update_progress(progress: float, message: str):
            progress_bar.progress(progress)
            status_text.markdown(f'<div class="status-text">🔄 {message}</div>', unsafe_allow_html=True)
        
        # Benchmark çalıştır
        runner = BenchmarkRunner()
        
        try:
            with st.spinner("🔮 Modeller yükleniyor ve test ediliyor..."):
                # custom_text parametresini benchmark'a ilet
                report = runner.run_full_benchmark(
                    model_configs=model_configs,
                    tasks=filtered_tasks,
                    custom_input=custom_text if custom_text else None,  # Özel metin eklendi!
                    progress_callback=update_progress
                )
            
            progress_bar.progress(1.0)
            status_text.markdown('<div class="status-text">✅ BENCHMARK TAMAMLANDI!</div>', unsafe_allow_html=True)
            
            # Sonuçları göster
            render_benchmark_results(report)
            
        except Exception as e:
            st.error(f"❌ Hata oluştu: {str(e)}")
            st.exception(e)
        
        finally:
            runner.cleanup()
    
    # Footer
    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="footer">
        <span class="footer-glow">⚡ NEURAL BENCHMARK</span> | 
        Streamlit + HuggingFace | 
        Built with 💜 for ML Community
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
