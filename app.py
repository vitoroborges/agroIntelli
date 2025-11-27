import streamlit as st
import pandas as pd
import numpy as np
import time
from sklearn.ensemble import RandomForestClassifier

# --- 1. CONFIGURAÇÃO VISUAL DA PÁGINA (Deve ser a primeira linha) ---
st.set_page_config(
    page_title="AgroIntelli",
    page_icon="🌾",
    layout="wide", # Usa a tela inteira
    initial_sidebar_state="expanded"
)

# CSS Customizado para dar um toque mais sofisticado
st.markdown("""
<style>
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        height: 3em;
        border-radius: 10px;
    }
    .main {
        background-color: #f5f5f5;
    }
    h1 {
        color: #2E7D32;
    }
</style>
""", unsafe_allow_html=True)

# --- 2. BACKEND (Igual ao anterior, mas com cache para performance) ---

@st.cache_data
def gerar_dataset_treino():
    # Lógica de geração de dados (Simplificada para brevidade, mas igual à anterior)
    data = {'temperatura': [], 'umidade': [], 'ph_solo': [], 'chuva': [], 'estacao': [], 'cultura': []}

    for _ in range(1500):
        # Arroz
        data['temperatura'].append(np.random.uniform(22, 35)); data['umidade'].append(np.random.uniform(80, 100))
        data['ph_solo'].append(np.random.uniform(6.0, 7.0)); data['chuva'].append(np.random.uniform(200, 300))
        data['estacao'].append(1); data['cultura'].append('Arroz')
        # Milho
        data['temperatura'].append(np.random.uniform(18, 28)); data['umidade'].append(np.random.uniform(50, 70))
        data['ph_solo'].append(np.random.uniform(5.5, 7.0)); data['chuva'].append(np.random.uniform(70, 120))
        data['estacao'].append(0); data['cultura'].append('Milho')
        # Café
        data['temperatura'].append(np.random.uniform(18, 24)); data['umidade'].append(np.random.uniform(60, 80))
        data['ph_solo'].append(np.random.uniform(5.0, 6.5)); data['chuva'].append(np.random.uniform(100, 160))
        data['estacao'].append(2); data['cultura'].append('Café')
        # Trigo
        data['temperatura'].append(np.random.uniform(10, 20)); data['umidade'].append(np.random.uniform(30, 60))
        data['ph_solo'].append(np.random.uniform(6.0, 7.5)); data['chuva'].append(np.random.uniform(40, 90))
        data['estacao'].append(3); data['cultura'].append('Trigo')
        # Soja (Adicionado para variar)
        data['temperatura'].append(np.random.uniform(20, 30)); data['umidade'].append(np.random.uniform(40, 70))
        data['ph_solo'].append(np.random.uniform(6.0, 7.0)); data['chuva'].append(np.random.uniform(100, 200))
        data['estacao'].append(0); data['cultura'].append('Soja')

    return pd.DataFrame(data)

@st.cache_resource
def treinar_modelo():
    df = gerar_dataset_treino()
    X = df[['temperatura', 'umidade', 'ph_solo', 'chuva', 'estacao']]
    y = df['cultura']
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    return model, list(X.columns)

model, feature_names = treinar_modelo()

# Dicionário de ícones e informações extras
info_culturas = {
    'Arroz': {'icon': '🍚', 'desc': 'Requer áreas alagadas ou muita chuva.'},
    'Milho': {'icon': '🌽', 'desc': 'Versátil, exige nitrogênio no solo.'},
    'Café': {'icon': '☕', 'desc': 'Gosta de altitude e clima ameno.'},
    'Trigo': {'icon': '🌾', 'desc': 'Cultura de inverno, tolerante ao frio.'},
    'Soja': {'icon': '🌱', 'desc': 'Principal commodity, gosta de sol pleno.'}
}

# --- 3. BARRA LATERAL (CONTROLES) ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/1040/1040241.png", width=80)
    st.title("Parâmetros de Análise")
    st.write("Ajuste os sensores abaixo:")

    st.markdown("### 🌡️ Clima")
    temp = st.slider("Temperatura (°C)", 0, 45, 25)
    umidade = st.slider("Umidade (%)", 10, 100, 60)
    chuva = st.number_input("Precipitação (mm)", 0, 500, 120, step=10)

    st.markdown("### ⛰️ Solo e Tempo")
    ph = st.slider("pH do Solo", 4.0, 9.0, 6.5, step=0.1)

    estacao_opcoes = {'Primavera': 0, 'Verão': 1, 'Outono': 2, 'Inverno': 3}
    estacao_nome = st.selectbox("Estação do Ano", list(estacao_opcoes.keys()))
    estacao_valor = estacao_opcoes[estacao_nome]

    st.markdown("---")
    btn_analisar = st.button("🚀 Processar Recomendação")

# --- 4. ÁREA PRINCIPAL (DASHBOARD) ---

# Cabeçalho principal
st.title("🌾 AgroIntelli")
st.markdown("Sistema de Apoio à Decisão Agrícola baseado em **Machine Learning**.")

# Exibir métricas atuais no topo (Feedback visual imediato)
col1, col2, col3, col4 = st.columns(4)
col1.metric("Temperatura", f"{temp}°C", delta="Ideal" if 20 < temp < 30 else "Extremo")
col2.metric("Chuva", f"{chuva} mm")
col3.metric("pH Solo", f"{ph}")
col4.metric("Estação", estacao_nome)

st.divider()

if btn_analisar:
    with st.spinner('Analisando 1.500 registros históricos e calculando probabilidades...'):
        time.sleep(1) # Efeito visual de processamento

        # Predição
        entrada = [[temp, umidade, ph, chuva, estacao_valor]]
        predicao_idx = model.predict(entrada)[0]
        probabilidades = model.predict_proba(entrada)[0]
        classes = model.classes_

        # Pegar infos da cultura vencedora
        info = info_culturas.get(predicao_idx, {'icon': '❓', 'desc': 'Sem dados extras'})

    # --- RESULTADO PRINCIPAL ---
    c_res1, c_res2 = st.columns([1, 2])

    with c_res1:
        st.success("Análise Concluída!")
        st.markdown(f"<h1 style='font-size: 80px; text-align: center;'>{info['icon']}</h1>", unsafe_allow_html=True)
        st.markdown(f"<h2 style='text-align: center; color: #4CAF50;'>{predicao_idx}</h2>", unsafe_allow_html=True)
        st.info(f"**Dica:** {info['desc']}")

    with c_res2:
        # Criar abas para análises detalhadas
        tab1, tab2, tab3 = st.tabs(["📊 Probabilidades", "🧠 Por que essa decisão?", "📋 Relatório"])

        with tab1:
            st.write("Confiança do modelo para cada cultura:")
            # Criar dataframe para o gráfico
            df_prob = pd.DataFrame({'Cultura': classes, 'Probabilidade': probabilidades})
            df_prob = df_prob.set_index('Cultura')
            st.bar_chart(df_prob, color="#4CAF50")

        with tab2:
            st.write("Importância das variáveis para o modelo Random Forest:")
            importancia = model.feature_importances_
            df_imp = pd.DataFrame({'Fator': ['Temperatura', 'Umidade', 'pH Solo', 'Chuva', 'Estação'], 'Peso': importancia})
            df_imp = df_imp.set_index('Fator')
            st.bar_chart(df_imp, horizontal=True) # Gráfico horizontal
            st.caption("*Valores mais altos indicam que essa variável influenciou mais a decisão da IA.*")

        with tab3:
            st.write("Resumo da simulação:")
            st.json({
                "Data": "2023-10-27",
                "Input": {"Temp": temp, "Chuva": chuva, "pH": ph},
                "Resultado": predicao_idx,
                "Confianca_Lider": f"{max(probabilidades)*100:.2f}%"
            })

else:
    # Estado inicial (antes de clicar no botão)
    st.info("👈 Ajuste os parâmetros na barra lateral e clique em 'Processar Recomendação' para iniciar.")

    # Mostrar um "teaser" dos dados
    with st.expander("Ver base de conhecimento (Amostra de dados sintéticos)"):
        st.dataframe(gerar_dataset_treino().head(5), use_container_width=True)
