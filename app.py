# app.py
import streamlit as st
import gensim
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.manifold import TSNE
import os

# -- 页面配置 --
st.set_page_config(
    page_title="Kant's Conceptual Universe",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -- 全局变量和路径 --
MODEL_DIR = 'models'
MODEL_FILES = {
    "Critique of Pure Reason (KrV)": os.path.join(MODEL_DIR, "Critique_of_Pure_Reason_(KrV)_model"),
    "Critique of Practical Reason (KpV)": os.path.join(MODEL_DIR, "Critique_of_Practical_Reason_(KpV)_model"),
    "Critique of Judgment (KU)": os.path.join(MODEL_DIR, "Critique_of_Judgment_(KU)_model")
}

# -- 核心功能：模型加载 --
# 使用Streamlit缓存机制，避免每次交互都重新加载模型
@st.cache_resource
def load_models(model_paths):
    models = {}
    missing_files = []
    for name, path in model_paths.items():
        if os.path.exists(path):
            try:
                models[name] = gensim.models.Word2Vec.load(path)
            except Exception as e:
                st.error(f"Error loading model {name}: {e}")
                missing_files.append(path)
        else:
            missing_files.append(path)
    if missing_files:
        st.info(f"Missing files: {missing_files}. Please run `train_models.py` first.")
    return models

models = load_models(MODEL_FILES)
if not models:
    st.error("No models loaded. Please ensure the model files exist and the `train_models.py` script has been run successfully.")
    st.stop()

# -- 侧边栏 UI --
st.sidebar.title("Kant's Conceptual Universe")
st.sidebar.markdown("Analysis of core concepts in the three Critiques")
selected_critique = st.sidebar.selectbox(
    "Select a Critique to analyze:",
    list(models.keys())
)

# 获取当前选择的模型
current_model = models[selected_critique]
vocab = current_model.wv.index_to_key

# -- 主页面布局 --
st.title(f"Analysis for: {selected_critique}")

# 使用tab布局组织三个功能
tab1, tab2, tab3 = st.tabs([
    "1. Concept Neighborhood Explorer",
    "2. Semantic Drift Quantifier",
    "3. Conceptual Constellation"
])

# -- 功能一：概念邻域浏览器 --
with tab1:
    st.header("1. Concept Neighborhood Explorer")
    st.markdown("Explore which words are most similar to a concept in this text.")
    
    # 自动补全的选择框
    concept1 = st.selectbox(
        "Select a concept:",
        ["reason", "understanding", "subject", "good", "will"] + list(vocab[:500]),
        # 预置常用词
        index=0,
        key="concept1"
    )
    top_n_1 = st.slider("Number of similar words (Top-N):", 5, 30, 10, key="slider1")
    
    if st.button("Show Neighborhood", key="btn1"):
        try:
            similar_words = current_model.wv.most_similar(concept1, topn=top_n_1)
            st.dataframe(pd.DataFrame(similar_words, columns=["Similar Concepts", "Similarity Score"]), use_container_width=True)
        except KeyError:
            st.error(f"'{concept1}' is not in the vocabulary of this model. Try a different concept.")

# -- 功能二：语义漂移量化器（Jaccard） --
with tab2:
    st.header("2. Semantic Drift Quantifier")
    st.markdown("Compare the semantic footprint of a concept across the three Critiques. How has its meaning drifted?")
    
    concept2 = st.selectbox(
        "Select a concept to compare:",
        ["reason", "subject", "good", "will", "beauty", "world"] + list(vocab[:500]),
        index=0,
        key="concept2"
    )
    top_n_2 = st.slider("Top-N Neighbor hood Size for Comparison:", 10, 100, 30, key="slider2")
    
    if st.button("Quantify Semantic Drift", key="btn2"):
        neighborhoods = {}
        valid_models = {}
        
        # 1. 获取所有模型中的词邻域集合
        for name, model in models.items():
            if concept2 in model.wv:
                similar_words = model.wv.most_similar(concept2, topn=top_n_2)
                neighborhoods[name] = set([word for word, score in similar_words])
                valid_models[name] = model
            else:
                st.warning(f"'{concept2}' not found in {name} model.")
        
        # 2. 计算Jaccard相似度
        if len(valid_models) > 1:
            st.subheader(f"Drift Analysis for '{concept2}' (Top-{top_n_2} Neighbors)")
            results = []
            
            model_names = list(valid_models.keys())
            
            # 比较 KrV vs KpV
            if "Critique of Pure Reason (KrV)" in valid_models and "Critique of Practical Reason (KpV)" in valid_models:
                set_krv = neighborhoods["Critique of Pure Reason (KrV)"]
                set_kpv = neighborhoods["Critique of Practical Reason (KpV)"]
                jaccard = len(set_krv.intersection(set_kpv)) / len(set_krv.union(set_kpv))
                results.append({
                    "Comparison": "KrV vs KpV", 
                    "Jaccard Similarity": jaccard, 
                    "Overlap Count": len(set_krv.intersection(set_kpv))
                })
            
            # 比较 KrV vs KU
            if "Critique of Pure Reason (KrV)" in valid_models and "Critique of Judgment (KU)" in valid_models:
                set_krv = neighborhoods["Critique of Pure Reason (KrV)"]
                set_ku = neighborhoods["Critique of Judgment (KU)"]
                jaccard = len(set_krv.intersection(set_ku)) / len(set_krv.union(set_ku))
                results.append({
                    "Comparison": "KrV vs KU", 
                    "Jaccard Similarity": jaccard, 
                    "Overlap Count": len(set_krv.intersection(set_ku))
                })
            
            # 比较 KpV vs KU
            if "Critique of Practical Reason (KpV)" in valid_models and "Critique of Judgment (KU)" in valid_models:
                set_kpv = neighborhoods["Critique of Practical Reason (KpV)"]
                set_ku = neighborhoods["Critique of Judgment (KU)"]
                jaccard = len(set_kpv.intersection(set_ku)) / len(set_kpv.union(set_ku))
                results.append({
                    "Comparison": "KpV vs KU", 
                    "Jaccard Similarity": jaccard, 
                    "Overlap Count": len(set_kpv.intersection(set_ku))
                })
            
            st.dataframe(pd.DataFrame(results), use_container_width=True)
        else:
            st.error("Need at least two models containing the concept to make a comparison.")

# -- 功能三：概念星空图（t-SNE） --
with tab3:
    st.header("3. Conceptual Constellation (t-SNE)")
    st.markdown(f"A 2D map of the top N most frequent words in **{selected_critique}**. Words that are semantically close should cluster together.")
    
    top_n_3 = st.slider("Number of words to plot (Top-N):", 100, 500, 200, key="slider3")
    
    if st.button(f"Generate Constellation for {selected_critique}", key="btn3"):
        # 缓存 t-SNE 计算结果
        @st.cache_data
        def get_tsne_plot(model_key, num_words):
            model = models[model_key]
            words = model.wv.index_to_key[:num_words]
            vectors = model.wv[words]
            
            # t-SNE 降维
            tsne = TSNE(n_components=2, perplexity=30, random_state=42, max_iter=1000)
            vectors_2d = tsne.fit_transform(vectors)
            
            df = pd.DataFrame(vectors_2d, columns=['x', 'y'])
            df['word'] = words
            
            # 使用 Plotly 创建可交互图表
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df['x'],
                y=df['y'],
                mode='text',
                text=df['word'],
                textfont=dict(size=10),
                hoverinfo='text',
                hovertext=df['word']
            ))
            fig.update_layout(
                title=f"Conceptual Constellation (Top {num_words} words)",
                xaxis=dict(showticklabels=False, zeroline=False, showgrid=False),
                yaxis=dict(showticklabels=False, zeroline=False, showgrid=False),
                hovermode='closest',
                height=800
            )
            return fig
        
        with st.spinner("Calculating t-SNE... This may take a minute."):
            # 使用 selected_critique 作为 key 来确保缓存正确
            fig = get_tsne_plot(selected_critique, top_n_3)
            st.plotly_chart(fig, use_container_width=True)


