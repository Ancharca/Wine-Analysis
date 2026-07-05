# app/streamlit_app.py

import streamlit as st
import pandas as pd
import plotly.express as px
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Настройка страницы
st.set_page_config(page_title="Анализ качества вина", layout="wide")
st.title("🍷 Анализ красного вина")
st.markdown("Данные о химических свойствах вина и оценке качества (от 0 до 10).")

# Загрузка данных
@st.cache_data
def load_clean_data():
    base_dir = Path(__file__).parent.parent
    file_path = base_dir / "data" / "processed" / "wine_clean.csv"
    df = pd.read_csv(file_path)
    return df

df = load_clean_data()

# Боковая панель с фильтрами (например, по качеству)
st.sidebar.header("Фильтры")
quality_filter = st.sidebar.slider("Качество (min – max)", 
                                   min_value=int(df['quality'].min()), 
                                   max_value=int(df['quality'].max()),
                                   value=(int(df['quality'].min()), int(df['quality'].max())))
filtered_df = df[(df['quality'] >= quality_filter[0]) & (df['quality'] <= quality_filter[1])]

# Основные вкладки
tab1, tab2, tab3, tab4 = st.tabs(["Данные", "Распределения", "Корреляции", "Попарные графики"])

with tab1:
    st.subheader("Первые 5 строк очищенных данных")
    st.dataframe(filtered_df.head())
    st.subheader("Описательная статистика")
    st.dataframe(filtered_df.describe())
    st.write(f"Всего строк: {len(filtered_df)}, признаки: {len(filtered_df.columns)}")

with tab2:
    st.subheader("Распределение оценок качества")
    fig_quality = px.histogram(filtered_df, x='quality', nbins=10, 
                               title="Количество вин по оценке качества",
                               labels={'quality': 'Оценка', 'count': 'Количество'})
    st.plotly_chart(fig_quality, use_container_width=True)

    # Выбор признака для гистограммы
    col = st.selectbox("Выберите признак для гистограммы", 
                       options=[c for c in filtered_df.columns if c != 'quality'])
    fig_hist = px.histogram(filtered_df, x=col, title=f"Гистограмма: {col}")
    st.plotly_chart(fig_hist, use_container_width=True)

with tab3:
    st.subheader("Корреляционная матрица")
    corr = filtered_df.corr()
    fig_corr = px.imshow(corr, text_auto=True, aspect="auto", 
                         title="Тепловая карта корреляций")
    st.plotly_chart(fig_corr, use_container_width=True)

with tab4:
    st.subheader("Точечные графики между двумя признаками")
    col1 = st.selectbox("Признак X", options=[c for c in filtered_df.columns if c != 'quality'], key='x')
    col2 = st.selectbox("Признак Y", options=[c for c in filtered_df.columns if c != 'quality'], key='y')
    fig_scatter = px.scatter(filtered_df, x=col1, y=col2, color='quality',
                             title=f"{col1} vs {col2} (цвет = качество)",
                             labels={col1: col1, col2: col2})
    st.plotly_chart(fig_scatter, use_container_width=True)

    # Дополнительно: матрица рассеяния для нескольких признаков (только если не слишком много)
    st.subheader("Матрица рассеяния (первые 5 признаков)")
    cols_for_matrix = st.multiselect("Выберите признаки для матрицы (не более 6)", 
                                     options=[c for c in filtered_df.columns if c != 'quality'],
                                     default=filtered_df.columns[:5].tolist())
    if len(cols_for_matrix) >= 2 and len(cols_for_matrix) <= 6:
        fig_matrix = px.scatter_matrix(filtered_df, dimensions=cols_for_matrix, color='quality')
        st.plotly_chart(fig_matrix, use_container_width=True)
    else:
        st.info("Выберите от 2 до 6 признаков для отображения матрицы рассеяния.")