import pickle
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from preprocessing import RAW_COLUMNS, predict

warnings.filterwarnings("ignore", message="Found unknown categories")

BASE = Path(__file__).parent
st.set_page_config(page_title="Цена автомобиля", page_icon="🚗", layout="wide")


@st.cache_resource
def load_artifact():
    with open(BASE / "model.pkl", "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_train():
    return pd.read_csv(BASE / "data" / "cars_train_clean.csv")


@st.cache_data
def model_weights(_artifact):
    pipe = _artifact["model"].regressor_
    names = pipe.named_steps["columntransformer"].get_feature_names_out()
    coefs = pipe.named_steps["ridge"].coef_
    w = pd.DataFrame({"feature": names, "coef": coefs})
    w["group"] = np.where(w["feature"].str.startswith("ohe__"), "категориальный (OHE)", "числовой (стандартизован)")
    w["feature"] = w["feature"].str.replace(r"^(ohe|num)__", "", regex=True)
    w["effect_%"] = (np.exp(w["coef"]) - 1) * 100
    return w


artifact = load_artifact()
train = load_train()

st.title("🚗 Предсказание стоимости подержанного автомобиля")
st.caption(
    "Ridge регрессия на логарифме цены, признаки марка, модель, возраст и логарифмы. "
    f"R² на тесте: **{artifact['metrics']['FE-3: + модель авто (brand + model OHE)']['R2_test']:.3f}**"
)

tab_eda, tab_pred, tab_weights = st.tabs(["📊 EDA", "🔮 Предсказание", "⚖️ Веса модели"])

with tab_eda:
    st.subheader("Обучающая выборка после очистки")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Объектов", f"{len(train):,}".replace(",", " "))
    c2.metric("Медианная цена", f"{train['selling_price'].median():,.0f}".replace(",", " "))
    c3.metric("Марок", train["name"].str.split().str[0].nunique())
    c4.metric("Годы выпуска", f"{train['year'].min()}–{train['year'].max()}")

    num_cols = train.select_dtypes("number").columns.tolist()
    col_l, col_r = st.columns(2)

    with col_l:
        feat = st.selectbox("Распределение признака", num_cols, index=num_cols.index("selling_price"))
        log_scale = st.checkbox("Логарифмировать", value=(feat == "selling_price"))
        fig, ax = plt.subplots(figsize=(6, 4))
        values = np.log1p(train[feat]) if log_scale else train[feat]
        sns.histplot(values, bins=50, ax=ax)
        ax.set_xlabel(f"log({feat})" if log_scale else feat)
        st.pyplot(fig)

    with col_r:
        x = st.selectbox("Цена против признака", [c for c in num_cols if c != "selling_price"],
                         index=[c for c in num_cols if c != "selling_price"].index("max_power"))
        hue = st.selectbox("Цвет по", ["transmission", "fuel", "seller_type", "owner"])
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.scatterplot(data=train, x=x, y="selling_price", hue=hue, s=10, alpha=0.5, ax=ax)
        ax.set_yscale("log")
        st.pyplot(fig)

    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("**Корреляции Спирмена числовых признаков**")
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(train[num_cols].corr("spearman"), annot=True, fmt=".2f", cmap="coolwarm",
                    center=0, vmin=-1, vmax=1, ax=ax, annot_kws={"size": 7})
        st.pyplot(fig)
    with col_r:
        st.markdown("**Цена по маркам (топ-15 по числу объявлений)**")
        brands = train.assign(brand=train["name"].str.split().str[0])
        top = brands["brand"].value_counts().head(15).index
        order = brands[brands["brand"].isin(top)].groupby("brand")["selling_price"].median().sort_values().index
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.boxplot(data=brands[brands["brand"].isin(top)], y="brand", x="selling_price",
                    order=order, fliersize=1, ax=ax, color="lightsteelblue")
        ax.set_xscale("log")
        st.pyplot(fig)

    st.markdown("**Медианная цена по году выпуска** растёт экспоненциально, поэтому модель обучена на логарифме цены")
    st.line_chart(train.groupby("year")["selling_price"].median())

TEMPLATE = pd.DataFrame([
    {"name": "Maruti Swift Dzire VDI", "year": 2014, "km_driven": 145500, "fuel": "Diesel",
     "seller_type": "Individual", "transmission": "Manual", "owner": "First Owner",
     "mileage": "23.4 kmpl", "engine": "1248 CC", "max_power": "74 bhp", "torque": "190Nm@ 2000rpm", "seats": 5},
    {"name": "Hyundai i20 Asta", "year": 2017, "km_driven": "45 000", "fuel": "petrol",
     "seller_type": "dealer", "transmission": "AT", "owner": "1", "mileage": "",
     "engine": "", "max_power": "", "torque": "", "seats": ""},
])


def read_any_csv(file):
    for enc in ("utf-8-sig", "cp1251"):
        try:
            file.seek(0)
            return pd.read_csv(file, sep=None, engine="python", encoding=enc, dtype=str)
        except UnicodeDecodeError:
            continue
    raise ValueError("Не удалось прочитать файл: сохраните его как CSV в UTF-8.")


def show_issues(issues):
    if not issues:
        st.info("Данные корректны, ничего исправлять не пришлось.")
        return
    st.warning(f"Исправлено или заполнено значений: {len(issues)}. Проверьте, что всё распознано верно.")
    with st.expander("Что было исправлено"):
        st.dataframe(pd.DataFrame(issues).rename(columns={
            "row": "строка", "column": "колонка", "value": "было", "action": "что сделано"}),
            width="stretch", hide_index=True)


with tab_pred:
    mode = st.radio("Источник данных", ["Ввести вручную", "Загрузить CSV"], horizontal=True)

    if mode == "Ввести вручную":
        st.caption("Если какой-то характеристики не знаете, оставьте поле пустым. "
                   "Подставим медиану по этой модели машины из обучающей выборки.")
        names = sorted(train["name"].unique())
        with st.form("car"):
            c1, c2, c3 = st.columns(3)
            name = c1.selectbox("Название (марка модель комплектация)", names,
                                index=names.index("Maruti Swift Dzire VDI") if "Maruti Swift Dzire VDI" in names else 0,
                                accept_new_options=True,
                                help="Можно выбрать из списка или ввести своё, например «Toyota Innova 2.5 G»")
            year = c1.number_input("Год выпуска", 1980, 2021, 2015)
            km = c1.number_input("Пробег, км", 0, 3_000_000, 60_000, step=1000)
            fuel = c2.selectbox("Топливо", ["Diesel", "Petrol", "CNG", "LPG"])
            seller = c2.selectbox("Продавец", ["Individual", "Dealer", "Trustmark Dealer"])
            trans = c2.selectbox("Коробка", ["Manual", "Automatic"])
            owner = c2.selectbox("Владелец", ["First Owner", "Second Owner", "Third Owner",
                                              "Fourth & Above Owner", "Test Drive Car"])
            mileage = c3.number_input("Расход, kmpl", 1.0, 60.0, value=None, placeholder="не знаю")
            engine = c3.number_input("Объём, CC", 500, 8000, value=None, placeholder="не знаю")
            power = c3.number_input("Мощность, bhp", 20.0, 800.0, value=None, placeholder="не знаю")
            torque = c3.number_input("Момент, Nm", 30.0, 2000.0, value=None, placeholder="не знаю")
            rpm = c3.number_input("Обороты макс. момента, rpm", 800, 8000, value=None, placeholder="не знаю")
            seats = c3.selectbox("Мест", [2, 4, 5, 6, 7, 8, 9, 10, 14], index=2)
            submitted = st.form_submit_button("Оценить", type="primary")

        if submitted:
            row = pd.DataFrame([{
                "name": name, "year": year, "km_driven": km, "fuel": fuel, "seller_type": seller,
                "transmission": trans, "owner": owner, "mileage": mileage, "engine": engine,
                "max_power": power, "torque": torque, "max_torque_rpm": rpm, "seats": seats,
            }])
            pred, issues = predict(artifact, row, return_issues=True)
            st.success(f"Оценка стоимости: **{pred[0]:,.0f}**".replace(",", " "))
            st.caption("Медианная относительная ошибка модели на тесте около 11%, примерно 47% оценок попадают в ±10%.")
            show_issues(issues)

    else:
        st.markdown(
            "Формат как у `cars_test.csv`: колонки "
            + ", ".join(f"`{c}`" for c in RAW_COLUMNS)
            + ". Колонка `selling_price` не обязательна, если она есть, посчитаем качество."
        )
        st.caption(
            "Данные можно не причёсывать. Единицы измерения вроде `18.9 kmpl` или `190Nm@ 2000rpm`, "
            "запятая в числах, любой регистр, синонимы вроде `AT`, `автомат`, `1st owner`, пропуски и "
            "отсутствующие колонки обработаются автоматически. Всё исправленное будет показано в отчёте."
        )
        st.download_button("Скачать пример CSV", TEMPLATE.to_csv(index=False).encode(), "example.csv", "text/csv")
        file = st.file_uploader("CSV-файл", type=["csv", "txt"])
        if file is not None:
            try:
                raw = read_any_csv(file)
                if raw.empty:
                    raise ValueError("Файл пустой.")
                pred, issues = predict(artifact, raw, return_issues=True)
            except Exception as e:
                st.error(f"Не получилось обработать файл: {e}")
            else:
                result = raw.copy()
                result["predicted_price"] = pred.round(0)
                show_issues(issues)
                price_col = next((c for c in raw.columns if c.strip().lower() in ("selling_price", "price", "цена")), None)
                y = pd.to_numeric(raw[price_col].astype(str).str.replace(r"[\s\u00a0,]", "", regex=True),
                                  errors="coerce") if price_col else None
                if y is not None and y.notna().sum() >= 2:
                    ok = y.notna() & (y > 0)
                    y, p = y[ok], result.loc[ok, "predicted_price"]
                    c1, c2, c3 = st.columns(3)
                    c1.metric("R²", f"{1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum():.3f}")
                    c2.metric("Доля в ±10%", f"{(np.abs(p - y) / y <= 0.1).mean():.1%}")
                    c3.metric("Медианная отн. ошибка", f"{(np.abs(p - y) / y).median():.1%}")
                    fig, ax = plt.subplots(figsize=(5, 5))
                    ax.scatter(y, p, s=8, alpha=0.5)
                    lim = [min(y.min(), p.min()), max(y.max(), p.max())]
                    ax.plot(lim, lim, "r--")
                    ax.set_xscale("log"); ax.set_yscale("log")
                    ax.set_xlabel("Реальная цена"); ax.set_ylabel("Предсказание")
                    st.pyplot(fig, width="content")
                st.dataframe(result, width="stretch")
                st.download_button("Скачать предсказания", result.to_csv(index=False).encode(),
                                   "predictions.csv", "text/csv")

with tab_weights:
    w = model_weights(artifact)
    st.markdown(
        "Модель предсказывает логарифм цены, поэтому коэффициент $\\beta$ значит что цена умножается на "
        "$e^{\\beta}$. Колонка `effect_%` равна $(e^{\\beta}-1)\\cdot 100\\%$. Для числовых признаков это эффект "
        "плюс одного стандартного отклонения, для категориальных отличие от базовой категории."
    )
    c1, c2 = st.columns([1, 3])
    group = c1.radio("Признаки", ["все", "числовой (стандартизован)", "категориальный (OHE)"])
    top_n = c1.slider("Сколько показать", 5, 60, 25)
    query = c1.text_input("Фильтр по названию", "")

    view = w if group == "все" else w[w["group"] == group]
    if query:
        view = view[view["feature"].str.contains(query, case=False)]
    view = view.reindex(view["coef"].abs().sort_values(ascending=False).index).head(top_n)

    with c2:
        fig, ax = plt.subplots(figsize=(8, max(3, 0.28 * len(view))))
        colors = np.where(view["coef"] > 0, "#2a9d8f", "#e76f51")
        ax.barh(view["feature"], view["coef"], color=colors)
        ax.invert_yaxis()
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel("коэффициент (шкала log-цены)")
        st.pyplot(fig)
    st.dataframe(view.round(4), width="stretch", hide_index=True)
    st.caption(f"Всего коэффициентов: {len(w)}; intercept = {artifact['model'].regressor_.named_steps['ridge'].intercept_:.3f}")
