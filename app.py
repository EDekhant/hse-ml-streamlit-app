from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "model_data.pickle"
DATA_PATH = Path(__file__).parent / "train_eda.csv"


@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def predict(df_input, bundle):
    df = df_input.copy()

    for col in ["mileage", "engine", "max_power"]:
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].astype(str).str.extract(r"([-+]?\d*\.?\d+)")[0]

    for col, med in bundle["medians"].items():
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(med)

    df["engine"] = df["engine"].astype(int)
    df["seats"] = df["seats"].astype(int)

    ohe_df = pd.DataFrame(
        bundle["ohe"].transform(df[bundle["cat_cols"]]),
        columns=bundle["ohe"].get_feature_names_out(bundle["cat_cols"]),
        index=df.index,
    )
    X = pd.concat([df[bundle["num_cols"]], ohe_df], axis=1)[bundle["feature_names"]]
    X_scaled = pd.DataFrame(bundle["scaler"].transform(X), columns=bundle["feature_names"])
    return bundle["model"].predict(X_scaled)


if not MODEL_PATH.exists():
    st.error("Нет файла model_data.pickle.")
    st.stop()

bundle = load_model()
features = bundle["num_cols"] + bundle["cat_cols"]

st.title("Предсказание стоимости автомобиля")

st.header("Основные графики EDA")
if DATA_PATH.exists():
    df_eda = pd.read_csv(DATA_PATH)
    left, right = st.columns(2)

    with left:
        fig, ax = plt.subplots()
        ax.hist(df_eda["selling_price"], bins=30)
        ax.set_title("Распределение цены (selling_price)")
        ax.set_xlabel("Цена")
        ax.set_ylabel("Количество")
        st.pyplot(fig)
        plt.close(fig)

    with right:
        fig, ax = plt.subplots()
        ax.scatter(df_eda["max_power"], df_eda["selling_price"], alpha=0.5)
        ax.set_title("Цена от мощности двигателя (max_power)")
        ax.set_xlabel("Мощность (bhp)")
        ax.set_ylabel("Цена")
        st.pyplot(fig)
        plt.close(fig)
else:
    st.info("Добавьте train_eda.csv для отображения графиков EDA.")

st.header("Прогноз для одного автомобиля")
with st.form("car"):
    c1, c2 = st.columns(2)
    with c1:
        year = st.number_input("Год выпуска", min_value=1980, max_value=2025, value=2017)
        km_driven = st.number_input("Пробег", min_value=0, max_value=2000000, value=50000)
        mileage = st.number_input("Расход топлива", min_value=0.0, max_value=50.0, value=19.5)
        engine = st.number_input("Объем двигателя", min_value=500, max_value=6000, value=1248)
        max_power = st.number_input("Мощность", min_value=20.0, max_value=600.0, value=88.5)
    with c2:
        seats = st.selectbox("Количество мест", [2, 4, 5, 6, 7, 8, 9, 10, 14], index=2)
        fuel = st.selectbox("Топливо", ["Diesel", "Petrol", "CNG", "LPG"])
        seller_type = st.selectbox("Продавец", ["Individual", "Dealer", "Trustmark Dealer"])
        transmission = st.selectbox("Коробка передач", ["Manual", "Automatic"])
        owner = st.selectbox(
            "Владелец",
            ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner", "Test Drive Car"],
        )
    submitted = st.form_submit_button("Предсказать")

if submitted:
    car = pd.DataFrame([{
        "year": year,
        "km_driven": km_driven,
        "mileage": mileage,
        "engine": engine,
        "max_power": max_power,
        "seats": seats,
        "fuel": fuel,
        "seller_type": seller_type,
        "transmission": transmission,
        "owner": owner,
    }])
    price = predict(car, bundle)[0]
    st.metric("Прогнозируемая цена", f"{price:.0f}")

st.header("Прогноз по CSV-файлу")
uploaded = st.file_uploader("CSV с автомобилями", type="csv")
if uploaded is None:
    st.info("Загрузите CSV с колонками признаков модели.")
else:
    batch = pd.read_csv(uploaded)
    missing = [col for col in features if col not in batch.columns]
    if missing:
        st.error(f"В файле нет колонок: {', '.join(missing)}")
    else:
        batch = batch.copy()
        batch["predicted_price"] = predict(batch, bundle)
        st.dataframe(batch, hide_index=True)
        st.download_button(
            "Скачать прогнозы",
            data=batch.to_csv(index=False).encode("utf-8"),
            file_name="predictions.csv",
            mime="text/csv",
            on_click="ignore",
        )

st.header("Веса обученной модели")
coef_df = pd.DataFrame({
    "feature": bundle["feature_names"],
    "coef": bundle["model"].coef_,
}).sort_values(by="coef")

fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(coef_df["feature"], coef_df["coef"])
ax.set_xlabel("Значение веса")
ax.set_title("Коэффициенты модели Ridge")
st.pyplot(fig)
plt.close(fig)
