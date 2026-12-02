import pickle
import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import mean_squared_error, r2_score

# -----------------------------------------------------------------------------
# Настройка страницы
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Car Price Predictor | ML HW1 Pro",
    layout="wide",
)

TRAIN_URL = "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv"


# -----------------------------------------------------------------------------
# Вспомогательные функции препроцессинга (идентично ноутбуку)
# -----------------------------------------------------------------------------
def parse_torque(torque_ser: pd.Series) -> tuple[pd.Series, pd.Series]:
  tqs = torque_ser.astype(str).str.replace(",", "").str.lower().copy()
  unit = tqs.str.extract(r"(nm|kgm)\b", expand=False)
  is_kgm = unit.eq("kgm").fillna(False)

  number = r"\d+(?:\.\d+)?"
  torque = pd.to_numeric(
      tqs.str.extract(rf"^\s*({number})", expand=False),
      errors="coerce",
  ).astype("float64")

  torque = torque.where(unit.notna())
  torque = torque.mask(is_kgm, torque * 9.80665)

  rpm = tqs.str.extract(
      rf"(?:@|\bat\b)\s*({number})" rf"(?:\s*[-–—]\s*({number}))?"
  ).astype("float64")
  max_torque_rpm = rpm.max(axis=1)

  return torque.rename("torque"), max_torque_rpm.rename("max_torque_rpm")


def clean_raw_dataframe(df_raw: pd.DataFrame, medians: dict) -> pd.DataFrame:
  """Очищает сырой датафрейм (как из CSV, так и из формы ввода)."""
  df = df_raw.copy()

  # Если столбцы ещё строковые (из CSV), парсим единицы измерения
  if df["mileage"].dtype == object:
    df["mileage"] = (
        df["mileage"]
        .astype(str)
        .str.replace(" kmpl", "")
        .str.replace(" km/kg", "")
    )
    df["mileage"] = pd.to_numeric(df["mileage"], errors="coerce")

  if df["engine"].dtype == object:
    df["engine"] = df["engine"].astype(str).str.replace(" CC", "")
    df["engine"] = pd.to_numeric(df["engine"], errors="coerce")

  if df["max_power"].dtype == object:
    df["max_power"] = (
        df["max_power"]
        .astype(str)
        .str.replace(" bhp", "")
        .replace(r"^\s*$", np.nan, regex=True)
    )
    df["max_power"] = pd.to_numeric(df["max_power"], errors="coerce")

  if "max_torque_rpm" not in df.columns:
    df["torque"], df["max_torque_rpm"] = parse_torque(df["torque"])
  else:
    df["torque"] = pd.to_numeric(df["torque"], errors="coerce")
    df["max_torque_rpm"] = pd.to_numeric(df["max_torque_rpm"], errors="coerce")

  # Заполнение пропусков медианами трейна
  for col, med_val in medians.items():
    if col in df.columns:
      df[col] = pd.to_numeric(df[col], errors="coerce").fillna(med_val)

  df["engine"] = df["engine"].astype(int)
  df["seats"] = df["seats"].astype(int)
  df["name"] = df["name"].astype(str).apply(lambda x: x.split(" ")[0])

  return df


def add_new_features(df: pd.DataFrame) -> pd.DataFrame:
  df_copy = df.copy()
  litres = (df_copy["engine"] / 1000.0).clip(lower=0.5)
  df_copy["power_per_litre"] = df_copy["max_power"] / litres
  df_copy["torque_per_litre"] = df_copy["torque"] / litres
  df_copy["power_to_torque"] = df_copy["max_power"] / df_copy["torque"].clip(
      lower=1.0
  )
  return df_copy


def prepare_features_for_model(
    df_clean: pd.DataFrame, artifacts: dict
) -> pd.DataFrame:
  """Применяет OHE и генерацию признаков, приводя датафрейм к формату модели."""
  df = df_clean.copy()
  if "selling_price" in df.columns:
    df = df.drop(columns=["selling_price"])

  ohe = artifacts["ohe"]
  cat_cols = artifacts["cat_cols"]
  infreq_cols = artifacts["infreq_cols"]

  ohe_arr = ohe.transform(df[cat_cols])
  ohe_df = pd.DataFrame(
      ohe_arr, columns=ohe.get_feature_names_out(), index=df.index
  )

  df = pd.concat([df.drop(columns=cat_cols), ohe_df], axis=1)
  df = df.drop(columns=[c for c in infreq_cols if c in df.columns])

  df = add_new_features(df)

  # Строгий порядок столбцов как при обучении
  return df[artifacts["feature_names"]]


def business_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> float:
  return float(np.mean(np.abs(y_pred - y_true) <= 0.1 * y_true))


# -----------------------------------------------------------------------------
# Загрузка артефактов и данных
# -----------------------------------------------------------------------------
@st.cache_resource
def load_artifacts(path: str = "ridge_best_v3.pkl") -> dict:
  with open(path, "rb") as f:
    data = pickle.load(f)
  return data


@st.cache_data
def load_eda_data(medians: dict) -> pd.DataFrame:
  df_raw = pd.read_csv(TRAIN_URL)
  features = [c for c in df_raw.columns if c != "selling_price"]
  df_raw = df_raw.drop_duplicates(subset=features).reset_index(drop=True)
  df_clean = clean_raw_dataframe(df_raw, medians)
  return add_new_features(df_clean)


try:
  artifacts = load_artifacts()
except Exception as e:
  st.error(
      f"Не удалось загрузить файл `ridge_best_v3.pkl`. Убедитесь, что вы сохранили словарь артефактов из Шага 1. Детали: {e}"
  )
  st.stop()

df_eda = load_eda_data(artifacts["medians"])

# -----------------------------------------------------------------------------
# Заголовок и вкладки
# -----------------------------------------------------------------------------
st.title("🚗 Сервис оценки стоимости автомобилей")
st.markdown(
    "Интерактивное приложение на базе модели **RidgeV3** "
    "(`QuantileTransformer` + `OneHotEncoder` + `TransformedTargetRegressor(log1p)`)."
)

tab_eda, tab_pred, tab_weights = st.tabs([
    "📊 EDA и визуализация данных",
    "🔮 Предсказание стоимости",
    "⚖️ Веса и интерпретация модели",
])

# =============================================================================
# ВКЛАДКА 1: EDA
# =============================================================================
with tab_eda:
  st.subheader("Разведочный анализ тренировочного датасета")

  col_m1, col_m2, col_m3, col_m4 = st.columns(4)
  col_m1.metric("Объектов в train (без дублей)", f"{len(df_eda):,}")
  col_m2.metric("Медианная цена", f"₹ {df_eda['selling_price'].median():,.0f}")
  col_m3.metric("Средняя цена", f"₹ {df_eda['selling_price'].mean():,.0f}")
  col_m4.metric("Уникальных брендов", f"{df_eda['name'].nunique()}")

  st.divider()

  c1, c2 = st.columns(2)
  with c1:
    st.markdown("##### 1. Распределение целевой переменной (`selling_price`)")
    log_scale = st.checkbox(
        "Логарифмировать целевую переменную (np.log1p)", value=True
    )
    target_vals = (
        np.log1p(df_eda["selling_price"])
        if log_scale
        else df_eda["selling_price"]
    )
    fig_hist = px.histogram(
        target_vals,
        nbins=50,
        labels={
            "value": (
                "log1p(selling_price)" if log_scale else "selling_price (₹)"
            )
        },
        title=(
            "Логарифм цены близок к нормальному распределению"
            if log_scale
            else "Исходное распределение цены (тяжёлый правый хвост)"
        ),
        color_discrete_sequence=["#2b5c8f"],
    )
    fig_hist.update_layout(showlegend=False)
    st.plotly_chart(fig_hist, use_container_width=True)

  with c2:
    st.markdown("##### 2. Зависимость цены от характеристик авто")
    x_axis = st.selectbox(
        "Выберите признак по оси X:",
        options=[
            "max_power",
            "year",
            "engine",
            "torque",
            "km_driven",
            "power_per_litre",
        ],
        index=0,
    )
    color_by = st.selectbox(
        "Цветовая группировка:",
        options=["transmission", "fuel", "seller_type", "owner"],
        index=0,
    )
    fig_scatter = px.scatter(
        df_eda,
        x=x_axis,
        y="selling_price",
        color=color_by,
        log_y=log_scale,
        opacity=0.6,
        hover_data=["name", "year", "max_power"],
        title=f"Зависимость цены от {x_axis} (по {color_by})",
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

  st.divider()
  c3, c4 = st.columns(2)

  with c3:
    st.markdown("##### 3. Топ-15 марок по медианной стоимости")
    brand_stats = (
        df_eda.groupby("name")["selling_price"]
        .agg(["count", "median"])
        .query("count >= 10")
        .sort_values("median", ascending=True)
        .tail(15)
        .reset_index()
    )
    fig_brands = px.bar(
        brand_stats,
        x="median",
        y="name",
        orientation="h",
        text_auto=".3s",
        labels={"median": "Медианная цена (₹)", "name": "Марка авто"},
        title="Медианная стоимость по брендам (минимум 10 авто в выборке)",
        color="median",
        color_continuous_scale="Blues",
    )
    st.plotly_chart(fig_brands, use_container_width=True)

  with c4:
    st.markdown("##### 4. Матрица корреляций числовых признаков")
    corr_method = st.radio(
        "Метод расчёта корреляции:",
        options=["spearman", "pearson"],
        horizontal=True,
    )
    num_cols_eda = [
        "selling_price",
        "year",
        "km_driven",
        "mileage",
        "engine",
        "max_power",
        "torque",
        "max_torque_rpm",
        "power_per_litre",
    ]
    corr_matrix = df_eda[num_cols_eda].corr(method=corr_method)
    fig_corr = px.imshow(
        corr_matrix,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title=f"Матрица корреляций ({corr_method.capitalize()})",
    )
    st.plotly_chart(fig_corr, use_container_width=True)


# =============================================================================
# ВКЛАДКА 2: ПРЕДСКАЗАНИЕ (ИНФЕРЕНС)
# =============================================================================
with tab_pred:
  mode = st.radio(
      "Выберите способ ввода данных:",
      options=[
          "✍️ Ручной ввод параметров одного автомобиля",
          "📂 Загрузка CSV-файла",
      ],
      horizontal=True,
  )

  if mode == "✍️ Ручной ввод параметров одного автомобиля":
    st.markdown("#### Введите характеристики автомобиля")
    ui_cats = artifacts["ui_categories"]
    meds = artifacts["medians"]

    with st.form("manual_input_form"):
      col1, col2, col3 = st.columns(3)

      with col1:
        name = st.selectbox(
            "Марка автомобиля (name)",
            options=ui_cats["name"],
            index=(
                ui_cats["name"].index("Maruti")
                if "Maruti" in ui_cats["name"]
                else 0
            ),
        )
        year = st.slider(
            "Год выпуска (year)",
            min_value=1990,
            max_value=2024,
            value=int(meds["year"]),
        )
        km_driven = st.number_input(
            "Пробег, км (km_driven)",
            min_value=0,
            max_value=2_500_000,
            value=int(meds["km_driven"]),
            step=5000,
        )
        seats = st.selectbox(
            "Количество мест (seats)",
            options=ui_cats["seats"],
            index=(
                ui_cats["seats"].index(5) if 5 in ui_cats["seats"] else 0
            ),
        )

      with col2:
        fuel = st.selectbox("Тип топлива (fuel)", options=ui_cats["fuel"])
        transmission = st.selectbox(
            "Коробка передач (transmission)", options=ui_cats["transmission"]
        )
        seller_type = st.selectbox(
            "Тип продавца (seller_type)", options=ui_cats["seller_type"]
        )
        owner = st.selectbox("Владелец по счёту (owner)", options=ui_cats["owner"])

      with col3:
        engine = st.number_input(
            "Объём двигателя, CC (engine)",
            min_value=500,
            max_value=6000,
            value=int(meds["engine"]),
            step=100,
        )
        max_power = st.number_input(
            "Мощность, bhp (max_power)",
            min_value=30.0,
            max_value=600.0,
            value=float(meds["max_power"]),
            step=5.0,
        )
        mileage = st.number_input(
            "Расход топлива, kmpl (mileage)",
            min_value=5.0,
            max_value=45.0,
            value=float(meds["mileage"]),
            step=0.5,
        )
        torque = st.number_input(
            "Крутящий момент, Nm (torque)",
            min_value=40.0,
            max_value=1000.0,
            value=float(meds["torque"]),
            step=10.0,
        )
        max_torque_rpm = st.number_input(
            "Обороты макс. момента, RPM",
            min_value=1000.0,
            max_value=8000.0,
            value=float(meds["max_torque_rpm"]),
            step=250.0,
        )

      submitted = st.form_submit_button(
          "Рассчитать стоимость 🔮", use_container_width=True
      )

    if submitted:
      single_df = pd.DataFrame([{
          "name": name,
          "year": year,
          "km_driven": km_driven,
          "fuel": fuel,
          "seller_type": seller_type,
          "transmission": transmission,
          "owner": owner,
          "mileage": mileage,
          "engine": engine,
          "max_power": max_power,
          "torque": torque,
          "max_torque_rpm": max_torque_rpm,
          "seats": seats,
      }])
      clean_single = clean_raw_dataframe(single_df, artifacts["medians"])
      X_single = prepare_features_for_model(clean_single, artifacts)
      pred_price = float(artifacts["model"].predict(X_single)[0])

      st.success(f"### 💰 Предсказанная стоимость: **₹ {pred_price:,.0f}**")
      st.caption(
          f"Сгенерированные инженерные признаки: "
          f"`power_per_litre` = {X_single['power_per_litre'].iloc[0]:.1f} bhp/L | "
          f"`torque_per_litre` = {X_single['torque_per_litre'].iloc[0]:.1f} Nm/L | "
          f"`power_to_torque` = {X_single['power_to_torque'].iloc[0]:.2f}"
      )

  else:
    st.markdown("#### Пакетное предсказание по CSV-файлу")
    st.info(
        "Загрузите CSV-файл в исходном формате (например, `cars_test.csv`). "
        "Сервис автоматически выполнит очистку единиц измерения, парсинг `torque`, заполнение пропусков и расчёт новых признаков."
    )
    uploaded_file = st.file_uploader("Выберите CSV-файл", type=["csv"])

    if uploaded_file is not None:
      df_uploaded = pd.read_csv(uploaded_file)
      st.write(f"Загружено строк: **{len(df_uploaded)}**")

      clean_batch = clean_raw_dataframe(df_uploaded, artifacts["medians"])
      X_batch = prepare_features_for_model(clean_batch, artifacts)
      preds = artifacts["model"].predict(X_batch)

      result_df = df_uploaded.copy()
      result_df["predicted_selling_price"] = np.round(preds, 0).astype(int)

      # Если в загруженном файле есть истинный selling_price, покажем метрики
      if (
          "selling_price" in df_uploaded.columns
          and df_uploaded["selling_price"].notna().all()
      ):
        y_true = df_uploaded["selling_price"].values
        r2_val = r2_score(y_true, preds)
        rmse_val = np.sqrt(mean_squared_error(y_true, preds))
        bm_val = business_metrics(y_true, preds)

        m1, m2, m3 = st.columns(3)
        m1.metric("R² на загруженном файле", f"{r2_val:.4f}")
        m2.metric("RMSE", f"₹ {rmse_val:,.0f}")
        m3.metric("Business Metric (ошибка ≤ 10%)", f"{bm_val * 100:.1f}%")

      st.dataframe(result_df.head(20), use_container_width=True)

      csv_bytes = result_df.to_csv(index=False).encode("utf-8")
      st.download_button(
          label="📥 Скачать результаты с предсказаниями (CSV)",
          data=csv_bytes,
          file_name="cars_predictions.csv",
          mime="text/csv",
      )


# =============================================================================
# ВКЛАДКА 3: ВЕСА МОДЕЛИ
# =============================================================================
with tab_weights:
  st.subheader("Визуализация коэффициентов (весов) обученной модели RidgeV3")
  st.markdown(
      "Модель обучалась на **логарифме цены (`np.log1p`)** после квантильной нормализации непрерывных признаков. "
      "Положительный вес означает увеличение логарифма стоимости автомобиля, отрицательный — удешевление."
  )

  # Извлекаем обученный пайплайн из TransformedTargetRegressor
  fitted_pipeline = artifacts["model"].regressor_
  preprocess_step = fitted_pipeline.named_steps["preprocess"]
  ridge_step = fitted_pipeline.named_steps["ridge"]

  raw_feat_names = preprocess_step.get_feature_names_out()
  clean_feat_names = [
      name.replace("quantile__", "").replace("remainder__", "")
      for name in raw_feat_names
  ]
  coefs = ridge_step.coef_

  weights_df = pd.DataFrame({
      "Признак": clean_feat_names,
      "Коэффициент": coefs,
      "Абс_вес": np.abs(coefs),
      "Влияние": np.where(
          coefs >= 0, "Увеличивает цену (+)", "Снижает цену (-)"
      ),
  }).sort_values("Коэффициент", ascending=True)

  top_n = st.slider(
      "Показать топ признаков по модулю веса:",
      min_value=10,
      max_value=len(weights_df),
      value=min(25, len(weights_df)),
  )

  top_weights_df = (
      weights_df.nlargest(top_n, "Абс_вес")
      .sort_values("Коэффициент", ascending=True)
  )

  fig_weights = px.bar(
      top_weights_df,
      x="Коэффициент",
      y="Признак",
      color="Влияние",
      orientation="h",
      text_auto=".3f",
      color_discrete_map={
          "Увеличивает цену (+)": "#2ca02c",
          "Снижает цену (-)": "#d62728",
      },
      title=f"Топ-{top_n} наиболее значимых признаков модели RidgeV3",
      height=max(500, top_n * 24),
  )
  st.plotly_chart(fig_weights, use_container_width=True)

  with st.expander("Посмотреть полную таблицу весов модели"):
    st.dataframe(
        weights_df.sort_values("Абс_вес", ascending=False)[
            ["Признак", "Коэффициент", "Влияние"]
        ],
        use_container_width=True,
    )