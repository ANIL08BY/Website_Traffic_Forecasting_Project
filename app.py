import os
import glob
import joblib
import kagglehub
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import statsmodels.api as sm
from huggingface_hub import hf_hub_download
from statsmodels.tsa.arima.model import ARIMA
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
from tensorflow.keras.models import load_model

# Sayfa yapılandırmasını ayarlıyoruz
st.set_page_config(page_title="Website Traffic Forecasting", page_icon="🌐", layout="wide")

HF_REPO_ID = "Anl08By/Website_Traffic_Forecasting_Project"
SUBFOLDER = "saved_models_website_traffic"


# Virgüllü metin tipindeki trafik sayaçlarını tam sayıya çeviren fonksiyon
def virgul_temizle(seri):
    return seri.astype(str).str.replace(",", "").astype(int)


# 1.5 * IQR sınırlarına göre uç değerleri baskılayan fonksiyon
def iqr_baskila(seri):
    q1 = seri.quantile(0.25)
    q3 = seri.quantile(0.75)
    iqr = q3 - q1
    return seri.clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)


# Hugging Face Hub üzerinden model dosyasını indiren yardımcı fonksiyon
def hf_dosya_indir(filename):
    try:
        return hf_hub_download(repo_id=HF_REPO_ID, filename=filename)
    except Exception:
        return hf_hub_download(repo_id=HF_REPO_ID, filename=f"{SUBFOLDER}/{filename}")


# Veri setini Kaggle'dan çekip temizlik, IQR baskılama ve özellik mühendisliği adımlarını uyguluyoruz
@st.cache_data(show_spinner="Web sitesi trafik verileri hazırlanıyor...")
def veriyi_yukle():
    dataset_path = kagglehub.dataset_download("bobnau/daily-website-visitors")
    csv_file = glob.glob(os.path.join(dataset_path, "*.csv"))[0]
    df = pd.read_csv(csv_file)

    if "Row" in df.columns:
        df = df.drop(columns=["Row"])

    traffic_cols = ["Page.Loads", "Unique.Visits", "First.Time.Visits", "Returning.Visits"]
    for col in traffic_cols:
        df[col] = virgul_temizle(df[col])

    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    df = df.ffill().bfill()

    # Haftalık mevsimsel diziyi koruyarak viral uçları baskılıyoruz
    for col in traffic_cols:
        df[col] = iqr_baskila(df[col])

    # Web analitiği özellik mühendisliği sütunları
    df["Returning_Ratio"] = df["Returning.Visits"] / df["Unique.Visits"]
    df["Pages_Per_Visit"] = df["Page.Loads"] / df["Unique.Visits"]
    df["Is_Weekend"] = df["Date"].dt.dayofweek.isin([5, 6]).astype(int)
    df["MA_7"] = df["Page.Loads"].rolling(7).mean().bfill()

    return df


# Hugging Face Hub üzerinden tüm eğitilmiş modelleri yüklüyoruz
@st.cache_resource(show_spinner="Modeller Hugging Face Hub üzerinden yükleniyor...")
def modelleri_yukle(df):
    train_df = df.iloc[:-60]

    try:
        arima_test = joblib.load(hf_dosya_indir("arima_test_model.pkl"))
        sarimax_test = joblib.load(hf_dosya_indir("sarimax_test_model.pkl"))
        sarimax_full = joblib.load(hf_dosya_indir("sarimax_full_model.pkl"))
    except Exception:
        arima_test = ARIMA(train_df["Page.Loads"], order=(7, 1, 1)).fit()
        sarimax_test = sm.tsa.statespace.SARIMAX(
            train_df["Page.Loads"], order=(1, 1, 1), seasonal_order=(1, 1, 1, 7)
        ).fit(disp=False)
        sarimax_full = sm.tsa.statespace.SARIMAX(
            df["Page.Loads"], order=(1, 1, 1), seasonal_order=(1, 1, 1, 7)
        ).fit(disp=False)

    try:
        scaler = joblib.load(hf_dosya_indir("minmax_scaler.pkl"))
    except Exception:
        scaler = MinMaxScaler().fit(train_df[["Page.Loads"]])

    lstm_path = hf_dosya_indir("lstm_model.keras")
    lstm_model = load_model(lstm_path, compile=False)

    return arima_test, sarimax_test, sarimax_full, scaler, lstm_model


df = veriyi_yukle()
arima_test, sarimax_test, sarimax_full, sc, lstm_model = modelleri_yukle(df)

# Başlık ve proje bağlantıları
st.title("🌐 Daily Website Traffic Forecasting — SARIMAX, ARIMA & LSTM")
st.markdown(
    f"**Veri Seti:** Kaggle (`bobnau/daily-website-visitors`) | "
    f"**Model Havuzu:** [Hugging Face (`{HF_REPO_ID}`)](https://huggingface.co/{HF_REPO_ID})"
)

# Yan menü ayarları
st.sidebar.header("⚙️ Trafik Tahmin Ayarları")
forecast_days = st.sidebar.slider("Gelecek Tahmin Günü (SARIMAX)", min_value=7, max_value=90, value=30, step=7)
history_window = st.sidebar.slider("Gösterilecek Geçmiş Gün", min_value=60, max_value=365, value=120, step=30)

st.sidebar.divider()
st.sidebar.subheader("🤖 LSTM Ertesi Gün Simülatörü")
last_loads = int(df["Page.Loads"].iloc[-1])
custom_loads = st.sidebar.number_input("Bugünkü Sayfa Yükleme (Page.Loads)", min_value=100, value=last_loads, step=100)
scaled_in = sc.transform(np.array([[float(custom_loads)]])).reshape(1, 1, 1)
next_day_lstm = int(round(float(sc.inverse_transform(lstm_model.predict(scaled_in, verbose=0))[0, 0])))
st.sidebar.metric("LSTM Yarınki Trafik Tahmini", f"{next_day_lstm:,}", f"{next_day_lstm - custom_loads:+,}")

# Üst KPI kartları
k1, k2, k3, k4 = st.columns(4)
k1.metric("Son Gün Sayfa Yükleme", f"{last_loads:,}")
k2.metric("7 Günlük Ortalama (MA_7)", f"{int(df['MA_7'].iloc[-1]):,}")
k3.metric("Sadık Ziyaretçi Oranı", f"%{df['Returning_Ratio'].mean() * 100:.1f}")
k4.metric("Ziyaret Başına Sayfa", f"{df['Pages_Per_Visit'].mean():.2f}")

tab1, tab2, tab3 = st.tabs(["🔮 Gelecek Trafik Tahmini", "📊 Model Karşılaştırması (Test)", "📅 Haftalık Mevsimsellik & EDA"])

with tab1:
    st.subheader(f"Gelecek {forecast_days} Günlük Web Sitesi Trafiği (SARIMAX)")
    future_preds = np.asarray(sarimax_full.forecast(forecast_days))
    future_dates = pd.date_range(start=df["Date"].iloc[-1] + pd.Timedelta(days=1), periods=forecast_days, freq="D")

    fig_fut = go.Figure()
    recent_df = df.iloc[-history_window:]
    fig_fut.add_trace(go.Scatter(x=recent_df["Date"], y=recent_df["Page.Loads"], name="Geçmiş Trafik", line=dict(color="#1f77b4")))
    fig_fut.add_trace(go.Scatter(x=future_dates, y=future_preds, name="SARIMAX Tahmini", line=dict(color="#e63946", width=3)))
    fig_fut.update_layout(xaxis_title="Tarih", yaxis_title="Sayfa Yükleme (Page.Loads)", hovermode="x unified")
    st.plotly_chart(fig_fut, use_container_width=True)

    fut_table = pd.DataFrame({
        "Tarih": future_dates.strftime("%Y-%m-%d"),
        "Gün": future_dates.day_name(),
        "Tahmin Edilen Sayfa Yükleme": np.round(future_preds, 0).astype(int)
    })
    st.dataframe(fut_table, use_container_width=True)

with tab2:
    st.subheader("Son 60 Gün Test Performansı: SARIMAX vs ARIMA vs LSTM")
    train_df = df.iloc[:-60]
    test_df = df.iloc[-60:]

    arima_p = np.asarray(arima_test.forecast(len(test_df)))
    sarimax_p = np.asarray(sarimax_test.forecast(len(test_df)))

    full_scaled = sc.transform(df[["Page.Loads"]])
    x_test = full_scaled[len(train_df) - 1 : -1].reshape(-1, 1, 1)
    lstm_p = sc.inverse_transform(lstm_model.predict(x_test, verbose=0)).flatten()

    metrics_df = pd.DataFrame({
        "Model": ["ARIMA(7,1,1)", "SARIMAX(1,1,1)(1,1,1,7)", "LSTM (1-Gün Adımlı)"],
        "RMSE": [
            np.sqrt(mean_squared_error(test_df["Page.Loads"], arima_p)),
            np.sqrt(mean_squared_error(test_df["Page.Loads"], sarimax_p)),
            np.sqrt(mean_squared_error(test_df["Page.Loads"], lstm_p))
        ],
        "MAE": [
            mean_absolute_error(test_df["Page.Loads"], arima_p),
            mean_absolute_error(test_df["Page.Loads"], sarimax_p),
            mean_absolute_error(test_df["Page.Loads"], lstm_p)
        ],
        "MAPE (%)": [
            mean_absolute_percentage_error(test_df["Page.Loads"], arima_p) * 100,
            mean_absolute_percentage_error(test_df["Page.Loads"], sarimax_p) * 100,
            mean_absolute_percentage_error(test_df["Page.Loads"], lstm_p) * 100
        ]
    })
    st.dataframe(metrics_df.style.format({"RMSE": "{:.1f}", "MAE": "{:.1f}", "MAPE (%)": "{:.2f}%"}), use_container_width=True)

    fig_cmp = go.Figure()
    fig_cmp.add_trace(go.Scatter(x=test_df["Date"], y=test_df["Page.Loads"], name="Gerçek Trafik", line=dict(color="black", width=3)))
    fig_cmp.add_trace(go.Scatter(x=test_df["Date"], y=sarimax_p, name="SARIMAX(1,1,1)(1,1,1,7)", line=dict(color="green", width=2)))
    fig_cmp.add_trace(go.Scatter(x=test_df["Date"], y=arima_p, name="ARIMA(7,1,1)", line=dict(color="orange", dash="dash")))
    fig_cmp.add_trace(go.Scatter(x=test_df["Date"], y=lstm_p, name="LSTM", line=dict(color="royalblue", dash="dot")))
    fig_cmp.update_layout(xaxis_title="Tarih", yaxis_title="Sayfa Yükleme", hovermode="x unified")
    st.plotly_chart(fig_cmp, use_container_width=True)

with tab3:
    st.subheader("Haftanın Günlerine Göre Ortalama Web Trafiği")
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    day_avg = df.groupby("Day", as_index=False)["Page.Loads"].mean()
    fig_day = px.bar(day_avg, x="Day", y="Page.Loads", category_orders={"Day": day_order}, color="Page.Loads", color_continuous_scale="Viridis")
    st.plotly_chart(fig_day, use_container_width=True)

    st.dataframe(df.tail(14), use_container_width=True)
