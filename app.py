import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd

from main import (
    load_data,
    prepare_data,
    LSTMModel,
    train_model,
    future_forecast
)

# -------------------------------------------------
# Page Config
# -------------------------------------------------
st.set_page_config(
    page_title="Apple Stock Forecast (PyTorch LSTM)",
    layout="wide"
)

st.title("Apple Stock Price Forecasting")
st.caption("PyTorch LSTM | Python 3.12 | Streamlit")

# -------------------------------------------------
# Load Data
# -------------------------------------------------
df = load_data()

st.subheader("Dataset Preview")
st.dataframe(df.tail())

# -------------------------------------------------
# Historical Price Plot
# -------------------------------------------------
st.subheader("Historical Closing Price")
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(df.index, df["Close"])
ax.set_xlabel("Date")
ax.set_ylabel("Close Price")
st.pyplot(fig)

# -------------------------------------------------
#  USER INPUT – Forecast Settings
# -------------------------------------------------
st.subheader("Forecast Settings")

forecast_days = st.number_input(
    "Enter number of days to forecast",
    min_value=1,
    max_value=120,
    value=30,
    step=1
)

epochs = st.number_input(
    "Training epochs",
    min_value=1,
    max_value=50,
    value=10,
    step=1
)

# -------------------------------------------------
# Train & Forecast
# -------------------------------------------------
if st.button("Train Model & Forecast"):

    with st.spinner("Training PyTorch LSTM model..."):
        # Prepare data
        X, y, scaler, data = prepare_data(df)

        # Train model
        model = LSTMModel()
        model = train_model(model, X, y, epochs=epochs)

        # Forecast (USER SELECTED DAYS 🔥)
        future_prices = future_forecast(
            model=model,
            data=data,
            scaler=scaler,
            days=forecast_days
        )

    st.success("Model trained successfully!")

    # -------------------------------------------------
    # Future Dates
    # -------------------------------------------------
    future_dates = pd.date_range(
        start=df.index[-1] + pd.Timedelta(days=1),
        periods=forecast_days
    )

    forecast_df = pd.DataFrame({
        "Date": future_dates,
        "Predicted Close Price": future_prices.flatten()
    })

    st.subheader(f"{forecast_days}-Day Forecast")
    st.dataframe(forecast_df)

    # -------------------------------------------------
    # Forecast Plot
    # -------------------------------------------------
    fig2, ax2 = plt.subplots(figsize=(10, 4))
    ax2.plot(
        df.index[-60:],
        df["Close"].iloc[-60:],
        label="Last 60 Days"
    )
    ax2.plot(
        future_dates,
        future_prices,
        linestyle="dashed",
        label="Forecast"
    )
    ax2.set_xlabel("Date")
    ax2.set_ylabel("Stock Price")
    ax2.legend()
    st.pyplot(fig2)

    # -------------------------------------------------
    # Business Decision
    # -------------------------------------------------
    current_price = df["Close"].iloc[-1]
    avg_future_price = future_prices.mean()
    expected_return = ((avg_future_price - current_price) / current_price) * 100

    st.subheader("Business Decision")
    st.metric("Current Price", f"{current_price:.2f}")
    st.metric("Expected Return (%)", f"{expected_return:.2f}")

    if expected_return > 5:
        st.success("BUY Positive outlook")
    elif expected_return > 0:
        st.warning("HOLD Moderate growth")
    else:
        st.error("SELL Negative outlook")


