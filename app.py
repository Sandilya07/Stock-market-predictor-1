import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
import gradio as gr

model = load_model("Stock Predictions Model.keras")

def stock_predictor(stock):
    start = '2012-01-01'
    end = '2022-12-31'

    data = yf.download(stock, start, end)

    data_train = pd.DataFrame(data.Close[0: int(len(data)*0.80)])
    data_test = pd.DataFrame(data.Close[int(len(data)*0.80): len(data)])

    scaler = MinMaxScaler(feature_range=(0,1))

    pas_100_days = data_train.tail(100)
    data_test = pd.concat([pas_100_days, data_test], ignore_index=True)
    data_test_scale = scaler.fit_transform(data_test)

    ma_50_days = data.Close.rolling(50).mean()
    fig1 = plt.figure(figsize=(8,6))
    plt.plot(ma_50_days, 'r', label = 'MA50')
    plt.plot(data.Close, 'g', label = 'Closed Price')
    plt.title('Price vs MA50')
    plt.xlabel('Time')
    plt.ylabel('Price')
    plt.legend()
    plt.tight_layout()
    

    ma_100_days = data.Close.rolling(100).mean()
    fig2 = plt.figure(figsize=(8,6))
    plt.plot(ma_50_days, 'r', label = 'MA50')
    plt.plot(ma_100_days, 'b', label = 'MA100')
    plt.plot(data.Close, 'g', label = 'Closed Price')
    plt.title('Price vs MA50 vs MA100')
    plt.xlabel('Time')
    plt.ylabel('Price')
    plt.legend()
    plt.tight_layout()
    

    ma_200_days = data.Close.rolling(200).mean()
    fig3 = plt.figure(figsize=(8,6))
    plt.plot(ma_100_days, 'r', label = 'MA100')
    plt.plot(ma_200_days, 'b', label = 'MA200')
    plt.plot(data.Close, 'g', label = 'Closed Price')
    plt.title('Price vs MA100 vs MA200')
    plt.xlabel('Time')
    plt.ylabel('Price')
    plt.legend()
    plt.tight_layout()
    

    x = []
    y = []

    for i in range(100, data_test_scale.shape[0]):
        x.append(data_test_scale[i-100:i])
        y.append(data_test_scale[i, 0])

    x, y = np.array(x), np.array(y)

    predict = model.predict(x)

    scale = 1 / scaler.scale_
    predict = predict * scale
    y = y * scale

    fig4 = plt.figure(figsize=(8,6))
    plt.plot(predict, 'r', label = 'Predicted Price')
    plt.plot(y, 'g', label = 'Original Price')
    plt.xlabel('Time')
    plt.ylabel('Price')
    plt.legend()
    plt.title('Original Price vs Predicted Price')
    plt.tight_layout()

    return data.tail(), fig1, fig2, fig3, fig4

interface = gr.Interface(
    fn=stock_predictor,
    inputs=gr.Textbox(label="Enter Stock Symbol", value="GOOG"),
    outputs=[
        gr.Dataframe(label="Stock Data"),
        gr.Plot(label="Price vs MA50"),
        gr.Plot(label="Price vs MA50 vs MA100"),
        gr.Plot(label="Price vs MA100 vs MA200"),
        gr.Plot(label="Original Price vs Predicted Price")
    ],
    title="Stock Market Predictor"
)

interface.launch()
