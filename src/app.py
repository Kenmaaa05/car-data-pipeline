# src/app.py

import time
import pandas as pd
import gradio as gr

from transformation import FEATURES, get_features_and_target
from ml import CarPriceModel
import visualization as viz


DATA_PATH = "data/autos_cleaned.csv"


# -----------------------------
# Prediction callback factory
# -----------------------------

def make_predict_fn(model):
    def predict_car_price(
        normalized_losses,
        wheel_base,
        engine_size,
        bore,
        stroke,
        compression_ratio,
        horsepower,
        peak_rpm,
    ):
        time.sleep(1.5)
        features = [
            normalized_losses,
            wheel_base,
            engine_size,
            bore,
            stroke,
            compression_ratio,
            horsepower,
            peak_rpm,
        ]
        return model.predict(features)

    return predict_car_price


# -----------------------------
# App builder (ALL side effects live here)
# -----------------------------

def build_app():
    # ---- Load data (NOW ingestion + cleaning already happened)
    df = pd.read_csv(DATA_PATH)

    # ---- Train model
    X, y = get_features_and_target(df)
    model = CarPriceModel()
    model.train(X, y)

    predict_fn = make_predict_fn(model)

    # ---- Visualization router
    def get_visualization(chart_type):
        if chart_type == "Price Distribution":
            return viz.price_distribution(df)
        elif chart_type == "Correlation Heatmap":
            return viz.correlation_heatmap(df, FEATURES)
        elif chart_type == "Fuel Type vs Price":
            return viz.fueltype_price_box(df)
        elif chart_type == "Top 10 Car Makes by Avg Price":
            return viz.make_average_price(df)
        elif chart_type == "Horsepower vs Price":
            return viz.horsepower_vs_price(df)
        elif chart_type == "Engine Size vs Price":
            return viz.engine_size_vs_price(df)
        elif chart_type == "Body Style vs Price":
            return viz.body_style_vs_price(df)
        elif chart_type == "Drive Type vs Price":
            return viz.price_by_drive(df)
        elif chart_type == "Make vs Price":
            return viz.price_by_make(df)

    # ---- Filter logic
    def filter_cars(min_price, max_price, fuel_type, body_style):
        filtered = df[(df["price"] >= min_price) & (df["price"] <= max_price)]

        if fuel_type != "All":
            filtered = filtered[filtered["fuel_type"] == fuel_type]

        if body_style != "All":
            filtered = filtered[filtered["body_style"] == body_style]

        stats = {
            "Total Cars": len(filtered),
            "Petrol Cars": len(filtered[filtered["fuel_type"] == "gas"]),
            "Diesel Cars": len(filtered[filtered["fuel_type"] == "diesel"]),
            "Hatchbacks": len(filtered[filtered["body_style"] == "hatchback"]),
        }

        stats_df = pd.DataFrame(stats.items(), columns=["Category", "Count"])

        return (
            filtered[
                ["make", "body_style", "fuel_type", "engine_size", "horsepower", "price"]
            ].sort_values(by="price"),
            stats_df,
        )

    # ---- Gradio UI
    with gr.Blocks(theme=gr.themes.Soft(primary_hue="orange")) as demo:
        gr.Markdown(
            """
            <div style='text-align:center;'>
                <h1>🚗 Car Price Prediction Dashboard</h1>
                <p>Prediction, exploration, and sanity.</p>
            </div>
            """
        )

        with gr.Tab("🔮 Predict"):
            nl = gr.Number(label="Normalized Losses", value=100)
            wb = gr.Number(label="Wheel Base", value=95)
            es = gr.Number(label="Engine Size", value=130)
            bore = gr.Number(label="Bore", value=3.2)
            stroke = gr.Number(label="Stroke", value=3.0)
            cr = gr.Number(label="Compression Ratio", value=9.0)
            hp = gr.Number(label="Horsepower", value=120)
            rpm = gr.Number(label="Peak RPM", value=5200)

            btn = gr.Button("Predict")
            out = gr.Number(label="Predicted Price")

            btn.click(
                fn=predict_fn,
                inputs=[nl, wb, es, bore, stroke, cr, hp, rpm],
                outputs=out,
            )

        with gr.Tab("📊 Visuals"):
            selector = gr.Dropdown(
                choices=[
                    "Price Distribution",
                    "Correlation Heatmap",
                    "Fuel Type vs Price",
                    "Top 10 Car Makes by Avg Price",
                    "Horsepower vs Price",
                    "Engine Size vs Price",
                    "Body Style vs Price",
                    "Drive Type vs Price",
                    "Make vs Price",
                ],
                value="Price Distribution",
            )

            plot = gr.Plot()
            selector.change(get_visualization, selector, plot)

        with gr.Tab("🎯 Filter"):
            min_p = gr.Number(label="Min Price", value=5000)
            max_p = gr.Number(label="Max Price", value=20000)
            fuel = gr.Dropdown(
                ["All"] + sorted(df["fuel_type"].dropna().unique()),
                value="All",
            )
            body = gr.Dropdown(
                ["All"] + sorted(df["body_style"].dropna().unique()),
                value="All",
            )

            btn = gr.Button("Apply")
            table = gr.Dataframe()
            stats = gr.Dataframe()

            btn.click(filter_cars, [min_p, max_p, fuel, body], [table, stats])

    return demo
