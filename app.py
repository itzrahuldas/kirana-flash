"""Look at a forecast day by day: streamlit run app.py"""

import json
from pathlib import Path

import h3
import pandas as pd
import pydeck
import streamlit as st

FORECAST, REPORT = Path("data/forecast.parquet"), Path("reports/results.json")


def area_map(day: pd.DataFrame) -> pydeck.Deck:
    per_area = day.groupby("area", observed=True)[["stock", "demand"]].sum().reset_index()
    most = max(per_area["stock"].max(), 1)
    per_area["shape"] = [[[lng, lat] for lat, lng in h3.cell_to_boundary(area)] for area in per_area["area"]]
    per_area["color"] = [[20, 90, 160, int(40 + 190 * stock / most)] for stock in per_area["stock"]]
    layer = pydeck.Layer("PolygonLayer", per_area, get_polygon="shape", get_fill_color="color", get_line_color=[255, 255, 255],
                         line_width_min_pixels=1, pickable=True)  # fmt: skip
    centers = pd.DataFrame([h3.cell_to_latlng(area) for area in per_area["area"]]).mean()
    view = pydeck.ViewState(latitude=centers[0], longitude=centers[1], zoom=11.5)
    return pydeck.Deck(layers=[layer], initial_view_state=view, map_style=None, tooltip={"text": "stock {stock}\ndemand {demand}"})


def main() -> None:
    st.set_page_config(page_title="Kirana-Flash", layout="wide")
    st.title("How much to prepare for each hour?")
    st.caption("Bike trips in Jersey City and Hoboken stand in for the orders of a store. One trip counts as one unit.")
    if not FORECAST.exists():
        st.info("There is no forecast yet. Run: python -m demand.data, then python -m demand.run")
        return
    forecast = pd.read_parquet(FORECAST)
    money = json.loads(REPORT.read_text(encoding="utf-8"))["money"]
    days = forecast["hour"].dt.date
    left, right = st.columns(2)
    chosen = left.date_input("Day", days.max() - pd.Timedelta(days=7), min_value=days.min(), max_value=days.max())
    day = forecast[days == chosen]
    order = day.groupby("area", observed=True)["stock"].sum().sort_values(ascending=False).index.tolist()
    area = right.selectbox("Area, the busiest first", order)
    hours = day[day["area"] == area].set_index(day[day["area"] == area]["hour"].dt.hour)

    missing = (hours["demand"] - hours["stock"]).clip(lower=0).sum()
    waste = (hours["stock"] - hours["demand"]).clip(lower=0).sum()
    boxes = st.columns(4)
    boxes[0].metric("Prepared", f"{hours['stock'].sum():.0f} units")
    boxes[1].metric("Demand", f"{hours['demand'].sum():.0f} units")
    boxes[2].metric("Missing", f"{missing:.0f} units", help=f"Each one loses ₹{money['price'] - money['cost']:.0f}.")
    boxes[3].metric("Thrown away", f"{waste:.0f} units", help=f"Each one loses ₹{money['cost']:.0f}.")

    st.subheader("The range for each hour, and what really happened")
    names = {"low": "rarely less", "high": "rarely more", "stock": "prepared", "demand": "real demand"}
    colors = ["#9ecae1", "#9ecae1", "#08519c", "#d94801"]
    st.line_chart(hours[list(names)].rename(columns=names), color=colors, x_label="hour of the day", y_label="units")
    st.subheader("All areas on this day")
    st.pydeck_chart(area_map(day))


if __name__ == "__main__":
    main()
