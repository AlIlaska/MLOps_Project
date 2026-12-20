"""Локальный анализ прогнозов стоимости ночи в Лондоне."""
from io import StringIO

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

BASE, NEW = "Старая", "Новая"
COLORS = {BASE: "#5643D6", NEW: "#3CACC5"}
PRED = ["prediction", "predictions", "y_pred", "predicted_price", "pred", "прогноз"]
TRUE = ["y_true", "price", "actual_price", "target", "actual"]


def example_data():
    rng = np.random.default_rng(42)
    data = {}
    for label, size, median in [(BASE, 600, 124), (NEW, 480, 143)]:
        price = rng.lognormal(np.log(median), 0.48, size)
        pred = price * rng.lognormal(0, 0.16, size)
        data[label] = pd.DataFrame({"prediction": pred.round(2), "y_true": price.round(2)})
    return data


def read_csv(raw):
    text = raw.decode("utf-8-sig")
    header = text.splitlines()[0] if text.strip() else ""
    sep = max([",", ";", "\t"], key=header.count)
    return pd.read_csv(StringIO(text), sep=sep, dtype=str)


def numbers(series):
    clean = series.astype(str).str.strip().str.replace(",", ".", regex=False)
    return pd.to_numeric(clean, errors="coerce").replace([np.inf, -np.inf], np.nan)


def summarize(frame, pred, target):
    values = numbers(frame[pred])
    x = values.dropna().to_numpy(dtype=float)
    if not len(x):
        raise ValueError("В выбранном столбце нет числовых прогнозов.")
    stats = {"Строк в CSV": len(frame), "Прогнозов": len(x), "Пропущено": len(frame)-len(x),
             "Среднее, £": x.mean(), "Медиана, £": np.median(x),
             "Станд. отклонение, £": x.std(), "Минимум, £": x.min(),
             "90-й перцентиль, £": np.quantile(x, .9), "Максимум, £": x.max()}
    quality = {}
    if target is not None:
        y = numbers(frame[target])
        valid = y.notna() & values.notna()
        if valid.any():
            actual = y[valid].to_numpy(float)
            error = values[valid].to_numpy(float) - actual
            quality = {"Пар": len(actual), "MAE, £": np.abs(error).mean(),
                       "RMSE, £": np.sqrt(np.mean(error**2))}
            if len(actual) > 1 and actual.var() > 0:
                quality["R²"] = 1 - np.sum(error**2) / np.sum((actual - actual.mean())**2)
    return x, stats, quality


def choose_columns(df, label):
    columns = df.columns.tolist()
    names = {c.strip().lower(): c for c in columns}
    guess = next((names[k] for k in PRED if k in names), columns[0] if len(columns)==1 else None)
    idx = columns.index(guess) if guess else None
    pred = st.selectbox("Столбец прогноза", columns, index=idx, key=label+"pred",
                        placeholder="Выберите столбец")
    choices = [None] + [c for c in columns if c != pred]
    actual = next((names[k] for k in TRUE if k in names and names[k] != pred), None)
    target = st.selectbox("Фактическая цена", choices, index=choices.index(actual),
                          format_func=lambda v: v or "Нет меток", key=label+"true")
    return pred, target


def charts(samples, bins):

    edges = np.histogram_bin_edges(np.concatenate(list(samples.values())), bins=bins)
    hist, box = go.Figure(), go.Figure()
    for label, x in samples.items():
        color = COLORS[label]
        counts = np.histogram(x, bins=edges)[0]
        hist.add_bar(name=label, x=(edges[1:] + edges[:-1])/2, y=counts/len(x),
                     marker_color=color, customdata=np.column_stack((edges[:-1], edges[1:])),
                     hovertemplate="£%{customdata[0]:.2f} – £%{customdata[1]:.2f}<br>%{y:.1%}")
        box.add_box(name=label, x=x, orientation="h", marker_color=color,
                    boxpoints="outliers", quartilemethod="linear", marker_size=4)
    hist.update_yaxes(title="Доля объектов", tickformat=".0%")
    box.update_layout(showlegend=False)
    for fig in (hist, box):
        fig.update_layout(height=320, margin=dict(l=10, r=15, t=35, b=15),
                          legend=dict(orientation="h", y=1.16), bargap=.12)
        fig.update_xaxes(title="Цена за ночь, £", gridcolor="rgba(125,135,150,0.18)")
    return hist, box


def main():
    st.set_page_config(page_title="Airbnb · Лондон", layout="wide")
    st.caption("AIRBNB   /    ЛОНДОН")
    st.title("Сколько стоит аренда жилья за ночь в Лондоне?")
    st.sidebar.header("Выборки")
    demo = st.sidebar.radio("Источник", ["Пример", "Загрузить CSV"], horizontal=True) == "Пример"
    frames = example_data() if demo else {}
    samples, stats, metrics = {}, {}, {}
    if demo:
        st.caption("Заранее подготовленные CSV для проверки интерфейса. Для анализа своей модели выберите -Загрузить CSV-")
    for label in (BASE, NEW):
        with st.sidebar:
            st.subheader(label)
            if demo:
                frame = frames[label]
                pred, target = "prediction", "y_true"
                st.download_button("Скачать пример CSV", frame.to_csv(index=False).encode("utf-8"),
                                   "baseline.csv" if label == BASE else "new.csv", "text/csv", key=label)
            else:
                file = st.file_uploader(f"{label} выборка", type=["csv"], key=label+"file")
                if file is None:
                    continue
                try:
                    frame = read_csv(file.getvalue())
                except (ValueError, UnicodeError, pd.errors.ParserError):
                    st.error("Не удалось прочитать CSV. Проверьте формат и кодировку UTF-8.")
                    continue
                pred, target = choose_columns(frame, label)
                if pred is None:
                    continue
            try:
                x, summary, quality = summarize(frame, pred, target)
            except ValueError as exc:
                st.error(str(exc))
                continue
            samples[label], stats[label] = x, summary
            if summary["Пропущено"]:
                st.warning(f'Исключено строк с некорректным прогнозом: {summary["Пропущено"]}')
            if quality:
                metrics[label] = quality
            elif target is not None:
                st.warning("Нет пар прогноза и фактической цены.")
    if not samples:
        st.info("Загрузите один CSV для анализа или два для сравнения. Подойдёт файл UTF-8 со столбцом prediction. Столбец y_true необязателен.")
        return
    bins = st.sidebar.slider("Интервалов гистограммы", 5, 60, 25)
    current = NEW if NEW in samples else BASE
    st.subheader(current + " выборка")
    both = len(samples) == 2
    if both:
        st.caption("Под каждым показателем указана разница с базовой выборкой.")
    keys = ["Прогнозов", "Среднее, £", "Медиана, £", "90-й перцентиль, £"]
    for col, key in zip(st.columns(4), keys):
        v = stats[current][key]
        unit = "" if key == keys[0] else "£"
        delta = v - stats[BASE][key] if both else None
        change = None if delta is None else (f"{delta:+d}" if not unit else f"{delta:+.2f} £")
        col.metric(key.split(",")[0], f"{unit}{v:.2f}" if unit else str(v), change,
                   delta_color="off", border=True)
    hist, box = charts(samples, bins)
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Распределение цен")
        st.plotly_chart(hist, width="stretch")
    with right:
        st.subheader("Медиана и разброс")
        st.plotly_chart(box, width="stretch")
        
    st.subheader("Статистика прогнозов")
    st.dataframe(pd.DataFrame.from_dict(stats, orient="index").round(2), width="stretch")
    
    if metrics:
        st.subheader("Качество на данных с известной ценой")
        st.dataframe(pd.DataFrame.from_dict(metrics, orient="index").round(3), width="stretch")
        st.caption("В расчёт входят только полные пары.")
    else:
        st.caption("Для расчёта MAE, RMSE и R2 добавьте фактическую цену.")


if __name__ == "__main__":
    main()
