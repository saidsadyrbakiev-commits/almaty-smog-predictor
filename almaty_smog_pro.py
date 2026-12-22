import json
import urllib.parse
import urllib.request
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Цвета для красивого вывода в консоли PyCharm
GREEN = "\033[92m"
YELLOW = "\033[93m"
ORANGE = "\033[38;5;208m"
RED = "\033[91m"
CYAN = "\033[96m"
BOLD = "\033[1m"
RESET = "\033[0m"

DISTRICTS = {
    "1": ("Бостандыкский (Аль-Фараби)", 43.218, 76.928),
    "2": ("Алмалинский (Центр)", 43.256, 76.928),
    "3": ("Медеуский", 43.238, 76.960),
    "4": ("Ауэзовский", 43.225, 76.860),
    "5": ("Турксибский", 43.330, 76.950),
}


def fetch_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=12) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_combined_data(lat: float, lon: float, past_days: int = 5) -> list[dict]:
    """Объединяет живые данные качества воздуха и погоды по часам."""
    air_params = urllib.parse.urlencode({
        "latitude": lat,
        "longitude": lon,
        "hourly": "pm2_5,pm10,us_aqi",
        "past_days": past_days,
        "forecast_days": 2,
        "timezone": "Asia/Almaty",
    })
    weather_params = urllib.parse.urlencode({
        "latitude": lat,
        "longitude": lon,
        "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,surface_pressure",
        "past_days": past_days,
        "forecast_days": 2,
        "timezone": "Asia/Almaty",
    })

    air = fetch_json(f"https://air-quality-api.open-meteo.com/v1/air-quality?{air_params}")["hourly"]
    weather = fetch_json(f"https://api.open-meteo.com/v1/forecast?{weather_params}")["hourly"]

    # Индексируем погоду по времени для точного совпадения
    w_map = {}
    for i, t in enumerate(weather["time"]):
        w_map[t] = {
            "temp": weather["temperature_2m"][i],
            "humidity": weather["relative_humidity_2m"][i],
            "wind": weather["wind_speed_10m"][i],
            "pressure": weather["surface_pressure"][i],
        }

    records = []
    for i, t in enumerate(air["time"]):
        pm25 = air["pm2_5"][i]
        w = w_map.get(t)
        if pm25 is None or not w or None in w.values():
            continue
        records.append({
            "time": t,
            "pm25": float(pm25),
            "pm10": float(air["pm10"][i] or 0),
            "aqi": float(air["us_aqi"][i] or 0),
            "temp": float(w["temp"]),
            "humidity": float(w["humidity"]),
            "wind": float(w["wind"]),
            "pressure": float(w["pressure"]),
        })
    return records


def pm25_status(pm25: float) -> tuple[str, str]:
    """Возвращает текстовый статус и цвет для консоли."""
    if pm25 <= 12:
        return "Чисто", GREEN
    elif pm25 <= 35:
        return "Умеренно", YELLOW
    elif pm25 <= 55:
        return "Вредно (чувств. группы)", ORANGE
    elif pm25 <= 150:
        return "Вредно (нужна маска)", RED
    return "ОПАСНО (сильный смог)", RED + BOLD


def pm25_class(pm25: float) -> int:
    """Классы для KNN: 0 — Чисто, 1 — Умеренно, 2 — Вредно/Опасно."""
    if pm25 <= 15:
        return 0
    elif pm25 <= 35:
        return 1
    return 2


CLASS_LABELS = {
    0: f"{GREEN}Чисто{RESET}",
    1: f"{YELLOW}Умеренно{RESET}",
    2: f"{RED}Вредно / Опасно{RESET}",
}


def inversion_risk(temp: float, wind: float, humidity: float) -> str:
    """Оценка риска застоя смога (характерно для котловины Алматы)."""
    score = 0
    if wind < 6.0:
        score += 2
    elif wind < 10.0:
        score += 1
    if humidity > 75:
        score += 1
    if temp < 0:
        score += 1

    if score >= 3:
        return f"{RED}ВЫСОКИЙ (слабый ветер запирает смог в городе){RESET}"
    elif score == 2:
        return f"{YELLOW}СРЕДНИЙ (рассеивание замедлено){RESET}"
    return f"{GREEN}НИЗКИЙ (воздух хорошо продувается){RESET}"


def train_live_models(records: list[dict]):
    """Обучает Linear Regression и KNN (k=3) на живых данных за последние дни."""
    now_str = datetime.now().strftime("%Y-%m-%dT%H:00")
    history = [r for r in records if r["time"] <= now_str]

    X = np.array([[r["temp"], r["humidity"], r["wind"], r["pressure"]] for r in history])
    y_reg = np.array([r["pm25"] for r in history])
    y_cls = np.array([pm25_class(r["pm25"]) for r in history])

    X_train, X_test, y_reg_train, y_reg_test, y_cls_train, y_cls_test = train_test_split(
        X, y_reg, y_cls, test_size=0.25, random_state=42
    )

    # Модель 1: Линейная регрессия (прогноз точного значения PM2.5)
    reg_model = make_pipeline(StandardScaler(), LinearRegression())
    reg_model.fit(X_train, y_reg_train)
    reg_preds = np.clip(reg_model.predict(X_test), 0, None)
    mae = mean_absolute_error(y_reg_test, reg_preds)

    # Модель 2: KNN (классификация уровня опасности, k=3)
    knn_model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=3))
    knn_model.fit(X_train, y_cls_train)
    knn_preds = knn_model.predict(X_test)
    acc = accuracy_score(y_cls_test, knn_preds) * 100

    return reg_model, knn_model, mae, acc, len(history)


def find_best_ventilation_window(records: list[dict]) -> tuple[str, str, float] | None:
    """Ищет самое чистое 2-часовое окно в ближайшие 24 часа."""
    now_str = datetime.now().strftime("%Y-%m-%dT%H:00")
    future = [r for r in records if r["time"] >= now_str][:24]
    if len(future) < 2:
        return None

    best_avg = float("inf")
    best_pair = None
    for i in range(len(future) - 1):
        avg_pm = (future[i]["pm25"] + future[i + 1]["pm25"]) / 2
        if avg_pm < best_avg:
            best_avg = avg_pm
            best_pair = (future[i]["time"], future[i + 1]["time"], avg_pm)
    return best_pair


def show_full_report(name: str, records: list[dict]):
    now_str = datetime.now().strftime("%Y-%m-%dT%H:00")
    past = [r for r in records if r["time"] <= now_str]
    cur = past[-1] if past else records[0]

    status, color = pm25_status(cur["pm25"])
    window = find_best_ventilation_window(records)

    print(f"\n{CYAN}{'=' * 58}{RESET}")
    print(f"{BOLD}СВОДКА ПО РАЙОНУ: {name}{RESET}")
    print(f"Время замера:   {cur['time'].replace('T', ' ')}")
    print(f"PM2.5 / PM10:   {color}{cur['pm25']:.1f}{RESET} / {cur['pm10']:.1f} мкг/м³  ({color}{status}{RESET})")
    print(f"US AQI:         {cur['aqi']:.0f}")
    print(f"Погода:         {cur['temp']:.1f}°C | Ветер: {cur['wind']:.1f} км/ч | Влажн.: {cur['humidity']:.0f}%")
    print(f"Риск застоя:    {inversion_risk(cur['temp'], cur['wind'], cur['humidity'])}")
    if window:
        t1 = window[0].split("T")[1]
        t2 = window[1].split("T")[1]
        d1 = window[0].split("T")[0]
        print(f"Чистое окно:    {GREEN}{d1} с {t1} до {t2} (средний PM2.5 ≈ {window[2]:.1f} мкг/м³){RESET}")
    print(f"{CYAN}{'=' * 58}{RESET}")


def run_what_if_simulator(reg_model, knn_model):
    print(f"\n{BOLD}--- ML-СИМУЛЯТОР «ЧТО ЕСЛИ?» ---{RESET}")
    print("Введи гипотетическую погоду в Алматы, а модели предскажут уровень смога:")
    try:
        temp = float(input("  Температура (°C, например -10): ").replace(",", "."))
        humidity = float(input("  Влажность (%, например 85): ").replace(",", "."))
        wind = float(input("  Скорость ветра (км/ч, например 2): ").replace(",", "."))
        pressure = float(input("  Давление (гПа, обычно ~920 для Алматы): ").replace(",", "."))
    except ValueError:
        print(f"{RED}Ошибка: вводи числа.{RESET}")
        return

    sample = np.array([[temp, humidity, wind, pressure]])
    pred_pm25 = max(0.0, float(reg_model.predict(sample)[0]))
    pred_cls = int(knn_model.predict(sample)[0])
    status, color = pm25_status(pred_pm25)

    print(f"\n{CYAN}{'-' * 50}{RESET}")
    print(f"Linear Regression прогноз PM2.5: {color}{pred_pm25:.1f} мкг/м³ ({status}){RESET}")
    print(f"KNN (k=3) класс опасности:       {CLASS_LABELS[pred_cls]}")
    print(f"Риск температурной инверсии:     {inversion_risk(temp, wind, humidity)}")
    print(f"{CYAN}{'-' * 50}{RESET}")


def build_dashboard(name: str, records: list[dict], mae: float, acc: float):
    """Строит и сохраняет тёмный график-дашборд smog_dashboard.png."""
    now_str = datetime.now().strftime("%Y-%m-%dT%H:00")
    # Берём последние 36 часов + прогноз на 24 часа
    now_idx = max(0, sum(1 for r in records if r["time"] <= now_str) - 1)
    sliced = records[max(0, now_idx - 36): now_idx + 24]

    times = [r["time"][5:].replace("T", "\n") for r in sliced]
    pm_vals = [r["pm25"] for r in sliced]
    wind_vals = [r["wind"] for r in sliced]
    split_x = min(36, now_idx)

    plt.style.use("dark_background")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.5), gridspec_kw={"height_ratios": [2.2, 1]}, sharex=True)
    fig.patch.set_facecolor("#0f172a")
    for ax in (ax1, ax2):
        ax.set_facecolor("#1e293b")

    # Зоны опасности на графике PM2.5
    ax1.axhspan(0, 12, color="#22c55e", alpha=0.10, label="Чисто (0-12)")
    ax1.axhspan(12, 35, color="#eab308", alpha=0.10, label="Умеренно (12-35)")
    ax1.axhspan(35, max(max(pm_vals) + 15, 65), color="#ef4444", alpha=0.10, label="Вредно (35+)")

    ax1.plot(range(len(pm_vals)), pm_vals, color="#38bdf8", linewidth=2.4, label="PM2.5 (мкг/м³)")
    ax1.axvline(split_x, color="#f97316", linestyle="--", linewidth=1.5, label="Сейчас (граница прогноза)")
    ax1.set_title(
        f"Almaty Smog Predictor — {name} | Live ML: MAE={mae:.1f} мкг/м³, KNN Acc={acc:.1f}%",
        fontsize=12, fontweight="bold", pad=12, color="#f8fafc"
    )
    ax1.set_ylabel("PM2.5 (мкг/м³)")
    ax1.grid(alpha=0.2)
    ax1.legend(loc="upper left", fontsize=8.5, ncol=2)

    # Нижний график — ветер (показывает связь с застоем смога)
    ax2.fill_between(range(len(wind_vals)), wind_vals, color="#a855f7", alpha=0.35)
    ax2.plot(range(len(wind_vals)), wind_vals, color="#c084fc", linewidth=1.8, label="Скорость ветра (км/ч)")
    ax2.axvline(split_x, color="#f97316", linestyle="--", linewidth=1.5)
    ax2.set_ylabel("Ветер (км/ч)")
    ax2.grid(alpha=0.2)
    ax2.legend(loc="upper left", fontsize=8.5)

    step = max(1, len(times) // 10)
    ax2.set_xticks(range(0, len(times), step))
    ax2.set_xticklabels(times[::step], fontsize=8)

    plt.tight_layout()
    filename = "smog_dashboard.png"
    plt.savefig(filename, dpi=150)
    print(f"\n{GREEN}Дашборд сохранён в файл: {filename}{RESET}")
    plt.show()


def compare_districts():
    print("\nСобираю актуальные данные по всем 5 районам Алматы...")
    rows = []
    for _, (name, lat, lon) in DISTRICTS.items():
        recs = fetch_combined_data(lat, lon, past_days=1)
        now_str = datetime.now().strftime("%Y-%m-%dT%H:00")
        past = [r for r in recs if r["time"] <= now_str]
        cur = past[-1] if past else recs[0]
        rows.append((name, cur["pm25"], cur["aqi"], cur["wind"]))

    rows.sort(key=lambda x: x[1], reverse=True)
    print(f"\n{CYAN}{'=' * 68}{RESET}")
    print(f"{BOLD}РЕЙТИНГ СМОГА В АЛМАТЫ ПРЯМО СЕЙЧАС (от грязного к чистому):{RESET}")
    for name, pm25, aqi, wind in rows:
        status, color = pm25_status(pm25)
        bar = "█" * min(20, int(pm25 // 3) + 1)
        print(f"  {name:<28} | {color}{pm25:5.1f} мкг/м³{RESET} | AQI {aqi:3.0f} | Ветер {wind:4.1f} | {color}{bar}{RESET}")
    print(f"{CYAN}{'=' * 68}{RESET}")


def select_district():
    print("\nВыбери район Алматы:")
    for k, (name, _, _) in DISTRICTS.items():
        print(f"  {k} — {name}")
    choice = input("Номер района (1-5, Enter = Бостандыкский): ").strip() or "1"
    return DISTRICTS.get(choice, DISTRICTS["1"])


def main():
    print(f"{CYAN}{BOLD}=== ALMATY SMOG PREDICTOR PRO (LIVE API + ML) ==={RESET}")
    name, lat, lon = select_district()
    print(f"Загружаю историю за 5 дней и обучаю ML-модели для: {name}...")

    try:
        records = fetch_combined_data(lat, lon, past_days=5)
        reg_model, knn_model, mae, acc, n_rows = train_live_models(records)
        print(f"{GREEN}Готово! Обучено на {n_rows} свежих почасовых замерах.{RESET}")
        print(f"  • Linear Regression MAE: {BOLD}{mae:.2f} мкг/м³{RESET}")
        print(f"  • KNN (k=3) Accuracy:    {BOLD}{acc:.1f}%{RESET}")
    except Exception as e:
        print(f"{RED}Ошибка загрузки данных (проверь интернет): {e}{RESET}")
        return

    while True:
        print(f"\n{BOLD}Меню ({name}):{RESET}")
        print("  1 — Полная сводка + риск инверсии + лучшее время проветривания")
        print("  2 — ML-симулятор «Что если?» (прогноз по твоей погоде)")
        print("  3 — Построить график-дашборд (PM2.5 + Ветер + Прогноз)")
        print("  4 — Сравнить все 5 районов Алматы прямо сейчас")
        print("  5 — Сменить район и переобучить модели")
        print("  0 — Выход")

        action = input("\nВыбери пункт (0-5): ").strip()

        if action == "0":
            print("Выход из программы.")
            break
        elif action == "1":
            show_full_report(name, records)
        elif action == "2":
            run_what_if_simulator(reg_model, knn_model)
        elif action == "3":
            build_dashboard(name, records, mae, acc)
        elif action == "4":
            compare_districts()
        elif action == "5":
            name, lat, lon = select_district()
            print(f"Обновляю данные и переобучаю модели для: {name}...")
            records = fetch_combined_data(lat, lon, past_days=5)
            reg_model, knn_model, mae, acc, n_rows = train_live_models(records)
            print(f"{GREEN}Готово! MAE={mae:.2f} мкг/м³, KNN Accuracy={acc:.1f}%{RESET}")
        else:
            print("Введи цифру от 0 до 5.")


if __name__ == "__main__":
    main()