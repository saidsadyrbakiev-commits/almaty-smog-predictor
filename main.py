import os
import requests
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, accuracy_score

# Словарь районов Алматы с их координатами (чтобы учитывать перепад высот)
DISTRICTS = {
    "1": ("Центр (Алмалинский)", 43.2567, 76.9286),
    "2": ("Медеуский (верхняя часть)", 43.2100, 76.9700),
    "3": ("Бостандыкский (район Аль-Фараби)", 43.2150, 76.9000),
    "4": ("Алатауский (нижняя часть)", 43.2750, 76.8200),
    "5": ("Турксибский (север)", 43.3300, 76.9500),
}

HISTORY_FILE = "history.csv"


# Перевод числа PM2.5 в класс риска (для KNN и рекомендаций)
def pm25_to_class(pm25):
    if pm25 <= 25:
        return "Низкий"
    elif pm25 <= 55:
        return "Умеренный"
    else:
        return "Высокий"


# 1. Загрузка реальных данных за 30 дней и обучение ДВУХ моделей (Линейная регрессия + KNN)
def load_data_and_train(lat, lon, district_name):
    csv_path = "almaty_air_data.csv"
    print(f"\nЗагружаю данные за последние 30 дней для района: {district_name}...")
    end_date = datetime.now().strftime("%Y-%m-%d")
    start_date = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")

    weather_url = (
        f"https://archive-api.open-meteo.com/v1/archive?"
        f"latitude={lat}&longitude={lon}&start_date={start_date}&end_date={end_date}"
        f"&hourly=temperature_2m,relative_humidity_2m,pressure_msl,wind_speed_10m&timezone=Asia%2FAlmaty"
    )
    air_url = (
        f"https://air-quality-api.open-meteo.com/v1/air-quality?"
        f"latitude={lat}&longitude={lon}&start_date={start_date}&end_date={end_date}"
        f"&hourly=pm2_5&timezone=Asia%2FAlmaty"
    )

    try:
        w_data = requests.get(weather_url, timeout=10).json()["hourly"]
        a_data = requests.get(air_url, timeout=10).json()["hourly"]
        df = pd.DataFrame({
            "temp": w_data["temperature_2m"],
            "humidity": w_data["relative_humidity_2m"],
            "pressure": w_data["pressure_msl"],
            "wind_speed": w_data["wind_speed_10m"],
            "pm25": a_data["pm2_5"]
        }).dropna()
        df.to_csv(csv_path, index=False)
        print(f"Готово! Загружено {len(df)} записей (сохранено в {csv_path}).")
    except Exception as e:
        print(f"Ошибка сети ({e}). Загружаю сохранённый {csv_path}...")
        df = pd.read_csv(csv_path).dropna()

    X = df[["temp", "wind_speed", "humidity", "pressure"]]
    y_reg = df["pm25"]
    y_cls = df["pm25"].apply(pm25_to_class)

    # Разделение на обучающую (80%) и тестовую (20%) выборки
    X_train, X_test, y_reg_train, y_reg_test, y_cls_train, y_cls_test = train_test_split(
        X, y_reg, y_cls, test_size=0.2, random_state=42
    )

    # Модель 1: Линейная регрессия (прогноз точного числа PM2.5)
    reg_model = LinearRegression()
    reg_model.fit(X_train, y_reg_train)
    y_reg_pred = reg_model.predict(X_test)
    mae = mean_absolute_error(y_reg_test, y_reg_pred)

    # Модель 2: KNN (классификация риска) с автоматическим подбором лучшего k
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    best_k = 3
    best_acc = 0.0
    print("\nПодбор параметра k для KNN:")
    for k in [3, 5, 7, 9, 11]:
        knn_temp = KNeighborsClassifier(n_neighbors=k)
        knn_temp.fit(X_train_scaled, y_cls_train)
        acc = accuracy_score(y_cls_test, knn_temp.predict(X_test_scaled))
        print(f"  k = {k:2d} -> точность на тесте: {acc * 100:.1f}%")
        if acc > best_acc:
            best_acc = acc
            best_k = k

    knn_model = KNeighborsClassifier(n_neighbors=best_k)
    knn_model.fit(X_train_scaled, y_cls_train)

    return {
        "reg_model": reg_model,
        "knn_model": knn_model,
        "scaler": scaler,
        "mae": mae,
        "best_k": best_k,
        "best_acc": best_acc,
        "y_test": y_reg_test.reset_index(drop=True),
        "y_pred": pd.Series(y_reg_pred),
    }


# 2. Получение текущей погоды и прогноза на 3 дня
def get_live_and_forecast(lat, lon):
    url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={lat}&longitude={lon}"
        f"&current=temperature_2m,relative_humidity_2m,pressure_msl,wind_speed_10m"
        f"&daily=temperature_2m_mean,relative_humidity_2m_mean,pressure_msl_mean,wind_speed_10m_mean"
        f"&forecast_days=4&timezone=Asia%2FAlmaty"
    )
    return requests.get(url, timeout=10).json()


# 3. Рекомендации по уровню PM2.5 (ветвления if / elif / else)
def get_recommendation(pm25, user_group):
    if pm25 <= 25:
        level = "Низкий (Безопасно)"
        advice = "Можно гулять и тренироваться на улице без ограничений."
    elif pm25 <= 55:
        level = "Умеренный"
        if user_group == "2":
            advice = "Интенсивные тренировки лучше перенести в зал."
        else:
            advice = "Прогулки допустимы, но лучше держаться подальше от загруженных дорог."
    else:
        level = "Высокий (Опасно)"
        advice = "Ограничьте время на улице, закройте окна, при выходе наденьте маску (FFP2)."
    return level, advice


# 4. Безопасный ввод числа (цикл while)
def get_float_input(prompt, min_val, max_val):
    while True:
        try:
            value = float(input(prompt))
            if min_val <= value <= max_val:
                return value
            print(f"Ошибка: введите число от {min_val} до {max_val}.")
        except ValueError:
            print("Ошибка: нужно ввести число.")


# 5. Сохранение каждого прогноза в history.csv
def save_to_history(district, mode, temp, wind, hum, pres, pm25, knn_class):
    record = pd.DataFrame([{
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "district": district,
        "mode": mode,
        "temp": round(temp, 1),
        "wind": round(wind, 1),
        "humidity": round(hum, 1),
        "pressure": round(pres, 1),
        "pred_pm25": round(pm25, 1),
        "knn_class": knn_class,
    }])
    header = not os.path.exists(HISTORY_FILE)
    record.to_csv(HISTORY_FILE, mode="a", header=header, index=False, encoding="utf-8-sig")


# 6. Выбор района Алматы
def choose_district():
    print("\nВыберите район Алматы:")
    for key, (name, _, _) in DISTRICTS.items():
        print(f"  {key}. {name}")
    while True:
        choice = input("Номер района (1-5): ").strip()
        if choice in DISTRICTS:
            return DISTRICTS[choice]
        print("Неверный выбор. Введите цифру от 1 до 5.")


# 7. Построение графика оценки модели (для отчёта и презентации)
def plot_model_evaluation(models):
    y_test = models["y_test"].iloc[:60]
    y_pred = models["y_pred"].iloc[:60]

    plt.figure(figsize=(10, 5))
    plt.plot(y_test.values, label="Реальный PM2.5", marker="o", linewidth=1.5)
    plt.plot(y_pred.values, label="Прогноз (Линейная регрессия)", linestyle="--", marker="x")
    plt.title("Сравнение реальных значений PM2.5 и прогноза модели (первые 60 точек теста)")
    plt.xlabel("Номер наблюдения в тестовой выборке")
    plt.ylabel("PM2.5 (мкг/м³)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("model_evaluation.png", dpi=150)
    print("\nГрафик сохранён в файл 'model_evaluation.png' (можно сразу вставить в документацию!).")
    plt.show()


# 8. Построение графика прогноза на 3 дня
def plot_3day_forecast(forecasts, district_name):
    dates = [d for d, _ in forecasts]
    values = [v for _, v in forecasts]
    colors = ["green" if v <= 25 else ("orange" if v <= 55 else "red") for v in values]

    plt.figure(figsize=(8, 4.5))
    bars = plt.bar(dates, values, color=colors, edgecolor="black")
    plt.axhline(25, color="green", linestyle="--", alpha=0.5, label="Порог 'Низкий' (25)")
    plt.axhline(55, color="red", linestyle="--", alpha=0.5, label="Порог 'Высокий' (55)")
    for bar, val in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}", ha="center", fontweight="bold")

    plt.title(f"Прогноз PM2.5 на ближайшие 3 дня — {district_name}")
    plt.ylabel("PM2.5 (мкг/м³)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("forecast_3days.png", dpi=150)
    print("График сохранён в файл 'forecast_3days.png'.")
    plt.show()


# Вспомогательная функция расчёта обеих моделей для одной точки погоды
def predict_both(models, temp, wind, hum, pres):
    features = pd.DataFrame(
        [[temp, wind, hum, pres]],
        columns=["temp", "wind_speed", "humidity", "pressure"]
    )
    pred_pm25 = max(0.0, float(models["reg_model"].predict(features)[0]))
    features_scaled = models["scaler"].transform(features)
    knn_class = str(models["knn_model"].predict(features_scaled)[0])
    return pred_pm25, knn_class


# 9. Главное меню
def main():
    district_name, lat, lon = choose_district()
    models = load_data_and_train(lat, lon, district_name)

    print("\n=== Авто-прогноз смога в Алматы (PM2.5) ===")
    print(f"Район: {district_name}")
    print(f"Линейная регрессия — средняя ошибка (MAE): {models['mae']:.1f} мкг/м³")
    print(f"KNN — лучшее k = {models['best_k']}, точность классификации: {models['best_acc'] * 100:.1f}%")

    while True:
        print("\nВыберите действие:")
        print("1. Что по сегодня? (авто-загрузка погоды прямо сейчас)")
        print("2. Сравнить ближайшие 3 дня + график")
        print("3. Проверить свой сценарий («А что, если?») — ручной ввод")
        print("4. Показать график точности модели (Реальный vs Прогноз)")
        print("5. Показать историю прогнозов (из history.csv)")
        print("6. Сменить район Алматы")
        print("7. Выход")

        choice = input("Ваш выбор (1-7): ").strip()

        if choice == "1":
            print("\nКто вы? 1 - Обычный житель, 2 - Спортсмен / тренировки на улице")
            group = input("Выбор (1 или 2): ").strip()

            data = get_live_and_forecast(lat, lon)["current"]
            temp, wind = data["temperature_2m"], data["wind_speed_10m"]
            hum, pres = data["relative_humidity_2m"], data["pressure_msl"]

            pred_pm25, knn_class = predict_both(models, temp, wind, hum, pres)
            level, advice = get_recommendation(pred_pm25, group)
            save_to_history(district_name, "Сегодня (авто)", temp, wind, hum, pres, pred_pm25, knn_class)

            print(f"\n--- Погода сейчас ({district_name}) ---")
            print(f"Температура: {temp} °C | Ветер: {wind} м/с | Влажность: {hum}% | Давление: {pres} гПа")
            print(f"Линейная регрессия -> PM2.5: {pred_pm25:.1f} мкг/м³ ({level})")
            print(f"KNN (k={models['best_k']}) -> класс риска: {knn_class}")
            print(f"Совет: {advice}")

        elif choice == "2":
            daily = get_live_and_forecast(lat, lon)["daily"]
            forecasts = []
            print(f"\n--- Сравнение ближайших дней ({district_name}) ---")
            for i in range(1, 4):
                date = daily["time"][i]
                t = daily["temperature_2m_mean"][i]
                w = daily["wind_speed_10m_mean"][i]
                h = daily["relative_humidity_2m_mean"][i]
                p = daily["pressure_msl_mean"][i]

                val, knn_cls = predict_both(models, t, w, h, p)
                forecasts.append((date, val))
                level, _ = get_recommendation(val, "1")
                print(f"{date}: {t:.1f}°C, ветер {w:.1f} м/с, влажн. {h:.0f}% -> PM2.5: {val:.1f} мкг/м³ ({level}, KNN: {knn_cls})")

            worst_day = max(forecasts, key=lambda x: x[1])
            print(f"\nСамый рискованный день: {worst_day[0]} (~{worst_day[1]:.1f} мкг/м³)")
            plot_3day_forecast(forecasts, district_name)

        elif choice == "3":
            print("\n--- Сценарий «А что, если?» ---")
            temp = get_float_input("Температура (°C, от -35 до 45): ", -35, 45)
            wind = get_float_input("Скорость ветра (м/с, от 0 до 30): ", 0, 30)
            hum = get_float_input("Влажность (%, от 5 до 100): ", 5, 100)
            pres = get_float_input("Давление (гПа, от 950 до 1060): ", 950, 1060)
            group = input("Кто вы? 1 - Обычный житель, 2 - Спортсмен: ").strip()

            pred_pm25, knn_class = predict_both(models, temp, wind, hum, pres)
            level, advice = get_recommendation(pred_pm25, group)
            save_to_history(district_name, "Ручной сценарий", temp, wind, hum, pres, pred_pm25, knn_class)

            print(f"\nРезультат (Линейная регрессия): {pred_pm25:.1f} мкг/м³ ({level})")
            print(f"Результат (KNN, k={models['best_k']}): класс риска — {knn_class}")
            print(f"Совет: {advice}")

        elif choice == "4":
            plot_model_evaluation(models)

        elif choice == "5":
            if os.path.exists(HISTORY_FILE):
                hist_df = pd.read_csv(HISTORY_FILE)
                print(f"\n--- История прогнозов (всего записей: {len(hist_df)}) ---")
                print(hist_df.tail(10).to_string(index=False))
            else:
                print("\nИстория пока пуста. Сделайте хотя бы один прогноз (пункт 1 или 3).")

        elif choice == "6":
            district_name, lat, lon = choose_district()
            models = load_data_and_train(lat, lon, district_name)

        elif choice == "7":
            print("Выход из программы.")
            break
        else:
            print("Неверный выбор. Введите цифру от 1 до 7.")


if __name__ == "__main__":
    main()