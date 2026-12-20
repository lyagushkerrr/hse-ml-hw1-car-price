"""Предобработка сырых данных об автомобилях.

Логика очистки и feature engineering — та же, что в ноутбуке. Дополнительно функция
`prepare` переживает «человеческий» ввод: регистр и пробелы в названиях колонок,
единицы измерения, запятую как десятичный разделитель, синонимы категорий
(«автомат», «AT», «1st owner»…), опечатки, пропуски и невозможные значения.
Всё, что пришлось исправить или заполнить, попадает в отчёт `issues`.
"""
import difflib
import re

import numpy as np
import pandas as pd

KGM_TO_NM = 9.80665
RAW_COLUMNS = [
    "name", "year", "km_driven", "fuel", "seller_type", "transmission", "owner",
    "mileage", "engine", "max_power", "torque", "seats",
]
NUMERIC = ["year", "km_driven", "mileage", "engine", "max_power", "torque", "max_torque_rpm", "seats"]
CATEGORICAL = ["fuel", "seller_type", "transmission", "owner"]
SPEC_COLS = ["mileage", "engine", "max_power", "torque", "max_torque_rpm", "seats"]

# Синонимы колонок (после приведения к нижнему регистру и snake_case)
COLUMN_ALIASES = {
    "km": "km_driven", "kms_driven": "km_driven", "пробег": "km_driven",
    "price": "selling_price", "цена": "selling_price",
    "power": "max_power", "bhp": "max_power", "мощность": "max_power",
    "engine_cc": "engine", "объем": "engine", "объём": "engine",
    "seller": "seller_type", "gearbox": "transmission", "коробка": "transmission",
    "fuel_type": "fuel", "топливо": "fuel", "год": "year", "название": "name", "model": "name",
    "владелец": "owner", "мест": "seats", "расход": "mileage", "момент": "torque",
}

# Синонимы значений категориальных признаков (ключи в нижнем регистре)
VALUE_ALIASES = {
    "fuel": {
        "diesel": "Diesel", "дизель": "Diesel", "d": "Diesel",
        "petrol": "Petrol", "gasoline": "Petrol", "gas": "Petrol", "бензин": "Petrol", "p": "Petrol",
        "cng": "CNG", "метан": "CNG", "lpg": "LPG", "пропан": "LPG",
    },
    "seller_type": {
        "individual": "Individual", "private": "Individual", "owner": "Individual",
        "частник": "Individual", "частное лицо": "Individual",
        "dealer": "Dealer", "дилер": "Dealer",
        "trustmark dealer": "Trustmark Dealer", "trustmark": "Trustmark Dealer",
    },
    "transmission": {
        "manual": "Manual", "mt": "Manual", "mechanical": "Manual", "механика": "Manual", "мкпп": "Manual",
        "automatic": "Automatic", "auto": "Automatic", "at": "Automatic", "автомат": "Automatic",
        "акпп": "Automatic", "cvt": "Automatic", "amt": "Automatic", "робот": "Automatic", "вариатор": "Automatic",
    },
    "owner": {
        "first owner": "First Owner", "first": "First Owner", "1": "First Owner", "1st": "First Owner",
        "1st owner": "First Owner", "первый": "First Owner",
        "second owner": "Second Owner", "second": "Second Owner", "2": "Second Owner", "2nd": "Second Owner",
        "2nd owner": "Second Owner", "второй": "Second Owner",
        "third owner": "Third Owner", "third": "Third Owner", "3": "Third Owner", "3rd": "Third Owner",
        "3rd owner": "Third Owner", "третий": "Third Owner",
        "fourth & above owner": "Fourth & Above Owner", "fourth": "Fourth & Above Owner",
        "4": "Fourth & Above Owner", "4+": "Fourth & Above Owner", "4th": "Fourth & Above Owner",
        "5": "Fourth & Above Owner", "6": "Fourth & Above Owner",
        "test drive car": "Test Drive Car", "test drive": "Test Drive Car",
    },
}

# Допустимые диапазоны: значения вне их считаем ошибкой ввода и заменяем медианой
VALID_RANGE = {
    "year": (1980, 2021), "km_driven": (0, 3_000_000), "mileage": (1, 60), "engine": (500, 8000),
    "max_power": (20, 800), "torque": (30, 2000), "max_torque_rpm": (800, 8000), "seats": (2, 14),
}


# ------------------------------------------------------------------ разбор чисел и torque
def to_number(value):
    """'18,9 kmpl' -> 18.9; '1,248 CC' -> 1248; '60 000' -> 60000; '60k' -> 60000."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    if isinstance(value, (int, float, np.number)):
        return float(value)
    s = str(value).strip().lower()
    s = re.sub(r"(?<=\d)[\s\u00a0](?=\d{3}\b)", "", s)      # пробел как разделитель тысяч
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)                # запятая как разделитель тысяч
    s = s.replace(",", ".")                                  # запятая как десятичная точка
    m = re.search(r"-?\d+\.?\d*", s)
    if not m:
        return np.nan
    num = float(m.group())
    if re.search(r"\d\s*k\b", s):
        num *= 1000
    return num


def parse_torque(s):
    """'190Nm@ 2000rpm' -> (190, 2000); '12.7@ 2,700(kgm@ rpm)' -> (124.5, 2700)."""
    if pd.isna(s):
        return np.nan, np.nan
    if isinstance(s, (int, float, np.number)):
        return float(s), np.nan
    s = str(s).lower().replace(",", "")
    m = re.search(r"(\d+\.?\d*)\s*(nm|kgm)?", s)
    if not m:
        return np.nan, np.nan
    value, unit = float(m.group(1)), m.group(2)
    if unit is None:
        unit = "kgm" if ("kgm" in s and "nm" not in s) else "nm"
    if unit == "kgm":
        value *= KGM_TO_NM
    parts = re.split(r"@|\bat\b", s, maxsplit=1)
    rpm = np.nan
    if len(parts) == 2:
        nums = [float(x) for x in re.findall(r"\d+\.?\d*", parts[1])]
        if nums:
            rpm = max(nums)
    return value, rpm


# ------------------------------------------------------------------ нормализация
def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    cols = df.columns.astype(str).str.strip().str.lower().str.replace(r"[\s\-]+", "_", regex=True)
    df = df.copy()
    df.columns = [COLUMN_ALIASES.get(c, c) for c in cols]
    return df.loc[:, ~df.columns.duplicated()]


def _is_empty(v):
    return pd.isna(v) or str(v).strip() == ""


def _match_category(value, column, known):
    """Известная категория: точное / без учёта регистра / синоним / нечёткое совпадение."""
    if _is_empty(value):
        return None
    s = re.sub(r"\s+", " ", str(value).strip())
    if s in known:
        return s
    low = s.lower()
    for k in known:
        if k.lower() == low:
            return k
    if low in VALUE_ALIASES.get(column, {}):
        return VALUE_ALIASES[column][low]
    close = difflib.get_close_matches(low, [k.lower() for k in known], n=1, cutoff=0.75)
    if close:
        return next(k for k in known if k.lower() == close[0])
    return None


def _normalize_name(value, brand_by_lower, model_by_lower):
    """Чистит пробелы и исправляет регистр/опечатки в марке и модели (первые два слова —
    только они используются моделью). Комплектация остаётся как есть."""
    if _is_empty(value):
        return None
    words = re.sub(r"\s+", " ", str(value).strip()).split(" ")
    brand = brand_by_lower.get(words[0].lower())
    if brand is None:
        close = difflib.get_close_matches(words[0].lower(), list(brand_by_lower), n=1, cutoff=0.8)
        brand = brand_by_lower[close[0]] if close else words[0]
    words[0] = brand
    if len(words) > 1:
        models = model_by_lower.get(brand, {})
        exact = words[1] in models.values()
        model = words[1] if exact else models.get(words[1].lower())
        if model is None:
            close = difflib.get_close_matches(words[1].lower(), list(models), n=1, cutoff=0.8)
            model = models[close[0]] if close else words[1]
        words[1] = model
    return " ".join(words)


def prepare(raw: pd.DataFrame, artifact: dict):
    """Сырые данные -> (очищенный DataFrame без пропусков, список замечаний).

    Каждое замечание: {'row', 'column', 'value', 'action'} — для показа пользователю.
    """
    fill = artifact["fill_values"]
    known = artifact["known_categories"]
    brand_by_lower = {b.lower(): b for b in known["brand"]}
    model_by_lower = {}
    for n in artifact["known_names"]:
        parts = n.split()
        if len(parts) > 1:
            model_by_lower.setdefault(parts[0], {})[parts[1].lower()] = parts[1]

    df = normalize_columns(raw).reset_index(drop=True)
    issues = []

    def note(mask, column, values, action):
        idx = df.index[mask]
        values = pd.Series(values, index=df.index)[mask] if not isinstance(values, str) else [values] * len(idx)
        actions = action[mask] if isinstance(action, pd.Series) else [action] * len(idx)
        for r, v, a in zip(idx, values, actions):
            issues.append({"row": str(r + 1), "column": column, "value": str(v), "action": a})

    for c in RAW_COLUMNS:
        if c not in df.columns:
            df[c] = np.nan
            issues.append({"row": "все", "column": c, "value": "—",
                           "action": "колонки нет — заполнено значением по умолчанию"})

    # --- name
    orig = df["name"].copy()
    df["name"] = [_normalize_name(v, brand_by_lower, model_by_lower) for v in orig]
    miss = df["name"].isna()
    note(miss, "name", "—", f"пусто — подставлено самое частое название: {fill['name']}")
    changed = ~miss & (df["name"] != orig.astype(str).str.strip().str.replace(r"\\s+", " ", regex=True))
    note(changed, "name", orig, "исправлено → " + df["name"].astype(str))
    df.loc[miss, "name"] = fill["name"]
    unknown_brand = ~df["name"].str.split().str[0].isin(known["brand"])
    note(unknown_brand, "name", df["name"], "марки нет в обучающих данных — прогноз ненадёжен")

    # --- torque -> torque + max_torque_rpm
    torque_raw = df["torque"].copy()
    parsed = df["torque"].apply(lambda s: pd.Series(parse_torque(s), index=["torque", "rpm"]))
    rpm_given = df["max_torque_rpm"].map(to_number) if "max_torque_rpm" in df.columns else np.nan
    df["max_torque_rpm"] = pd.Series(rpm_given, index=df.index).fillna(parsed["rpm"])
    df["torque"] = parsed["torque"]

    # --- числа. Пропуски и невозможные значения заполняются статистиками train:
    # для ТТХ — медианой той же модели авто, если её нет — марки, иначе общей медианой.
    spec = artifact.get("spec_medians", {})
    brand_s = df["name"].str.split().str[0]
    model_s = df["name"].str.split().str[:2].str.join(" ")

    def fill_for(c):
        """Значение для заполнения и его описание — по каждой строке."""
        if c not in SPEC_COLS:
            return pd.Series(fill[c], index=df.index), pd.Series(f"медианой {fill[c]:g}", index=df.index)
        vals, labels = [], []
        for b, m in zip(brand_s, model_s):
            v = spec.get("model", {}).get(m, {}).get(c)
            if v is not None and not pd.isna(v):
                vals.append(v); labels.append(f"медианой модели {m}: {v:g}")
                continue
            v = spec.get("brand", {}).get(b, {}).get(c)
            if v is not None and not pd.isna(v):
                vals.append(v); labels.append(f"медианой марки {b}: {v:g}")
                continue
            vals.append(fill[c]); labels.append(f"общей медианой {fill[c]:g}")
        return pd.Series(vals, index=df.index, dtype=float), pd.Series(labels, index=df.index)

    for c in NUMERIC:
        source = torque_raw if c == "torque" else df[c].copy()
        if c not in ("torque", "max_torque_rpm"):
            df[c] = df[c].map(to_number)
        df[c] = df[c].astype(float)
        value, label = fill_for(c)
        lo, hi = VALID_RANGE[c]
        bad = df[c].notna() & ((df[c] < lo) | (df[c] > hi))
        note(bad, c, source, f"вне диапазона [{lo}, {hi}] — заменено " + label)
        df.loc[bad, c] = np.nan
        empty = source.map(_is_empty)
        unparsed = df[c].isna() & ~bad & ~empty
        if c != "max_torque_rpm":  # обороты часто не указаны вовсе — не засоряем отчёт
            note(unparsed, c, source, "не удалось распознать число — заменено " + label)
            note(empty & df[c].isna(), c, "—", "пусто — заполнено " + label)
        df[c] = df[c].fillna(value)
    df[["year", "engine", "seats"]] = df[["year", "engine", "seats"]].round().astype(int)

    # --- категории
    for c in CATEGORICAL:
        orig = df[c].copy()
        df[c] = [_match_category(v, c, known[c]) for v in orig]
        miss = df[c].isna()
        empty = orig.map(_is_empty)
        note(miss & empty, c, "—", f"пусто — подставлено самое частое: {fill[c]}")
        note(miss & ~empty, c, orig, f"не распознано — подставлено самое частое: {fill[c]}")
        changed = ~miss & (df[c] != orig.astype(str).str.strip())
        note(changed, c, orig, "распознано как " + df[c].astype(str))
        df[c] = df[c].fillna(fill[c])

    return df, issues


# ------------------------------------------------------------------ признаки и предсказание
def make_features(df: pd.DataFrame, ref_year: int) -> pd.DataFrame:
    """Feature engineering из Части 4 ноутбука."""
    X = df.drop(columns=["selling_price"], errors="ignore").copy()
    parts = X["name"].astype(str).str.split()
    X["brand"] = parts.str[0]
    X["model"] = parts.str[:2].str.join(" ")
    X["age"] = ref_year - X["year"]
    X["age2"] = X["age"] ** 2
    X["log_km"] = np.log1p(X["km_driven"])
    X["log_power"] = np.log1p(X["max_power"])
    X["log_engine"] = np.log(X["engine"])
    X["log_torque"] = np.log1p(X["torque"])
    X["power_per_liter"] = X["max_power"] / X["engine"] * 1000
    X["good_owner_dealer"] = (
        X["owner"].isin(["First Owner", "Second Owner"]) & X["seller_type"].ne("Individual")
    ).astype(int)
    return X.drop(columns=["name", "year"])


def predict(artifact: dict, raw: pd.DataFrame, return_issues: bool = False):
    clean, issues = prepare(raw, artifact)
    X = make_features(clean, artifact["ref_year"])
    pred = artifact["model"].predict(X[artifact["num_features"] + artifact["cat_features"]])
    return (pred, issues) if return_issues else pred
