import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

TRAIN_URL = 'https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv'

st.set_page_config(page_title='Цена автомобиля', layout='wide')

BLUE, RED = '#5977e3', '#d65244'

def fix_numeric_columns(df):
    def _get_numbers(s):
        res = []
        curr = ''
        for c in s + ' ':
            if c.isdigit() or c == '.':
                curr += c
            elif curr:
                res.append(float(curr))
                curr = ''
        return res

    def _parse_torque(s):
        if pd.isna(s):
            return np.nan, np.nan
        s = s.lower().replace(',', '').replace(' at ', '@').replace('/', '@')
        head, _, tail = s.partition('@')
        t = _get_numbers(head)[0]
        if 'nm' not in s and 'kgm' in s:
            t *= 9.80665  # kgm to Nm
        rpm = _get_numbers(tail)
        return t, max(rpm) if rpm else np.nan

    df = df.copy()
    for col in ['mileage', 'engine', 'max_power']:
        df[col] = pd.to_numeric(df[col].str.split().str[0], errors='coerce')
    df['torque'], df['max_torque_rpm'] = zip(*df['torque'].map(_parse_torque))
    return df

def add_features(df):
    df = df.copy()
    df['age'] = 2021 - df['year']
    df['age_sq'] = df['age'] ** 2
    df['power_per_liter'] = df['max_power'] / df['engine'] * 1000
    return df.drop(columns=['year'])

def prepare(df, artifact, medians):
    df = fix_numeric_columns(df)
    df['name'] = df['name'].str.split().str[0]
    df = df[artifact['input_columns']]
    df = df.fillna(medians)
    df[['engine', 'seats']] = df[['engine', 'seats']].astype(int)
    return add_features(df)

@st.cache_resource
def load_artifact():
    with open('model.pickle', 'rb') as f:
        return pickle.load(f)

@st.cache_data
def load_train():
    df = pd.read_csv(TRAIN_URL)
    df = df.drop_duplicates(subset=df.columns.drop('selling_price')).reset_index(drop=True)
    df = fix_numeric_columns(df)
    df['brand'] = df['name'].str.split().str[0]
    return df

artifact = load_artifact()
model = artifact['model']
train = load_train()
num_input_cols = [c for c in artifact['input_columns'] if c not in artifact['cat_cols']]
medians = artifact.get('medians', train[num_input_cols + ['seats']].median())

st.title('Предсказание цены автомобиля')
tab_eda, tab_pred, tab_weights = st.tabs(['EDA', 'Предсказание', 'Веса модели'])

with tab_eda:
    st.subheader('Распределение цены')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(train['selling_price'], bins=50, color=BLUE, ax=axes[0])
    axes[0].set_title('selling_price')
    sns.histplot(np.log(train['selling_price']), bins=50, color=BLUE, ax=axes[1])
    axes[1].set_title('log(selling_price)')
    st.pyplot(fig)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader('Цена от года')
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.scatterplot(data=train, x='year', y='selling_price', hue='transmission', alpha=0.4, s=15, palette={'Manual': BLUE, 'Automatic': RED}, ax=ax)
        ax.set_yscale('log')
        st.pyplot(fig)
    with col2:
        st.subheader('Цена от мощности')
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.scatterplot(data=train, x='max_power', y='selling_price', alpha=0.4, s=15, color=BLUE, ax=ax)
        ax.set_yscale('log')
        st.pyplot(fig)

    st.subheader('Корреляции числовых признаков')
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(train.select_dtypes(include=np.number).corr(), annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1, ax=ax)
    st.pyplot(fig)

    st.subheader('Медианная цена по маркам')
    stats = train.groupby('brand')['selling_price'].median().sort_values()
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.barh(stats.index, stats.values, color=BLUE)
    ax.set_xscale('log')
    st.pyplot(fig)

with tab_pred:
    mode = st.radio('Способ ввода', ['Загрузить CSV', 'Ввести вручную'], horizontal=True)

    if mode == 'Загрузить CSV':
        st.write('CSV в формате исходных данных (столбец `selling_price` необязателен)')
        file = st.file_uploader('CSV-файл', type='csv')
        if file is not None:
            raw = pd.read_csv(file)
            missing = set(artifact['input_columns']) - set(raw.columns) - {'max_torque_rpm'}
            if missing:
                st.error(f'В файле нет столбцов: {sorted(missing)}')
            else:
                result = raw.copy()
                result['predicted_price'] = model.predict(prepare(raw, artifact, medians))
                st.dataframe(result)
                st.download_button('Скачать предсказания', result.to_csv(index=False), 'predictions.csv')
    else:
        c1, c2, c3 = st.columns(3)
        name = c1.selectbox('Марка', sorted(train['brand'].unique()))
        year = c1.number_input('Год', 1980, 2021, 2015)
        km_driven = c1.number_input('Пробег, км', 0, 1_000_000, 60_000, step=5_000)
        fuel = c1.selectbox('Топливо', sorted(train['fuel'].unique()))
        seller_type = c2.selectbox('Продавец', sorted(train['seller_type'].unique()))
        transmission = c2.selectbox('Коробка', sorted(train['transmission'].unique()))
        owner = c2.selectbox('Владелец', sorted(train['owner'].unique()))
        seats = c2.selectbox('Мест', sorted(train['seats'].dropna().astype(int).unique()), index=2)
        mileage = c3.number_input('Расход, км/л', 0.0, 50.0, 19.4)
        engine = c3.number_input('Объём двигателя, см³', 600, 6000, 1248)
        max_power = c3.number_input('Мощность, л.с.', 30.0, 600.0, 82.0)
        torque = c3.number_input('Момент, Nm', 40.0, 1000.0, 160.0)
        rpm = c3.number_input('Обороты макс. момента', 1000, 7000, 3000)

        row = pd.DataFrame([{
            'name': name, 'year': year, 'km_driven': km_driven, 'fuel': fuel,
            'seller_type': seller_type, 'transmission': transmission, 'owner': owner,
            'mileage': f'{mileage} kmpl', 'engine': f'{engine} CC', 'max_power': f'{max_power} bhp',
            'torque': f'{torque}Nm@ {rpm}rpm', 'seats': seats,
        }])
        if st.button('Предсказать цену'):
            price = model.predict(prepare(row, artifact, medians))[0]
            st.metric('Предсказанная цена', f'{price:,.0f}')

with tab_weights:
    coefs = pd.Series(artifact['coefs'], index=artifact['feature_names'])

    coef_df = pd.DataFrame({
        'feature': coefs.index,
        'coef': coefs.values,
        'abs_coef': coefs.abs().values,
        'sign': np.where(coefs.values < 0, '-', '+'),
    }).sort_values('abs_coef', ascending=False)

    fig, ax = plt.subplots(figsize=(8, 0.3 * len(coef_df) + 1))
    ax.axvline(0, color='black', lw=0.8)
    sns.barplot(data=coef_df, x='coef', y='feature', hue='sign', palette={'+': BLUE, '-': RED}, ax=ax)
    ax.set_xlabel('Коэффициент')
    ax.set_ylabel('')
    ax.set_title('Важность признаков')
    st.pyplot(fig)