import pandas as pd
import numpy as np
import re
from sklearn import preprocessing
from category_encoders import BinaryEncoder

def process_raw_nums(df: pd.DataFrame) -> pd.DataFrame:
    raw_cols = ['rating', 'reviews_count', 'good_votes', 'bad_votes', 'favourite_count']
    for col in raw_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    df['rating_norm'] = df['rating'] / 5
    df['log_reviews'] = np.log1p(df['reviews_count'])
    df['log_favourites'] = np.log1p(df['favourite_count'])
    df['engagement'] = df['good_votes'] / (df['good_votes'] + df['bad_votes'] + 1)
    df['has_reviews'] = (df['reviews_count'] > 0).astype(int)
    df['has_favourites'] = (df['favourite_count'] > 0).astype(int)
    df.drop(columns=[c for c in raw_cols], inplace=True)

    scaler = preprocessing.StandardScaler()
    scale_f = ['log_reviews', 'log_favourites']
    df[scale_f] = scaler.fit_transform(df[scale_f])

    return df

def add_brand_features(df: pd.DataFrame) -> pd.DataFrame:
    brand_stats = df.groupby('Бренд').agg({
        'rating': ['mean', 'count'],
        'reviews_count': 'mean'
    }).round(2)
    brand_stats.columns = ['brand_avg_rating', 'brand_product_count', 'brand_avg_reviews']

    df = df.merge(brand_stats, on='Бренд', how='left')
    return df

def count_popularity_scores(df: pd.DataFrame) -> pd.DataFrame:
    df['popularity_score'] = (
            0.4 * df['rating_norm'] +
            0.3 * df['engagement']
    )

    terz1 = df['popularity_score'].quantile(0.33)
    terz2 = df['popularity_score'].quantile(0.66)

    def popularity_class_3cat(score):
        if score <= terz1:
            return "Неизвестный"
        elif score <= terz2:
            return "Средне популярный"
        else:
            return "Популярный"

    df['popularity_class'] = df['popularity_score'].apply(popularity_class_3cat)
    return df

def process_note_layers(df: pd.DataFrame) -> pd.DataFrame:
    note_layers = {
        'top_notes': 'Верхние ноты',
        'middle_notes': 'Средние ноты',
        'base_notes': 'Базовые ноты'
    }

    notes_dfs = []
    for layer, column_name in note_layers.items():
        df[column_name] = df[column_name].fillna("").astype(str)
        all_notes_series = df[column_name].apply(lambda x: [note.strip() for note in x.split(',') if note.strip()])
        unique_notes = set(note for notes in all_notes_series for note in notes)
        layer_df = pd.DataFrame(0, index=df.index, columns=[f"{layer}_{n}" for n in unique_notes])
        for idx, notes in enumerate(all_notes_series):
            for n in notes:
                layer_df.at[idx, f"{layer}_{n}"] = 1
        notes_dfs.append(layer_df)

    df = pd.concat([df] + notes_dfs, axis=1)
    df.drop(columns=['Верхние ноты', 'Средние ноты', 'Базовые ноты'], inplace=True)
    return df

def process_categories(df: pd.DataFrame) -> pd.DataFrame:
    df = pd.concat([df, pd.get_dummies(df['Пол'])], axis=1)
    df.drop(columns=['Пол'], inplace=True)

    category_fields = ['Группы', 'Бренд', 'Шлейф', 'Сегмент', 'Стойкость', 'Страна', 'Парфюмер', 'Концентрация']

    for column in category_fields:
        df[column] = df[column].fillna("").astype(str)

    encoder = BinaryEncoder(cols=category_fields, return_df=True)
    df = encoder.fit_transform(df)
    return df

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    num_columns = ['rating_norm', 'log_reviews', 'log_favourites', 'engagement']
    df_clean = df.copy()
    for column in num_columns:
        q1, q3 = df_clean[column].quantile([.25, .75])
        iqr = q3 - q1
        df_clean = df_clean[
            (df_clean[column] > q1 - iqr * 3) & (df_clean[column] < q3 * 3)
            ]

    def clean_year(val):
        if pd.isna(val):
            return np.nan
        years = re.findall(r'\d{4}', str(val))
        return float(min(years)) if years else np.nan

    df_clean['Год создания'] = df_clean['Год создания'].apply(clean_year).astype(float)
    df_clean['is_modern'] = (df_clean['Год создания'] > 2015).astype(int)

    return df_clean




def process_data(df: pd.DataFrame) -> pd.DataFrame:
    df = add_brand_features(df)
    df = process_raw_nums(df)
    df = count_popularity_scores(df)
    df = process_note_layers(df)
    df = process_categories(df)
    clean_df = clean_data(df)
    return clean_df