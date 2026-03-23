import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def load_data(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    return df

def analize(df: pd.DataFrame) -> None:
    print("First lines:")
    print(df.head())
    print("Data info:")
    print(df.info())
    print("Data general statistcs:")
    print(df.describe())
    analyze_notes(df)
    analyze_categories(df)

def create_plots(df: pd.DataFrame, columns: list) -> None:
    sns.set(style="darkgrid")
    for column in columns:
        plt.figure(figsize = (5,5))
        sns.histplot(df[column], kde = True)
        plt.show()


def analyze_categories(df: pd.DataFrame) -> None:
    cat_cols = ['Пол', 'Группы', 'Бренд', 'Шлейф', 'Сегмент', 'Стойкость', 'Концентрация', 'Страна']

    fig, axes = plt.subplots(3, 3, figsize=(25, 18))
    axes = axes.ravel()

    for i, col in enumerate(cat_cols):
        if col in df.columns:
            value_counts = df[col].value_counts().head(10)
            axes[i].bar(value_counts.index, value_counts.values)
            axes[i].set_title(f'{col}')
            axes[i].tick_params(axis='x', rotation=45)
            axes[i].tick_params(axis='x', labelsize=9)

    for i in range(len(cat_cols), len(axes)):
        axes[i].axis('off')

    plt.subplots_adjust(wspace=0.4, hspace=0.6)
    plt.show()


def analyze_notes(df: pd.DataFrame) -> None:
    note_cols = ['Верхние ноты', 'Средние ноты', 'Базовые ноты']

    for col in note_cols:
        if col in df.columns:
            all_notes = df[col].fillna('').str.split(',').explode().str.strip()
            note_counts = all_notes[all_notes != ''].value_counts().head(10)

            plt.figure(figsize=(10, 5))
            plt.bar(note_counts.index, note_counts.values)
            plt.title(f'top-10 {col}')
            plt.xticks(rotation=45)
            plt.show()

            unique_notes = all_notes[all_notes != ''].nunique()
            print(f"{col}: {unique_notes} unigue notes")