import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display
import phik
from phik.report import plot_correlation_matrix
from typing import Optional
from typing import Union

class DataExplorer:
    """
    Класс для проведения комплексного разведочного анализа данных (EDA).

    Позволяет загрузить данные из CSV или Excel, получить сводную информацию,
    проанализировать числовые и категориальные признаки, а также построить
    основные визуализации для оценки распределений и корреляций.

    Атрибуты:
    ----------
    filepath : str
        Путь к файлу с данными (CSV, .xls, .xlsx).
    df : pd.DataFrame или None
        Загруженный датафрейм. Устанавливается в None, если загрузка не удалась.

    Методы:
    -------
    show_basic_info():
        Выводит основную информацию: первые 5 строк и результат df.info().
        
    summarize_missing_values() -> pd.DataFrame:
        Возвращает и выводит DataFrame со сводкой по пропущенным значениям.
        
    describe_numerical():
        Выводит описательную статистику для всех числовых признаков.
        
    describe_categorical():
        Выводит количество уникальных значений и частоту топ-10 значений
        для всех категориальных признаков.
        
    visualize_distributions(exclude_columns: list = []):
        Строит гистограммы и "ящики с усами" для всех числовых признаков,
        а также выводит описательную статистику и информацию о выбросах.
        Исключает столбцы, переданные в `exclude_columns` (например, 'id').
        
    visualize_discrete(columns: list = []):
        Строит столбчатые диаграммы (countplot) для указанных дискретных признаков.
        
    visualize_categorical(exclude_columns: list = []):
        Строит столбчатые диаграммы и круговые диаграммы (pie chart) для
        всех категориальных признаков. Исключает столбцы, переданные в
        `exclude_columns`.
        
    visualize_correlations():
        Строит и отображает тепловую карту корреляций для числовых признаков.
    """

    def __init__(self, data: Union[str, pd.DataFrame]):
        """
        Инициализирует класс, принимая на вход либо путь к файлу, либо DataFrame.
        Параметры:
        -----------
        data : str или pd.DataFrame
            - Если str: путь к файлу с данными (CSV или Excel).
            - Если pd.DataFrame: уже существующий датафрейм pandas.
        """
        self.df = None
        
        try:
            if isinstance(data, str):
                self.filepath = data
                self.df = self._load_data()
                print(f"✅ Данные успешно загружены из файла: '{self.filepath}'")

            elif isinstance(data, pd.DataFrame):
                self.df = data.copy() 
                self.filepath = None
                print(f"✅ Данные успешно загружены из существующего DataFrame.")
            
            else:
                raise TypeError("На вход ожидается либо путь к файлу (str), либо pandas DataFrame.")

            if self.df is not None:
                print(f"   Размерность данных: {self.df.shape[0]} строк, {self.df.shape[1]} столбцов.")

        except FileNotFoundError:
            print(f"❌ Ошибка: Файл не найден по пути '{self.filepath}'")
            self.df = None
        except Exception as e:
            print(f"❌ Произошла ошибка при обработке данных: {e}")
            self.df = None

    def _load_data(self) -> pd.DataFrame:
        """Внутренний метод для загрузки данных в зависимости от расширения файла."""
        if self.filepath.endswith('.csv'):
            return pd.read_csv(self.filepath)
        elif self.filepath.endswith(('.xls', '.xlsx')):
            return pd.read_excel(self.filepath)
        else:
            raise ValueError("Неподдерживаемый формат файла. Используйте .csv или .xlsx")

    def show_basic_info(self):
        """Выводит базовую информацию о датафрейме."""
        if self.df is None:
            print("Датафрейм не загружен.")
            return
        
        print("\nПервые 5 строк данных")
        display(self.df.head())
        
        print("\nИнформация о типах данных и пропусках")
        self.df.info()

    def summarize_missing_values(self):
        """Создает и выводит сводную таблицу по пропущенным значениям."""
        if self.df is None:
            print("Датафрейм не загружен.")
            return

        print("\nСводка по пропущенным значениям")
        missing_values = self.df.isnull().sum()
        missing_percent = (missing_values / len(self.df) * 100).round(2)
        missing_df = pd.DataFrame({
            'Кол-во пропусков': missing_values,
            'Процент пропусков (%)': missing_percent
        })
        missing_df = missing_df[missing_df['Кол-во пропусков'] > 0].sort_values(
            by='Кол-во пропусков', ascending=False
        )
        
        if missing_df.empty:
            print("✅ Отлично! Пропущенных значений не найдено.")
        else:
            display(missing_df)
        return missing_df

    def describe_numerical(self):
        """Выводит описательные статистики для числовых столбцов."""
        if self.df is None:
            print("Датафрейм не загружен.")
            return
            
        print("\nОписательная статистика для числовых признаков")
        numerical_df = self.df.select_dtypes(include=np.number)
        if numerical_df.empty:
            print("Числовые признаки не найдены.")
        else:
            display(numerical_df.describe().T)

    def describe_categorical(self):
        """Выводит информацию о значениях для категориальных/объектных столбцов."""
        if self.df is None:
            print("Датафрейм не загружен.")
            return
            
        print("\nАнализ категориальных признаков")
        categorical_df = self.df.select_dtypes(include=['object', 'category'])
        if categorical_df.empty:
            print("Категориальные признаки не найдены.")
        else:
            for col in categorical_df.columns:
                print(f"\nАнализ столбца: '{col}'")
                print(f"Количество уникальных значений: {self.df[col].nunique()}")
                display(self.df[col].value_counts(normalize=True).head(10).to_frame())

    def visualize_distributions(self, columns: list = [], bins: int = 50):
        """Строит гистограммы для всех числовых столбцов."""
        for col in columns:
            
            # Описательная статистика
            print("\nОписательная статистика:\n")
            print(self.df[col].describe())
            
            # График 'ящик с усами'
            plt.figure(figsize=(15, 2))
            sns.boxplot(data=self.df[col], orient='h')
            plt.title(f'Ящик с "усами" для столбца {col}')
            plt.xlabel('Значения')
            plt.ylabel('Признаки')
            plt.grid()
            plt.show();
            
            # Гистограмма распределения
            plt.figure(figsize=(10, 5))
            sns.histplot(self.df[col], kde=True, color='skyblue', bins=bins)
            plt.title(f'Гистограмма распределения для столбца {col}')
            plt.xlabel(col)
            plt.ylabel('Частота')
            plt.grid()
            plt.show();
            
            # Статистика выбросов
            print("\nСтатистика выбросов:\n")
            q1 = self.df[col].quantile(0.25)
            q3 = self.df[col].quantile(0.75)
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            outliers = self.df[(self.df[col] < lower_bound) | (self.df[col] > upper_bound)]
            print(f"{col}: {len(outliers)} выбросов\n")
            # разделитель
            print("-" * 150)

    def visualize_discrete(self, columns: list = []):
        """
        Строит столбчатые диаграммы (countplot) для указанных дискретных столбцов
        с подписями количества над каждым столбцом.
        """
        if self.df is None:
            print("Датафрейм не загружен.")
            return
            
        for col in columns:
            # Создаем фигуру и оси для графика, чтобы иметь к ним доступ
            plt.figure(figsize=(12, 6))
            ax = sns.countplot(
                data=self.df, 
                x=col,
            )
            
            plt.title(f'Столбчатая диаграмма для столбца {col}', fontsize=16)
            plt.xlabel(col, fontsize=12)
            plt.ylabel('Количество', fontsize=12)
            plt.xticks(rotation=45) # Поворачиваем подписи по оси X, если они длинные

            # Добавляем подписи с количеством над столбцами
            for p in ax.patches:
                # p.get_height() - это высота столбца (то есть количество)
                height = p.get_height()
                ax.annotate(
                    f'{height}', # Текст для подписи
                    (p.get_x() + p.get_width() / 2., height), # Координаты (x, y)
                    ha='center', # Горизонтальное выравнивание по центру
                    va='center', # Вертикальное выравнивание по центру
                    xytext=(0, 5), # Смещение текста на 5 пунктов вверх от точки
                    textcoords='offset points'
                )
            
            plt.tight_layout() # Улучшаем расположение элементов
            plt.show();

    def visualize_categorical(self, columns: list = [], top_n: int = 10):
        """Строит графики для всех категориальных столбцов."""
        for col in columns:
            # Статистика по уникальным значениям
            print("\nСтатистика уникальных значений:\n")
            display(self.df[col].value_counts(dropna=False).to_frame())
            print(f"Количество уникальных значений: {self.df[col].nunique()}")
            print("-"*150)
            
            # График перевернутой столбчатой диаграммы
            plt.figure(figsize=(15, 2))
            sns.barplot(x=self.df[col].value_counts().values, 
                        y=self.df[col].value_counts().index, 
                        )
            plt.title(f'Перевернутая столбчатая диаграмма для столбца {col}')
            plt.xlabel('Количество')
            plt.ylabel(col)
            plt.grid()
            plt.show()
            
            # Статистика баланса классов
            class_balance = self.df[col].value_counts()
            
            if len(class_balance) > top_n:
                # Берем топ-N и объединяем остальные в категорию "Другие"
                top_categories = class_balance.head(top_n)
                other_count = class_balance.iloc[top_n:].sum()
                if other_count > 0:
                    top_categories['Другие'] = other_count
                class_balance = top_categories
            
            plt.figure(figsize=(6, 6))
            explode = [0.05] * len(class_balance)
            if len(explode) > 0: explode[0] = 0.1 # Чуть больший для самой большой
            if len(explode) > 1: explode[1] = 0.1 # И для второй

            wedges, texts, autotexts = plt.pie(
                class_balance, 
                autopct='%1.1f%%',       
                startangle=140,          
                explode=explode,         
                pctdistance=0.85,        
                shadow=True              
            )

            plt.setp(autotexts, size=10, weight="bold", color="white")

            plt.title(f'Соотношение значений в столбце "{col}"', fontsize=16)
            plt.legend(
                wedges, 
                class_balance.index,
                title="Категории",
                loc="center left",
                bbox_to_anchor=(1, 0, 0.5, 1) # Располагаем легенду справа от графика
            )
            
            # Убираем лишние подписи с осей, они не нужны для pie chart
            plt.xlabel('')
            plt.ylabel('')
            
            plt.show()
            print("-" * 150)

    def visualize_correlations(self, phik_bins: int = 10, figsize: tuple = (12, 9), interval_cols: list = []):
            """Строит тепловую карту корреляций Phik (φk)."""
            if self.df is None:
                print("Датафрейм не загружен.")
                return

            print("\nТепловая карта корреляций Phik (φk)")
            
            try:
                # Рассчитываем матрицу корреляций Phik
                # interval_cols указывают, какие столбцы считать непрерывными
                phik_matrix = self.df.phik_matrix(interval_cols=interval_cols, bins=phik_bins)
                
                # Строим тепловую карту с помощью встроенной в phik функции
                plot_correlation_matrix(
                    phik_matrix.values,
                    x_labels=phik_matrix.columns,
                    y_labels=phik_matrix.index,
                    vmin=0, vmax=1,
                    title=r"Матрица корреляций Phik ($\phi_k$)",
                    figsize=figsize,
                    color_map='coolwarm',
                    fontsize_factor=1.2 # Множитель для размера шрифта аннотаций
                )
                plt.tight_layout() # Автоматически подгоняем размер, чтобы все поместилось
                plt.show()

            except Exception as e:
                print(f"❌ Не удалось построить матрицу корреляций Phik: {e}")
            