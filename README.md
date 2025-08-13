# Рекомендательная система для Instacart

## Описание
Это решение для соревнования на Kaggle по предсказанию следующих покупок пользователей Instacart. 
Модель использует LightGBM для ранжирования кандидатов на основе признаков взаимодействий, популярности и временных паттернов.
Достигнутый score на Kaggle: 0.25363 (MAP@10).

## Требования
- Python 3.10+
- Библиотеки: pandas, numpy, tqdm, lightgbm, concurrent.futures, gc

Установите зависимости:
pip install pandas numpy tqdm lightgbm


## Инструкции по запуску
1. Поместите файлы данных: `products.csv`, `transactions.csv` в директорию с скриптом.
2. Запустите скрипт:  python instacart_recommender.py
3. Скрипт обучит модель, сгенерирует `submission.csv` для Kaggle.

## Для продакшена
- Используйте класс `InstacartRecommender`:
  - `fit(df_trans, df_products)`: Обучение.
  - `predict(user_id, k=10)`: Рекомендации для одного пользователя.
  - `predict_batch(user_ids, k=10)`: Для списка.
  - `add_transactions(new_df)`: Добавление транзакций.
  - `update_products(new_products)`: Обновление продуктов.
  - `retrain()`: Переобучение.

Время обучения: <2 часа на 4 CPU / 32 GB RAM.
Время предсказания: <15 мин на всех пользователях.

## Эксперименты
См. комментарии в конце кода для деталей экспериментов и выводов.
