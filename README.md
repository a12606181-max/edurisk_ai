# EduRisk AI

EduRisk AI — это многопользовательская AI-платформа для колледжа или университета, которая прогнозирует риск отчисления, академического выгорания, снижения вовлечённости и провала дисциплины на основе синтетического цифрового следа студентов.

Платформа построена как конкурсный EdTech SaaS-прототип высокого уровня:

- с ролями `Admin`, `Teacher`, `Student`;
- с регистрацией и защищённым входом;
- с хранением данных в `SQLite`;
- с персонализированными AI-профилями;
- с role-based доступом к аналитике;
- с сохранением прогнозов, рекомендаций и alert-событий в БД.

## Проблема

Образовательные организации часто узнают о риске слишком поздно: когда студент уже начал системно пропускать занятия, срывать дедлайны, выпадать из LMS и терять академическую устойчивость.

Из-за этого:

- растёт риск отчисления;
- усиливается академическое выгорание;
- падает вовлечённость;
- преподаватели и кураторы работают реактивно, а не проактивно.

## Цель проекта

Создать работающий прототип цифровой AI-платформы университета, которая:

- выявляет студентов группы риска заранее;
- объясняет причины риска;
- персонализирует рекомендации;
- защищает доступ к данным по ролям;
- поддерживает управленческие сценарии для администратора, преподавателя и студента.

## Что умеет система

### 1. AI-модуль

Для каждого студента система рассчитывает:

- `dropout_probability`
- `burnout_probability`
- `fail_subject_probability`
- `AI Risk Score`
- `engagement_risk_score`
- `intervention_priority`

Используемые модели:

- `LogisticRegression`
- `RandomForestClassifier`
- `GradientBoostingClassifier`

Метрики качества:

- `accuracy`
- `precision`
- `recall`
- `F1-score`
- `balanced accuracy`
- `ROC-AUC`
- `confusion matrix`
- `feature importance`

### 2. Role-based архитектура

#### Admin

- видит всех пользователей и всю аналитику;
- загружает и обновляет datasets;
- запускает retrain моделей;
- управляет назначением преподавателей;
- меняет группы;
- удаляет пользователей;
- видит system-wide AI insights.

#### Teacher

- видит только своих студентов;
- получает AI-alerts только по своим студентам;
- смотрит risk score, рекомендации и аналитику по своей группе;
- фильтрует студентов и сортирует их по риску.

#### Student

- видит только собственный профиль;
- видит собственные риски, прогресс и рекомендации;
- получает student-facing alerts;
- может сравнить себя со средней группой.

### 3. Аутентификация и безопасность

Реализовано:

- регистрация Teacher и Student;
- login/logout;
- управление сессией через `streamlit.session_state`;
- role-based access control;
- protected navigation;
- безопасное хеширование паролей через `passlib` (`pbkdf2_sha256`);
- валидация email и пароля;
- отсутствие хранения паролей в открытом виде.

### 4. Персонализированные AI-результаты

Для каждого студента сохраняются:

- AI Risk Score;
- вероятности ключевых рисков;
- explainability summary;
- top risk factors;
- персональные рекомендации;
- AI alerts;
- приоритет интервенции.

## База данных

Файл базы данных:

```text
database/edurisk.db
```

Основные таблицы:

- `users`
- `teachers`
- `students`
- `student_metrics`
- `predictions`
- `recommendations`
- `alerts`

### Логика связей

```text
Teacher -> many Students
Student -> one Metrics row
Student -> one Prediction row
Student -> many Recommendations
Student -> many Alerts
```

## Архитектура проекта

```text
edurisk_ai/
│
├── app.py
├── requirements.txt
├── README.md
│
├── database/
│   └── edurisk.db
│
├── auth/
│   ├── __init__.py
│   ├── login.py
│   ├── register.py
│   ├── roles.py
│   └── security.py
│
├── pages/
│   ├── __init__.py
│   ├── admin_dashboard.py
│   ├── teacher_dashboard.py
│   ├── student_dashboard.py
│   ├── analytics.py
│   ├── recommendations.py
│   └── user_management.py
│
├── data/
│   └── synthetic_students.csv
│
├── models/
│   └── trained_model.pkl
│
└── src/
    ├── __init__.py
    ├── data_generator.py
    ├── explainability.py
    ├── history.py
    ├── insights.py
    ├── model_training.py
    ├── platform_repository.py
    ├── preprocessing.py
    ├── recommendations.py
    ├── risk_scoring.py
    └── visualizations.py
```

## Dashboard-страницы

### Login Page

- вход по email и паролю;
- безопасная аутентификация;
- demo credentials.

### Registration Page

- отдельная регистрация Teacher и Student;
- валидация данных;
- моментальная запись в БД.

### Admin Panel

- общая аналитика системы;
- AI insights по институту;
- dataset management;
- retrain AI pipeline;
- очередь интервенций;
- system alerts.

### User Management

- удаление пользователей;
- назначение преподавателей студентам;
- смена групп.

### Teacher Dashboard

- количество студентов;
- high-risk students;
- средний GPA;
- посещаемость;
- heatmap активности;
- AI alerts;
- топ студентов по риску;
- аналитика по группам.

### Student Dashboard

- собственный AI Risk Score;
- burnout risk;
- dropout probability;
- fail subject risk;
- personal radar chart;
- progress timeline;
- сравнение со средней группой;
- explainability summary;
- персональные рекомендации.

### AI Analytics

Для Admin/Teacher:

- correlation heatmap;
- глобальные факторы риска;
- сравнение моделей;
- confusion matrix.

Для Student:

- персональная AI-аналитика;
- risk components;
- probability gauges.

### Student Profile

- детальный профиль студента;
- top risk factors;
- explainability;
- список рекомендаций.

### Recommendations Center

- рекомендации по выбранному студенту;
- alert feed;
- персональный центр рекомендаций для студента.

## AI workflow

### 1. Генерация данных

При первом запуске система автоматически создаёт:

- demo admin;
- 5 teachers;
- 120 students;
- synthetic metrics;
- teacher-student assignments.

### 2. Обучение

Система загружает `student_metrics`, обучает модели и сохраняет модельный пакет в:

```text
models/trained_model.pkl
```

### 3. Предсказания

Для каждого студента рассчитываются:

- вероятности риска;
- общий AI Risk Score;
- engagement risk;
- intervention priority.

### 4. Explainable AI

Используется упрощённый explainability-модуль:

- глобальные feature importance;
- локальные отклонения от среднего профиля;
- narrative summary;
- top risk factors;
- protective factors.

### 5. Сохранение результатов

Предсказания и рекомендации записываются в:

- `predictions`
- `recommendations`
- `alerts`

## AI Alerts

Система генерирует alert-сигналы, если:

- `AI Risk Score > 75`
- `burnout_probability` выше порога
- посещаемость слишком низкая
- `inactive_days` слишком велики

Результат:

- Teacher получает teacher-facing alert;
- Student получает recommendation alert;
- Admin видит весь alert feed.

## AI-инсайты

Платформа автоматически строит выводы уровня управленческой аналитики, например:

- “У 23% студентов наблюдается высокий риск выгорания”
- “Главный фактор риска: низкая LMS-активность”
- “Студенты с attendance < 60% имеют кратно выше риск отчисления”
- “Группа с самой слабой вовлечённостью требует приоритетной поддержки”

## Demo-аккаунты

### Admin

- Email: `admin@edurisk.ai`
- Password: `Admin123!`

### Teachers

- `teacher1@edurisk.ai`
- `teacher2@edurisk.ai`
- `teacher3@edurisk.ai`
- `teacher4@edurisk.ai`
- `teacher5@edurisk.ai`

Пароль для всех teacher demo-аккаунтов:

```text
Teacher123!
```

### Students

Пример:

- `student001@edurisk.ai`

Пароль для demo-students:

```text
Student123!
```

## Как запустить

### 1. Установить зависимости

```bash
pip install -r requirements.txt
```

### 2. Запустить приложение

Основной вариант:

```bash
streamlit run app.py
```

Если `streamlit` не находится в `PATH`, используйте:

```bash
python -m streamlit run app.py
```

## Что происходит при первом запуске

При старте приложение автоматически:

1. создаёт `database/edurisk.db`;
2. создаёт demo users;
3. генерирует synthetic dataset;
4. обучает модели;
5. сохраняет predictions, recommendations и alerts.

## Deployment guide

Для локального demo/development-сценария достаточно:

1. установить зависимости;
2. запустить `streamlit run app.py`;
3. использовать demo-аккаунты.

Для дальнейшего развития в production:

- вынести секреты и конфигурацию в `.env`;
- перейти на Postgres вместо SQLite;
- добавить reverse proxy;
- подключить централизованное логирование;
- хранить модельные артефакты отдельно;
- реализовать audit trail и password reset.

## Практическая польза

EduRisk AI можно использовать для:

- раннего выявления студентов группы риска;
- планирования адресной академической поддержки;
- приоритизации работы преподавателей и кураторов;
- снижения риска отчисления;
- мониторинга вовлечённости;
- поддержки деканата и учебного офиса в принятии решений.

## Ограничения MVP

- используются только синтетические данные;
- временная динамика студента имитируется;
- workflow ориентирован на demo/pilot формат;
- для продакшена нужны реальная интеграция с LMS/SIS и расширенная политика безопасности.

## Перспективы развития

- интеграция с реальной LMS;
- weekly tracking и динамика риска;
- уведомления по email/Telegram;
- отдельные рабочие пространства куратора, преподавателя и деканата;
- SHAP/LIME;
- экспорт отчётов;
- контейнеризация и cloud deployment.
