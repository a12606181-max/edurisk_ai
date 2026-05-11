from __future__ import annotations

import streamlit as st

from src.platform_repository import (
    assign_teacher,
    create_student_account,
    create_teacher_account,
    delete_user,
    get_user_delete_summary,
    list_teachers,
    list_users,
    load_students_dataframe,
    reset_user_password,
    set_user_active_status,
    update_student_directory,
    update_user_account,
)


AUTO_ASSIGNMENT = "__AUTO__"


def _role_label(role: str) -> str:
    return {
        "Admin": "Администратор",
        "Teacher": "Преподаватель",
        "Student": "Студент",
    }.get(str(role), str(role))


def _yes_no(value: object) -> str:
    return "Да" if str(value) in {"1", "True", "true"} else "Нет"


def _teacher_option_map(teachers_df) -> dict[str, str]:
    options = {AUTO_ASSIGNMENT: "Автоматически по учреждению и группе"}
    for _, row in teachers_df.iterrows():
        options[str(row["teacher_id"])] = (
            f"{row['full_name']} ({row['teacher_id']}) • "
            f"{row['institution_name']} • {row['managed_group']}"
        )
    return options


def _student_option_map(students_df) -> dict[str, str]:
    return {
        str(row["student_id"]): f"{row['student_name']} ({row['student_id']})"
        for _, row in students_df.iterrows()
    }


def _render_health_block(users_df, teachers_df, students_df) -> None:
    students_without_teacher = int(
        students_df["assigned_teacher_id"].fillna("").astype(str).str.strip().eq("").sum()
    )
    teachers_without_group = int(
        teachers_df["managed_group"].fillna("").astype(str).str.strip().eq("").sum()
    )
    empty_directory = int(
        students_df["institution_name"].fillna("").astype(str).str.strip().eq("").sum()
        + students_df["group_name"].fillna("").astype(str).str.strip().eq("").sum()
    )
    inactive_users = int((users_df["is_active"].fillna(0).astype(int) == 0).sum())

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Студентов без преподавателя", students_without_teacher)
    col2.metric("Преподавателей без группы", teachers_without_group)
    col3.metric("Пустых учебных полей", empty_directory)
    col4.metric("Неактивных аккаунтов", inactive_users)

    hints: list[str] = []
    if students_without_teacher:
        hints.append("Есть студенты без закреплённого преподавателя.")
    if teachers_without_group:
        hints.append("У части преподавателей не заполнена учебная группа.")
    if empty_directory:
        hints.append("Есть записи с пустым учреждением или группой.")
    if inactive_users:
        hints.append("В системе есть отключённые аккаунты.")
    if hints:
        st.warning(" • ".join(hints))
    else:
        st.success("Критичных проблем в реестре пользователей сейчас не видно.")


def _render_registry(users_df) -> None:
    search = st.text_input("Поиск по ФИО или электронной почте")
    role_filter = st.selectbox("Роль", ["Все", "Администратор", "Преподаватель", "Студент"])
    status_filter = st.selectbox("Статус", ["Все", "Активные", "Неактивные"])

    filtered = users_df.copy()
    if search.strip():
        mask = (
            filtered["full_name"].fillna("").str.contains(search.strip(), case=False, na=False)
            | filtered["email"].fillna("").str.contains(search.strip(), case=False, na=False)
            | filtered["profile_id"].fillna("").astype(str).str.contains(search.strip(), case=False, na=False)
        )
        filtered = filtered.loc[mask]

    if role_filter != "Все":
        role_map = {
            "Администратор": "Admin",
            "Преподаватель": "Teacher",
            "Студент": "Student",
        }
        filtered = filtered.loc[filtered["role"] == role_map[role_filter]]

    if status_filter != "Все":
        target = 1 if status_filter == "Активные" else 0
        filtered = filtered.loc[filtered["is_active"].fillna(0).astype(int) == target]

    display = filtered.rename(
        columns={
            "id": "Идентификатор",
            "role": "Роль",
            "full_name": "ФИО",
            "email": "Электронная почта",
            "is_active": "Активен",
            "profile_id": "Профиль",
            "institution_name": "Учреждение",
            "group_name": "Группа",
            "created_at": "Создан",
        }
    )
    if "Роль" in display.columns:
        display["Роль"] = display["Роль"].map(_role_label)
    if "Активен" in display.columns:
        display["Активен"] = display["Активен"].map(_yes_no)

    st.markdown("### Реестр аккаунтов")
    if display.empty:
        st.info("По выбранным фильтрам пользователей не найдено.")
    else:
        st.dataframe(display, width="stretch", hide_index=True)
        st.download_button(
            "Экспортировать в CSV",
            data=display.to_csv(index=False).encode("utf-8-sig"),
            file_name="users_registry.csv",
            mime="text/csv",
            width="stretch",
        )


def _render_user_card(current_user: dict, users_df, teachers_df, students_df) -> None:
    st.markdown("### Карточка пользователя и доступ")
    options = {int(row["id"]): f"{row['full_name']} ({_role_label(row['role'])})" for _, row in users_df.iterrows()}
    selected_user_id = st.selectbox("Выберите пользователя", list(options.keys()), format_func=options.get)
    selected_user = users_df.loc[users_df["id"] == selected_user_id].iloc[0]

    info_col1, info_col2, info_col3, info_col4 = st.columns(4)
    info_col1.metric("Роль", _role_label(selected_user["role"]))
    info_col2.metric("Профиль", str(selected_user.get("profile_id", "-")))
    info_col3.metric("Активен", _yes_no(selected_user.get("is_active", 0)))
    info_col4.metric("Создан", str(selected_user.get("created_at", ""))[:10])

    st.caption(
        f"Учреждение: {selected_user.get('institution_name', '-')} • "
        f"Группа: {selected_user.get('group_name', '-')}"
    )

    with st.form("edit_user_base_form", clear_on_submit=False):
        full_name = st.text_input("ФИО", value=str(selected_user["full_name"]))
        email = st.text_input("Электронная почта", value=str(selected_user["email"]))
        submitted = st.form_submit_button("Сохранить основные данные", width="stretch")
        if submitted:
            ok, message = update_user_account(int(selected_user_id), full_name, email)
            (st.success if ok else st.error)(message)
            if ok:
                st.rerun()

    if selected_user["role"] == "Teacher":
        teacher_row = teachers_df.loc[teachers_df["teacher_id"] == selected_user["profile_id"]]
        if not teacher_row.empty:
            teacher = teacher_row.iloc[0]
            st.info(
                f"Кафедра/направление: {teacher['department']} • "
                f"Предметы: {teacher['subjects']} • "
                f"Студентов: {int(teacher['students_count'])}"
            )
    elif selected_user["role"] == "Student":
        student_row = students_df.loc[students_df["student_id"] == selected_user["profile_id"]]
        if not student_row.empty:
            student = student_row.iloc[0]
            st.info(
                f"Курс: {int(student['course'])} • "
                f"Преподаватель: {student.get('teacher_name') or 'не назначен'}"
            )

    access_col1, access_col2 = st.columns(2)
    is_self = int(selected_user_id) == int(current_user["id"])
    toggle_label = "Деактивировать аккаунт" if int(selected_user["is_active"]) == 1 else "Активировать аккаунт"
    if access_col1.button(toggle_label, width="stretch", disabled=is_self):
        ok, message = set_user_active_status(int(selected_user_id), int(selected_user["is_active"]) != 1)
        (st.success if ok else st.error)(message)
        if ok:
            st.rerun()
    if is_self:
        access_col1.caption("Собственный аккаунт отсюда отключать нельзя.")

    with access_col2.form("reset_password_form", clear_on_submit=True):
        new_password = st.text_input("Новый пароль", type="password")
        reset_submitted = st.form_submit_button("Сбросить пароль", width="stretch")
        if reset_submitted:
            ok, message = reset_user_password(int(selected_user_id), new_password)
            (st.success if ok else st.error)(message)


def _render_create_forms(teachers_df) -> None:
    st.markdown("### Создание аккаунтов")
    teacher_tab, student_tab = st.tabs(["Преподаватель", "Студент"])

    with teacher_tab:
        with st.form("create_teacher_form", clear_on_submit=True):
            teacher_id = st.text_input("Идентификатор преподавателя")
            full_name = st.text_input("ФИО преподавателя")
            email = st.text_input("Электронная почта преподавателя")
            password = st.text_input("Пароль", type="password")
            department = st.text_input("Кафедра / направление")
            subjects = st.text_input("Предметы")
            institution_name = st.text_input("Учреждение")
            managed_group = st.text_input("Закреплённая группа")
            submitted = st.form_submit_button("Создать преподавателя", width="stretch")
            if submitted:
                ok, message = create_teacher_account(
                    {
                        "teacher_id": teacher_id.strip(),
                        "full_name": full_name.strip(),
                        "email": email.strip(),
                        "password": password,
                        "department": department.strip(),
                        "subjects": subjects.strip(),
                        "institution_name": institution_name.strip(),
                        "managed_group": managed_group.strip(),
                    }
                )
                (st.success if ok else st.error)(message)
                if ok:
                    st.rerun()

    with student_tab:
        teacher_options = _teacher_option_map(teachers_df)
        with st.form("create_student_form", clear_on_submit=True):
            student_id = st.text_input("Идентификатор студента")
            full_name = st.text_input("ФИО студента")
            email = st.text_input("Электронная почта студента")
            password = st.text_input("Пароль", type="password")
            course = st.selectbox("Курс", [1, 2, 3, 4, 5, 6], index=0)
            institution_name = st.text_input("Учреждение")
            group_name = st.text_input("Группа")
            assigned_teacher_id = st.selectbox(
                "Преподаватель",
                list(teacher_options.keys()),
                format_func=teacher_options.get,
            )
            submitted = st.form_submit_button("Создать студента", width="stretch")
            if submitted:
                ok, message = create_student_account(
                    {
                        "student_id": student_id.strip(),
                        "full_name": full_name.strip(),
                        "email": email.strip(),
                        "password": password,
                        "group_name": group_name.strip(),
                        "institution_name": institution_name.strip(),
                        "course": int(course),
                        "assigned_teacher_id": None if assigned_teacher_id == AUTO_ASSIGNMENT else assigned_teacher_id,
                    }
                )
                (st.success if ok else st.error)(message)
                if ok:
                    st.rerun()


def _render_assignment_tab(students_df, teachers_df) -> None:
    st.markdown("### Связь преподаватель-студент")
    if students_df.empty:
        st.info("Нет студентов для назначения.")
        return

    student_options = _student_option_map(students_df)
    teacher_options = _teacher_option_map(teachers_df)
    student_id = st.selectbox("Студент", list(student_options.keys()), format_func=student_options.get)
    teacher_id = st.selectbox("Преподаватель", list(teacher_options.keys()), format_func=teacher_options.get)
    if st.button("Сохранить связь", width="stretch"):
        ok, message = assign_teacher(student_id, None if teacher_id == AUTO_ASSIGNMENT else teacher_id)
        (st.success if ok else st.error)(message)
        if ok:
            st.rerun()


def _render_directory_tab(students_df, teachers_df) -> None:
    st.markdown("### Учреждение, группа и логика назначения")
    if students_df.empty:
        st.info("Нет студентов для редактирования.")
        return

    student_options = _student_option_map(students_df)
    teacher_options = _teacher_option_map(teachers_df)
    student_id = st.selectbox(
        "Студент для изменения данных",
        list(student_options.keys()),
        format_func=student_options.get,
        key="directory_student_select",
    )
    current_row = students_df.loc[students_df["student_id"] == student_id].iloc[0]
    col1, col2 = st.columns(2)
    with col1:
        institution_name = st.text_input("Учреждение", value=str(current_row["institution_name"]))
    with col2:
        group_name = st.text_input("Группа", value=str(current_row["group_name"]))

    teacher_mode = st.radio(
        "Что делать с преподавателем после обновления данных",
        ["Сохранить текущего", "Назначить автоматически", "Выбрать вручную"],
    )
    selected_teacher_id = AUTO_ASSIGNMENT
    if teacher_mode == "Выбрать вручную":
        selected_teacher_id = st.selectbox(
            "Преподаватель вручную",
            [key for key in teacher_options.keys() if key != AUTO_ASSIGNMENT],
            format_func=teacher_options.get,
        )

    if st.button("Обновить данные студента", width="stretch"):
        preserve_existing = teacher_mode == "Сохранить текущего"
        explicit_teacher = None
        if teacher_mode == "Выбрать вручную":
            explicit_teacher = selected_teacher_id
        ok, message = update_student_directory(
            student_id,
            institution_name.strip(),
            group_name.strip(),
            teacher_id=explicit_teacher,
            preserve_existing_teacher=preserve_existing,
        )
        (st.success if ok else st.error)(message)
        if ok:
            st.rerun()


def _render_delete_tab(current_user: dict, users_df) -> None:
    st.markdown("### Безопасное удаление")
    removable = users_df.loc[users_df["id"] != current_user["id"]].copy()
    if removable.empty:
        st.info("Нет пользователей для удаления.")
        return

    options = {int(row["id"]): f"{row['full_name']} ({_role_label(row['role'])})" for _, row in removable.iterrows()}
    user_id = st.selectbox("Пользователь для удаления", list(options.keys()), format_func=options.get)
    summary = get_user_delete_summary(int(user_id))
    if summary is None:
        st.error("Не удалось загрузить данные для удаления.")
        return

    st.warning(
        "Удаление необратимо. Перед подтверждением проверьте, какие данные будут затронуты."
    )
    st.caption(
        f"Роль: {_role_label(summary['role'])} • Профиль: {summary.get('profile_id', '-')} • "
        f"Электронная почта: {summary['email']}"
    )
    if summary["related_counts"]:
        st.dataframe(
            {
                "Связанные данные": list(summary["related_counts"].keys()),
                "Количество": list(summary["related_counts"].values()),
            },
            width="stretch",
            hide_index=True,
        )

    confirmation = st.text_input("Введите УДАЛИТЬ для подтверждения")
    if st.button("Удалить пользователя", width="stretch", disabled=confirmation.strip() != "УДАЛИТЬ"):
        ok, message = delete_user(int(user_id))
        (st.success if ok else st.error)(message)
        if ok:
            st.rerun()


def render_user_management(current_user: dict) -> None:
    users_df = list_users()
    teachers_df = list_teachers()
    students_df = load_students_dataframe()
    active_users = (
        int(users_df["is_active"].fillna(0).astype(int).sum())
        if "is_active" in users_df.columns
        else int(len(users_df))
    )

    st.markdown("## Управление пользователями")
    st.caption(
        "Здесь администратор управляет аккаунтами, доступом, учебными привязками и безопасным удалением записей."
    )

    metric_total, metric_active, metric_teachers, metric_students = st.columns(4)
    metric_total.metric("Всего пользователей", len(users_df))
    metric_active.metric("Активных", active_users)
    metric_teachers.metric("Преподавателей", len(teachers_df))
    metric_students.metric("Студентов", len(students_df))

    _render_health_block(users_df, teachers_df, students_df)
    _render_registry(users_df)

    tabs = st.tabs(
        [
            "Карточка и доступ",
            "Создать пользователя",
            "Связь преподаватель-студент",
            "Учреждение и группа",
            "Удаление",
        ]
    )

    with tabs[0]:
        _render_user_card(current_user, users_df, teachers_df, students_df)
    with tabs[1]:
        _render_create_forms(teachers_df)
    with tabs[2]:
        _render_assignment_tab(students_df, teachers_df)
    with tabs[3]:
        _render_directory_tab(students_df, teachers_df)
    with tabs[4]:
        _render_delete_tab(current_user, users_df)
