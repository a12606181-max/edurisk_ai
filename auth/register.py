from __future__ import annotations

import streamlit as st

from auth.security import validate_email, validate_password_strength
from src.platform_repository import DEFAULT_INSTITUTION, create_student_account, create_teacher_account, list_teachers

COLLEGE_OPTIONS = [
    "Смоленский колледж Международного юридического института",
    "Колледж Топ Академия",
    "Смоленский колледж телекоммуникаций",
    "Смоленская академия градостроительства и архитектуры",
    "Смоленский базовый медицинский колледж им. К. С. Константиновой",
    "Смоленский автотранспортный колледж им. Е. Г. Трубицына",
    "Моего учебного заведения нет в списке",
]


def render_registration_page() -> None:
    st.markdown("### Регистрация")
    teacher_tab, student_tab = st.tabs(["Преподаватель", "Студент"])

    with teacher_tab:
        with st.form("teacher_register_form", clear_on_submit=False):
            teacher_id = st.text_input("Идентификатор преподавателя")
            full_name = st.text_input("ФИО")
            institution_choice = st.selectbox("Учебное заведение", COLLEGE_OPTIONS, index=0, key="teacher_college")
            st.caption("Если вашего учебного заведения нету в списке, напишите полное название самостоятельно.")
            institution_custom = st.text_input(
                "Полное название учебного заведения",
                value=DEFAULT_INSTITUTION if institution_choice == "Моего учебного заведения нет в списке" else "",
                key="teacher_college_custom",
            )
            managed_group = st.text_input("Группа, за которую вы отвечаете")
            department = st.text_input("Отделение / кафедра")
            subjects = st.text_input("Предметы")
            email = st.text_input("Электронная почта", key="teacher_email")
            password = st.text_input("Пароль", type="password", key="teacher_password")
            submitted = st.form_submit_button("Зарегистрироваться как преподаватель", width="stretch")

            institution_name = _resolve_institution_name(institution_choice, institution_custom)

            if submitted:
                issues = validate_password_strength(password)
                if not validate_email(email):
                    st.error("Введите корректную электронную почту.")
                elif not institution_name.strip() or not managed_group.strip():
                    st.error("Укажите учебное заведение и группу.")
                elif issues:
                    for issue in issues:
                        st.warning(issue)
                else:
                    ok, message = create_teacher_account(
                        {
                            "teacher_id": teacher_id.strip(),
                            "full_name": full_name.strip(),
                            "email": email,
                            "password": password,
                            "department": department.strip() or "Без отдела",
                            "subjects": subjects.strip() or "Не указано",
                            "institution_name": institution_name.strip(),
                            "managed_group": managed_group.strip(),
                        }
                    )
                    (st.success if ok else st.error)(message)
                    if ok:
                        st.session_state["platform_bootstrapped"] = False

    with student_tab:
        teachers_df = list_teachers()
        teacher_options = ["Автоматически определить преподавателя"] + teachers_df.apply(
            lambda row: f"{row['teacher_id']} | {row['full_name']} | {row['institution_name']} | {row['managed_group']}",
            axis=1,
        ).tolist()

        with st.form("student_register_form", clear_on_submit=False):
            student_id = st.text_input("Идентификатор студента")
            full_name = st.text_input("ФИО студента")
            institution_choice = st.selectbox("Учебное заведение", COLLEGE_OPTIONS, index=0, key="student_college")
            st.caption("Если вашего учебного заведения нету в списке, напишите полное название самостоятельно.")
            institution_custom = st.text_input(
                "Полное название учебного заведения",
                value=DEFAULT_INSTITUTION if institution_choice == "Моего учебного заведения нет в списке" else "",
                key="student_college_custom",
            )
            group_name = st.text_input("Группа")
            course = st.selectbox("Курс", [1, 2, 3, 4, 5, 6], index=0)
            selected_teacher = st.selectbox("Преподаватель", teacher_options, index=0)
            email = st.text_input("Электронная почта", key="student_email")
            password = st.text_input("Пароль", type="password", key="student_password")
            submitted = st.form_submit_button("Зарегистрироваться как студент", width="stretch")

            institution_name = _resolve_institution_name(institution_choice, institution_custom)

            if submitted:
                issues = validate_password_strength(password)
                if not validate_email(email):
                    st.error("Введите корректную электронную почту.")
                elif not institution_name.strip() or not group_name.strip():
                    st.error("Укажите учебное заведение и группу.")
                elif issues:
                    for issue in issues:
                        st.warning(issue)
                else:
                    assigned_teacher_id = None
                    if selected_teacher != teacher_options[0]:
                        assigned_teacher_id = selected_teacher.split(" | ")[0]
                    ok, message = create_student_account(
                        {
                            "student_id": student_id.strip(),
                            "full_name": full_name.strip(),
                            "email": email,
                            "password": password,
                            "group_name": group_name.strip(),
                            "institution_name": institution_name.strip(),
                            "course": int(course),
                            "assigned_teacher_id": assigned_teacher_id,
                        }
                    )
                    (st.success if ok else st.error)(message)
                    if ok:
                        st.session_state["platform_bootstrapped"] = False
                        st.info("Если группа и учебное заведение совпадают с профилем преподавателя, связь произойдёт автоматически.")


def _resolve_institution_name(selected_value: str, custom_value: str) -> str:
    if selected_value == "Моего учебного заведения нет в списке":
        return custom_value.strip()
    return selected_value.strip()
