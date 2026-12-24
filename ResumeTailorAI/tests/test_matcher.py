from src.schemas import JDAnalysis, Profile, Contact, SkillCategory, Job, Education
from src.matcher import Matcher


def make_profile() -> Profile:
    return Profile(
        name="Test User",
        contact=Contact(email="t@t.com"),
        skills=[SkillCategory(category="Languages", groups=[["Python", "SQL", "FastAPI", "Docker"]])],
        experience=[Job(
            company="Acme", dates="2024", title="Data Scientist", location="Pune",
            bullets=["Built Python ETL pipelines with pandas and scikit-learn for churn prediction.",
                     "Deployed Dockerized REST APIs on AWS."],
        )],
        education=[Education(school="MIT", dates="2020", degree="B.Tech Computer Science", location="")],
    )


def make_jd() -> JDAnalysis:
    return JDAnalysis(
        company_name="Acme", job_title="ML Engineer",
        required_skills=["Python", "scikit-learn", "Kubernetes"],
        preferred_skills=["PySpark"],
        responsibilities=["Build and deploy ML models"],
        tools_and_technologies=["Docker", "AWS"],
        education_requirements=["Bachelor degree in Computer Science"],
        ats_keywords=["python", "machine learning", "kubernetes"],
    )


def test_score_is_deterministic_and_bounded():
    s1 = Matcher(make_profile(), make_jd()).score()
    s2 = Matcher(make_profile(), make_jd()).score()
    assert s1.score == s2.score
    assert 0 <= s1.score <= 100
    assert s1.weights_used["required_skills"] == 0.35


def test_python_is_exact_kubernetes_missing():
    score = Matcher(make_profile(), make_jd()).score()
    statuses = {m.requirement: m.status for m in score.required_skills}
    assert statuses["Python"] == "exact"
    assert statuses["Kubernetes"] == "missing"
    assert "Kubernetes" in score.missing_mandatory


def test_keyword_coverage():
    score = Matcher(make_profile(), make_jd()).score()
    assert score.keyword_coverage["covered"] >= 1
    assert "kubernetes" in score.keyword_coverage["missing"]
