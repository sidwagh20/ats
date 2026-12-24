"""Structured data shared by the parser, matcher, and optimizer."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator

MatchStatus = Literal["exact", "equivalent", "related", "missing"]


class Contact(BaseModel):
    phone: str = ""
    email: str = ""
    linkedin_url: str = ""
    linkedin_label: str = "LinkedIn"
    portfolio_url: str = ""
    portfolio_label: str = "Portfolio"
    location: str = ""


class SkillCategory(BaseModel):
    category: str
    groups: list[list[str]]


class Job(BaseModel):
    company: str
    dates: str
    title: str
    location: str
    bullets: list[str]


class Education(BaseModel):
    school: str
    dates: str
    degree: str
    location: str


class UserSkill(BaseModel):
    category: str
    name: str
    evidence: str = "Added manually by the user."
    verification_status: str = "user_added"


class Profile(BaseModel):
    name: str
    contact: Contact
    skills: list[SkillCategory]
    experience: list[Job]
    education: list[Education]
    certifications: list[str] = Field(default_factory=list)
    projects: list[str] = Field(default_factory=list)
    user_skills: list[UserSkill] = Field(default_factory=list)


class EvidenceItem(BaseModel):
    skill: str
    section: str
    evidence: str
    confidence: float
    verification_status: str
    notes: str = ""


class JDAnalysis(BaseModel):
    company_name: Optional[str] = None
    job_title: Optional[str] = None
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    responsibilities: list[str] = Field(default_factory=list)
    tools_and_technologies: list[str] = Field(default_factory=list)
    experience_requirements: list[str] = Field(default_factory=list)
    education_requirements: list[str] = Field(default_factory=list)
    ats_keywords: list[str] = Field(default_factory=list)
    domain_terms: list[str] = Field(default_factory=list)
    mandatory_requirements: list[str] = Field(default_factory=list)
    optional_requirements: list[str] = Field(default_factory=list)
    parser_notes: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def coerce_fields(cls, data):
        if not isinstance(data, dict):
            return data
        list_fields = {
            "required_skills",
            "preferred_skills",
            "responsibilities",
            "tools_and_technologies",
            "experience_requirements",
            "education_requirements",
            "ats_keywords",
            "domain_terms",
            "mandatory_requirements",
            "optional_requirements",
            "parser_notes",
        }
        cleaned = dict(data)
        for key in list_fields:
            value = cleaned.get(key)
            if value is None:
                cleaned[key] = []
            elif isinstance(value, str):
                cleaned[key] = [value] if value.strip() else []
            elif isinstance(value, list):
                cleaned[key] = [str(item).strip() for item in value if str(item).strip()]
        for key in ("company_name", "job_title"):
            value = cleaned.get(key)
            if value is None:
                continue
            text = str(value).strip()
            if text.lower() in {"", "null", "none", "n/a", "unknown", "not specified"}:
                cleaned[key] = None
            else:
                cleaned[key] = text
        return cleaned


class RequirementMatch(BaseModel):
    requirement: str
    status: MatchStatus
    score: float
    evidence: str
    counts_as_met: bool


class ScoreBreakdown(BaseModel):
    score: float
    weights_used: dict[str, float]
    components: dict[str, float]
    required_skills: list[RequirementMatch]
    preferred_skills: list[RequirementMatch]
    tools: list[RequirementMatch]
    responsibilities: list[RequirementMatch]
    mandatory: list[RequirementMatch]
    missing_mandatory: list[str]
    keyword_coverage: dict
    methodology: str


class ChangeEntry(BaseModel):
    kind: str
    company: str = ""
    original: str = ""
    updated: str = ""
    reason: str = ""
    jd_requirement: str = ""
    keywords_added: list[str] = Field(default_factory=list)
    keywords_removed: list[str] = Field(default_factory=list)
    supported_by_master_profile: bool = True
    confidence: float = 0.0
    omitted: bool = False
