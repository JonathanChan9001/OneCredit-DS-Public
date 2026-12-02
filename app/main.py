"""Show source records and saved summaries, with optional local generation."""

import json
import logging
import os
import re
from hashlib import sha256
from http.client import HTTPException as HTTPClientError
from pathlib import Path
from threading import Lock
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, ValidationError
from pydantic.alias_generators import to_camel

from evaluate_summaries import REPORT, Evaluation, evaluation_input
from evaluate_summaries import main as run_pipeline
from generate_summaries import VERSIONS, SavedSummary, load_records, read_summaries

ROOT = Path(__file__).resolve().parent.parent
COMPANIES = ROOT / "data" / "companies.jsonl"
SUMMARIES = ROOT / "summaries"
GENERATION_LOCK = Lock()


class Model(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class FormerName(Model):
    name: str
    changed_on: str


class Profile(Model):
    company_name: str
    status: str
    company_type: str
    incorporation_date: str
    industry: str
    state: str
    nature_of_business: str
    share_capital: int
    former_names: list[FormerName]


class Director(Model):
    name: str
    designation: str
    appointed_on: str


class Shareholder(Model):
    type: Literal["company", "individual"]
    name: str
    percentage: float
    registration_number: str | None = None
    incorporated_in: str | None = None


class Relationships(Model):
    directors: list[Director]
    shareholders: list[Shareholder]


class Audit(Model):
    firm: str
    opinion: str


class FinancialYear(Model):
    financial_year: int
    financial_year_end: str
    audit: Audit
    statements: dict[str, int]
    ratios_and_metrics: dict[str, dict[str, float | None]]


class Financials(Model):
    years: list[FinancialYear]


class Case(Model):
    case_number: str
    role: Literal["plaintiff", "defendant"]
    case_type: str
    court: str
    filed_on: str
    status: str
    claim_amount: float


class Litigation(Model):
    cases: list[Case]


class Company(Model):
    registration_number: str
    profile: Profile
    relationships: Relationships
    financials: Financials
    litigation: Litigation


class CompanyListItem(Model):
    registration_number: str
    company_name: str
    industry: str
    state: str


class SummaryLine(Model):
    registration_number: str
    summary: str


class SummaryVersion(Model):
    summaries: dict[str, str]
    invalid_lines: list[int]


class GenerationRequest(Model):
    registration_number: str


class SummaryEvaluation(Model):
    summary: str
    evaluation: Evaluation | None = None


app = FastAPI(title="Company summaries viewer")


def load_companies() -> list[Company]:
    lines = COMPANIES.read_text(encoding="utf-8").splitlines()
    return [Company.model_validate_json(line) for line in lines if line.strip()]


@app.get("/api/companies")
def list_companies() -> list[CompanyListItem]:
    return [
        CompanyListItem(
            registration_number=c.registration_number,
            company_name=c.profile.company_name,
            industry=c.profile.industry,
            state=c.profile.state,
        )
        for c in load_companies()
    ]


@app.get("/api/companies/{registration_number}")
def get_company(registration_number: str) -> Company:
    for company in load_companies():
        if company.registration_number == registration_number:
            return company
    raise HTTPException(404, f"No company {registration_number}")


@app.get("/api/summaries")
def list_versions() -> list[str]:
    return sorted(p.stem for p in SUMMARIES.glob("*.jsonl"))


@app.get("/api/summaries/{version}")
def get_version(version: str) -> SummaryVersion:
    path = SUMMARIES / f"{version}.jsonl"
    if not re.fullmatch(r"[A-Za-z0-9._-]+", version) or not path.is_file():
        raise HTTPException(404, f"No summaries/{version}.jsonl")
    summaries: dict[str, str] = {}
    invalid_lines: list[int] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = SummaryLine.model_validate_json(line)
        except ValidationError:
            invalid_lines.append(number)
            continue
        summaries[row.registration_number] = row.summary
    return SummaryVersion(summaries=summaries, invalid_lines=invalid_lines)


@app.get("/api/companies/{registration_number}/evaluations")
def get_evaluations(registration_number: str) -> dict[str, SummaryEvaluation]:
    records = load_records()
    if registration_number not in records:
        raise HTTPException(404, f"No company {registration_number}")
    if not REPORT.is_file():
        return {}

    record = json.loads(records[registration_number])
    results = {}
    for line in REPORT.read_text(encoding="utf-8").splitlines():
        try:
            row = Evaluation.model_validate_json(line)
        except ValidationError:
            continue
        version = row.summary_version
        if row.registration_number != registration_number or version not in VERSIONS:
            continue
        try:
            summary = read_summaries(SUMMARIES / f"{version}.jsonl", records).get(registration_number)
            if summary is None:
                continue
            if summary.as_of is None and row.age_as_of is not None:
                summary = SavedSummary(summary.text, row.age_as_of)
            data, _, _ = evaluation_input(version, summary, record)
        except ValueError:
            continue
        matched = row if row.matches(sha256(data.encode()).hexdigest()) else None
        results[version] = SummaryEvaluation(summary=summary.text, evaluation=matched)
    return results


def generation_available(request: Request) -> bool:
    return (
        request.url.hostname in {"localhost", "127.0.0.1", "::1"}
        and os.getenv("ENABLE_SUMMARY_GENERATION") == "1"
        and bool(os.getenv("GROQ_API_KEY"))
        and bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
    )


@app.get("/api/generation")
def generation_status(request: Request) -> dict[str, bool]:
    return {"enabled": generation_available(request)}


@app.post("/api/generation")
def generate_company_summary(request: Request, payload: GenerationRequest) -> dict[str, str]:
    if not generation_available(request):
        raise HTTPException(403, "Start the local viewer with generation enabled and both API keys.")
    if request.headers.get("content-type", "").split(";", 1)[0] != "application/json":
        raise HTTPException(415, "Send a JSON request.")
    origin = request.headers.get("origin")
    if origin is not None and origin != str(request.base_url).rstrip("/"):
        raise HTTPException(403, "Generate summaries from the local viewer.")
    company = get_company(payload.registration_number)
    if not GENERATION_LOCK.acquire(blocking=False):
        raise HTTPException(409, "Another company is being generated. Try again when it finishes.")
    try:
        run_pipeline(["--generate", "--company", company.registration_number])
    except (HTTPClientError, KeyError, OSError, RuntimeError, ValueError) as error:
        logging.getLogger(__name__).warning("Generation failed for %s: %s", company.registration_number, error)
        raise HTTPException(502, "The pipeline stopped before finishing. Retry to resume or check the Docker logs.") from None
    finally:
        GENERATION_LOCK.release()
    return {"registrationNumber": company.registration_number}


app.mount("/", StaticFiles(directory=ROOT / "app" / "static", html=True), name="static")
