import argparse
import fcntl
import json
import os
import re
import sys
import time
from collections.abc import Collection, Iterable
from datetime import date, datetime
from decimal import Decimal
from http.client import HTTPException, HTTPSConnection
from operator import itemgetter
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, NamedTuple
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "data" / "companies.jsonl"
MODEL = "qwen/qwen3.8-27b"
VERSIONS = ("qwen-baseline", "python-reference")
SAMPLE = (
    "SYN-000029",
    "SYN-000165",
    "SYN-000217",
    "SYN-000286",
    "SYN-000302",
    "SYN-000476",
    "SYN-000545",
    "SYN-001212",
)
QWEN_BASELINE_PROMPT = (
    "Write a brief Markdown summary for a supplier-vetting analyst. "
    "Use only facts from the supplied company record. Cover the business and status, "
    "material ownership or financial facts, and any litigation. Distinguish missing "
    "information from findings. Aim for 120 to 180 words. "
    "Prefix every monetary amount with RM, including share capital, financial figures, and court claims. "
    "Repeat the prefix on both amounts in a range. For example, write RM 4,419,464 or -RM 20,288. "
    "Keep years, percentages, ratios, share counts, and case counts in their own units."
)
SCREENING_PROMPT = (
    "Compose a short Markdown brief for someone deciding what to investigate in supplier vetting. "
    "Copy the overview as the first paragraph. Include every required finding as a dash bullet, one finding per bullet. "
    "Put the most useful findings first. Include at most one optional finding when it adds a useful signal. "
    "If follow-up choices are supplied, end with a separate paragraph beginning '**Follow-up** ' and choose exactly one "
    "of those actions. Give priority to winding-up status or a pending winding-up petition, then audit and cash-flow risks. "
    "Copy the supplied text verbatim, including Markdown. Use no headings or additional claims and stay within 150 words."
)


class SavedSummary(NamedTuple):
    text: str
    as_of: date | None = None


def load_records() -> dict[str, str]:
    return {
        json.loads(line)["registrationNumber"]: line
        for line in DATASET.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def read_summaries(path: Path, registrations: Collection[str] | None = None) -> dict[str, SavedSummary]:
    if not path.exists():
        return {}

    known_registrations = load_records() if registrations is None else registrations
    summaries = {}
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, start=1):
            try:
                row = json.loads(line)
                registration = row["registrationNumber"]
                summary = row["summary"]
                as_of = date.fromisoformat(row["asOf"]) if "asOf" in row else None
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path} has an invalid summary on line {number}.") from error
            if not isinstance(registration, str) or registration not in known_registrations or registration in summaries:
                raise ValueError(f"{path} has an unexpected or duplicate company on line {number}.")
            if not isinstance(summary, str) or not summary.strip():
                raise ValueError(f"{path} has an empty or invalid summary on line {number}.")
            summaries[registration] = SavedSummary(summary, as_of)
    return summaries


def write_jsonl(path: Path, lines: Iterable[str]) -> None:
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
        try:
            for line in lines:
                temporary.write(line + "\n")
            temporary.flush()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def save_summaries(path: Path, summaries: dict[str, SavedSummary]) -> None:
    rows = []
    for registration, summary in summaries.items():
        row = {"registrationNumber": registration, "summary": summary.text}
        if summary.as_of is not None:
            row["asOf"] = summary.as_of.isoformat()
        rows.append(row)
    write_jsonl(path, (json.dumps(row, ensure_ascii=False) for row in rows))


def generate_summary(record: str, prompt: str, api_key: str) -> tuple[str, int, int]:
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": record},
        ],
        "reasoning_effort": "none",
        "temperature": 0.2,
        "max_completion_tokens": 500,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "onecredit-ds-assessment/0.1",
    }
    body = json.dumps(payload).encode("utf-8")
    retries = 0
    while True:
        connection = HTTPSConnection("api.groq.com", timeout=30)
        try:
            connection.request("POST", "/openai/v1/chat/completions", body=body, headers=headers)
            with connection.getresponse() as response:
                if response.status == 200:
                    result = json.load(response)
                    break
                retry_after = response.getheader("Retry-After", "")
                delay = max(1, int(retry_after)) if retry_after.isdecimal() else 10
                if response.status != 429 or retries >= 4 or delay > 60:
                    detail = response.read(500).decode("utf-8", errors="replace").replace(api_key, "[redacted]").strip()
                    raise RuntimeError(f"Groq returned HTTP {response.status}. {detail}")
        finally:
            connection.close()
        print(f"Groq rate limit reached. Retrying in {delay}s.", file=sys.stderr, flush=True)
        time.sleep(delay)
        retries += 1

    choice = result["choices"][0]
    summary = (choice["message"]["content"] or "").strip()
    if result["model"] != MODEL or choice["finish_reason"] != "stop" or not summary:
        raise RuntimeError(f"Expected a complete summary from {MODEL}. Finish reason: {choice['finish_reason']}.")
    usage = result["usage"]
    return summary, usage["prompt_tokens"], usage["completion_tokens"]


def format_audit_opinions(years: list[dict[str, Any]]) -> str:
    if not years:
        return "No audit opinions recorded."
    opinions: dict[str, list[str]] = {}
    for year in years:
        opinion = year["audit"]["opinion"]
        opinions.setdefault(opinion, []).append(f"FY{year['financialYear']}")
    return "\n".join(f"- {', '.join(periods)} recorded **{opinion}**." for opinion, periods in opinions.items())


def format_ringgit(amount: int | float | None, *, places: int = 0) -> str:
    if amount is None:
        return "Not reported"
    sign = "-" if amount < 0 else ""
    return f"{sign}RM{abs(amount):,.{places}f}"


def financial_trend_facts(years: list[dict[str, Any]]) -> dict[str, str]:
    if not years:
        return {"coverage": "no reported fiscal years"}
    if len(years) == 1:
        return {"coverage": "one reported fiscal year"}

    first, last = years[0], years[-1]
    directions = []
    for field in ("revenue", "profitAfterTax"):
        start, end = first["statements"][field], last["statements"][field]
        direction = "was unchanged"
        if end > start:
            direction = "rose"
        elif end < start:
            direction = "fell"
        directions.append(direction)
    facts = {
        "first fiscal year": f"FY{first['financialYear']}",
        "last fiscal year": f"FY{last['financialYear']}",
        "revenue": directions[0],
        "profit after tax": directions[1],
    }
    free_cash_flows = [year["ratiosAndMetrics"]["liquidityAndCashFlow"].get("freeCashFlow") for year in years]
    first_cash_flow, last_cash_flow = free_cash_flows[0], free_cash_flows[-1]
    cash_flow_change = ""
    if first_cash_flow is not None and last_cash_flow is not None:
        if first_cash_flow >= 0 > last_cash_flow:
            cash_flow_change = "turned negative"
        elif first_cash_flow < 0 <= last_cash_flow:
            cash_flow_change = "turned positive" if last_cash_flow > 0 else "recovered to zero"
        elif all(value is not None and value < 0 for value in free_cash_flows):
            cash_flow_change = "stayed negative"
    if cash_flow_change:
        facts["free cash flow"] = f"free cash flow {cash_flow_change}"
    return facts


def render_python_reference(company: dict[str, Any]) -> str:
    years: list[dict[str, Any]] = company["financials"]["years"]
    years.sort(key=itemgetter("financialYear"))
    facts = financial_trend_facts(years)
    if "coverage" in facts:
        takeaway = f"The supplied record has {facts['coverage']}, so a multi-year trend cannot be assessed."
    else:
        revenue, profit = facts["revenue"], facts["profit after tax"]
        if revenue == profit:
            direction = "were unchanged" if revenue == "was unchanged" else revenue
            changes = f"revenue and profit after tax {direction}"
        else:
            changes = f"revenue {revenue} and profit after tax {profit}"
        if "free cash flow" in facts:
            changes += f", while {facts['free cash flow']}"
        takeaway = f"From {facts['first fiscal year']} to {facts['last fiscal year']}, {changes}."
    registration = company["registrationNumber"]
    profile = company["profile"]

    directors = company["relationships"]["directors"]
    managing_directors = [f"**{director['name']}**" for director in directors if director["designation"] == "Managing Director"]
    incorporation_year = date.fromisoformat(profile["incorporationDate"]).year
    overview = (
        f"**{profile['companyName']}** (**{registration}**) has registry status **{profile['status']}**. "
        f"It was incorporated in **{incorporation_year}** and its recorded state is **{profile['state']}**. "
        f"It has share capital of **{format_ringgit(profile['shareCapital'])}**. "
        f"The record describes its business as {profile['natureOfBusiness']}."
    )
    if managing_directors:
        overview += f" The record lists {', '.join(managing_directors)} as **Managing Director**."

    director_roles = {director["name"]: director["designation"] for director in directors}
    shareholders = sorted(company["relationships"]["shareholders"], key=itemgetter("percentage"), reverse=True)
    owner_lines = []
    for shareholder in shareholders:
        name = shareholder["name"]
        role = (
            "Corporate shareholder" if shareholder["type"] == "company" else director_roles.get(name, "Individual shareholder")
        )
        owner_lines.append(f"- **{name}** ({role}) holds **{shareholder['percentage']:g}%**.")
    ownership = "\n".join(owner_lines) or "No shareholders listed."

    year_lines = []
    if years:
        by_year = {year["financialYear"]: year for year in years}
        for period in range(min(by_year), max(by_year) + 1):
            year_lines.append(f"- **FY{period}:**")
            year = by_year.get(period)
            if year is None:
                year_lines.append("  - Financial statements are missing from the supplied record.")
                continue

            statements = year["statements"]
            working_capital = year["ratiosAndMetrics"]["operationalEfficiency"]["netWorkingCapital"]
            free_cash_flow = year["ratiosAndMetrics"]["liquidityAndCashFlow"].get("freeCashFlow")
            year_lines.extend(
                (
                    f"  - Revenue **{format_ringgit(statements['revenue'])}**",
                    f"  - Profit after tax **{format_ringgit(statements['profitAfterTax'])}**",
                    f"  - Operating cash flow **{format_ringgit(statements['operatingCashFlow'])}**",
                    f"  - Free cash flow **{format_ringgit(free_cash_flow)}**",
                    f"  - Net working capital **{format_ringgit(working_capital)}**",
                    f"  - Cash **{format_ringgit(statements.get('cash'))}**, "
                    f"total borrowings **{format_ringgit(statements.get('borrowings'))}**",
                )
            )
    financials = takeaway
    if year_lines:
        financials = "\n".join(year_lines) + "\n\n" + financials
    audits = format_audit_opinions(years)

    cases = company["litigation"]["cases"]
    pending_count = sum(case["status"] == "Pending" for case in cases)
    litigation = f"Total recorded cases **{len(cases)}**, pending **{pending_count}**."
    if cases:
        case_lines = [
            f"- **{case['caseNumber']}:**\n"
            f"  - Type **{case['caseType']}**\n"
            f"  - Court **{case['court']}**\n"
            f"  - Filed **{case['filedOn']}**\n"
            f"  - Company role **{case['role']}**\n"
            f"  - Status **{case['status']}**\n"
            f"  - Claimed amount **{format_ringgit(case['claimAmount'], places=2)}**"
            for case in cases
        ]
        litigation += "\n\n" + "\n".join(case_lines)

    return (
        f"**1. Company Overview**\n{overview}\n\n**2. Ownership**\n{ownership}\n\n"
        f"**3. Financials**\n{financials}\n\n**4. Audit opinions**\n{audits}\n\n**5. Litigation**\n{litigation}"
    )


def screening_evidence(company: dict[str, Any]) -> tuple[str, list[str], list[str], list[str]]:
    profile = company["profile"]
    overview = (
        f"**{profile['companyName']}** is listed as **{profile['status']}**. "
        f"Its stated business is {profile['natureOfBusiness']}."
    )
    required: list[str] = []
    optional: list[str] = []
    follow_ups: list[str] = []
    if profile["status"] == "Winding up":
        follow_ups.append("Confirm the current **winding-up status**.")

    years: list[dict[str, Any]] = company["financials"]["years"]
    years.sort(key=itemgetter("financialYear"))
    trend = financial_trend_facts(years)
    if not years:
        required.append("The supplied record has **no reported fiscal years**.")
        follow_ups.append("Request financial statements before assessing financial performance.")
    else:
        latest = years[-1]
        period = f"**FY{latest['financialYear']}**"
        if len(years) == 1:
            finance = f"Only {period} financial statements are reported."
            follow_ups.append("Request earlier financial statements to assess the trend.")
        else:
            first, last = trend["first fiscal year"], trend["last fiscal year"]
            revenue, profit = trend["revenue"], trend["profit after tax"]
            if revenue == profit:
                change = "were unchanged" if revenue == "was unchanged" else revenue
                movement = f"revenue and profit after tax **{change}**"
            else:
                movement = f"revenue **{revenue}** and profit after tax **{profit}**"
            finance = f"From **{first}** to **{last}**, {movement}."

            reported = {year["financialYear"] for year in years}
            missing = [f"**FY{year}**" for year in range(min(reported), max(reported) + 1) if year not in reported]
            if missing:
                gaps = ", ".join(missing)
                finance += f" The record is missing {gaps}."
                follow_ups.append(f"Request the missing {gaps} financial statements.")
            if profit == "fell":
                follow_ups.append(f"Review the decline in profit after tax through {period}.")

        if "free cash flow" in trend:
            cash_flow_note = trend["free cash flow"]
            finance += f" **{cash_flow_note.capitalize()}**."
            if cash_flow_note.endswith("negative"):
                follow_ups.append("Review the reported years with **negative free cash flow**.")
        working_capital = latest["ratiosAndMetrics"]["operationalEfficiency"]["netWorkingCapital"]
        if working_capital is not None and working_capital < 0:
            finance += f" {period} net working capital was **{format_ringgit(working_capital)}**."
            follow_ups.append(f"Review the negative net working capital in {period}.")
        required.append(finance)

        audit_exceptions = [year for year in years if year["audit"]["opinion"] != "Unqualified"]
        if audit_exceptions:
            required.append(
                " ".join(f"**FY{year['financialYear']}** recorded **{year['audit']['opinion']}**." for year in audit_exceptions)
            )
            follow_ups.append(f"Review the **FY{audit_exceptions[0]['financialYear']}** audit report.")

    cases: list[dict[str, Any]] = company["litigation"]["cases"]
    pending = [case for case in cases if case["status"] == "Pending"]
    judgments = [case for case in cases if case["status"] == "Judgment entered"]
    if not cases:
        required.append("The supplied record has **no court cases**.")
    else:
        case_word = "case" if len(pending) == 1 else "cases"
        court = f"The record shows **{len(pending)} pending {case_word}**."
        petitions = [case for case in pending if case["caseType"] == "Winding-up petition"]
        if pending:
            case = max(petitions or pending, key=itemgetter("claimAmount"))
            amount = format_ringgit(case["claimAmount"], places=2)
            court = (
                f"The record shows **{len(pending)} pending {case_word}**, including **{case['caseNumber']}**, "
                f"a **{case['caseType'].lower()}** case with the company as {case['role']} and **{amount}** claimed."
            )
            follow_ups.append(f"Check the latest status of **{case['caseNumber']}**.")
        elif not judgments:
            court += " " + screening_case(max(cases, key=itemgetter("claimAmount")))
        required.append(court)
        if judgments:
            case = max(judgments, key=itemgetter("claimAmount"))
            required.append(screening_case(case))
            follow_ups.append(f"Review the entered judgment in **{case['caseNumber']}**.")

    largest = max(company["relationships"]["shareholders"], key=itemgetter("percentage"), default=None)
    if largest is not None and largest["percentage"] > 50:
        optional.append(f"**{largest['name']}** holds **{largest['percentage']:g}%** of recorded shares.")
    return overview, required, optional, follow_ups


def screening_case(case: dict[str, Any]) -> str:
    amount = format_ringgit(case["claimAmount"], places=2)
    return (
        f"**{case['caseNumber']}** lists the company as {case['role']} in a **{case['caseType'].lower()}** case "
        f"with status **{case['status']}** and a claimed amount of **{amount}**."
    )


def screening_issue(draft: str, overview: str, required: list[str], optional: list[str], follow_ups: list[str]) -> str:
    lines = [line.strip() for line in draft.splitlines() if line.strip()]
    if not lines or lines[0] != overview:
        return "Copy the supplied overview verbatim as the first paragraph."
    if len(draft.split()) > 150:
        return "Keep the brief within 150 words and omit optional findings if needed."

    findings = lines[1:]
    if follow_ups:
        if not findings or findings[-1] not in [f"**Follow-up** {choice}" for choice in follow_ups]:
            return "Finish with one supplied follow-up, copied verbatim after **Follow-up**."
        findings = findings[:-1]
    if any(not line.startswith("- ") for line in findings):
        return "Use one supplied finding per dash bullet."
    selected = [line[2:] for line in findings]
    if len(set(selected)) != len(selected):
        return "Include each selected finding at most once."
    for bullet in selected:
        if bullet not in required + optional:
            complete = next((fact for fact in required if bullet in fact), None)
            if complete:
                return f"Copy the complete finding, including each sentence, as one bullet: {complete}"
            return "Copy only supplied findings verbatim, including punctuation and Markdown."
    for fact in required:
        if fact not in selected:
            return f"Include this required finding verbatim: {fact}"
    return ""


def generate_screening(record: str, api_key: str) -> tuple[str, int, int]:
    overview, required, optional, follow_ups = screening_evidence(json.loads(record))
    evidence = json.dumps(
        {"overview": overview, "required": required, "optional": optional, "follow_up_choices": follow_ups},
        ensure_ascii=False,
    )
    prompt = SCREENING_PROMPT
    last_issue = ""
    total_input, total_output = 0, 0
    for _ in range(2):
        draft, input_tokens, output_tokens = generate_summary(evidence, prompt, api_key)
        total_input += input_tokens
        total_output += output_tokens
        last_issue = screening_issue(draft, overview, required, optional, follow_ups)
        if not last_issue:
            return draft, total_input, total_output
        prompt = f"{SCREENING_PROMPT} Repair this validation issue: {last_issue}"
    raise RuntimeError(f"Qwen did not return a supported screening brief. {last_issue}")


def label_ringgit_amounts(summary: str, company: dict[str, Any]) -> str:
    source_amounts = {abs(Decimal(company["profile"]["shareCapital"]))}
    source_amounts.update(abs(Decimal(str(case["claimAmount"]))) for case in company["litigation"]["cases"])
    for year in company["financials"]["years"]:
        metrics = year["ratiosAndMetrics"]
        amounts = (
            *year["statements"].values(),
            metrics["profitability"].get("ebitda"),
            metrics["liquidityAndCashFlow"].get("freeCashFlow"),
            metrics["operationalEfficiency"].get("netWorkingCapital"),
        )
        source_amounts.update(abs(Decimal(str(value))) for value in amounts if value is not None)

    summary = re.sub(r"\bMYR(?=[ \t]*(?:\*\*)?[+\u2212-]?\d)", "RM", summary, flags=re.IGNORECASE)
    scale_exponents = {"thousand": 3, "million": 6, "billion": 9}
    figures = re.compile(
        r"(?<![\w.,+\u2212-])(?P<sign>[+\u2212-]?)(?P<value>\d+(?:,\d{3})*(?:\.\d+)?)"
        r"(?:[ \t]+(?P<scale>thousand|million|billion))?(?!\w|[.,-]\d)",
        flags=re.IGNORECASE,
    )
    money_context = re.compile(
        r"\b(?:share capital|revenue|(?:net |gross |operating )?profit(?: after tax)?|cash(?: flow)?|"
        r"(?:total )?(?:assets|liabilities|equity|borrowings)|(?:net )?working capital|claim(?:ed)? amount|claims)"
        r"(?:\s+(?:was|were|is|of|at|stood|from|to|reached|exceeding|increased|decreased|fell|rose|declined))*[\s(:]*$",
        re.IGNORECASE,
    )

    def add_label(match: re.Match[str]) -> str:
        before = summary[max(0, match.start() - 110) : match.start()].replace("*", "")
        after = summary[match.end() : match.end() + 35].replace("*", "")
        if re.search(r"(?:\b(?:RM|USD|SGD|EUR|GBP)|[$€£])\s*[+\u2212-]?\s*$", before, re.IGNORECASE):
            return match[0]
        if re.match(r"\s*-?(?:[%\u00d7]|(?:x|shares?|years?|days?|months?|cases?|times|units?|employees?)\b)", after, re.I):
            return match[0]
        if re.search(
            r"\b(?:number of shares|share count|case count|ratio)\b(?:\s+(?:was|were|is|of|at|stood))*\s*$", before, re.I
        ):
            return match[0]
        value = match["value"]
        scale = match["scale"]
        number = Decimal(value.replace(",", ""))
        exponent = scale_exponents[scale.lower()] if scale else 0
        amount = number.scaleb(exponent)
        tolerance = Decimal("0.5").scaleb(exponent - len(value.partition(".")[2])) if scale else Decimal(0)
        recognizable_amount = bool(scale or "," in value or amount >= 10000)
        source_match = recognizable_amount and any(abs(source - amount) <= tolerance for source in source_amounts)
        if source_match or money_context.search(before):
            sign = match["sign"]
            return f"{sign}RM {match[0][len(sign) :]}"
        return match[0]

    return figures.sub(add_label, summary)


def highlight_baseline(summary: str, company: dict[str, Any]) -> str:
    profile = company["profile"]
    relationships = company["relationships"]
    terms = {
        profile["companyName"],
        profile["state"],
        profile["status"],
        "disclaimer of opinion",
        "free cash flow",
        "going concern",
        "judgment entered",
        "net working capital",
        "pending",
        "winding-up petition",
    }
    terms.update(person["name"] for person in relationships["directors"] + relationships["shareholders"])
    terms.update(year["audit"]["firm"] for year in company["financials"]["years"])
    terms.update(case["caseType"] for case in company["litigation"]["cases"])
    entities = "|".join(re.escape(term) for term in sorted(terms - {""}, key=lambda term: (-len(term), term)))
    identifiers = r"(?:CASE-\d{4}-\d+|SYN-\d+)"
    numbers = r"[+-]?(?:RM\s*|FY\s*)?\d+(?:,\d{3})*(?:\.\d+)?(?:%|\s+(?:million|billion|thousand))?"
    keywords = re.compile(rf"(?<!\w)(?:{entities}|{identifiers}|{numbers})(?!\w)", re.IGNORECASE)
    parts = re.split(r"(^[ \t]*\d+[.)][ \t]+|\*\*[^*\n]+\*\*|`[^`\n]+`)", summary, flags=re.MULTILINE)
    parts[::2] = [keywords.sub(lambda match: f"**{match[0]}**", part) for part in parts[::2]]
    return "".join(parts)


def format_qwen_baseline(company_name: str, tldr: str, narrative: str) -> str:
    first_line, _, rest = narrative.partition("\n")
    title = first_line.strip(" #*").casefold()
    if title == "supplier vetting summary" or title.startswith("supplier vetting summary:"):
        narrative = rest.lstrip("\n")

    first_line, _, rest = narrative.partition("\n")
    if first_line.strip(" #*").casefold() in {"business profile and status", "business status", "company overview"}:
        narrative = rest.lstrip("\n")

    return f"# Supplier vetting summary: {company_name}\n\n**TLDR**\n{tldr}\n\n**Business Profile and Status**\n{narrative}"


def company_age(incorporated: date, as_of: date) -> int:
    if as_of < incorporated:
        raise ValueError("The as-of date must be on or after incorporation.")
    return as_of.year - incorporated.year - ((as_of.month, as_of.day) < (incorporated.month, incorporated.day))


def render_qwen_baseline(company: dict[str, Any], screening: str, original: str, as_of: date) -> str:
    age = company_age(date.fromisoformat(company["profile"]["incorporationDate"]), as_of)
    unit = "year" if age == 1 else "years"
    overview, separator, findings = screening.partition("\n")
    tldr = f"{overview} It is **{age} {unit} old**.{separator}{findings}"
    narrative = highlight_baseline(label_ringgit_amounts(original, company), company)
    return format_qwen_baseline(company["profile"]["companyName"], tldr, narrative)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate summaries for the configured company sample.")
    parser.add_argument("version", choices=VERSIONS)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "summaries", help="Directory for the versioned JSONL file.")
    parser.add_argument("--company", help="Generate only this registration number from the source file.")
    parser.add_argument(
        "--as-of",
        type=date.fromisoformat,
        default=datetime.now(ZoneInfo("Asia/Kuala_Lumpur")).date(),
        help="Date for company age in qwen-baseline, in YYYY-MM-DD format (default: today in Malaysia).",
    )
    args = parser.parse_args(argv)
    records = load_records()
    requested = (args.company,) if args.company else SAMPLE
    for registration in requested:
        if registration not in records:
            parser.error(f"No source record for {registration}.")
    output = args.output_dir / f"{args.version}.jsonl"

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_name(f".{output.name}.lock").open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another run is using {output}.") from None

        summaries = read_summaries(output, records)
        pending = [registration for registration in requested if registration not in summaries]
        if not pending:
            print(f"{output} already contains all {len(requested)} requested summaries.")
            return

        api_key = os.getenv("GROQ_API_KEY", "")
        if args.version != "python-reference" and not api_key:
            raise RuntimeError("Set GROQ_API_KEY in the environment or pass --env-file .env to uv run.")
        for registration in pending:
            record = records[registration]
            if args.version == "qwen-baseline":
                screening, screening_input, screening_output = generate_screening(record, api_key)
                original, baseline_input, baseline_output = generate_summary(record, QWEN_BASELINE_PROMPT, api_key)
                summary = render_qwen_baseline(json.loads(record), screening, original, args.as_of)
                input_tokens, output_tokens = screening_input + baseline_input, screening_output + baseline_output
            else:
                summary = render_python_reference(json.loads(record))
                input_tokens, output_tokens = 0, 0
            summaries[registration] = SavedSummary(summary, args.as_of if args.version == "qwen-baseline" else None)
            save_summaries(output, summaries)
            print(f"{registration} saved ({input_tokens} input, {output_tokens} output tokens).", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (HTTPException, KeyError, OSError, RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from None
