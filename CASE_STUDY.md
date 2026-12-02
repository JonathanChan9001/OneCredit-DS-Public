# Company summaries for supplier vetting

## What a good summary is for this team, and why

### **What the reviewer needs**

The short summary (TLDR) helps a reviewer decide what to check next. It gives the company’s status, what it does, its age, and its main risks. It suggests a next step when the record supports it.

### **What to include**

- **Finances.** Give the financial year and put RM before money amounts. Note missing years, audit warnings, and large changes in profit or cash flow.

- **Court cases.** Say whether the company brought the case or is defending it. Give the status and the amount claimed. Count only cases marked **Pending**. Keep the amount claimed separate from any award.

- **Ownership.** Say who holds the largest share when it matters. Python Reference lists all recorded shareholders.

## What you built

### **Pipeline**

```mermaid
flowchart TD
    source["Company record"]
    source --> qwen["Qwen Baseline"]
    source --> reference["Python Reference"]
    qwen --> summaries["Saved summaries"]
    reference --> summaries
    summaries --> viewer["Viewer"]
    summaries --> evaluator["Python checks and Gemini judge"]
    source -.-> evaluator
    evaluator --> report["Evaluation report"]
```

The evaluation step uses Gemini 3.5 Flash-Lite with a Free Tier key from Google AI Studio.

### **Viewer layout**

```text
+-------------------+----------------------------+--------------------------------------------+
| Companies         | Company record             | Summary                                    |
+-------------------+----------------------------+--------------------------------------------+
| Filter companies  | Company name               | [Generate summary]                         |
| Company list      | Overview & Relationships   | Version               Compare with         |
|                   | Directors & Shareholders   | Qwen Baseline         Python Reference     |
|                   | Financials                 | Summary text          Summary text         |
|                   | Litigation                 | ▸ Gemini evaluation   ▸ Gemini evaluation  |
+-------------------+----------------------------+--------------------------------------------+
```

**Generate summary** appears when you enable generation with both API keys. Saved summaries and Gemini evaluations work without keys.

### **Qwen Baseline**

Qwen 3.8 27B runs on Groq and reads the full record to write the longer summary. For the TLDR, Qwen puts facts from Python in order and suggests a next step. Python checks the 150-word limit before it adds age in whole years. It uses bold for key words and puts RM before money amounts it can identify. The saved ages are as of 3 December 2026. [Generator](generate_summaries.py) · [Qwen Baseline summaries](summaries/qwen-baseline.jsonl)

#### **Prompt changes**

I tried a few versions of the Qwen prompt. In one run, Qwen confused a pending winding-up petition with the **Active** company status for `SYN-000286`. For the TLDR, I then gave Qwen the status and court facts from the record. Python checks that Qwen keeps the exact wording and includes all required facts.

### **Python Reference**

Python builds this version from the company’s JSON record with fixed rules and zero LLM calls. It puts shareholders, financial years, audit opinions, and court cases into a fixed layout. With two or more years, Python compares the first and last in one sentence.

This version serves as a reference for checking Qwen Baseline. Open it under **Compare with** in the viewer. [Python Reference summaries](summaries/python-reference.jsonl)

### **Model settings**

| Model | Settings |
| --- | --- |
| Qwen (`qwen/qwen3.8-27b`) | Temperature 0.2. Thinking off. Limit of 500 output tokens per request. |
| Gemini (`gemini-3.5-flash-lite`) | Low thinking. JSON response with required fields. Limit of 3,000 output tokens per request. |

### **Choosing providers and models**

Reviewers can choose other LLM providers and models. This project uses keys from Groq and Google AI Studio. To switch providers, update the API client, model ID, and key setting in the code.

I use Gemini to judge Qwen’s summaries to reduce the risk of a model favoring its own work. [Study on judge bias](https://arxiv.org/abs/2404.13076)

### **Saved evaluations**

The pipeline saves Gemini’s checks and shows them below each summary in the viewer. It reuses the report when the summary, record, model, and rules match. [Evaluator](evaluate_summaries.py)

### **AI tools I used**

I used OpenAI Codex to read the records, write the code, run checks, and draft this case study.

### **Companies I used**

I chose eight of the 50 made-up companies. [Source records](data/companies.jsonl)

| Company | Why I picked it |
| --- | --- |
| `SYN-000029` | Active company with no court cases. Revenue rose while profit fell. |
| `SYN-000165` | One shareholder owns 98.34%. The company brought a court case that later settled. |
| `SYN-000217` | The FY2023 audit label is **Disclaimer of opinion**. |
| `SYN-000286` | The record skips FY2023. It lists **Active** status and a pending winding-up petition. |
| `SYN-000302` | The record lists no financial years or court cases. |
| `SYN-000476` | Another company owns 100%. Revenue and profit both fell. |
| `SYN-000545` | The record lists **Winding up** status and four pending cases. The audit questions whether the company can stay in business. |
| `SYN-001212` | A case with a claim of RM9,468,400 has status **Judgment entered**. Two employment claims are pending. |

### **Run with Docker Compose**

Start Docker Desktop. Run this command from the assessment folder to open the saved results. It needs no API keys.

```bash
docker compose up -d --wait
```

Open [localhost:8000](http://127.0.0.1:8000). Use `docker compose down` to stop the viewer.

For new summaries, put `GROQ_API_KEY` and `GEMINI_API_KEY` in the ignored `.env` file. Run the following command.

```bash
docker compose run --rm -T app uv run --locked --no-dev --env-file .env python evaluate_summaries.py --generate
```

### **Generate summaries for more companies**

#### **From the viewer**

Keep both API keys in `.env`. Use both Docker files to enable the button.

```bash
docker compose -f docker-compose.yml -f docker-compose.generate.yml up -d --wait
```

Select a company. Click **Generate summary**. The viewer shows both summaries and their Gemini reports when the run ends.

I used **Generate summary** for Jaya Prima Travel (`SYN-000067`), a company outside the original sample. The button saved both summaries and both Gemini reports. Gemini returned zero flags. All three Python checks passed.

#### **From the terminal**

1. Find the company in the viewer and copy its registration number.

2. For one company, add `--company` and its registration number to the Docker pipeline command. For several, add their numbers to `SAMPLE`. [Generator](generate_summaries.py)

3. Run the command. It saves both summaries and checks them with Gemini.

4. Refresh the viewer and select the company. Choose **Python Reference** under **Compare with**.

## How you know whether it's good

### **How Gemini checked each summary**

Each request gave Gemini one summary and the full company record. I asked it to flag wrong claims and important missing facts. I also asked it to name the source fields behind each flag. [Saved evaluation report](evaluations/gemini-flash-lite.jsonl)

### **Free Tier rate limit**

My Free Tier project in Google AI Studio showed a limit of 15 requests per minute for this model. The pipeline starts requests at least seven seconds apart. At that pace, one run starts at most nine requests per minute. [Google’s rate limit guide](https://aistudio.google.com/docs/rate-limits)

### **Gemini results for the original sample**

| Summary version | Gemini reports | Error flags | Missing fact flags |
| --- | ---: | ---: | ---: |
| Qwen Baseline | 8 | 1 | 0 |
| Python Reference | 8 | 0 | 0 |

### **What Gemini caught and missed**

- **What Gemini caught.** The longer summary for `SYN-000545` adds up to five pending cases. The record and TLDR both show four. Gemini missed this on the first run. It caught the error after I gave it counts for each type of case.

- **What Gemini missed.** The summary for `SYN-001212` calls the 2021 winding-up petition the latest. The record lists a later petition, `CASE-2022-3082`, marked **Judgment entered**.

I checked both examples against the records. Python also checked eight ages and 16 counts of pending cases. All 24 checks passed.

### **Evaluation demo**

Open `SYN-000545` in the viewer. Expand **Gemini evaluation** below Qwen Baseline. Match its four case IDs with the rows marked **Pending** in the **Litigation** tab.

Use this command to see the same report in the terminal. Both views work without API keys.

```bash
docker compose run --rm -T app uv run --locked --no-dev python evaluate_summaries.py \
  --version qwen-baseline --company SYN-000545
```

## What you'd do next, and how you'd keep improving it

### **More records and reviewer checks**

1. Test more companies. Ask a second reviewer to check for wrong or missing facts and review the suggested next step.

2. Use filing dates to check the order of court cases. Ask reviewers if they need to know about short-term debts or board changes. Python Reference leaves out the new independent director for `SYN-000286`.

3. Time how long reviewers take to choose a next step from the TLDR. Compare that with the time they take using the full record.
