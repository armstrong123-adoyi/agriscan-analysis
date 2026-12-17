from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import os
from dotenv import load_dotenv
from supabase import create_client
from google import genai

load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

supabase = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])
genai_client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])


def load_template_dataframe(template_id: int) -> pd.DataFrame:
    fields = supabase.table("form_fields").select("id, question_text").eq("template_id", template_id).execute().data
    field_map = {f["id"]: f["question_text"] for f in fields}

    responses = supabase.table("survey_responses").select("id").eq("template_id", template_id).execute().data
    response_ids = [r["id"] for r in responses]

    if not response_ids:
        return pd.DataFrame()

    answers = supabase.table("extracted_answers").select("response_id, field_id, corrected_value").in_("response_id", response_ids).execute().data

    rows = {}
    for a in answers:
        rid = a["response_id"]
        question = field_map.get(a["field_id"], f"field_{a['field_id']}")
        if rid not in rows:
            rows[rid] = {}
        rows[rid][question] = a["corrected_value"]

    df = pd.DataFrame.from_dict(rows, orient="index")
    return df


@app.get("/")
def read_root():
    return {"message": "AgriScan analysis server is running"}


@app.get("/preview/{template_id}")
def preview_data(template_id: int):
    df = load_template_dataframe(template_id)
    if df.empty:
        return {"rows": 0, "columns": [], "data": []}
    return {
        "rows": len(df),
        "columns": list(df.columns),
        "data": df.to_dict(orient="records"),
    }


class AnalysisRequest(BaseModel):
    template_id: int
    instruction: str


@app.post("/analyze")
def analyze(req: AnalysisRequest):
    df = load_template_dataframe(req.template_id)
    if df.empty:
        return {"error": "No data found for this template"}

    columns = list(df.columns)

    prompt = f"""
You are a data analyst. You will be given a list of dataset columns and a
student's plain-English analysis request.

Dataset columns:
{columns}

Student's request:
"{req.instruction}"

Write a single Python function named analyze(df) using pandas that performs
this analysis on a DataFrame called df with exactly the columns listed above.

Rules:
- All values in df are strings. Convert to numbers with pd.to_numeric(..., errors="coerce") when needed.
- Return a dictionary with keys "result_table" (a list of records, using
  df.to_dict(orient="records") style) and "result_summary" (a short plain
  English description of the finding).
- Do not fabricate columns that are not listed above.
- If the request cannot be answered with the given columns, return a
  dictionary with only "result_summary" explaining why, and an empty list
  for "result_table".
- Return ONLY the Python function code. No explanation, no markdown fences.
"""

    response = genai_client.models.generate_content(
        model="gemini-3.6-flash",
        contents=prompt,
    )

    code = response.text.replace("```python", "").replace("```", "").strip()

    try:
        local_scope = {}
        exec(code, {"pd": pd}, local_scope)
        result = local_scope["analyze"](df)
    except Exception as e:
        return {
            "instruction": req.instruction,
            "error": str(e),
            "generated_code": code,
        }

    return {
        "instruction": req.instruction,
        "generated_code": code,
        "result": result,
    }