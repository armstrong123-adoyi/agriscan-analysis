from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import os
from dotenv import load_dotenv
from supabase import create_client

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