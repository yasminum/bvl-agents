"""Reportero Linear: cada decision del Portfolio Manager se crea como Issue
auditable con la transcripcion completa del debate. No-op elegante (CSV) si
no hay credenciales. Free tier de Linear: hasta 250 issues activos."""
import json
import os

import requests

MUTATION = """
mutation IssueCreate($input: IssueCreateInput!) {
  issueCreate(input: $input) { success issue { identifier url title } }
}
"""


def report_decision(decision, debate, snapshot, source):
    key = os.getenv("LINEAR_API_KEY")
    team = os.getenv("LINEAR_TEAM_ID")
    if not key or not team:
        print("[linear] sin credenciales: modo CSV (decisiones_auditoria.csv)")
        return None
    body = json.dumps({"snapshot": snapshot, "debate": debate,
                        "decision": decision, "data_source": source},
                       ensure_ascii=False, indent=2)
    payload = {"query": MUTATION,
               "variables": {"input": {
                   "teamId": team,
                   "projectId": os.getenv("LINEAR_PROJECT_ID") or None,
                   "title": f"[BVL] {decision.get('action')} confianza={decision.get('confidence')}",
                   "description": body[:45000]}}}
    r = requests.post("https://api.linear.app/graphql",
                      headers={"Authorization": key,
                               "Content-Type": "application/json"},
                      json=payload, timeout=30)
    r.raise_for_status()
    res = r.json()["data"]["issueCreate"]
    print(f"[linear] Issue {res['issue']['identifier']} -> {res['issue']['url']}")
    return res["issue"]
