"""Prepare P4 without network access. --execute explicitly enables paid generation."""
import argparse
import csv
import json
import os
import re
import urllib.request
from pathlib import Path
from .run_questionnaire import CUSTOM_PROFILES, QUESTIONNAIRE, build_prompt

MODEL = 'gpt-6.3-astra'
OUT = Path(__file__).resolve().parents[1] / 'LLM_Responses' / 'astra_p4_few_responses.csv'


def plan():
    for pid, profile in enumerate(CUSTOM_PROFILES, 1):
        for item in QUESTIONNAIRE:
            system, user = build_prompt(item['question'], item['answers'], profile, 4, 'few', pid)
            yield pid, item, dict(model=MODEL, instructions=system, input=user, store=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    jobs = list(plan())
    print(MODEL, len(jobs), 'P4 few-shot requests')
    if not args.execute:
        print('Dry run. No API calls.')
        return
    key = os.environ['OPENAI_API_KEY']
    fields = 'profile question answer option_ids model resolved_model response_id created_at'.split()
    previous = []
    if OUT.exists():
        with OUT.open() as src:
            previous = list(csv.DictReader(src))
        if len(previous) > len(jobs) or any(
            (row['profile'], row['question'], row['model']) !=
            (str(pid), item['question'], MODEL) or not row['option_ids']
            for row, (pid, item, _) in zip(previous, jobs)
        ):
            raise ValueError('Invalid checkpoint')
    with OUT.open('a', newline='') as dest:
        writer = csv.DictWriter(dest, fields)
        if dest.tell() == 0:
            writer.writeheader()
        for pid, item, payload in jobs[len(previous):]:
            request = urllib.request.Request('https://api.openai.com/v1/responses',
                json.dumps(payload).encode(), {'Authorization': 'Bearer '+key,
                                               'Content-Type': 'application/json'})
            with urllib.request.urlopen(request, timeout=120) as response:
                result = json.load(response)
            answer = ' '.join(c['text'] for m in result['output'] if m['type']=='message'
                              for c in m['content'] if c['type']=='output_text').strip()
            ids = re.findall(r'\boption_\d+\b', answer)
            if (result['status'] != 'completed' or not ids or
                not set(ids) <= set(item['answers']) or
                not re.fullmatch(r'(?:option_\d+[\s,;]*)+', answer)):
                raise ValueError(f'Inspect response {result["id"]} before resuming')
            writer.writerow(dict(zip(fields, [pid, item['question'], answer, ', '.join(ids),
                MODEL, result['model'], result['id'], result['created_at']])))
            dest.flush()


if __name__ == '__main__':
    main()
