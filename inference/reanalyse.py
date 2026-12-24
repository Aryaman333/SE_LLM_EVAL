"""Offline question-level reanalysis of archived survey profiles. Python 3.10+."""
import csv
import math
import re
from collections import Counter
from pathlib import Path
from statistics import mean
from .run_questionnaire import QUESTIONNAIRE
from .astra import OUT

ROOT = Path(__file__).resolve().parents[1]
MULTI = {2, 6, 8}
QUESTIONS = range(1, 13)
PRIMARY = {'GPT-3.5 Turbo':'gpt3.5_profile', 'LLaMA-2 7B':'llama2_profile'}
MODERN = {'GPT-4o':'gpt4o', 'Claude Sonnet 4.6':'claudesonnet', 'LLaMA-3.3 70B':'llama3370b'}
for prompt in ['p4_few', 'p4_zero', 'p5_zero']:
    for name, slug in MODERN.items():
        PRIMARY[name+' '+prompt[:2].upper()+('Z' if prompt=='p4_zero' else '')] = slug+'_'+prompt


def question(text):
    prefix = text.strip().replace('What is you preferred','What is your preferred')[:19]
    q, = [i for i in QUESTIONS if QUESTIONNAIRE[i-1]['question'].startswith(prefix)]
    return q


def human_label(q, text):
    if not text.strip():
        return None
    if text.startswith('Both macOS') and q == 1:
        return (4,)
    if text == 'Leetcode' and q == 2:
        return (5,)
    text = text.replace('‚Äô', "'")
    ids = tuple(i for i, label in enumerate(QUESTIONNAIRE[q-1]['answers'].values(),1)
                if label[:10 if q==2 else 23] in text)
    if not ids or (q not in MULTI and len(ids)!=1):
        raise ValueError((q,text))
    return ids


def load_human():
    counts = {q:Counter() for q in QUESTIONS}
    totals = Counter()
    with (ROOT/'Datasets/survey_responses.csv').open() as src:
        for row in csv.DictReader(src):
            q = question(row['Question'])
            n = int(row['Count'])
            totals[q] += n
            label = human_label(q,row['Option'])
            if label:
                counts[q][label] += n
    if any(totals[q]!=46 for q in QUESTIONS):
        raise ValueError(totals)
    return counts


def load_model(path):
    counts = {q:Counter() for q in QUESTIONS}
    seen = set()
    with path.open() as src:
        for row in csv.DictReader(src):
            q = question(row.get('question') or row['Question'])
            pid = row.get('profile') or row['Profile']
            if (pid,q) in seen:
                raise ValueError('Duplicate profile/question')
            seen.add((pid,q))
            raw = row.get('option_ids',row.get('Option IDs',row.get('Answer','')))
            ids = tuple(sorted(set(map(int,re.findall(r'option_(\d+)',raw)))))
            if not ids or min(ids)<1 or max(ids)>len(QUESTIONNAIRE[q-1]['answers']):
                raise ValueError((path,q,raw))
            counts[q][ids] += 1
    if len({pid for pid,q in seen})!=10 or len(seen)!=120:
        raise ValueError(f'Incomplete panel {path}')
    return counts


def entropy(counts):
    n = sum(counts.values())
    return 0.0-sum(c/n*math.log2(c/n) for c in counts.values() if c)


def matched(counts, size=10):
    """Exact expected plug-in entropy under sampling without replacement."""
    n = sum(counts.values())
    return sum(-k/size*math.log2(k/size)*math.comb(c,k)*math.comb(n-c,size-k)
               for c in counts.values() for k in range(1,size+1))/math.comb(n,size)


def sampling_tv(counts, size=10):
    """Expected TV of a size-m human subsample against its parent histogram."""
    n = sum(counts.values())
    return sum(abs(k/size-c/n)*math.comb(c,k)*math.comb(n-c,size-k)
               for c in counts.values() for k in range(size+1))/(2*math.comb(n,size))


def agreement(counts):
    n = sum(counts.values())
    return sum(c*(c-1) for c in counts.values())/(n*(n-1))


def distances(a,b):
    p = Counter({k:v/sum(a.values()) for k,v in a.items()})
    r = Counter({k:v/sum(b.values()) for k,v in b.items()})
    tv = sum(abs(p[k]-r[k]) for k in p.keys()|r.keys())/2
    return tv, entropy(p+r)-(entropy(p)+entropy(r))/2


def option_gap(a, b, q):
    """Mean absolute difference in option inclusion probabilities."""
    def rate(counts, option):
        return sum(n for ids,n in counts.items() if option in ids)/sum(counts.values())
    return mean(abs(rate(a,i)-rate(b,i))
                for i in range(1,len(QUESTIONNAIRE[q-1]['answers'])+1))


def analyse(name, panel, humans):
    for q,c in panel.items():
        h = humans[q]
        valid = Counter({k:v for k,v in c.items() if q in MULTI or len(k)==1})
        invalid = sum(c.values())-sum(valid.values())
        strict = valid.copy()
        if invalid:
            strict['invalid'] = invalid
        tv,js = distances(strict,h)
        yield dict(model=name,q=q,n=sum(c.values()),invalid=invalid,
                   entropy=entropy(c),matched=matched(c),agreement=agreement(c),
                   tv=tv,js=js,option_gap=option_gap(c,h,q),sampling_tv=sampling_tv(h),
                   valid_tv=distances(valid,h)[0] if valid else None,
                   counts=';'.join('+'.join(map(str,k))+':'+str(v) for k,v in sorted(c.items())))


def save(name,rows):
    with (ROOT/'results'/name).open('w',newline='') as dest:
        writer = csv.DictWriter(dest,rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k:round(v,6) if isinstance(v,float) else v for k,v in row.items()})


def main():
    humans = load_human()
    panels = {'Human':humans}
    for name, slug in PRIMARY.items():
        panels[name] = load_model(ROOT/'LLM_Responses'/(slug+'_responses.csv'))
    if OUT.exists():
        panels['GPT-6.3 Astra P4'] = load_model(OUT)
    summary, details = [], []
    for name,panel in panels.items():
        rows = list(analyse(name,panel,humans))
        details.extend(rows)
        avg = {k:mean(r[k] for r in rows) for k in
               ['entropy','matched','agreement','tv','js','sampling_tv']}
        loo = [mean(r['tv'] for r in rows if r['q']!=q) for q in QUESTIONS]
        summary.append(dict(model=name,invalid=sum(r['invalid'] for r in rows),
                            **avg,
                            multi_gap=mean(r['option_gap'] for r in rows if r['q'] in MULTI),
                            valid_questions=sum(r['valid_tv'] is not None for r in rows),
                            conditional_tv=mean(r['valid_tv'] for r in rows if r['valid_tv'] is not None),
                            multi_tv=mean(r["tv"] for r in rows if r["q"] in MULTI),no_q1=loo[0],loo_min=min(loo),loo_max=max(loo),
                            lower_H=sum(r['entropy']+1e-10<matched(humans[r['q']]) for r in rows)))
    save('survey_items.csv',details)
    save('survey_summary.csv',summary)


if __name__=='__main__':
    main()
