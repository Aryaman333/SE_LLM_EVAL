"""Regenerate the manuscript's tabular data from the audited CSVs."""
import csv
from .reanalyse import ROOT


def table(name,rows):
    with (ROOT/'paper'/name).open('w') as out:
        for row in rows:
            print(' & '.join(row)+r' \\',file=out)


def main():
    with (ROOT/'results/survey_summary.csv').open() as src:
        rows = list(csv.DictReader(src))
    def fmt(row,keys):
        return [f'{float(row[k]):.3f}' for k in keys.split()]
    base = rows[1:6]
    table('primary.tex',([r['model'],r['invalid']]+fmt(r,'entropy agreement tv js')+
                         [r['lower_H']] for r in base))
    table('sensitivity.tex',([r['model']]+fmt(r,'no_q1 multi_tv loo_min loo_max')
                             for r in base))
    table('compliance.tex',([r['model'],r['valid_questions']]+fmt(r,'conditional_tv multi_tv multi_gap')
                            for r in base))
    table('prompt.tex',([r['model'],r['invalid']]+fmt(r,'entropy agreement tv js')
                        for r in rows[6:12]))
    with (ROOT/'results/survey_items.csv').open() as src:
        items = {(r['model'],int(r['q'])):r for r in csv.DictReader(src)}
    topics = ['Environment','Learning*','Challenges','Language','Coordination',
              'Staying current*','Deadlines','Social impact*','AI dismissal',
              'New language','Release bug','SaaS bug']
    table('items.tex',([str(q),name]+fmt(items['Human',q],'matched')+
                       [fmt(items[r['model'],q],'entropy')[0] for r in base]
                       for q,name in enumerate(topics,1)))


if __name__ == '__main__':
    main()
