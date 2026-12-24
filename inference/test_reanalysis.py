import unittest
from itertools import combinations
from collections import Counter
from statistics import mean
from . import reanalyse as a
from .astra import plan


class SurveyTests(unittest.TestCase):
    def test_reference_cases(self):
        x, y = Counter('aa'), Counter('bb')
        self.assertEqual(a.distances(x,y),(1,1))
        self.assertEqual(a.distances(x,x),(0,0))
        self.assertEqual(a.agreement(x),1)
        self.assertEqual(a.entropy(x+y),1)
        self.assertAlmostEqual(a.agreement(x+y),1/3)

    def test_subsamples(self):
        c = Counter('aaabbc')
        samples = list(map(Counter,combinations('aaabbc',3)))
        self.assertAlmostEqual(a.matched(c,3),mean(map(a.entropy,samples)))
        self.assertAlmostEqual(a.sampling_tv(c,3),mean(a.distances(x,c)[0] for x in samples))

    def test_archive(self):
        human = a.load_human()
        self.assertEqual(sum(map(sum,(x.values() for x in human.values()))),551)
        for slug in a.PRIMARY.values():
            panel = a.load_model(a.ROOT/'LLM_Responses'/(slug+'_responses.csv'))
            self.assertEqual(len(panel),12)
            self.assertTrue(all(sum(c.values())==10 for c in panel.values()))

    def test_astra(self):
        jobs = list(plan())
        self.assertEqual(len(jobs),120)
        self.assertEqual(len({(p,q['question']) for p,q,_ in jobs}),120)
        self.assertTrue(all('Example answer' in r['input'] for _,_,r in jobs))

    def test_final_answer_and_metadata(self):
        import csv
        import re
        for slug in list(a.PRIMARY.values())[2:]:
            with (a.ROOT/'LLM_Responses'/(slug+'_responses.csv')).open() as src:
                for row in csv.DictReader(src):
                    final = re.split('(?im)^answer:', row['answer'])[-1]
                    self.assertEqual(set(re.findall(r'option_\d+',final)),
                                     set(row['option_ids'].split(', ')))
                    self.assertEqual(row['shot_type'],slug.split('_')[-1])
                    self.assertEqual(row['prompt_num'],slug.split('_')[1][1])

    def test_partial_overlap(self):
        x, y = Counter({(1,2):10}), Counter({(1,):10})
        self.assertEqual(a.distances(x,y)[0],1)
        self.assertEqual(a.option_gap(x,y,2),0.2)
        self.assertEqual(a.option_gap(x,x,2),0)

    def test_instrument(self):
        self.assertEqual({i for i,r in enumerate(a.QUESTIONNAIRE,1)
                          if 'select all that apply' in r['question'].lower()},a.MULTI)
        self.assertEqual(a.human_label(2,'Books, Online Courses or Certification'),(1,2))
        self.assertIsNone(a.human_label(6,''))

    def test_configuration_files(self):
        import csv
        import json
        for slug in list(a.PRIMARY.values())[2:]:
            root = a.ROOT/'LLM_Responses'
            meta = json.loads((root/(slug+'_metadata.json')).read_text())
            with (root/(slug+'_responses.csv')).open() as src:
                rows = list(csv.DictReader(src))
            self.assertEqual({r['model'] for r in rows},{meta['model']})
            self.assertEqual(len(rows),meta['n_profiles']*meta['n_questions'])
            self.assertEqual(meta['shot_type'],slug.split('_')[-1])
            self.assertEqual(str(meta['prompt_num']),slug.split('_')[1][1])
