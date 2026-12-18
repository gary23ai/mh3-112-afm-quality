"""Rebuild the paired benchmark from scalar features and operator-held-out observations."""
import csv
from contextlib import redirect_stdout
import gzip
import io
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import numpy as np
from scipy.stats import rankdata
from paired_control import paired_residual
from pairwise_ranker import combine

D = Path(__file__).resolve().parent
A = D / 'records'
K = D.parent


def load(name):
    return json.loads((A/(name+'.json')).read_bytes())


def table(path):
    with open(path, newline='') as fp:
        return list(csv.DictReader(fp))


def sample_tests():
    image = np.random.default_rng(10).normal(size=(80,80))
    value, shift = paired_residual(image, np.roll(image,2,axis=1))
    assert np.isfinite(value) and shift==2
    np.testing.assert_array_equal(combine([0,0], [1,2]), [-1,1])
    for t,r in [(image,image[:,:5]), (image,image*np.nan)]:
        try:
            paired_residual(t,r)
        except ValueError:
            continue
        raise AssertionError('Invalid input accepted')


def rankings():
    # Reuse the fitting scripts without overwriting any local experiment.
    import extract
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        extract.SRC = work/'cache'
        extract.W = work
        import panel_check, rank_audit, mild, blend
        for file in A.glob('*.csv.gz'):
            (work/file.stem).write_bytes(gzip.decompress(file.read_bytes()))
        for file in ['audit.json','overlap.csv']:
            shutil.copyfile(A/file,work/file)
        (work/'v5').mkdir()
        for file in ['v5/paired.csv','scorer_reference.json']:
            shutil.copyfile(K/'reference'/file,work/file)
        with redirect_stdout(io.StringIO()):
            panel_check.main()
            rank_audit.test()
            mild.main()
            blend.main()
        panels = json.loads((work/'panels.json').read_bytes())
        assert panels==load('panels')
        assert len(set(h for _,h in load('audit')['files']))==40
        print('Operator separation:',panels['verified_centers_and_scales'],'normalizations,',
              panels['cross_operator_pairs'],'cross-operator comparisons')
        ranking = json.loads((work/'ranking.json').read_bytes())
        assert sum(x['seven_way'] for x in ranking.values())==40
        for op in ranking:
            ckpt = 'excluding-'+op
            model = json.loads((work/(ckpt+'.json')).read_bytes())
            saved = load(ckpt)
            for key in ['weight','scale','center']:
                np.testing.assert_allclose(model[key],saved[key],atol=1.e-5)
        rows = table(work/'blend.csv')
        assert rows==table(A/'blend.csv') and len(rows)==240
        print('Level / SNR score / learned ranker / blend')
        for level in [1,3,5,6,7,8]:
            matches = [r for r in rows if int(r['level'])==level]
            assert len(set(r['file'] for r in matches))==40
            print(level, *(sum(int(r[name]) for r in matches) for name in ['original','ranker','blend']))


def diagnostics():
    from validate_pair import tests
    observations = load('diagnostics')
    names = {name:i for i,name in enumerate(observations)}
    assert len(names)==40
    op = np.array([n.split('_')[0] for n in names])
    def auc_by_operator(v):
        # Within each scan, position 0 is the control and position 1 the dilation.
        a = []
        for label in sorted(set(op)):
            s = v[op==label]
            n = len(s)
            r = rankdata(s.ravel())
            a.append((r[1::2].sum()-n*(n+1)/2)/(n*n))
        return np.asarray(a)
    matched = np.array([x['matched'] for x in observations.values()])
    controls = table(A/'control_check.csv')
    assert len(controls)==80
    for row in controls:
        score = matched[names[row['file']],int(row['tip_nm'])//5,4]
        np.testing.assert_allclose(score, float(row['paired_residual']), atol=1.e-9)
    expected = load('morph-matched')['0']
    for key,column in [('single',0),('average',4)]:
        by_op = auc_by_operator(-matched[:,:,column])
        np.testing.assert_allclose(by_op, expected[key]['ops'])
        print('Matched', key, 'mean', round(by_op.mean(),6), 'by operator', by_op)
    v = np.array([x['validation'] for x in observations.values()]).reshape(40,len(tests),2,3)
    expected = load('validation')
    blind = []
    for j,(key,*_) in enumerate(tests):
        a = []
        for i,method in enumerate(['opening','paired','unregistered']):
            vals = auc_by_operator(v[:,j,:,i])
            np.testing.assert_allclose(vals, expected[key][method]['ops'])
            a.append(vals)
        if key in ('blindA','blindB','blindC'):
            blind.append(a)
    before, after, direct = np.mean(blind,axis=0)
    dif = after-before
    from itertools import product
    sign_flips = np.array(list(product([-1,1],repeat=4)))@dif/4
    p = np.mean(abs(sign_flips)>=abs(dif.mean())-1.e-8)
    check = load('paired_summary')['blind_average']
    np.testing.assert_allclose([before.mean(),after.mean(),p],
                               [check['reference'],check['new'],check['sign_flip_two_sided']])
    print('Three new draws, forward / registered / unregistered / sign-flip p:',
          np.round([before.mean(),after.mean(),direct.mean(),p],6))


if __name__=='__main__':
    sample_tests()
    rankings()
    diagnostics()

