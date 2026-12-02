"""Small deterministic controls for the matched H768 recipe experiment."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

from trainer.king_buckets import DEFAULT_MAP, load_map
from trainer.model import NGNN
from trainer.train import apply_recipe, learning_rate, parser
from trainer.ngnp import RECORD_DTYPE, encode_record
from trainer.tests.test_ngnn3 import positions, NGNN3Tests


class RecipeTests(unittest.TestCase):
    def test_layout_and_feature_perspectives(self):
        mapping = load_map('recipe-v2')
        rows = [[0,1,2,3],[4,4,5,5],[6]*4,[6]*4,*[[7]*4 for _ in range(4)]]
        self.assertEqual([list(mapping[r*8:r*8+4]) for r in range(8)],rows)
        for r in range(8):
            self.assertEqual(mapping[r*8:r*8+4],mapping[r*8+4:r*8+8][::-1])
        NGNN3Tests().check_decode('cpu',mapping)

    def test_presets_and_exact_cosine_endpoints(self):
        args = ['--data','unused','--out','unused','--hidden','768','--buckets','8']
        v1 = apply_recipe(parser().parse_args(args+['--recipe','v1']))
        v2 = apply_recipe(parser().parse_args(args+['--recipe','v2']))
        self.assertEqual(load_map(v1.kb_map),DEFAULT_MAP)
        self.assertFalse(v1.king_factorizer)
        self.assertTrue(v2.king_factorizer)
        self.assertEqual(v2.kb_map,'recipe-v2')
        for recipe, tail in ((v1,.1),(v2,.0025)):
            self.assertEqual(learning_rate(recipe,0,101),recipe.lr)
            self.assertEqual(learning_rate(recipe,100,101),recipe.lr*tail)
            self.assertEqual(learning_rate(recipe,50,101),recipe.lr*(1+tail)/2)
        # The added shared tensor consumes no RNG; both models start identically.
        torch.manual_seed(87)
        ordinary=NGNN(16,8,DEFAULT_MAP)
        torch.manual_seed(87)
        factorized=NGNN(16,8,load_map('recipe-v2'),True)
        for name in ('w1','b1','o','ob'):
            torch.testing.assert_close(getattr(ordinary,name),getattr(factorized,name),rtol=0,atol=0)
        self.assertEqual(factorized.w1_shared.count_nonzero().item(),0)

    def test_paused_cosine_resume_is_byte_identical(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            data=root/'small.ngnp'
            np.asarray([encode_record(p,i) for i,p in enumerate(positions()[:8])],dtype=RECORD_DTYPE).tofile(data)
            cmd=[sys.executable,'-m','trainer.train','--data',str(data),'--hidden','16',
                 '--buckets','8','--format','3','--kb-map','recipe-v2','--king-factorizer',
                 '--batch','4','--epochs','3','--min-lr-ratio','.0025','--device','cpu',
                 '--precision','fp32','--threads','2']
            env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
            def run(tail):
                p=subprocess.run(cmd+tail,env=env,text=True,capture_output=True,timeout=45)
                self.assertEqual(p.returncode,0,p.stdout+p.stderr)
            run(['--out',str(root/'full')])
            run(['--out',str(root/'split'),'--stop-after-epoch','1'])
            run(['--out',str(root/'split'),'--resume',str(root/'split/epoch-0001.pt')])
            self.assertEqual((root/'full/epoch-0003.nnue').read_bytes(),(root/'split/epoch-0003.nnue').read_bytes())
            final=torch.load(root/'split/epoch-0003.pt',weights_only=True)
            self.assertEqual(sum(r['positions'] for r in final['history']),24)
            self.assertEqual(final['history'][-1]['lr'],.001*.0025)
            self.assertGreater(final['model']['w1_shared'].abs().sum().item(),0)

    def test_sequence_has_equal_commands_and_fixed_horizon(self):
        path=Path('experiments/1115/nnue-recipev2')
        sys.path.insert(0,str(path.resolve()))
        try:
            spec=importlib.util.spec_from_file_location('recipe_sequence',path/'sequence.py')
            module=importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            plan=json.loads((path/'plan.json').read_text())
            self.assertEqual([n*plan['positions_per_epoch'] for n in plan['milestones']],[7350000000,29400000000])
            with tempfile.TemporaryDirectory() as out:
                plan['out'] = out
                for epoch in plan['milestones']:
                    a=module.training_command(plan,'v1',epoch)
                    b=module.training_command(plan,'v2',epoch)
                    def normalized(command, recipe):
                        result = []
                        for token in command:
                            if token == recipe:
                                token = 'R'
                            elif token.endswith('/'+recipe):
                                token = token[:-len(recipe)]+'R'
                            else:
                                token = token.replace('/'+recipe+'/', '/R/')
                            result.append(token)
                        return result
                    self.assertEqual(normalized(a,'v1'),normalized(b,'v2'))
                    self.assertEqual(a[a.index('--epochs')+1],'40')
                    self.assertEqual('--resume' in a,epoch==40)
                    self.assertNotIn('--warm-start',a)
        finally:
            sys.path.pop(0)


if __name__ == '__main__':
    unittest.main()
