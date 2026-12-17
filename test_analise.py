"""Regressões numéricas sem executar o pipeline ao importar o script."""
import ast
from pathlib import Path
import re
import tempfile
import unittest

import numpy as np
import pandas as pd
from scipy import special, stats


ROOT = Path(__file__).parent
tree = ast.parse((ROOT / "analise.py").read_text(encoding="utf-8"))
nomes = {"_tex", "salvar_tabela", "mistura_lognormal", "lrt"}
namespace = dict(np=np, pd=pd, special=special, stats=stats, re=re, TEX_HEAD={}, CURTO={})
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in nomes],
                        type_ignores=[]), "analise.py", "exec"), namespace)


class AnaliseTests(unittest.TestCase):
    def test_mistura_recupera_otimo_perdido(self):
        df = pd.read_csv(ROOT / "data/ndt_tests_corrigido.csv")
        x = df.loc[df.client == "client01", "rtt_upload_sec"].to_numpy() * 1000
        ajuste = namespace["mistura_lognormal"]
        ll = ajuste(x)
        self.assertGreater(ll, -1420.27)  # antes: -1678,46 com uma única inicialização
        self.assertAlmostEqual(ll, ajuste(x), places=9)
        with self.assertRaises(RuntimeError):
            ajuste(x, iters=1)
        with self.assertRaises(ValueError):
            ajuste(np.array([0.0, 1.0]))

    def test_tabelas_sao_utf8(self):
        with tempfile.TemporaryDirectory() as pasta:
            namespace["TAB"] = Path(pasta)
            namespace["salvar_tabela"](pd.DataFrame({"ΔAIC": [1.25], "θ": ["μ"]}), "teste")
            for ext in ("md", "tex"):
                texto = (Path(pasta) / f"teste.{ext}").read_bytes().decode("utf-8")
                self.assertIn("ΔAIC", texto)
                self.assertIn("μ", texto)

    def test_lrt_normal_compara_medias_e_e_simetrico(self):
        lrt = namespace["lrt"]
        a, b = np.array([1., 2., 3.]), np.array([2., 3., 4., 5.])
        self.assertAlmostEqual(lrt(a, b, "normal")["W_obs"], lrt(b, a, "normal")["W_obs"])
        self.assertAlmostEqual(lrt(a, np.array([0., 2., 4.]), "normal")["W_obs"], 0.)


if __name__ == "__main__":
    unittest.main()
