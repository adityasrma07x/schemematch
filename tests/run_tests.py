"""Run the tests without pytest:  python tests/run_tests.py"""
import sys, tempfile, pathlib, types
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
sys.modules.setdefault("pytest", types.SimpleNamespace(fixture=lambda *a, **k: (lambda f: f)))
import test_schemematch as t

world = t.world()
for name, fn in [("eligibility_rules", t.test_eligibility_rules),
                 ("recommendations", lambda: t.test_recommendations_only_eligible_and_unenrolled(world)),
                 ("clustering", lambda: t.test_clustering_and_profiles(world)),
                 ("choose_k", t.test_choose_k_in_range),
                 ("pipeline", lambda: t.test_pipeline_outputs(pathlib.Path(tempfile.mkdtemp()), world))]:
    fn(); print("ok  ", name)
