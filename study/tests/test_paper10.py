"""Ten-seed study design and aggregation checks using synthetic fixtures."""
import csv, tempfile, unittest, sys, shutil, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import study_common as c
import scope
import study_export as x
import reference_catalog as catalog

class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan=c.read_plan()
        cls.p,cls.f=x.reference_plans(x.B)
    def test_exact_scope(self):
        self.assertEqual(len(self.plan["tasks"]),301)
        self.assertEqual(len(scope.target_grid()),580)
        self.assertEqual(len({scope.key(t) for t in self.plan["tasks"]}),301)
        self.assertEqual(len({t["input_id"] for t in self.plan["tasks"]}),69)
    def test_reference_and_study_cells_are_disjoint(self):
        self.assertFalse(set(scope.GRID)&{scope.key(t) for t in self.p["tasks"]+self.f["tasks"]})
    def test_nominal_bandwidth_input_binding(self):
        records=catalog.load_catalog(x.B)["nominal_bandwidth_mapping"]["inputs"]
        self.assertEqual({r["seed"] for r in records},set(range(104,111)))
        for row in records:
            a=row["analysis_input_binding"]["matched_inputs"];b=row["source_input_binding"]["matched_inputs"]
            self.assertEqual({k:v for k,v in a.items() if k!="physical_config_sha256"},
                             {k:v for k,v in b.items() if k!="physical_config_sha256"})
    def test_reference_catalog_resealed_treatment_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/"reference_results"
            shutil.copytree(x.B,root)
            record=c.read(root/"CATALOG.json")
            cohort=record["cohorts"]["reference"]
            cohort["tasks"][0]["quota_fraction"]=0.123
            cohort["scientific_tasks_sha256"]=catalog.digest(cohort["tasks"])
            record["catalog_sha256"]=catalog.digest({k:v for k,v in record.items() if k!="catalog_sha256"})
            c.write(root/"CATALOG.json",record)
            with self.assertRaisesRegex(ValueError,"Reference catalog identity differs"):
                catalog.load_catalog(root)
    def test_changed_reference_table_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/"reference_results"
            shutil.copytree(x.B,root)
            with (root/"reference_service.csv").open("ab") as stream:
                stream.write(b"\n")
            with self.assertRaisesRegex(ValueError,"Reference table bytes differ"):
                catalog.load_catalog(root)
    def fixture(self, directory):
        # Nonphysical substitution for testing coverage and arithmetic only.
        # Never write task receipts or a result under the real run directory.
        for name in x.TABLES:
            a=x.group(x.B/("reference_"+name),name,self.p)
            b=x.group(x.B/("federation_"+name),name,self.f)
            rows=[]
            for t in self.plan["tasks"]:
                ph,case,seed,arm,delay=scope.key(t)
                if case in scope.BANDWIDTH_CASES:
                    source=b[("core","B60",seed,arm,0.0)]
                elif case=="A0.5":
                    source=a[("core","A0.5",101,arm,0.0)]
                else:
                    source=a[("core",case,seed,"eager" if ph=="support" else arm,0.0)]
                for r in source:
                    rr=dict(r)
                    for k in ("phase","case","seed","arm","stage_overhead_s","input_id","purpose","experiment","value","policy_label","quota_fraction"):
                        if k in rr:rr[k]=t[k]
                    rr["task_id"]=t["id"]
                    rows.append(rr)
            x.write_csv(directory/name,rows)
    def test_merge_gate(self):
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp)
            self.fixture(directory)
            merged,provenance=x.take_merged(directory,self.plan)
            seed,summaries,contrasts=x.summarize(merged)
            self.assertEqual(len(seed),580)
            self.assertEqual(len([r for r in seed if r["evidence_source"]=="run"]),301)
            self.assertEqual(len([r for r in seed if r["evidence_source"]=="nominal_bandwidth"]),42)
            self.assertTrue(all(r["n"]==10 for r in summaries+contrasts))
            export=directory/"exports";export.mkdir()
            with self.assertRaises(ValueError):
                x.build_exports(directory,export,self.plan,{"status":"INCOMPLETE","verified_tasks":300})
            self.assertFalse(list(export.iterdir()))
            # Remove one row to verify table coverage/reconciliation gate.
            rows=c.rows(directory/"service.csv")
            x.write_csv(directory/"service.csv",rows[:-1])
            with self.assertRaises(ValueError):
                m,_=x.take_merged(directory,self.plan)
                x.summarize(m)
    def test_changed_treatment_rejected(self):
        import copy
        p=copy.deepcopy(self.plan)
        p["tasks"][0]["stage_overhead_s"]=.123
        p["plan_sha256"]=c.digest({k:v for k,v in p.items() if k!="plan_sha256"})
        with self.assertRaises(ValueError):c.validate_plan(p)
if __name__=="__main__":unittest.main()
