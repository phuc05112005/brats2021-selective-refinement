"""Build all 19 notebooks into their stage folders. Usage: python build_all.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from nbtools import save, ROOT
import nb_a, nb_b, nb_c, nb_d

SPEC = [
    ("01_E0_DATA_AUDIT", "BRATS_E0_Recovery_and_Validation", nb_a.nb01),
    ("03_E1_PREPROCESSING", "BRATS_E1_Preprocessing_Pilot_Validation", nb_a.nb02),
    ("03_E1_PREPROCESSING", "BRATS_E1_Full_Preprocessing", nb_b.nb03),
    ("04_E2_TRAINING_PILOT", "BRATS_E2_Training_Pilot", nb_b.nb04),
    ("05_TN1_COMPONENT_SEARCH", "BRATS_TN1_1_Backbone_Search", nb_c.nb05),
    ("05_TN1_COMPONENT_SEARCH", "BRATS_TN1_2_Context_Search", nb_c.nb06),
    ("05_TN1_COMPONENT_SEARCH", "BRATS_TN1_3_Refinement_Search", nb_c.nb07),
    ("06_TN2_FUSION_MODALITY_UNCERTAINTY", "BRATS_TN2_1_Fusion_Search", nb_c.nb08),
    ("06_TN2_FUSION_MODALITY_UNCERTAINTY", "BRATS_TN2_2_MRI_Modality_Guidance", nb_c.nb09),
    ("06_TN2_FUSION_MODALITY_UNCERTAINTY", "BRATS_TN2_3_Uncertainty_Evaluation", nb_c.nb10),
    ("06_TN2_FUSION_MODALITY_UNCERTAINTY", "BRATS_TN2_4_Selective_Refinement", nb_c.nb11),
    ("07_TN3_BENCHMARK_ABLATION_ROBUSTNESS", "BRATS_TN3_1_Benchmark", nb_d.nb12),
    ("07_TN3_BENCHMARK_ABLATION_ROBUSTNESS", "BRATS_TN3_2_Ablation", nb_d.nb13),
    ("07_TN3_BENCHMARK_ABLATION_ROBUSTNESS", "BRATS_TN3_3_Robustness_and_Missing_Modality", nb_d.nb14),
    ("07_TN3_BENCHMARK_ABLATION_ROBUSTNESS", "BRATS_TN3_4_External_Testing", nb_d.nb15),
    ("07_TN3_BENCHMARK_ABLATION_ROBUSTNESS", "BRATS_TN3_5_Additional_Metrics_and_Compute", nb_d.nb16),
    ("08_TN4_STATISTICAL_STABILITY", "BRATS_TN4_MultiSeed_Statistics", nb_d.nb17),
    ("09_TN5_XAI_ERROR_ANALYSIS", "BRATS_TN5_XAI_and_Error_Analysis", nb_d.nb18),
    ("15_FINAL_DELIVERABLES", "BRATS_Final_Reproducibility_Report", nb_d.nb19),
]

if __name__ == "__main__":
    for i, (folder, name, fn) in enumerate(SPEC, 1):
        p = save(fn(), ROOT / folder / f"{name}.ipynb", name)
        print(f"{i:2d}. {p.relative_to(ROOT)}")
