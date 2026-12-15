# Code for the bachelor thesis "Comparative Evaluation of Machine Learning Algorithms for Explainable Personalized Workout Recommendation"

All paths are relative to this folder. Python 3.13, scikit-learn 1.9, XGBoost 3.4, SHAP 0.52, pandas, NumPy, SciPy, Matplotlib.

Data
- SmartFit: put train-00000-of-00001.parquet (https://huggingface.co/datasets/Tomertg/SmartFit_Dataset) in ./data/
- NHANES: nh_build.py downloads the public CDC files into ./raw/ and builds nhanes_workout.csv and nhanes_relevance.csv
  (1999-2004); `python nh_build.py external` builds the 2005-2006 files (*_ext.csv).

Order of execution
1. sf_robustness.py, sf_figs.py, sf_shap_figs.py, sf_eval2.py   (SmartFit, Sections 3.1-3.4 and 4.1)
2. nh_build.py; nh_build.py external; nh_eda.py               (NHANES datasets, Sections 2.9 and 3.5)
3. nh_experiment.py, nh_improve.py, nh_shap.py, nh_beeswarm.py (Sections 3.6-3.13)
4. nh_eval3.py                                                  (extended measures, tests, external validation)
5. nh_shap_ext.py, proto_eval.py                                (Section 4.4)
6. figs_v7.py, gen_tables.py                                    (figures of Chapters 3-4 and the tables of Appendix 3)

The script that tuned the four models on SmartFit (Tables P3.1 and P3.2) is not included yet.
./results/ holds the saved outputs used in the thesis.
