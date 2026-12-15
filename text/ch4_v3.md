#INTRO
This chapter reports the results of the experiments described in Chapter 3. Sections 4.1 to 4.4 cover SmartFit: the benchmark, the checks that explain its perfect scores, robustness to label noise, and the SHAP analysis. Sections 4.5 to 4.11 cover NHANES, where the labels describe what real people do: the data, the benchmark and its statistical comparison, the attempts to improve accuracy, the feature tiers, behaviour per class and generalisation. Because the goal of the thesis is to identify the features that drive the recommendations, the explanations on NHANES are analysed in most detail (Sections 4.12 to 4.14), including beeswarm plots and checks of how reliable the explanations are. Section 4.15 compares the two datasets. Table 4.1 lists the experiments. All results come from the scripts in Appendix A, with the random seed fixed at 42 unless stated otherwise.

!TABLE 4.1 | Experiments reported in this chapter
| Section | Dataset | Experiment | Question |
|---|---|---|---|
| 4.1 | SmartFit | Benchmark, full and cold-start feature sets | How do the four algorithms compare? |
| 4.2 | SmartFit | Permutation test, determinism, overlap, single tree, group split | Are the perfect scores caused by leakage or by the data? |
| 4.3 | SmartFit | Label noise at 5% to 30% | How do the algorithms behave with imperfect labels? |
| 4.4 | SmartFit | SHAP bar and beeswarm plots | Which attributes drive the rule? |
| 4.5 | NHANES | Descriptive analysis | What does the real data look like? |
| 4.6 to 4.8 | NHANES | Benchmark, repeated cross-validation, significance tests, improvement attempts | Which algorithm is best, is it better than a non-personalised baseline, and can accuracy be improved? |
| 4.9 to 4.11 | NHANES | Feature tiers, per-class results, learning curve, temporal validation, personalisation | Where does the information come from, and where does personalisation help? |
| 4.12 to 4.14 | NHANES | SHAP (global, beeswarm, dependence, local), stability across retrains and models, domain validation | Which features drive the recommendations, how reliable is this, and is it plausible? |

## 4.1 SmartFit: benchmark results
Table 4.2 gives the hyperparameters selected by cross-validation (search ranges in Table 3.2) and Table 4.3 the test-set results.

!TABLE 4.2 | Selected hyperparameters and cross-validation weighted F1 on SmartFit
| Algorithm | Selected configuration | CV weighted F1 |
|---|---|---|
| k-NN | k = 10, Manhattan distance | 0.9617 |
| Random Forest | 500 trees, no depth limit, minimum 5 samples per split | 0.9883 |
| XGBoost | learning rate 0.3, max depth 6, 100 trees, subsample 0.8, column sample 0.8 | 1.0000 |
| MLP | two hidden layers of 64 units, initial learning rate 0.01, alpha 0.0001 | 1.0000 |

!TABLE 4.3 | SmartFit test-set results (n = 2,000)
| Model | Feature set | Accuracy | Weighted F1 | NDCG@5 | NDCG@10 |
|---|---|---|---|---|---|
| Dummy, uniform | - | 0.0425 | 0.0487 | 0.0704 | 0.1478 |
| Dummy, stratified | - | 0.0745 | 0.0748 | 0.1261 | 0.1967 |
| Dummy, majority class | - | 0.1435 | 0.0360 | 0.1986 | 0.2739 |
| k-NN | full | 0.9720 | 0.9719 | 0.9865 | 0.9875 |
| Random Forest | full | 0.9895 | 0.9894 | 0.9944 | 0.9945 |
| XGBoost | full | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| MLP | full | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| k-NN | cold-start | 0.9915 | 0.9914 | 0.9951 | 0.9959 |
| Random Forest | cold-start | 0.9975 | 0.9975 | 0.9989 | 0.9989 |
| XGBoost | cold-start | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| MLP | cold-start | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

All algorithms are far above every baseline, and XGBoost and MLP make no errors on either feature set. Removing age and the two body measurements improves k-NN (0.9720 to 0.9915) and Random Forest (0.9895 to 0.9975), so the cold-start set is at least as good as the full one. Taken at face value, this would mean that workout recommendation from a registration profile is solved, which Section 4.2 shows is not the case.

## 4.2 SmartFit: validity of the perfect scores
Perfect accuracy can come from data leakage or from a task simple enough to be solved exactly (Kaufman et al., 2012). Table 4.4 summarises the checks from Section 3.8.

!TABLE 4.4 | Validity checks on SmartFit (accuracy on held-out data)
| Model | Real labels | Shuffled training labels | Unseen five-attribute profile | Unseen Goal, Equipment and Injury combination |
|---|---|---|---|---|
| k-NN | 0.9720 | 0.0982 (0.0065) | 0.7251 (0.0448) | 0.5299 (0.0902) |
| Random Forest | 0.9895 | 0.1174 (0.0081) | 0.8674 (0.0311) | 0.5799 (0.0799) |
| XGBoost | 1.0000 | 0.1051 (0.0057) | 1.0000 (0.0000) | 0.7844 (0.0876) |
| MLP | 1.0000 | 0.0731 (0.0031) | 1.0000 (0.0000) | 0.8876 (0.1007) |
!NOTE Mean and standard deviation (in brackets) over five shuffles or five group splits. Group splits use the cold-start feature set.

With shuffled labels, every model falls to between 7.3% and 11.7%, around the stratified baseline (7.5%) and below the majority-class baseline (14.4%). The models perform at chance once the link between profile and label is broken, which, together with training-only preprocessing, rules out leakage (Ojala & Garriga, 2010).

The data themselves are simple. The 10,000 records contain 273 combinations of Goal, Equipment and Injury, and each is linked to exactly one plan; any two of the three attributes leave ambiguous groups (Goal and Injury allow at most 79.6% accuracy, Equipment and Injury 69.3%, Goal and Equipment 42.7%). 97.3% of test records have a five-attribute profile that also occurs in training, and 99.95% a combination of the three relevant attributes. A single decision tree reaches 99.85% accuracy from depth 12 with 41 to 44 leaves, and 100% on the cold-start set with 40 leaves.

The group splits show what the models have learned. When only the irrelevant attributes (Gender and Experience) make a profile new, XGBoost and MLP stay perfect, while k-NN, whose distance weights all attributes equally, drops to 0.725. When the combination of the three relevant attributes is new, all models lose accuracy and vary strongly between splits; MLP keeps 0.888 and XGBoost 0.784, so the rule has some additive structure they can extrapolate. The perfect scores are therefore genuine for this dataset but come from a compact, noise-free rule. SmartFit measures how well an algorithm recovers a clean rule, not how well it recommends workouts to real people.

## 4.3 SmartFit: robustness to label noise
Table 4.5 and Fig. 4.1 show the effect of replacing labels with a random wrong plan in training and test data (Frénay & Verleysen, 2014).

!TABLE 4.5 | Accuracy under label noise, full feature set (mean over five noise draws; standard deviation 0.0015 to 0.013)
| Noise rate | Ceiling | k-NN | Random Forest | XGBoost | MLP |
|---|---|---|---|---|---|
| 0% | 1.000 | 0.9720 | 0.9895 | 1.0000 | 1.0000 |
| 5% | 0.950 | 0.9211 | 0.9393 | 0.9453 | 0.9067 |
| 10% | 0.900 | 0.8701 | 0.8869 | 0.8892 | 0.8084 |
| 20% | 0.800 | 0.7624 | 0.7835 | 0.7746 | 0.6649 |
| 30% | 0.700 | 0.6567 | 0.6790 | 0.6626 | 0.5533 |
| 30%, compared with clean labels | - | 0.9376 | 0.9695 | 0.9459 | 0.7848 |

!FIG figs/fig_sf_noise.png | Fig. 4.1. Accuracy on SmartFit under label noise, against noisy test labels (left) and against the original clean labels (right); error bars show the standard deviation over five noise draws

No model can exceed one minus the noise rate on noisy labels. Random Forest and XGBoost stay close to this ceiling and, compared with the clean labels, still recover 98.2% and 97.1% of the true plans at 20% noise. The MLP, tied with XGBoost on clean data, loses accuracy fastest (0.5533 at 30% noise) and recovers only 82.9% of the true plans at 20% noise: the lightly regularised network fits the noisy labels themselves, as over-parameterised networks are known to do (Zhang et al., 2017). On the cold-start set the models are closer together (at 30% noise 0.6851 for k-NN, 0.6850 for XGBoost, 0.6783 for Random Forest and 0.6512 for MLP), because the irrelevant attributes no longer add noise to the input. The tie on clean data hides a large difference in robustness, in line with the finding that tree-based models tend to outperform neural networks on tabular data (Grinsztajn et al., 2022).

## 4.4 SmartFit: SHAP explainability
SHAP values were computed with TreeExplainer for XGBoost on all 2,000 test records and 24 classes. Injury (mean absolute SHAP value 1.7230), Goal (1.3244) and Equipment (0.9733) account for 94.6% of the total importance, while Weight_kg (0.0676), Height_cm (0.0626), Age (0.0524), Experience (0.0306) and Gender (0.0158) contribute little (Fig. 4.2). These are exactly the three attributes that define the generating rule (Section 4.2), so where the correct answer is known, SHAP recovers it.

!FIG figs/fig_sf_shap_global.png | Fig. 4.2. Global SHAP feature importance on SmartFit (XGBoost, full feature set)

A beeswarm plot shows the same result for a single class (Fig. 4.3). Each point is one test record, its horizontal position is the SHAP value of the feature for that record (in log-odds of the class), and its colour is the feature's encoded value. For the largest plan, "Seated Upper Body Strength & Rowing", the Injury points form two separate clusters: all 287 test users with an ankle injury (code 0, blue) have a SHAP value of +5.40 and all others -6.06, while no other feature moves the prediction by more than about 0.4. The plan is given to every user with an ankle injury and to nobody else, whatever their goal or equipment, which is the injury override expected in Section 3.7. Because the features are categorical, the colours represent category codes and not an order.

!FIG figs/fig_sf_beeswarm.png | Fig. 4.3. SHAP beeswarm plot for the plan "Seated Upper Body Strength & Rowing" on SmartFit (XGBoost)

## 4.5 NHANES: description of the data
The NHANES dataset (Section 3.9) has 7,722 adults and 11 workout categories (Fig. 4.4). Walking & hiking is the primary workout of 44.5%, followed by Aerobics & dance (11.3%), Outdoor recreation (7.4%), Team sports (7.4%), Cycling (6.4%), Cardio machines (6.3%), Strength training (5.0%), Running & jogging (4.8%), Swimming & water (2.7%), Stretching & yoga (2.5%) and Racquet & combat (1.7%). The participants are 50.7% women, with a mean age of 46.3 years (SD 18.4) and a mean BMI of 27.9 (SD 6.0). Most want to lose weight (62.0%), and joint pain (41.9%), low back pain (35.3%), hypertension (26.7%) and arthritis (20.7%) are common.

!FIG figs/fig_nh_class_distribution.png | Fig. 4.4. Distribution of primary workout categories in the NHANES dataset (n = 7,722)

Workout choice varies strongly with age and gender (Fig. 4.5). Among men aged 20 to 39, team sports (25%) are more common than walking (20%) and strength training reaches 12%; among women of the same age, walking (48%) is followed by aerobics & dance (19%). Walking becomes more common with age, reaching 62% of women and 56% of men aged 60 or older, while team sports almost disappear. Women make up 70.0% of those whose main workout is aerobics & dance but only 14.3% of team sports. These patterns agree with an earlier descriptive analysis of the same NHANES activity records (Watson et al., 2016).

!FIG figs/fig_nh_age_gender_heatmap.png | Fig. 4.5. Share of each primary workout by gender and age band in the NHANES dataset

Table 4.6 measures the association of each feature with the target. Every feature except asthma is related to the workout people choose, but the associations are weak: gender has a Cramér's V of 0.350, and no other categorical feature exceeds 0.17. This is the opposite of SmartFit, where three attributes determine the label completely, and it explains why the NHANES results are much lower. Unlike the rejected Gym Members dataset (Section 3.2.1), however, the relationships are statistically clear, which is the situation in which machine learning can be useful.

!TABLE 4.6 | Association between each feature and the primary workout (all p < 0.001 except asthma, p = 0.63)
| Feature | Value | Feature | Value |
|---|---|---|---|
| Gender (V) | 0.350 | Stroke (V) | 0.096 |
| Hypertension (V) | 0.166 | Daily activity level (V) | 0.095 |
| Stooping difficulty (V) | 0.158 | Joint pain (V) | 0.091 |
| Arthritis (V) | 0.156 | Neck pain (V) | 0.089 |
| Weight goal (V) | 0.139 | Activity compared with peers (V) | 0.089 |
| Tried to lose weight (V) | 0.123 | Chronic lung disease (V) | 0.074 |
| Lifting difficulty (V) | 0.121 | Low back pain (V) | 0.065 |
| Walking difficulty (V) | 0.120 | Asthma (V) | 0.032 |
| Any limitation (V) | 0.119 | Age (ε²) | 0.103 |
| Heart condition (V) | 0.118 | Height (ε²) | 0.091 |
| Diabetes (V) | 0.107 | Weight (ε²) | 0.013 |
| - | - | BMI (ε²) | 0.009 |
!NOTE V: Cramér's V for categorical and binary features; ε²: epsilon-squared effect size of the Kruskal-Wallis test for numeric features.

## 4.6 NHANES: benchmark results
Table 4.7 gives the configurations selected on the 6,177 training records (search ranges in Table 3.5) and Table 4.8 the test-set results with 95% bootstrap confidence intervals.

!TABLE 4.7 | Selected hyperparameters and cross-validation weighted F1 on NHANES
| Algorithm | Selected configuration | CV weighted F1 |
|---|---|---|
| k-NN | k = 10, Euclidean distance, uniform weights | 0.3412 |
| Random Forest | 200 trees, no depth limit, minimum 2 samples per split, minimum 1 per leaf | 0.3265 |
| XGBoost | learning rate 0.1, max depth 9, 100 trees, subsample 1.0, column sample 1.0, minimum child weight 5 | 0.3350 |
| MLP | two hidden layers of 64 units, initial learning rate 0.01, alpha 0.0001, early stopping | 0.3245 |
| Logistic regression | C = 10 | 0.3219 |

!TABLE 4.8 | NHANES test-set results, full profile (n = 1,545; 95% bootstrap confidence intervals in brackets)
| Model | Accuracy | Weighted F1 | Macro F1 | Balanced accuracy | Hit rate at 3 | NDCG@5 | NDCG@10 |
|---|---|---|---|---|---|---|---|
| Dummy, stratified | 0.2324 | 0.2304 | 0.0889 | 0.0897 | 0.4097 | 0.4042 | 0.4840 |
| Dummy, majority class | 0.4453 | 0.2744 | 0.0560 | 0.0909 | 0.6324 | 0.6403 | 0.7221 |
| Popularity (age x gender) | 0.4550 [0.431, 0.480] | 0.3170 [0.293, 0.343] | 0.0907 | 0.1408 | 0.7003 [0.678, 0.724] | 0.6755 [0.660, 0.691] | 0.7402 |
| k-NN | 0.4045 [0.380, 0.430] | 0.3322 [0.306, 0.358] | 0.1279 | 0.1343 | 0.6265 [0.602, 0.651] | 0.6198 [0.603, 0.637] | 0.6953 |
| Random Forest | 0.4485 [0.424, 0.473] | 0.3336 [0.306, 0.361] | 0.1196 | 0.1352 | 0.6783 [0.654, 0.702] | 0.6583 [0.643, 0.674] | 0.7306 |
| XGBoost | 0.4472 [0.423, 0.473] | 0.3404 [0.314, 0.368] | 0.1247 | 0.1395 | 0.6809 [0.658, 0.704] | 0.6620 [0.645, 0.678] | 0.7310 |
| MLP | 0.4608 [0.436, 0.485] | 0.3165 [0.291, 0.343] | 0.0911 | 0.1340 | 0.6984 [0.675, 0.722] | 0.6817 [0.665, 0.697] | 0.7464 |
| Logistic regression | 0.4660 [0.442, 0.490] | 0.3244 [0.298, 0.350] | 0.1077 | 0.1370 | 0.7036 [0.682, 0.726] | 0.6855 [0.670, 0.701] | 0.7491 |

The best weighted F1 is 0.3404 (XGBoost) and the best accuracy 0.4660 (logistic regression), against 0.4453 for always recommending walking. Ranking is more encouraging: logistic regression places the primary workout among its top three suggestions for 70.4% of participants. The models form two groups. The tree ensembles and k-NN have the highest weighted and macro F1, because they sometimes predict smaller classes such as Team sports, while logistic regression and the MLP have the highest accuracy and ranking scores, because their probabilities are smoother. The popularity baseline, which only counts workouts per age band and gender, is within the confidence intervals of the best models on every metric, so the comparison needs the repeated tests in Section 4.7.

## 4.7 NHANES: statistical comparison
All models and baselines were evaluated on the same 15 folds of a repeated cross-validation (Table 4.9, Fig. 4.6), and the differences from the popularity baseline were tested with the corrected resampled t-test (Nadeau & Bengio, 2003) (Table 4.10).

!TABLE 4.9 | Repeated cross-validation on NHANES, full profile (mean and standard deviation over 15 folds)
| Model | Accuracy | Weighted F1 | Macro F1 | Hit rate at 3 | NDCG@5 |
|---|---|---|---|---|---|
| Majority class | 0.4455 (0.0001) | 0.2746 (0.0002) | 0.0560 (0.0000) | 0.6327 (0.0006) | 0.6390 (0.0024) |
| Popularity (age x gender) | 0.4562 (0.0053) | 0.3173 (0.0032) | 0.0924 (0.0018) | 0.6959 (0.0080) | 0.6758 (0.0049) |
| k-NN | 0.4085 (0.0077) | 0.3347 (0.0063) | 0.1284 (0.0069) | 0.6342 (0.0116) | 0.6236 (0.0072) |
| Random Forest | 0.4439 (0.0070) | 0.3302 (0.0057) | 0.1168 (0.0074) | 0.6780 (0.0083) | 0.6627 (0.0054) |
| XGBoost | 0.4383 (0.0054) | 0.3347 (0.0038) | 0.1225 (0.0045) | 0.6786 (0.0064) | 0.6635 (0.0041) |
| MLP | 0.4597 (0.0039) | 0.3157 (0.0044) | 0.0941 (0.0044) | 0.6998 (0.0064) | 0.6824 (0.0053) |
| Logistic regression | 0.4622 (0.0046) | 0.3224 (0.0043) | 0.1043 (0.0057) | 0.7053 (0.0067) | 0.6881 (0.0046) |

!FIG figs/fig_nh_rcv.png | Fig. 4.6. Weighted F1 and hit rate at 3 on NHANES across 15 cross-validation folds (mean and standard deviation)

!TABLE 4.10 | Difference from the popularity baseline on repeated cross-validation (corrected resampled t-test, 14 degrees of freedom)
| Model | Accuracy | Weighted F1 | Macro F1 | Hit rate at 3 | NDCG@5 |
|---|---|---|---|---|---|
| k-NN | -0.0477 (p < 0.001) | +0.0174 (p < 0.001) | +0.0360 (p < 0.001) | -0.0617 (p < 0.001) | -0.0522 (p < 0.001) |
| Random Forest | -0.0123 (p < 0.001) | +0.0129 (p < 0.001) | +0.0244 (p < 0.001) | -0.0179 (p < 0.001) | -0.0131 (p < 0.001) |
| XGBoost | -0.0180 (p < 0.001) | +0.0175 (p < 0.001) | +0.0301 (p < 0.001) | -0.0173 (p < 0.001) | -0.0123 (p < 0.001) |
| MLP | +0.0035 (p = 0.13) | -0.0016 (p = 0.56) | +0.0017 (p = 0.48) | +0.0039 (p = 0.32) | +0.0066 (p = 0.029) |
| Logistic regression | +0.0060 (p = 0.052) | +0.0051 (p = 0.067) | +0.0119 (p = 0.002) | +0.0095 (p = 0.024) | +0.0123 (p < 0.001) |

The result is a trade-off rather than a winner. The tree ensembles and k-NN significantly improve weighted F1 (XGBoost by 0.0175) and macro F1 (by 0.0301), but are significantly worse on accuracy and ranking, because their departures from the group's most popular workout are wrong more often than right (Section 4.11). Logistic regression is the only model better than the baseline on both ranking metrics (+0.0095 in hit rate at 3 and +0.0123 in NDCG@5), and the MLP is indistinguishable from it on most metrics. Balanced accuracy goes the other way: the popularity baseline has the highest value of all methods (0.1408 on the test set, 0.1436 in cross-validation), and every model is below it (logistic regression -0.0098, p = 0.001), because the baseline predicts Team sports for every man aged 20 to 39.

A Friedman test over the folds confirms that the five models differ in weighted F1 (chi-squared = 45.12, p < 0.001), although folds are not fully independent (Demšar, 2006). McNemar's test on the test set (McNemar, 1947; Dietterich, 1998) shows that XGBoost is correct on significantly more records than k-NN (138 against 72, p < 0.001) and on fewer than logistic regression (38 against 67, p = 0.006), but does not differ significantly from Random Forest (p = 0.92), the MLP (p = 0.051), the popularity baseline (p = 0.32) or the majority class (p = 0.87). The gains of learned models over a demographic rule are real but small, about one to two percentage points.

## 4.8 NHANES: attempts to improve accuracy
Because the accuracy is modest, five further options were tested on the same 15 folds (Table 4.11): logistic regression tuned for log-loss instead of weighted F1, logistic regression with interaction features (age band by gender and BMI class), XGBoost with shallow trees (depth 2, 200 trees, learning rate 0.05) tuned for log-loss, a soft-voting ensemble of these with Random Forest, and a multi-label logistic regression trained on every workout a person does instead of only the primary one. A further metric, any-hit at 3, gives the share of users for whom at least one of the three suggestions is a workout they actually do.

!TABLE 4.11 | Improvement attempts on NHANES (mean over the same 15 folds)
| Model | Accuracy | Weighted F1 | Hit rate at 3 | NDCG@5 | Any-hit at 3 |
|---|---|---|---|---|---|
| Popularity (age x gender) | 0.4562 | 0.3173 | 0.6959 | 0.6758 | 0.8393 |
| Logistic regression (Table 4.9) | 0.4622 | 0.3224 | 0.7053 | 0.6881 | 0.8471 |
| XGBoost (Table 4.9) | 0.4383 | 0.3347 | 0.6786 | 0.6635 | 0.8298 |
| Logistic regression, log-loss tuned | 0.4625 | 0.3180 | 0.7070 | 0.6890 | 0.8494 |
| Logistic regression with interactions | 0.4636 | 0.3171 | 0.7074 | 0.6887 | 0.8497 |
| XGBoost, shallow trees, log-loss tuned | 0.4620 | 0.3157 | 0.7040 | 0.6870 | 0.8486 |
| Soft-voting ensemble | 0.4624 | 0.3186 | 0.7050 | 0.6864 | 0.8495 |
| Multi-label logistic regression | 0.4579 | 0.3156 | 0.6974 | 0.6855 | 0.8499 |

None of the options improves on the existing models. The ranking-oriented variants reach the same hit rate at 3, NDCG@5 and any-hit at 3 as plain logistic regression (differences within 0.003, none significant), only the multi-label model is slightly worse on hit rate at 3 (-0.008, p = 0.014), and all of them have lower weighted F1 than XGBoost. The ranking-oriented models put at least one workout the user actually does among the three suggestions for about 85% of users, compared with 83.9% for the popularity baseline. Together with the flat learning curve (Section 4.10), this indicates that the limit is the information in the profile and not the algorithm.

## 4.9 NHANES: feature tiers and behaviour per class
Table 4.12 compares the three feature tiers (Fig. 4.7).

!TABLE 4.12 | NHANES test-set results by feature tier (weighted F1 / hit rate at 3)
| Model | T1 Basic | T2 + goals and activity | T3 Full profile |
|---|---|---|---|
| k-NN | 0.3166 / 0.6375 | 0.3444 / 0.6220 | 0.3322 / 0.6265 |
| Random Forest | 0.3152 / 0.6401 | 0.3326 / 0.6576 | 0.3336 / 0.6783 |
| XGBoost | 0.3191 / 0.6738 | 0.3316 / 0.6731 | 0.3404 / 0.6809 |
| MLP | 0.3168 / 0.6848 | 0.3229 / 0.7126 | 0.3165 / 0.6984 |
| Logistic regression | 0.3130 / 0.7055 | 0.3242 / 0.7049 | 0.3244 / 0.7036 |
!NOTE Popularity baseline on the same test set: 0.3170 / 0.7003.

!FIG figs/fig_nh_tiers.png | Fig. 4.7. Weighted F1 and hit rate at 3 by feature tier on the NHANES test set; the dashed line is the popularity baseline

With the basic profile (T1), every model is close to the popularity baseline, because age and gender are the main information in T1 and the baseline already uses both. Adding goals and self-reported activity (T2) gives the clearest gain (k-NN +0.028 in weighted F1, Random Forest +0.017, XGBoost +0.012). Adding health conditions (T3) helps only the tree ensembles slightly; for k-NN, MLP and logistic regression the 14 extra features make no difference or a small loss, because each extra dimension adds noise to distances, as on SmartFit. For the cold-start question, a short form with age, gender, a weight goal, a recent attempt to lose weight and two questions on activity habits captures nearly all the information a profile offers.

Per class, XGBoost predicts Walking & hiking for 79.7% of test participants (recall 0.901, precision 0.504). Team sports is the only other class predicted with some success (F1 0.333), because it is concentrated in young men, and four classes (Cardio machines, Swimming & water, Stretching & yoga, Racquet & combat) are never predicted correctly (Table 4.13, Fig. 4.8). 29% of those who mainly do strength training and 16% of those who mainly run are predicted as Team sports, because these are all workouts of young men. Training Random Forest with class weights (He & Garcia, 2009) raises macro F1 from 0.1196 to 0.1483 and balanced accuracy from 0.1352 to 0.1605, but lowers accuracy from 0.4485 to 0.2699 and hit rate at 3 from 0.6783 to 0.6091 (XGBoost behaves similarly): the profile does not contain enough information to move predictions to the right alternative.

!TABLE 4.13 | Per-class results for XGBoost, full profile (test set)
| Workout | Test records | Precision | Recall | F1 |
|---|---|---|---|---|
| Walking & hiking | 688 | 0.504 | 0.901 | 0.646 |
| Aerobics & dance | 175 | 0.190 | 0.063 | 0.094 |
| Outdoor recreation | 115 | 0.233 | 0.061 | 0.097 |
| Team sports | 114 | 0.304 | 0.368 | 0.333 |
| Cycling | 99 | 0.083 | 0.010 | 0.018 |
| Cardio machines | 97 | 0.000 | 0.000 | 0.000 |
| Strength training | 77 | 0.189 | 0.091 | 0.123 |
| Running & jogging | 74 | 0.115 | 0.041 | 0.060 |
| Swimming & water | 41 | 0.000 | 0.000 | 0.000 |
| Stretching & yoga | 39 | 0.000 | 0.000 | 0.000 |
| Racquet & combat | 26 | 0.000 | 0.000 | 0.000 |

!FIG figs/fig_nh_confusion.png | Fig. 4.8. Confusion matrix for XGBoost on the NHANES test set, normalised by actual class

## 4.10 NHANES: generalisation across sample size and time
The learning curve is almost flat (Fig. 4.9). With 617 training records, Random Forest and logistic regression reach weighted F1 of 0.3296 and 0.3349, practically the same as with all 6,177 records (0.3336 and 0.3244); only XGBoost gains noticeably (0.3214 to 0.3404 in weighted F1, 0.6434 to 0.6809 in hit rate at 3). In the temporal validation (Table 4.14), all models lose up to 0.03 in weighted F1 and hit rate at 3 on the later cycle. XGBoost and k-NN keep the best weighted F1 and logistic regression the best ranking, still above the popularity baseline (0.6887 against 0.6748 in hit rate at 3); Random Forest falls from second to last place on weighted F1, which suggests that its fully grown trees fit patterns specific to the earlier cycles.

!FIG figs/fig_nh_learning_curve.png | Fig. 4.9. Learning curves on NHANES: weighted F1 and hit rate at 3 against the number of training records

!TABLE 4.14 | Temporal validation: trained on 1999-2002, tested on 2003-2004
| Model | Accuracy | Weighted F1 | Macro F1 | Hit rate at 3 | NDCG@5 |
|---|---|---|---|---|---|
| Popularity (age x gender) | 0.4433 | 0.3012 | 0.0940 | 0.6748 | 0.6640 |
| k-NN | 0.3991 | 0.3186 | 0.1269 | 0.6247 | 0.6142 |
| Random Forest | 0.4294 | 0.3090 | 0.1140 | 0.6478 | 0.6487 |
| XGBoost | 0.4255 | 0.3195 | 0.1269 | 0.6599 | 0.6449 |
| MLP | 0.4429 | 0.3093 | 0.1091 | 0.6809 | 0.6650 |
| Logistic regression | 0.4465 | 0.3103 | 0.1110 | 0.6887 | 0.6730 |

## 4.11 NHANES: where personalisation helps
A recommender adds value when it departs from the generic default and is right. Table 4.15 compares each model's first recommendation with the popularity baseline on the test set.

!TABLE 4.15 | Test-set cases where the model's first recommendation differs from the popularity baseline
| Model | Agreement with popularity | Cases of disagreement | Model correct | Popular choice correct | Model's choice done by the person | Popular choice done by the person |
|---|---|---|---|---|---|---|
| k-NN | 71.5% | 440 | 13.4% | 31.1% | 28.4% | 48.6% |
| Random Forest | 82.7% | 267 | 19.9% | 23.6% | 38.6% | 37.1% |
| XGBoost | 81.6% | 285 | 19.6% | 23.9% | 35.4% | 42.1% |
| MLP | 93.1% | 106 | 25.5% | 17.0% | 52.8% | 26.4% |
| Logistic regression | 90.4% | 149 | 26.8% | 15.4% | 49.0% | 28.2% |

k-NN and the tree ensembles depart often (17% to 29% of cases) and are then wrong more often than the popular choice, which explains their lower accuracy and ranking. Logistic regression and the MLP depart only when the profile gives a clearer signal. When logistic regression departs (9.6% of the test set), its recommendation is correct 1.7 times as often as the popular choice (26.8% against 15.4%) and names an activity the person does in 49.0% against 28.2% of cases. The gain is largest for men aged 20 to 39, the group with the most varied choices (top-1 accuracy 28.3% against 23.5%), and zero for women aged 60 or older, where 62% walk (61.9% for both). Personalisation helps the minority of users for whom the group default is wrong.

## 4.12 NHANES: SHAP explainability
SHAP was applied to XGBoost, which has the highest weighted F1 on the test set (Section 4.6) and is a tree model, so TreeExplainer gives exact values (Lundberg et al., 2020). The analysis covers all 1,545 test records and 11 classes.

### 4.12.1 Global importance
Age (mean absolute SHAP value 0.354) and gender (0.312) are the most influential features, followed by height (0.228), BMI (0.181) and weight (0.166) (Fig. 4.10). The goal and activity items come next: activity compared with peers (0.099), tried to lose weight (0.098), daily activity level (0.078) and weight goal (0.055). The 14 health features have the smallest values, led by joint pain (0.051) and arthritis (0.043), with stroke last (0.005). By tier, the five basic features account for 63.3% of the importance, the four goal and activity items for 16.8% and the 14 health features for 19.9%; each goal and activity item is individually more important than any health feature, which matches the tier results in Section 4.9. Height, weight and BMI are related to each other and to gender, and SHAP divides credit among related features, so part of their importance stands for gender and body size in general.

!FIG figs/fig_nh_shap_global.png | Fig. 4.10. Global SHAP feature importance on NHANES (XGBoost, full profile)

### 4.12.2 Beeswarm plots
A global ranking does not show how a feature acts. Fig. 4.11 and Fig. 4.12 show beeswarm plots for four workouts. In each plot, features are ordered by their importance for that workout, each point is one test user, the horizontal position is the SHAP value (how far the feature pushes that user towards the workout, in log-odds, positive to the right), and the colour is the feature's value from blue (low) to red (high). For binary features red means "yes", for gender blue is female and red male, for activity compared with peers blue is "less", purple "more" and red "same", and for weight goal blue is "gain", purple "lose" and red "maintain".

!FIG figs/fig_nh_beeswarm_A.png | Fig. 4.11. SHAP beeswarm plots for a) Walking & hiking and b) Team sports on NHANES (XGBoost, full profile)

Walking & hiking (Fig. 4.11 a) is pushed up by older age, female gender and lower self-rated activity: users aged 60 or older have a mean SHAP value of age of +0.43 against -0.33 for users under 40, and users who consider themselves less active than their peers +0.23 against -0.15 for those who consider themselves more active. Hypertension and a physical limitation push slightly towards walking, while arthritis, joint pain and walking difficulty (-0.12) push away from it.

Team sports (Fig. 4.11 b) shows the strongest single effect in the study. The SHAP value of age ranges from about +1.3 for the youngest users to about -3.5 for the oldest, male gender adds about +0.4 and female gender subtracts about 1.0, and hypertension pushes away (-0.26 on average for users who have it). The model treats team sports as mainly an activity of young men, and it relies on age and gender for this far more than on any other information.

!FIG figs/fig_nh_beeswarm_B.png | Fig. 4.12. SHAP beeswarm plots for a) Running & jogging and b) Strength training on NHANES (XGBoost, full profile)

Running & jogging (Fig. 4.12 a) has the clearest health effects. Older age (-1.00 on average for users aged 60 or older), higher BMI (-0.34 for BMI of 30 or more against +0.22 below 25) and arthritis (-0.45) push away from running, while being more active than peers and having tried to lose weight push towards it. Running is a high-impact activity, and the model has learned that users with joint problems or higher body weight rarely choose it.

Strength training (Fig. 4.12 b) is the only workout for which the goal matters strongly: users who want to gain weight have a mean SHAP value of weight goal of +0.56 against -0.18 for those who want to lose weight, which matches the use of resistance training to build muscle. Male gender (+0.39 against -0.67 for women), younger age and high self-rated activity also push towards strength training, and stooping difficulty and neck pain push away from it. The other categories follow the same logic: aerobics & dance is driven by female gender and attempts to lose weight, and stretching & yoga by female gender, older age and joint and back pain. Age and gender set the general direction, and the goal, activity and health items adjust it for specific workouts.

### 4.12.3 Importance per workout and effect of age
Fig. 4.13 shows the mean absolute SHAP value of the ten most important features for each workout. Team sports has by far the largest values for age (0.90) and gender (0.70); gender leads for Strength training (0.54), Racquet & combat (0.46), Aerobics & dance (0.33) and Outdoor recreation (0.28); age leads for Running & jogging (0.44) and Walking & hiking (0.31); height leads for Cycling (0.37). Having tried to lose weight matters most for Cardio machines (0.19), Running & jogging (0.17) and Strength training (0.14), and weight goal mainly for Strength training (0.19).

!FIG figs/fig_nh_shap_per_class.png | Fig. 4.13. Mean absolute SHAP value per workout category for the ten most important features (XGBoost, NHANES)

The effect of age is not linear (Fig. 4.14). For Team sports its SHAP value is highest at 20, falls steadily, turns negative in the mid-forties and drops again after 75. For Running & jogging it stays slightly positive up to about 55 and then becomes clearly negative. For Walking & hiking it moves from negative in the twenties and thirties to positive from about 50, and for Stretching & yoga it is negative in the early twenties, close to zero through middle age and strongly positive after about 75.

!FIG figs/fig_nh_shap_age.png | Fig. 4.14. SHAP value of age against age for four workout categories (XGBoost, NHANES test set)

### 4.12.4 Local explanations
Fig. 4.15 decomposes three correct recommendations. For a 24-year-old man, Team sports is recommended mainly because of his gender and age, with a probability of only 0.22 and Strength training a close second. For a 30-year-old woman who wants to lose weight, Aerobics & dance is recommended mainly because of her gender and weight, with a probability of 0.36, almost tied with walking (0.34). For a 77-year-old man with arthritis, joint pain and walking difficulty, Walking & hiking is recommended with a probability of 0.54; his age is the largest contribution in favour, while his walking difficulty pushes against walking. Such explanations can be shown to a user in plain terms, but the low and close probabilities also show how uncertain a recommendation from a registration profile is.

!FIG figs/fig_nh_shap_local.png | Fig. 4.15. SHAP contributions for three correct recommendations from the NHANES test set; orange bars push towards the predicted workout, blue bars push away

## 4.13 NHANES: reliability of the explanations
An explanation is only useful if it does not change with every retraining. Table 4.16 compares the feature rankings from XGBoost SHAP, from XGBoost retrained on five bootstrap samples of the training data, from SHAP on Random Forest and on logistic regression (exact linear SHAP), and from permutation importance.

!TABLE 4.16 | Rank of the ten most important features by five explanation methods on NHANES
| Feature | XGBoost SHAP | Range over 5 bootstrap retrains | Random Forest SHAP | Logistic regression SHAP | Permutation importance |
|---|---|---|---|---|---|
| Age | 1 | 1 to 1 | 2 | 2 | 1 |
| Gender | 2 | 2 to 3 | 1 | 1 | 2 |
| Height | 3 | 2 to 3 | 3 | 4 | 4 |
| BMI | 4 | 4 to 4 | 6 | 5 | 7 |
| Weight | 5 | 5 to 5 | 7 | 3 | 5 |
| Activity compared with peers | 6 | 6 to 8 | 4 | 6 | 9 |
| Tried to lose weight | 7 | 6 to 9 | 5 | 7 | 15 |
| Daily activity level | 8 | 7 to 8 | 9 | 19 | 12 |
| Weight goal | 9 | 9 to 10 | 10 | 8 | 3 |
| Joint pain | 10 | 7 to 13 | 11 | 15 | 6 |

The ranking is stable. Across the original XGBoost model and five bootstrap retrains, the mean pairwise rank correlation is 0.97 (Spearman, minimum 0.92), and the five most important features are the same in all six models. Different algorithms agree closely: the rank correlation of the SHAP rankings is 0.94 between XGBoost and Random Forest and 0.88 between XGBoost and logistic regression, although the latter is a linear model, and all three put age and gender first. Permutation importance agrees with the SHAP ranking at 0.78; it gives weight goal a higher rank (third) and several rare health features almost no weight. The lower part of the ranking is less certain: health features move by up to six places between retrains and are ordered differently by different methods. That age, gender, body size and activity habits drive the recommendations is robust; the order of the individual health conditions is not.

## 4.14 NHANES: validation against domain knowledge
The demographic patterns the model has learned (team sports and strength training for young men, aerobics and dance for women, walking increasing with age, running and sports declining with age) match those reported by Watson et al. (2016) for the same survey years. Because Watson et al. analysed the same survey descriptively, the agreement is expected, but it shows that the model and SHAP's account of it are consistent with observed behaviour and do not introduce artefacts of the method. Most health and goal effects are plausible: joint pain, arthritis and higher BMI push away from running, joint and back pain push towards stretching and yoga, walking difficulty pushes away from walking, and a goal of gaining weight pushes towards strength training. A few directions are harder to explain, such as stooping difficulty pushing towards team sports and joint pain and arthritis pushing slightly towards racquet and combat sports; these come from features with small SHAP values and unstable ranks (Section 4.13) and more likely reflect noise in small subgroups than real preferences. The explanations therefore identify the influential features consistently and plausibly, and they also show the limit of a registration profile: the model knows who does which kind of workout in general, mainly from age and gender, but cannot tell among similar people who prefers swimming and who prefers cycling.

## 4.15 Comparison of the two datasets
!TABLE 4.17 | Main findings on the two datasets
| Aspect | SmartFit (synthetic) | NHANES (real) |
|---|---|---|
| How the label arises | Deterministic rule over Goal, Equipment and Injury | Activity people report doing in the past 30 days |
| Strongest single association | Complete determination by three attributes | Gender, Cramér's V = 0.35 |
| Best weighted F1 | 1.0000 (XGBoost, MLP) | 0.3404 (XGBoost, test); 0.3347 (XGBoost and k-NN, repeated CV) |
| Best hit rate at 3 | 1.0000 (follows from perfect accuracy) | 0.7036 (logistic regression, test); 0.7074 (repeated CV, logistic regression with interactions) |
| Strongest non-learning baseline | 0.1435 accuracy (majority class) | 0.4550 accuracy, 0.7003 hit rate at 3 (popularity by age and gender) |
| Gain of the best model over that baseline | Very large | Small but significant: +0.0175 weighted F1 (XGBoost), +0.0095 hit rate at 3 (logistic regression) |
| Effect of reducing the profile (cold-start) | No loss, slight gain | Basic profile no better than the baseline; goals and activity items give most of the gain |
| Best algorithm | XGBoost and MLP tied on clean labels; MLP least robust under noise | Depends on the metric: tree ensembles and k-NN for F1, logistic regression for ranking |
| Most important features (SHAP) | Injury, Goal, Equipment (95% of importance) | Age and gender, then body size and activity habits; health features minor |
| Reliability of the explanations | Matches the generating rule exactly | Stable across retrains (0.97) and models (0.88 to 0.94); consistent with published NHANES patterns |

On SmartFit, the benchmark shows whether an algorithm can recover a clean rule, and SHAP identifies that rule exactly. On NHANES, a registration profile predicts a real person's main workout only to a limited degree: the best models improve on a demographic popularity rule by one to two percentage points, none of the tested improvements changes this, and the flat learning curve points to the profile itself as the limit. The explanations, however, are informative and reliable. They identify age and gender as the dominant features, followed by body size and activity habits, show how each feature acts on specific workouts, stay stable across retrained models and algorithms, and agree with published activity patterns. These results are discussed in relation to the thesis goal in Chapter 5.
